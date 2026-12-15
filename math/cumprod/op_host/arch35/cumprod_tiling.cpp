/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file cumprod_tiling.cpp
 * \brief Cumprod算子tiling实现（ascend950，PyPTO kernel）
 *
 * 视图分解 [outer, red, inner]（red = shape[axis]），与 op_kernel/cumprod.py 的
 * CumprodTiling 结构体（force-include 的 CumprodTiling_tiling.h）一一对应：
 *   - Dataflow A（inner > 1，扫描轴跨步）：job = outer × ceil(inner / W)，按dtype类别的W分块
 *   - Dataflow B（inner == 1，扫描轴连续）：job = ceil(outer / ROWS)
 * TilingKey 与 kernel 侧 CumprodTilingKey 的位 packing 一致：
 *   bit0 = Dataflow 取值索引，bit1-3 = DtypeClass 取值索引。
 */

#include <algorithm>
#include "../../cumprod_schedule.h"
#include "exe_graph/runtime/tiling_context.h"
#include "graph/utils/type_utils.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "log/log.h"
#include "CumprodTiling_tiling.h"

namespace optiling {

// TilingKey字段取值索引（与op_kernel/cumprod.py的CumprodTilingKey.values一一对应）
constexpr uint64_t DATAFLOW_STRIDED = 0;    // A：inner > 1
constexpr uint64_t DATAFLOW_CONTIGUOUS = 1; // B：inner == 1
constexpr uint64_t DTYPE_CLASS_FLOAT32 = 0;
constexpr uint64_t DTYPE_CLASS_FLOAT16 = 1;
constexpr uint64_t DTYPE_CLASS_BFLOAT16 = 2;
constexpr uint64_t DTYPE_CLASS_INT32 = 3;
constexpr uint64_t DTYPE_CLASS_INT8 = 4;
constexpr uint64_t DTYPE_CLASS_UINT8 = 5;

// kernel侧按dtype类别的lane宽度（A流W / B流ROWS），仅用于host侧job计数
constexpr int64_t LANE_WIDTH_32BIT = 64;  // fp32 / int32
constexpr int64_t LANE_WIDTH_16BIT = 128; // fp16 / bf16 / int8 / uint8

constexpr int64_t INPUT_X_INDEX = 0;
constexpr int64_t INPUT_AXIS_INDEX = 1;
constexpr int64_t ATTR_EXCLUSIVE_INDEX = 0;
constexpr int64_t ATTR_REVERSE_INDEX = 1;

// 向框架登记tiling data布局。字段与PyPTO生成的CumprodTiling一一对应。
BEGIN_TILING_DATA_DEF(CumprodTilingData)
TILING_DATA_FIELD_DEF(int64_t, outer)
TILING_DATA_FIELD_DEF(int64_t, red)
TILING_DATA_FIELD_DEF(int64_t, inner)
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(Cumprod, CumprodTilingData)

struct CumprodCompileInfo {};

template <typename T>
static ge::graphStatus ReadConstAxis(gert::TilingContext* context, const gert::Tensor* axisTensor, int64_t& axis)
{
    const T* axisData = axisTensor->GetData<T>();
    // For rank 0/1 every valid axis denotes the same scan. GE may invoke
    // compile-time tiling without the runtime scalar's data for these shapes.
    // If the value is available, retain the normal axis range validation below.
    if (axisData == nullptr) {
        const auto* shape = context->GetInputShape(INPUT_X_INDEX);
        if (shape != nullptr && shape->GetStorageShape().GetDimNum() <= 1) {
            axis = 0;
            return ge::GRAPH_SUCCESS;
        }
    }
    OP_CHECK_NULL_WITH_CONTEXT(context, axisData);
    axis = static_cast<int64_t>(axisData[0]);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetAxisValue(gert::TilingContext* context, int64_t& axis)
{
    const gert::Tensor* axisTensor = context->GetInputTensor(INPUT_AXIS_INDEX);
    OP_CHECK_IF(axisTensor == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "axis", "unknown",
                                                      "axis must be a compile-time constant scalar."),
                return ge::GRAPH_FAILED);
    ge::DataType axisType = axisTensor->GetDataType();
    switch (axisType) {
        case ge::DT_INT32:
            return ReadConstAxis<int32_t>(context, axisTensor, axis);
        case ge::DT_INT64:
            return ReadConstAxis<int64_t>(context, axisTensor, axis);
        default:
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "axis",
                                                  ge::TypeUtils::DataTypeToSerialString(axisType).c_str(),
                                                  "axis dtype must be int32 or int64.");
            return ge::GRAPH_FAILED;
    }
}

static ge::graphStatus GetDtypeClass(gert::TilingContext* context, uint64_t& dtypeClass, int64_t& laneWidth)
{
    auto inputDesc = context->GetInputDesc(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    ge::DataType dataType = inputDesc->GetDataType();
    switch (dataType) {
        case ge::DT_FLOAT:
            dtypeClass = DTYPE_CLASS_FLOAT32;
            laneWidth = LANE_WIDTH_32BIT;
            break;
        case ge::DT_FLOAT16:
            dtypeClass = DTYPE_CLASS_FLOAT16;
            laneWidth = LANE_WIDTH_16BIT;
            break;
        case ge::DT_BF16:
            dtypeClass = DTYPE_CLASS_BFLOAT16;
            laneWidth = LANE_WIDTH_16BIT;
            break;
        case ge::DT_INT32:
            dtypeClass = DTYPE_CLASS_INT32;
            laneWidth = LANE_WIDTH_32BIT;
            break;
        case ge::DT_INT8:
            dtypeClass = DTYPE_CLASS_INT8;
            laneWidth = LANE_WIDTH_16BIT;
            break;
        case ge::DT_UINT8:
            dtypeClass = DTYPE_CLASS_UINT8;
            laneWidth = LANE_WIDTH_16BIT;
            break;
        default:
            OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x",
                                      ge::TypeUtils::DataTypeToSerialString(dataType).c_str(),
                                      "float32, float16, bfloat16, int32, int8 or uint8");
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CumprodTilingFunc(gert::TilingContext* context)
{
    // 1、平台信息
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "aiv coreNum is %ld", coreNum), return ge::GRAPH_FAILED);

    // 2、dtype与lane宽度
    uint64_t dtypeClass = 0;
    int64_t laneWidth = 0;
    OP_CHECK_IF(GetDtypeClass(context, dtypeClass, laneWidth) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Cumprod: failed to resolve x dtype class."), return ge::GRAPH_FAILED);

    // 3、exclusive/reverse映射到tiling key（kernel四模式全支持，编译期折叠分支）
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* exclusive = attrs->GetAttrPointer<bool>(ATTR_EXCLUSIVE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, exclusive);
    const bool* reverse = attrs->GetAttrPointer<bool>(ATTR_REVERSE_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, reverse);
    const uint64_t exclusiveKey = *exclusive ? 1U : 0U;
    const uint64_t reverseKey = *reverse ? 1U : 0U;

    // 4、shape与axis归一化
    auto inputX = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    const gert::Shape& xShape = inputX->GetStorageShape();
    size_t dimNum = xShape.GetDimNum();

    int64_t axis = 0;
    OP_CHECK_IF(GetAxisValue(context, axis) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "Cumprod: axis must be a compile-time constant scalar."), return ge::GRAPH_FAILED);
    if (dimNum == 0) {
        // 0维张量：按[1]处理，仅允许axis=0/-1
        OP_CHECK_IF(axis != 0 && axis != -1,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "axis", std::to_string(axis).c_str(),
                                              "axis must be 0 or -1 for a 0-dim tensor"),
                    return ge::GRAPH_FAILED);
        axis = 0;
    } else {
        OP_CHECK_IF(axis < -static_cast<int64_t>(dimNum) || axis >= static_cast<int64_t>(dimNum),
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "axis", std::to_string(axis).c_str(),
                                              ("axis must be in range [-" + std::to_string(dimNum) + ", " +
                                               std::to_string(static_cast<int64_t>(dimNum) - 1) + "].")
                                                  .c_str()),
                    return ge::GRAPH_FAILED);
        if (axis < 0) {
            axis += static_cast<int64_t>(dimNum);
        }
    }

    // 5、[outer, red, inner]分解
    int64_t outerNum = 1;
    int64_t innerNum = 1;
    for (size_t i = 0; i < static_cast<size_t>(axis); ++i) {
        outerNum *= xShape.GetDim(i);
    }
    for (size_t i = static_cast<size_t>(axis) + 1; i < dimNum; ++i) {
        innerNum *= xShape.GetDim(i);
    }
    int64_t axisNum = (dimNum == 0) ? 1 : xShape.GetDim(static_cast<size_t>(axis));

    // 6、填充tiling data（CumprodTiling来自PyPTO kernel的dataclass，经force-include可见）
    CumprodTiling* tilingData = context->GetTilingData<CumprodTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->outer = outerNum;
    tilingData->red = axisNum;
    tilingData->inner = innerNum;

    // 7、block_dim与tiling key
    uint64_t dataflow = DATAFLOW_CONTIGUOUS;
    int64_t jobs = 0;
    uint64_t segKey = 0;
    if (innerNum > 1) {
        dataflow = DATAFLOW_STRIDED;
        int64_t chunks = (innerNum + laneWidth - 1) / laneWidth;
        jobs = outerNum * chunks;
    } else {
        const int64_t rowsPerJob = std::max<int64_t>(1, std::min(laneWidth, (outerNum + coreNum - 1) / coreNum));
        jobs = (outerNum + rowsPerJob - 1) / rowsPerJob;
        if ((dtypeClass == DTYPE_CLASS_FLOAT32 || dtypeClass == DTYPE_CLASS_INT32) &&
            CumprodSchedule::UseSegments(outerNum, axisNum, innerNum, coreNum)) {
            segKey = 1;
            jobs = outerNum;
        }
    }
    // Parallel scan is a private tiling specialization; public attrs remain unchanged.
    if ((dtypeClass == DTYPE_CLASS_FLOAT32 || dtypeClass == DTYPE_CLASS_INT32) && outerNum == 1 && innerNum == 1 &&
        axisNum >= 8192) {
        segKey = 2;
        jobs = std::min<int64_t>(128, std::max<int64_t>(1, axisNum / 8192));
    }
    if ((dtypeClass == DTYPE_CLASS_FLOAT32 || dtypeClass == DTYPE_CLASS_INT32) && innerNum > 1 && axisNum >= 8192 &&
        jobs <= coreNum / 2) {
        segKey = 3;
        jobs = std::min<int64_t>(64, coreNum);
    }
    if ((dtypeClass == DTYPE_CLASS_FLOAT16 || dtypeClass == DTYPE_CLASS_BFLOAT16) && outerNum == 1 && innerNum == 1 &&
        axisNum >= 8192) {
        segKey = 1;
        jobs = std::min<int64_t>(64, coreNum);
    }
    int64_t blockDim = (jobs < coreNum) ? jobs : coreNum;
    if (blockDim < 1) {
        blockDim = 1; // 空tensor：kernel侧循环为空，仅保底启动
    }
    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    // Reserve for every possible runtime core limit, not only the requested grid.
    // For C <= blockDim: C*(ceil(ceil(N/(512*C))*8/120)+2)
    // is bounded by ceil(N/(64*120)) + 4*blockDim rows of 64 floats.
    const size_t parallelRows = static_cast<size_t>((axisNum + 7679) / 7680 + 4 * blockDim);
    currentWorkspace[0] = (segKey == 2) ? parallelRows * 64U * sizeof(float) :
                                          ((segKey == 3) ? static_cast<size_t>(blockDim) * 128U * sizeof(float) :
                                                           ((segKey == 1 && (dtypeClass == DTYPE_CLASS_FLOAT16 ||
                                                                             dtypeClass == DTYPE_CLASS_BFLOAT16)) ?
                                                                static_cast<size_t>(blockDim) * 16U * sizeof(uint16_t) :
                                                                0U));

    context->SetTilingKey(dataflow | (dtypeClass << 1) | (exclusiveKey << 4) | (reverseKey << 5) | (segKey << 6));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForCumprod([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Cumprod)
    .Tiling(CumprodTilingFunc)
    .TilingParse<CumprodCompileInfo>(TilingParseForCumprod)
    .TilingInputsDataDependency({1});
} // namespace optiling
