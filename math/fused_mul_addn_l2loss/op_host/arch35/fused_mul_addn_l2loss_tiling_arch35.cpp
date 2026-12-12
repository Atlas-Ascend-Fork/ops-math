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
 * \file fused_mul_addn_l2loss_tiling_arch35.cpp
 * \brief FusedMulAddNL2loss arch35 tiling
 *        展平为一维，按核均分；不使用 workspace
 *        （y2 归约：fp16/fp32 统一走 per-core (acc, comp) → y1 尾部 scratch →
 *          core0 确定性合并，见 kernel 注释）
 */

#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "fused_mul_addn_l2loss_tiling_arch35.h"
#include "log/log.h"

using namespace optiling;

// asc_opc 编译需要注册 tiling 结构体（字段与 op_kernel 侧 plain struct 二进制一致）
BEGIN_TILING_DATA_DEF(FusedMulAddNL2lossTilingDataDef)
TILING_DATA_FIELD_DEF(int64_t, totalElements);
TILING_DATA_FIELD_DEF(int64_t, coreElements);
TILING_DATA_FIELD_DEF(int64_t, tailCoreElements);
TILING_DATA_FIELD_DEF(int64_t, ubTileSize);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FusedMulAddNL2loss, FusedMulAddNL2lossTilingDataDef)

using namespace ge;

namespace optiling {

static constexpr int64_t VL = 64;       // fp32 向量寄存器宽度
static constexpr int64_t QUEUE_NUM = 3; // x1_in, x2_in, y1_out（双缓冲）
static constexpr int64_t DOUBLE_BUFFER = 2;

static constexpr int64_t FLOAT_BYTES = 4;
// TPipe 元数据 + ReduceSum 小 buffer(320B) + TwoSum 补偿累加 scratch(6 x 32B) + 余量
static constexpr int64_t RESERVED_UB = 8768;

ge::graphStatus FusedMulAddNL2lossTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        auto compileInfo = reinterpret_cast<const FusedMulAddNL2lossCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfo == nullptr, OP_LOGE(context_, "compile info is null"), return ge::GRAPH_FAILED);
        coreNum_ = compileInfo->coreNum;
        ubSize_ = compileInfo->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();
        uint64_t ubSizePlatForm = 0;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
        ubSize_ = static_cast<int64_t>(ubSizePlatForm);
    }
    OP_CHECK_IF(coreNum_ <= 0, OP_LOGE(context_, "invalid coreNum %ld", coreNum_), return ge::GRAPH_FAILED);
    OP_CHECK_IF(ubSize_ <= 0, OP_LOGE(context_, "invalid ubSize %ld", ubSize_), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMulAddNL2lossTiling::DoTiling()
{
    if (GetPlatformInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    // README 约束：x1/x2/x3 dtype 必须一致且仅支持 FLOAT/FLOAT16（kernel 路径不经过 GE InferDataType，须在此校验）
    auto inputX1Desc = context_->GetInputDesc(0);
    auto inputX2Desc = context_->GetInputDesc(1);
    auto inputX3Desc = context_->GetInputDesc(2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX1Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX2Desc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX3Desc);
    ge::DataType x1Dtype = inputX1Desc->GetDataType();
    ge::DataType x2Dtype = inputX2Desc->GetDataType();
    ge::DataType x3Dtype = inputX3Desc->GetDataType();
    OP_CHECK_IF(
        x1Dtype != ge::DT_FLOAT && x1Dtype != ge::DT_FLOAT16,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x1", Ops::Base::ToString(x1Dtype).c_str(),
                                              "The dtype of x1 must be FLOAT or FLOAT16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        x2Dtype != x1Dtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x1, x2", Ops::Base::ToString(x2Dtype).c_str(),
                                               "The dtype of x2 must match the dtype of x1"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        x3Dtype != x1Dtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x1, x3", Ops::Base::ToString(x3Dtype).c_str(),
                                               "The dtype of x3 must match the dtype of x1"),
        return ge::GRAPH_FAILED);

    // 取 x1 shape，展平为 N
    auto inputX1Shape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX1Shape);
    auto shapeX1 = inputX1Shape->GetStorageShape();
    // ND 合法 rank 0..8，rank-9 拒绝（与 InferShape kMaxNdrRank=8 对齐；kernel 路径不经过 GE InferShape，须在此校验）
    int64_t x1Rank = static_cast<int64_t>(shapeX1.GetDimNum());
    OP_CHECK_IF(x1Rank > 8,
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x1", std::to_string(x1Rank).c_str(), "0..8"),
                return ge::GRAPH_FAILED);
    int64_t totalN = shapeX1.GetShapeSize();
    OP_CHECK_IF(totalN <= 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x1", std::to_string(totalN).c_str(),
                                                          "total elements must be greater than 0"),
                return ge::GRAPH_FAILED);

    // 对齐 910b verifier：x2 必须与 x1 元素数一致（kernel 按同一 N 索引 x2）
    auto inputX2Shape = context_->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX2Shape);
    int64_t totalX2 = inputX2Shape->GetStorageShape().GetShapeSize();
    std::string x2Reason = "elements must equal x1 elements (" + std::to_string(totalN) + ")";
    OP_CHECK_IF(totalX2 != totalN,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x2",
                                                          std::to_string(totalX2).c_str(), x2Reason.c_str()),
                return ge::GRAPH_FAILED);

    // README 约束：x3 为单元素张量（kernel 按 x3[0] 标量广播）；未知维跳过元素数校验
    auto inputX3Shape = context_->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX3Shape);
    auto shapeX3 = inputX3Shape->GetStorageShape();
    int64_t totalX3 = shapeX3.GetShapeSize();
    OP_CHECK_IF(
        totalX3 < 0,
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x3", std::to_string(totalX3).c_str(),
                                                  "The shape size of x3 must be non-negative"),
        return ge::GRAPH_FAILED);
    // 空 x3（totalX3==0）同样拒绝：kernel Init 无条件读 x3[0]，0 元素张量会越界 GM 读
    OP_CHECK_IF(totalX3 != 1,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context_->GetNodeName(), "x3", std::to_string(totalX3).c_str(), "must be a single-element tensor"),
                return ge::GRAPH_FAILED);

    // UB tile 宽度：fp32 路径 3 队列×双缓冲×4B + reduceTmp 4B = 28B/elem；
    // fp16 路径 3 队列×双缓冲×2B + 3 个 fp32 计算 buf×4B + reduceTmp 4B 同为 28B/elem
    int64_t ubAvail = ubSize_ - RESERVED_UB;
    int64_t perElemBytes = (QUEUE_NUM * DOUBLE_BUFFER + 1) * FLOAT_BYTES; // 7 buf × 4B
    int64_t ubTileSize = (ubAvail / perElemBytes) / VL * VL;              // FloorAlign to VL
    OP_CHECK_IF(ubTileSize < VL,
                OP_LOGE(context_, "ub too small, ubTileSize=%ld, must be at least VL=%ld", ubTileSize, VL),
                return ge::GRAPH_FAILED);

    // 核数：每核至少 VL 个元素（1 个完整向量寄存器），不超过平台核数
    int64_t usedCores = totalN / VL;
    if (usedCores > coreNum_) {
        usedCores = coreNum_;
    }
    if (usedCores < 1) {
        usedCores = 1;
    }

    // 每核元素数（前 usedCores-1 核），尾核取余
    int64_t coreElements = totalN / usedCores;
    int64_t tailCoreElements = totalN - coreElements * (usedCores - 1);

    // 不使用框架 workspace：y2 跨核确定性归约借用 y1 尾部 scratch（见 kernel 注释）
    int64_t wsBytes = 0;

    // 填 tiling data
    auto* tilingData = reinterpret_cast<FusedMulAddNL2lossTilingData*>(context_->GetRawTilingData()->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    tilingData->totalElements = totalN;
    tilingData->coreElements = coreElements;
    tilingData->tailCoreElements = tailCoreElements;
    tilingData->ubTileSize = ubTileSize;
    context_->GetRawTilingData()->SetDataSize(sizeof(FusedMulAddNL2lossTilingData));

    context_->SetBlockDim(usedCores);
    context_->SetTilingKey(0); // 单一路径，key=0 对应 kernel 函数索引 _0
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = wsBytes;

    OP_LOGI(context_, "FusedMulAddNL2loss tiling: N=%ld, cores=%ld, coreElem=%ld, tailElem=%ld, ubTile=%ld, ws=%ld",
            totalN, usedCores, coreElements, tailCoreElements, ubTileSize, wsBytes);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingForFusedMulAddNL2loss(gert::TilingContext* context)
{
    FusedMulAddNL2lossTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForFusedMulAddNL2loss(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<FusedMulAddNL2lossCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    uint64_t ubSizePlatForm = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSize = static_cast<int64_t>(ubSizePlatForm);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedMulAddNL2loss)
    .Tiling(TilingForFusedMulAddNL2loss)
    .TilingParse<FusedMulAddNL2lossCompileInfo>(TilingPrepareForFusedMulAddNL2loss);

} // namespace optiling
