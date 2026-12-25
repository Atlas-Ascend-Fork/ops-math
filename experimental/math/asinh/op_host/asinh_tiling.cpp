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
 * \file asinh_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/asinh_tiling_data.h"
#include "../op_kernel/asinh_tiling_key.h"

namespace optiling {

constexpr int32_t BUFFER_NUM = 2;
static const int64_t MULTI_CORE_SHAPE_SIZE_LIMIT = 2048; // 2k x 8字节 * OP_COEXISTING_NUM小于192k
static const uint32_t
    OP_COEXISTING_NUM = 8; // 算子计算过程中需要用到的Tensor内存数量（基于Asinh类中TQue+TBuf占用的空间来的）
constexpr uint32_t g_dataSize[] = {4, 2, 1, 4, 1, 2, 2, 8, 4, 1, 4}; // 数据类型占用字节数，数组下标参考ge::DataType
static const uint32_t BUFFER_ALIGN = 256;                            // kernel侧计算的时候必须用256字节对齐
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

struct AsinhCompileInfo {};
// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

// tiling 计算生成
static ge::graphStatus CalcTilingData(const uint64_t totalLength, const ge::DataType dtype_x, const uint64_t coreNum,
                                      uint64_t ubSize, AsinhTilingData& tiling)
{
    const int32_t dtypeIdx = static_cast<int32_t>(dtype_x);
    if (dtypeIdx < 0 || static_cast<size_t>(dtypeIdx) >= sizeof(g_dataSize) / sizeof(g_dataSize[0]) ||
        dtype_x > ge::DataType::DT_DOUBLE || coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    if (totalLength == 0) {
        tiling.formerCoreNum = 1;
        tiling.tailCoreNum = 0;
        tiling.formerCoreDataNum = 0;
        tiling.tailCoreDataNum = 0;
        tiling.formerCoreLoopCount = 0;
        tiling.formerCoreFormerDataNum = 0;
        tiling.formerCoreTailDataNum = 0;
        tiling.tailCoreLoopCount = 0;
        tiling.tailCoreFormerDataNum = 0;
        tiling.tailCoreTailDataNum = 0;
        return ge::GRAPH_SUCCESS;
    }

    uint64_t tileBufferLen = ubSize / (g_dataSize[dtypeIdx] * OP_COEXISTING_NUM);
    // tileBufferLen必须保证占用字节数是256整数倍
    uint64_t align_len = BUFFER_ALIGN / g_dataSize[dtypeIdx];
    tileBufferLen = (tileBufferLen / align_len) * align_len;
    if (tileBufferLen == 0) {
        return ge::GRAPH_FAILED;
    }

    if (totalLength <= MULTI_CORE_SHAPE_SIZE_LIMIT) { /* 数据量小用单核即可 */
        tiling.formerCoreNum = 1;
        tiling.tailCoreNum = 0;
        tiling.formerCoreDataNum = totalLength;
        tiling.tailCoreDataNum = 0;
        tiling.formerCoreLoopCount = (totalLength + tileBufferLen - 1) / tileBufferLen;
        tiling.formerCoreFormerDataNum = totalLength > tileBufferLen ? tileBufferLen : totalLength;
        tiling.formerCoreTailDataNum = totalLength % tileBufferLen == 0 ? tileBufferLen : totalLength % tileBufferLen;
        tiling.tailCoreLoopCount = 0;
        tiling.tailCoreFormerDataNum = 0;
        tiling.tailCoreTailDataNum = 0;
        return ge::GRAPH_SUCCESS;
    } else {
        tiling.formerCoreNum = totalLength % coreNum == 0 ? coreNum : totalLength % coreNum;
        tiling.tailCoreNum = coreNum - tiling.formerCoreNum; /* 不能均分的场景时，后核比前核少处理一个 */

        tiling.formerCoreDataNum = (totalLength + coreNum - 1) / coreNum;
        tiling.tailCoreDataNum = tiling.tailCoreNum == 0 ? 0 : totalLength / coreNum;

        tiling.formerCoreLoopCount = (tiling.formerCoreDataNum + tileBufferLen - 1) / tileBufferLen;
        tiling.formerCoreFormerDataNum = tiling.formerCoreDataNum > tileBufferLen ? tileBufferLen :
                                                                                    tiling.formerCoreDataNum;
        tiling.formerCoreTailDataNum = tiling.formerCoreDataNum % tileBufferLen == 0 ?
                                           tileBufferLen :
                                           tiling.formerCoreDataNum % tileBufferLen;

        tiling.tailCoreLoopCount = (tiling.tailCoreDataNum + tileBufferLen - 1) / tileBufferLen;
        tiling.tailCoreFormerDataNum = tiling.tailCoreDataNum > tileBufferLen ? tileBufferLen : tiling.tailCoreDataNum;
        tiling.tailCoreTailDataNum = tiling.tailCoreDataNum % tileBufferLen == 0 ?
                                         tileBufferLen :
                                         tiling.tailCoreDataNum % tileBufferLen;
        return ge::GRAPH_SUCCESS;
    }
}

// tiling 分发入口
static ge::graphStatus AsinhTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    // 2、获取shape、属性信息
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    ge::DataType dtype_x = inputDesc->GetDataType();
    uint32_t D_T_X = static_cast<uint32_t>(dtype_x);
    int64_t shapeSize = inputShape->GetOriginShape().GetShapeSize();
    OP_CHECK_IF(shapeSize < 0, OP_LOGE(context, "shapeSize is negative: %ld", shapeSize), return ge::GRAPH_FAILED);
    uint64_t totalLength = static_cast<uint64_t>(shapeSize);

    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    AsinhTilingData* tiling = context->GetTilingData<AsinhTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(
        CalcTilingData(totalLength, dtype_x, static_cast<uint64_t>(coreNum), ubSize, *tiling) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "CalcTilingData error"), return ge::GRAPH_FAILED);
    context->SetBlockDim(tiling->formerCoreNum + tiling->tailCoreNum);
    ASCENDC_TPL_SEL_PARAM(context, D_T_X); // 模板参数tilingkey配置
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForAsinh([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}
// tiling注册入口.
IMPL_OP_OPTILING(Asinh).Tiling(AsinhTilingFunc).TilingParse<AsinhCompileInfo>(TilingParseForAsinh);
} // namespace optiling
