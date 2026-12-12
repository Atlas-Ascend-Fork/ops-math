/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Liu Jun <@kbryantttt>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file triu_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/triu_tiling_data.h"
#include "../op_kernel/triu_tiling_key.h"

namespace optiling {
namespace {
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
const uint32_t minNum = 1;

const uint32_t keyOne = 1;
const uint32_t keyTwo = 2;
const uint32_t keyThree = 3;
const uint32_t keyFour = 4;

const uint32_t bufferTwo = 2;
const uint32_t bufferFour = 4;
const uint32_t BlockSize = 32;
const uint32_t computeBatchSize = 256;

struct TriuCompileInfo {};
} // namespace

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

// 获取属性，shape信息
static ge::graphStatus GetShapeAttrsInfo(gert::TilingContext* context, int64_t& totalIdx, ge::DataType& dataType)
{
    // 获取输入shape信息
    auto inputX = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputX);
    totalIdx = inputX->GetStorageShape().GetShapeSize();
    // dtype校验
    const std::set<ge::DataType> supportedDtype = {ge::DT_INT32, ge::DT_INT16, ge::DT_FLOAT, ge::DT_FLOAT16};
    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    if (supportedDtype.count(dataType) == 0) {
        OP_LOGE(context, "invalid dtype");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus TriuTilingFunc(gert::TilingContext* context)
{
    // 1、获取平台运行信息
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);
    // 2、获取shape、属性信息
    int64_t totalIdx = 0;
    ge::DataType dataType;
    OP_CHECK_IF(GetShapeAttrsInfo(context, totalIdx, dataType) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAttrsInfo error"), return ge::GRAPH_FAILED);
    // handle empty input
    if (totalIdx <= 0) {
        TriuTilingData* tiling = context->GetTilingData<TriuTilingData>();
        OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
        memset_s(tiling, sizeof(TriuTilingData), 0, sizeof(TriuTilingData));
        context->SetBlockDim(1);
        context->SetTilingKey(GET_TPL_TILING_KEY(ELEMENTWISE_TPL_SCH_MODE_0));
        return ge::GRAPH_SUCCESS;
    }
    // 3、获取WorkspaceSize信息
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    // 4、设置tiling信息
    TriuTilingData* tiling = context->GetTilingData<TriuTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(TriuTilingData), 0, sizeof(TriuTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint32_t typeSize = 0;
    ge::TypeUtils::GetDataTypeLength(dataType, typeSize);
    if (typeSize == 0) {
        OP_LOGE(context, "typeSize is 0");
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(1);
    const auto inputShape = context->GetInputTensor(0)->GetOriginShape();
    const int64_t dimSize = inputShape.GetDimNum();
    int64_t matrixNum = 1;
    int64_t dim = 0;
    for (; dim < dimSize - 2; ++dim) {
        matrixNum *= inputShape.GetDim(dim);
    }
    const int64_t rowLength = inputShape.GetDim(dim);
    int64_t columnLength = inputShape.GetDim(dim + 1);
    const int64_t matrixSize = rowLength * columnLength;
    const int64_t diagVal = *context->GetAttrs()->GetInt(0);

    uint64_t tilingKey = keyOne;
    if (diagVal <= -rowLength) {
        tilingKey = keyTwo;
    } else if (diagVal >= columnLength - 1) {
        tilingKey = keyThree;
    }

    const uint32_t alignNum = BlockSize / typeSize;
    const uint32_t totalLengthAligned = (matrixNum * matrixSize + alignNum - 1) / alignNum * alignNum;
    uint64_t loopCnt;
    uint64_t fullTileLength;
    uint64_t lastTileLength;
    int32_t fullCnt = 0;
    int32_t lastCnt = 0;
    if (tilingKey == keyOne && diagVal <= 0 && columnLength % (computeBatchSize / typeSize) == 0) {
        // The aligned fast path tiles one matrix at a time.
        tilingKey = keyFour;
        if (columnLength == 0) {
            columnLength = minNum;
        }
        const uint64_t ubLength = (ubSize / typeSize / bufferFour) / columnLength * columnLength;
        loopCnt = (matrixSize + ubLength - 1) / ubLength;
        if (loopCnt == 1) {
            lastCnt = rowLength;
        } else {
            fullCnt = ubLength / columnLength;
            lastCnt = rowLength - fullCnt * (loopCnt - 1);
        }
        fullTileLength = fullCnt * columnLength;
        lastTileLength = lastCnt * columnLength;
    } else {
        // The zero-fill kernel uses separate double-buffered input and output queues.
        const uint32_t bufferCount = tilingKey == keyThree ? bufferFour : bufferTwo;
        const uint64_t ubLength = (ubSize / typeSize / bufferCount) / alignNum * alignNum - alignNum;
        loopCnt = (totalLengthAligned + ubLength - 1) / ubLength;
        fullTileLength = loopCnt == 1 ? 0 : ubLength;
        lastTileLength = totalLengthAligned - ubLength * (loopCnt - 1);
    }

    tiling->totalLengthAligned = totalLengthAligned;
    tiling->matrixNum = matrixNum;
    tiling->matrixSize = matrixSize;
    tiling->rowLength = rowLength;
    tiling->columnLength = columnLength;
    tiling->diagVal = diagVal;
    tiling->loopCnt = loopCnt;
    tiling->fullTileLength = fullTileLength;
    tiling->lastTileLength = lastTileLength;
    tiling->fullCnt = fullCnt;
    tiling->lastCnt = lastCnt;
    tiling->alignNum = alignNum;
    tiling->typeSize = typeSize;

    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForTriu([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(Triu).Tiling(TriuTilingFunc).TilingParse<TriuCompileInfo>(TilingParseForTriu);
} // namespace optiling
