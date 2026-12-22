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
 * - Zhou Jiamin <@zhou-jiamin-666>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file lin_space_d_tiling.cpp
 * \brief LinSpaceD operator tiling implementation
 */
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/lin_space_d_tiling_data.h"
#include "../op_kernel/lin_space_d_tiling_key.h"

namespace optiling {

static const size_t INPUT_IDX_START = 0;
static const size_t INPUT_IDX_STOP = 1;
static const size_t INPUT_IDX_NUM = 2;
static const uint64_t USER_SIZE = 0;

struct LinSpaceDCompileInfo {};

// 获取平台信息
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint32_t& coreNum, uint64_t& wsSysSize)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNum();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    wsSysSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

// 获取shape和数据类型信息
static ge::graphStatus GetShapeAndTypeInfo(gert::TilingContext* context, int64_t& totalLength, ge::DataType& start_type,
                                           ge::DataType& end_type)
{
    // 获取num输入张量
    auto tensorN = context->GetInputTensor(INPUT_IDX_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, tensorN);
    OP_CHECK_IF(tensorN->GetDataType() != ge::DT_INT64, OP_LOGE(context, "num must be int64."),
                return ge::GRAPH_FAILED);
    const auto* dataPtr = tensorN->GetData<int64_t>();
    OP_CHECK_NULL_WITH_CONTEXT(context, dataPtr);
    OP_CHECK_IF(*dataPtr < 0, OP_LOGE(context, "num must be non-negative."), return ge::GRAPH_FAILED);
    totalLength = *dataPtr;

    // 获取数据类型
    auto inputStartDesc = context->GetInputDesc(INPUT_IDX_START);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStartDesc);
    start_type = inputStartDesc->GetDataType();

    auto inputEndDesc = context->GetInputDesc(INPUT_IDX_STOP);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputEndDesc);
    end_type = inputEndDesc->GetDataType();

    return ge::GRAPH_SUCCESS;
}

// 获取WorkspaceSize信息
static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context, uint64_t wsSysSize, uint64_t userSize)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = wsSysSize + userSize;
    return ge::GRAPH_SUCCESS;
}

// tiling 分发入口
static ge::graphStatus LinSpaceDTilingFunc(gert::TilingContext* context)
{
    // 获取平台运行信息
    uint32_t coreNum;
    uint64_t wsSysSize;
    uint64_t userSize = USER_SIZE;
    OP_CHECK_IF(GetPlatformInfo(context, coreNum, wsSysSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    // 获取shape和类型信息
    int64_t totalLength;
    ge::DataType start_type, end_type;
    OP_CHECK_IF(GetShapeAndTypeInfo(context, totalLength, start_type, end_type) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetShapeAndTypeInfo error"), return ge::GRAPH_FAILED);

    // 获取WorkspaceSize信息
    OP_CHECK_IF(GetWorkspaceSize(context, wsSysSize, userSize) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetWorkspaceSize error"), return ge::GRAPH_FAILED);

    // Each kernel iteration produces one 32-byte tile, including the final partial tile.
    auto* tiling = context->GetTilingData<LinSpaceDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    const int64_t tiles = Ops::Base::CeilDiv<int64_t>(totalLength, LIN_SPACE_D_TILE_ELEMENTS);
    const uint32_t blockDim = tiles == 0 ? 1 : static_cast<uint32_t>(std::min<int64_t>(tiles, coreNum));
    tiling->totalLength = totalLength;
    tiling->tilesPerCore = tiles / blockDim;
    tiling->extraTiles = tiles % blockDim;
    context->SetBlockDim(blockDim);

    uint64_t tilingKey = 0;
    if ((start_type == ge::DT_UINT8 || start_type == ge::DT_BF16 || start_type == ge::DT_FLOAT16 ||
         start_type == ge::DT_FLOAT || start_type == ge::DT_INT8 || start_type == ge::DT_INT16 ||
         start_type == ge::DT_INT32) &&
        (end_type == ge::DT_UINT8 || end_type == ge::DT_BF16 || end_type == ge::DT_FLOAT16 ||
         end_type == ge::DT_FLOAT || end_type == ge::DT_INT8 || end_type == ge::DT_INT16 || end_type == ge::DT_INT32)) {
        tilingKey = GET_TPL_TILING_KEY(start_type, end_type);
        OP_CHECK_IF(context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS, OP_LOGE(context, "SetTilingKey failed"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE(context, "Unsupported data type combination");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLinSpaceD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口
IMPL_OP_OPTILING(LinSpaceD)
    .Tiling(LinSpaceDTilingFunc)
    .TilingInputsDataDependency({2})
    .TilingParse<LinSpaceDCompileInfo>(TilingParseForLinSpaceD);
} // namespace optiling
