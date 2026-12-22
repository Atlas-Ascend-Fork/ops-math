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
 * \file logical_or_tiling.cpp
 * \brief
 */

#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/logical_or_tiling_data.h"
#include "../op_kernel/logical_or_tiling_key.h"

namespace optiling {
namespace {
constexpr uint64_t BLOCK_SIZE = 32;
// Three double-buffered BOOL queues and two half buffers.
constexpr uint64_t UB_BYTES_PER_ELEMENT = 3 * 2 + 2 * sizeof(uint16_t);

struct LogicalOrCompileInfo {};

static ge::graphStatus SetBroadcastInfo(gert::TilingContext* context, LogicalOrTilingData& tiling)
{
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    const auto* y = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, y);
    const auto& a = x1->GetStorageShape();
    const auto& b = x2->GetStorageShape();
    const auto& out = y->GetStorageShape();
    const size_t rank = out.GetDimNum();
    OP_CHECK_IF(rank > LOGICAL_OR_MAX_DIMS || rank != std::max(a.GetDimNum(), b.GetDimNum()),
                OP_LOGE(context, "Invalid LogicalOr output rank."), return ge::GRAPH_FAILED);

    bool broadcast = false;
    uint64_t stride1 = 1;
    uint64_t stride2 = 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = out.GetDim(rank - 1 - i);
        const int64_t dim1 = i < a.GetDimNum() ? a.GetDim(a.GetDimNum() - 1 - i) : 1;
        const int64_t dim2 = i < b.GetDimNum() ? b.GetDim(b.GetDimNum() - 1 - i) : 1;
        OP_CHECK_IF(dim < 0 || (dim1 != dim2 && dim1 != 1 && dim2 != 1) || dim != (dim1 == 1 ? dim2 : dim1),
                    OP_LOGE(context, "Invalid LogicalOr broadcast or output shape."), return ge::GRAPH_FAILED);
        if (dim == 1) {
            continue;
        }
        broadcast |= dim1 != dim2;
        const uint32_t axis = tiling.rank++;
        tiling.shape[axis] = dim;
        tiling.x1Stride[axis] = dim1 == 1 ? 0 : stride1;
        tiling.x2Stride[axis] = dim2 == 1 ? 0 : stride2;
        stride1 *= dim1;
        stride2 *= dim2;
    }
    const int64_t length = out.GetShapeSize();
    OP_CHECK_IF(length < 0, OP_LOGE(context, "Invalid LogicalOr output size."), return ge::GRAPH_FAILED);
    tiling.totalLength = length;
    if (length == 0 || !broadcast) {
        tiling.rank = 0;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LogicalOrTilingFunc(gert::TilingContext* context)
{
    auto* tiling = context->GetTilingData<LogicalOrTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    *tiling = {};
    if (SetBroadcastInfo(context, *tiling) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const uint32_t coreNum = platform.GetCoreNum();
    tiling->tileLength = Ops::Base::FloorAlign(ubSize / UB_BYTES_PER_ELEMENT, BLOCK_SIZE);
    OP_CHECK_IF(coreNum == 0 || tiling->tileLength == 0, OP_LOGE(context, "Invalid core count or UB size."),
                return ge::GRAPH_FAILED);

    const uint64_t length = tiling->totalLength;
    const uint64_t cores = length <= tiling->tileLength && tiling->rank == 0 ? 1 : coreNum;
    tiling->blockLength = Ops::Base::CeilAlign(Ops::Base::CeilDiv(length, cores), BLOCK_SIZE);
    context->SetBlockDim(length == 0 ? 1 : Ops::Base::CeilDiv(length, tiling->blockLength));
    context->SetTilingKey(tiling->rank == 0 ? ELEMENTWISE_TPL_SCH_MODE_0 : ELEMENTWISE_TPL_SCH_MODE_1);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLogicalOr([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

} // namespace
IMPL_OP_OPTILING(LogicalOr).Tiling(LogicalOrTilingFunc).TilingParse<LogicalOrCompileInfo>(TilingParseForLogicalOr);
} // namespace optiling
