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
 * \file reduce_any_tiling_arch35.cpp
 * \brief tiling for reduce any
 */

#include "reduce_any_tiling_arch35.h"
#include "reduce_any_fast_plan.h"
#include "platform/platform_ascendc.h"
#include "../../op_kernel/arch35/reduce_any_dag.h"
#include "../../op_kernel/arch35/reduce_any_tiling_key.h"
#include "atvoss/reduce/reduce_tiling_data.h"
#include "op_host/tiling_base_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

namespace optiling {
using namespace Ops::Base;
static ge::graphStatus ScheduleReduceAny(gert::TilingContext* context, ReduceOpInputParam& opInput,
                                         ReduceTilingKey& key)
{
    const auto dType = opInput.inputDtype;
    if (dType == ge::DT_FLOAT) {
        return Tiling4ReduceOp<NsReduceAny::ReduceAnyDagB32<float, int32_t>::OpDag>(context, opInput, key);
    } else if (dType == ge::DT_BF16) {
        return Tiling4ReduceOp<NsReduceAny::ReduceAnyDagB32<bfloat16_t, int32_t>::OpDag>(context, opInput, key);
    } else {
        return Tiling4ReduceOp<NsReduceAny::ReduceAnyDag<int8_t, half>::OpDag>(context, opInput, key);
    }
}

static bool TryFastTiling(gert::TilingContext* context, const ReduceOpInputParam& input)
{
    if (context->GetPlatformInfo() == nullptr) {
        return false;
    }
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    if (platform.GetCurNpuArch() != Ops::Base::DAV_3510) {
        return false;
    }
    const auto type = input.inputDtype;
    if (input.dimStrides.size() != input.shape.size()) {
        return false;
    }
    const uint32_t bytes = ge::GetSizeByDataType(type);
    const uint32_t cores = platform.GetCoreNumAiv();
    NsReduceAny::FastPlan plan;
    if (!plan.Init(
            input.shape.size(), input.axes, input.axes.size(), [&](int64_t i) { return input.shape[i]; },
            [&](int64_t i) { return input.dimStrides[i]; }, bytes, cores)) {
        return false;
    }
    ReduceTilingKey key{};
    key.isContiguous = true;
    key.batchInvariant = false;
    const uint32_t width = plan.reduced * bytes;
    const uint32_t tile = REDUCE_ANY_FAST_TILE(width);
    const bool powerOfTwo = (width & (width - 1)) == 0;
    if (plan.inner > 1) {
        key.patternID = REDUCE_ANY_FAST_INNER;
    } else if (plan.IsWord(bytes)) {
        key.patternID = REDUCE_ANY_FAST_WORD;
        key.loopARCount = width;
    } else if (plan.outer == 1 && powerOfTwo && width >= NsReduceAny::ALIGN_BYTES) {
        key.patternID = REDUCE_ANY_FAST_FULL;
        key.loopARCount = __builtin_ctz(width);
    } else if (plan.outer % tile == 0 && plan.outer / tile <= cores && powerOfTwo &&
               width >= NsReduceAny::SHORT_ROW_BYTES && width <= NsReduceAny::MAX_ALIGNED_BYTES) {
        key.patternID = REDUCE_ANY_FAST_ALIGNED;
        key.loopARCount = __builtin_ctz(width);
        plan.tile = tile;
        plan.blocks = plan.outer / tile;
    } else if (plan.outer == 1 && width <= NsReduceAny::PACKED_WIDTH_LIMIT) {
        key.patternID = REDUCE_ANY_FAST_SMALL;
    } else if (type == ge::DT_BOOL && plan.reduced <= NsReduceAny::PACKED_WIDTH_LIMIT &&
               plan.reduced % NsReduceAny::ALIGN_BYTES != 0) {
        key.patternID = REDUCE_ANY_FAST_PACKED;
        if (width == NsReduceAny::SHORT_ROW_BYTES && plan.tile < tile) {
            plan.tile = tile;
            plan.blocks = (plan.outer - 1) / tile + 1;
        }
    } else {
        key.patternID = REDUCE_ANY_FAST_ROWS;
    }
    auto* tiling = context->GetTilingData<ReduceAnyTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (tiling == nullptr || workspace == nullptr) {
        return false;
    }
    *tiling = {plan.outer, plan.reduced, plan.inner, plan.tile};
    workspace[0] = 0;
    uint64_t tilingKey;
    GEN_REDUCE_TILING_KEY(tilingKey, key);
    const auto blockRet = context->SetBlockDim(plan.blocks);
    if (blockRet != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "SetBlockDim(%u) failed, rc=%d", plan.blocks,
                               static_cast<int32_t>(blockRet));
        return false;
    }
    const auto keyRet = context->SetTilingKey(tilingKey);
    if (keyRet != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "SetTilingKey(%lu) failed, rc=%d", tilingKey,
                               static_cast<int32_t>(keyRet));
        return false;
    }
    return true;
}

static void ReportTilingFailure(const char* opName, const std::string& reason)
{
    const char* safeOpName = opName == nullptr ? "nil" : opName;
    OP_LOGE_WITHOUT_REPORT(safeOpName, "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{safeOpName, reason.c_str()}));
}

static ge::graphStatus Tiling4ReduceAny(gert::TilingContext* context)
{
    if (context == nullptr) {
        ReportTilingFailure("nil", "stage=Tiling4ReduceAny failed; context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = static_cast<const ReduceOpCompileInfo*>(context->GetCompileInfo());
    if (compileInfo == nullptr) {
        ReportTilingFailure(context->GetNodeName(),
                            "stage=Tiling4ReduceAny callee=GetCompileInfo failed; compileInfo is nullptr.");
        return ge::GRAPH_FAILED;
    }

    ReduceOpInputParam opInput;
    const auto inputStatus = ReduceOpTmpl::GetInputParam(context, opInput, 0, 1, 0);
    OP_CHECK_IF(
        inputStatus == ge::GRAPH_FAILED,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "x", "GetInputParam failed: failed to parse input x/axes, see PLOG for detail"),
        return ge::GRAPH_FAILED);

    const auto dType = opInput.inputDtype;
    if (dType != ge::DT_BOOL && dType != ge::DT_FLOAT && dType != ge::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(dType).c_str(), "bool, fp32, bf16");
        return ge::GRAPH_FAILED;
    }
    NsReduceAny::NormalizeAxes(opInput.axes, opInput.shape.size());
    if (TryFastTiling(context, opInput)) {
        return ge::GRAPH_SUCCESS;
    }
    ReduceTilingKey key;
    OP_CHECK_IF((NsReduceAny::DoTiling(context, opInput, key, ScheduleReduceAny) == ge::GRAPH_FAILED),
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "stage=Tiling4ReduceAny callee=DoTiling failed"),
                return ge::GRAPH_FAILED);
    uint64_t tilingKey;
    GEN_REDUCE_TILING_KEY(tilingKey, key);
    OP_LOGI(context->GetNodeName(),
            "patternID:%u, loopARCount:%u, loopInnerARCount:%u, isContiguous:%d, Tiling Key is:%lu", key.patternID,
            key.loopARCount, key.loopInnerARCount, key.isContiguous ? 1 : 0, tilingKey);
    const auto keyStatus = context->SetTilingKey(tilingKey);
    if (keyStatus != ge::GRAPH_SUCCESS) {
        const std::string reason = "stage=Tiling4ReduceAny callee=SetTilingKey failed; tilingKey=" +
                                   std::to_string(tilingKey) +
                                   ", rc=" + std::to_string(static_cast<int32_t>(keyStatus)) + ".";
        ReportTilingFailure(context->GetNodeName(), reason);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ReduceAny(gert::TilingParseContext* context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ReduceAny).Tiling(Tiling4ReduceAny).TilingParse<ReduceOpCompileInfo>(TilingPrepare4ReduceAny);
} // namespace optiling
