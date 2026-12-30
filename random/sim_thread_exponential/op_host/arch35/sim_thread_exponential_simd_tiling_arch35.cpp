/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sim_thread_exponential_simd_tiling_arch35.h"
#include <limits>
#include <string>
#include "log/log.h"
#include "register/op_def_registry.h"
#include "util/math_util.h"

namespace optiling {
namespace {
constexpr uint16_t OUTPUT_IDX_SELF = 0;
constexpr uint16_t ATTR_IDX_COUNT = 0;
constexpr uint16_t ATTR_IDX_LAMBD = 1;
constexpr uint16_t ATTR_IDX_SEED = 2;
constexpr uint16_t ATTR_IDX_OFFSET = 3;
constexpr int64_t OFFSET_MULTIPLE = 4;
constexpr int64_t GRID_CLAMP = 624;
constexpr int64_t THREAD_GROUP_SIZE = 256;

int64_t SelfSizeofT(gert::TilingContext* context)
{
    const auto* outputDesc = context->GetOutputDesc(OUTPUT_IDX_SELF);
    if (outputDesc == nullptr) {
        return static_cast<int64_t>(sizeof(float));
    }
    return static_cast<int64_t>(ge::GetSizeByDataType(outputDesc->GetDataType()));
}

const int64_t* GetInt64Attr(gert::TilingContext* context, uint16_t idx, const char* paramName)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "attrs");
        return nullptr;
    }
    const auto* attr = attrs->GetAttrPointer<int64_t>(idx);
    if (attr == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), paramName);
        return nullptr;
    }
    return attr;
}
} // namespace

SimThreadExponentialSimdTiling::SimThreadExponentialSimdTiling(gert::TilingContext* context)
    : RandomSimdTilingBase(context, BuildOpConfig(context))
{}

RandomSimdTilingConfig SimThreadExponentialSimdTiling::BuildOpConfig(gert::TilingContext* context)
{
    RandomSimdTilingConfig config;

    config.outputCheckRules = {
        {OUTPUT_IDX_SELF, {{ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}, -1, MakeDimNumSet(MAX_TENSOR_DIMS), nullptr}},
    };

    int64_t outputSize = -1;
    const auto* countAttr = GetInt64Attr(context, ATTR_IDX_COUNT, "count");
    const auto* outputShape = context->GetOutputShape(OUTPUT_IDX_SELF);
    if (countAttr != nullptr && outputShape != nullptr) {
        outputSize = *countAttr;
        const int64_t outputShapeSize = outputShape->GetStorageShape().GetShapeSize();
        if (outputSize != outputShapeSize) {
            std::string valueStr = std::to_string(outputSize) + " and " + std::to_string(outputShapeSize);
            std::string reasonMsg = "count must be equal to output shape size";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "attr count", valueStr.c_str(),
                                                  reasonMsg.c_str());
            outputSize = -1;
        }
    }
    config.outputSize = outputSize;

    config.vec = 1;
    int64_t grid = (outputSize > 0) ? Ops::Base::CeilDiv(outputSize, THREAD_GROUP_SIZE) : 1;
    grid = (grid > GRID_CLAMP) ? GRID_CLAMP : grid;
    config.totalThreads = grid * THREAD_GROUP_SIZE;
    config.enableSplitBlocks = true;

    config.outSizeofT = SelfSizeofT(context);
    return config;
}

ge::graphStatus SimThreadExponentialSimdTiling::FillOpTilingData()
{
    const auto* attrs = context_->GetAttrs();
    OP_CHECK_IF((attrs == nullptr), OP_LOGE_WITH_INVALID_INPUT(RandomBase::context_->GetNodeName(), "attrs"),
                return ge::GRAPH_FAILED);
    const auto* lambdAttr = attrs->GetAttrPointer<float>(ATTR_IDX_LAMBD);
    OP_CHECK_IF((lambdAttr == nullptr), OP_LOGE_WITH_INVALID_INPUT(RandomBase::context_->GetNodeName(), "lambd"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (*lambdAttr <= 0.0f),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(RandomBase::context_->GetNodeName(), "attr lambd",
                                              std::to_string(*lambdAttr).c_str(), "lambd must be greater than 0"),
        return ge::GRAPH_FAILED);
    tilingData_.lambd = *lambdAttr;

    const auto* seedAttr = GetInt64Attr(RandomBase::context_, ATTR_IDX_SEED, "seed");
    if (seedAttr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData_.seed = *seedAttr;

    const auto* offsetAttr = GetInt64Attr(RandomBase::context_, ATTR_IDX_OFFSET, "offset");
    if (offsetAttr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(
        (*offsetAttr % OFFSET_MULTIPLE != 0),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(RandomBase::context_->GetNodeName(), "attr offset",
                                              std::to_string(*offsetAttr).c_str(), "offset must be a multiple of 4"),
        return ge::GRAPH_FAILED);
    tilingData_.offset = *offsetAttr;

    // 等价老 SIMT AdvanceOffset 守卫（逐步累加逐步检查）：按 kernel BuildSplitBlockTable/Process 的
    // 实际累加链校验——首块整量预推进 + 逐块累加前块消耗，任一步加法溢出即拒绝
    if (tilingData_.splitBlockCount > 1) {
        const int64_t elemSize = SelfSizeofT(RandomBase::context_);
        const int64_t maxOffset = std::numeric_limits<int64_t>::max();
        int64_t accumulatedOffset = tilingData_.offset;
        int64_t blockDelta = CalcOffsetDelta(tilingData_.outputSize, tilingData_.totalThreads, tilingData_.randNum);
        int64_t lo = 0;
        while (lo < tilingData_.outputSize) {
            OP_CHECK_IF((accumulatedOffset > maxOffset - blockDelta),
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                            RandomBase::context_->GetNodeName(), "offset", std::to_string(tilingData_.offset).c_str(),
                            ("offset plus PRNG counter increment " + std::to_string(blockDelta) + " exceeds INT64_MAX")
                                .c_str()),
                        return ge::GRAPH_FAILED);
            accumulatedOffset += blockDelta;
            const int64_t boundary = SplitBlockBoundary(lo, tilingData_.outputSize, elemSize);
            blockDelta = CalcOffsetDelta(boundary - lo, tilingData_.totalThreads, tilingData_.randNum);
            lo = boundary;
        }
    }

    const auto* outputDesc = RandomBase::context_->GetOutputDesc(OUTPUT_IDX_SELF);
    OP_CHECK_IF((outputDesc == nullptr), OP_LOGE_WITH_INVALID_INPUT(RandomBase::context_->GetNodeName(), "self"),
                return ge::GRAPH_FAILED);
    const auto outputDtype = outputDesc->GetDataType();
    if (outputDtype == ge::DT_FLOAT16) {
        dtypeKey_ = TILING_KEY_FP16;
    } else if (outputDtype == ge::DT_BF16) {
        dtypeKey_ = TILING_KEY_BF16;
    } else {
        dtypeKey_ = TILING_KEY_FP32;
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t SimThreadExponentialSimdTiling::CalcTilingKey() const { return dtypeKey_; }

} // namespace optiling
