/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stateless_exponential_simd_tiling_arch35.h"
#include <string>
#include "log/log.h"
#include "register/op_def_registry.h"
#include "util/math_util.h"

namespace optiling {
namespace {
constexpr uint16_t INPUT_IDX_SELF = 0;
constexpr uint16_t INPUT_IDX_SEED = 1;
constexpr uint16_t INPUT_IDX_OFFSET = 2;
constexpr uint16_t OUTPUT_IDX_SELF = 0;
constexpr uint16_t ATTR_IDX_LAMBD = 0;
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
} // namespace

StatelessExponentialSimdTiling::StatelessExponentialSimdTiling(gert::TilingContext* context)
    : RandomSimdTilingBase(context, BuildOpConfig(context))
{}

RandomSimdTilingConfig StatelessExponentialSimdTiling::BuildOpConfig(gert::TilingContext* context)
{
    RandomSimdTilingConfig config;

    config.inputCheckRules = {
        {INPUT_IDX_SELF, {{ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}, -1, {}, nullptr}},
        {INPUT_IDX_SEED, {{ge::DT_INT64}, 1, {}, nullptr}},
        {INPUT_IDX_OFFSET, {{ge::DT_INT64}, 1, {}, nullptr}},
    };
    config.outputCheckRules = {
        {OUTPUT_IDX_SELF, {{ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}, -1, {}, nullptr}},
    };

    int64_t outputSize = -1;
    const auto* selfShape = context->GetInputShape(INPUT_IDX_SELF);
    if (selfShape != nullptr) {
        outputSize = selfShape->GetStorageShape().GetShapeSize();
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

ge::graphStatus StatelessExponentialSimdTiling::FillOpTilingData()
{
    const auto* attrs = context_->GetAttrs();
    OP_CHECK_IF((attrs == nullptr), OP_LOGE_WITH_INVALID_INPUT(RandomBase::context_->GetNodeName(), "attrs"),
                return ge::GRAPH_FAILED);
    const auto* lambdAttr = attrs->GetAttrPointer<float>(ATTR_IDX_LAMBD);
    OP_CHECK_IF((lambdAttr == nullptr), OP_LOGE_WITH_INVALID_INPUT(RandomBase::context_->GetNodeName(), "lambd"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        (*lambdAttr <= 0.0f),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            RandomBase::context_->GetNodeName(), "attr lambda", std::to_string(*lambdAttr).c_str(),
            "lambda must be greater than 0; extremely small lambda values that underflow to 0 in double-to-fp32 "
            "conversion (not representable in fp32) are also rejected"),
        return ge::GRAPH_FAILED);
    tilingData_.lambd = *lambdAttr;

    const auto* outputShapeInfo = RandomBase::context_->GetOutputShape(OUTPUT_IDX_SELF);
    OP_CHECK_IF((outputShapeInfo == nullptr), OP_LOGE_WITH_INVALID_INPUT(RandomBase::context_->GetNodeName(), "self"),
                return ge::GRAPH_FAILED);
    const auto outputDimNum = outputShapeInfo->GetStorageShape().GetDimNum();
    OP_CHECK_IF((outputDimNum > MAX_TENSOR_DIMS),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(RandomBase::context_->GetNodeName(), "output tensor",
                                                         std::to_string(outputDimNum).c_str(),
                                                         "output rank exceeds max supported 8"),
                return ge::GRAPH_FAILED);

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

uint64_t StatelessExponentialSimdTiling::CalcTilingKey() const { return dtypeKey_; }

} // namespace optiling
