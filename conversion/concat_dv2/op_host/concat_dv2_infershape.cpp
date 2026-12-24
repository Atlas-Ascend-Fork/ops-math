/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../concat/op_host/concat_infershape.h"

namespace ops {
static ge::graphStatus InferShape4ConcatDV2(gert::InferShapeContext* context)
{
    constexpr size_t inputIndex = 0;
    const auto* computeNodeInfo = context->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, computeNodeInfo);
    const auto* inputInstance = computeNodeInfo->GetInputInstanceInfo(inputIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputInstance);

    const auto* attrs = context->GetAttrs();
    const auto* concatDim = attrs == nullptr ? nullptr : attrs->GetAttrPointer<int64_t>(INDEX_CONCAT_DIM);
    if (concatDim == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(Ops::Base::GetOpInfo(context->GetNodeName()), "concat_dim", "missing",
                                              "The attribute is required");
        return ge::GRAPH_FAILED;
    }

    return ConcatInferShapeCommon(context, inputIndex, inputInstance->GetInstanceNum(), *concatDim);
}

IMPL_OP_INFERSHAPE(ConcatDV2).InferShape(InferShape4ConcatDV2);
} // namespace ops
