/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

namespace ops {

constexpr size_t INDICES_OUTPUT = 1;

static ge::graphStatus InferShape4Cummax(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const gert::Shape* inputXShape = context->GetInputShape(0);
    if (inputXShape == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x", "Required input x is missing");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputYShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputYShape);

    gert::Shape* outputIndicesShape = context->GetOutputShape(INDICES_OUTPUT);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputIndicesShape);

    *outputYShape = *inputXShape;
    *outputIndicesShape = *inputXShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Cummax).InferShape(InferShape4Cummax);

} // namespace ops
