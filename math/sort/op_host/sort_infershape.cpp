/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sort_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static ge::graphStatus SortInferShapeFunc(gert::InferShapeContext* context)
{
    const char* nodeName = Ops::Base::GetOpInfo(context->GetNodeName());
    const gert::Shape* x1_shape = context->GetInputShape(0);
    OP_CHECK_IF(x1_shape == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "x",
                                                         "Shape inference needs the input shape to infer both outputs"),
                return ge::GRAPH_FAILED);

    gert::Shape* output_shape_1 = context->GetOutputShape(0);
    OP_CHECK_IF(output_shape_1 == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    nodeName, "y1", "The shape context must provide a writable shape for the sorted values"),
                return ge::GRAPH_FAILED);
    gert::Shape* output_shape_2 = context->GetOutputShape(1);
    OP_CHECK_IF(output_shape_2 == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    nodeName, "y2", "The shape context must provide a writable shape for the sorted indices"),
                return ge::GRAPH_FAILED);

    *output_shape_1 = *x1_shape;
    *output_shape_2 = *x1_shape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Sort).InferShape(SortInferShapeFunc);
} // namespace ops
