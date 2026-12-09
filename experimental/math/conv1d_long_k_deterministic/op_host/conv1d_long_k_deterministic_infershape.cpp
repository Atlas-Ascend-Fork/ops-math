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
 * \file conv1d_long_k_deterministic_infershape.cpp
 * \brief acc = [T, C_out]: T from x's rows (stride 1, symmetric pad preserves T), C_out from weight's cols.
 *        The dtype inference lives in op_graph/conv1d_long_k_deterministic_graph_infer.cpp (op_graph is the
 *        mandated location for InferDataType; see docs/zh/develop/aicore_develop_guide.md).
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConv1dLongKDeterministic(gert::InferShapeContext* ctx)
{
    const gert::Shape* xShape = ctx->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, xShape);
    const gert::Shape* wShape = ctx->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, wShape);
    gert::Shape* outShape = ctx->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, outShape);

    const int64_t t = xShape->GetDim(0);
    const int64_t cOut = wShape->GetDim(1);
    outShape->SetDimNum(2);
    outShape->SetDim(0, t);
    outShape->SetDim(1, cOut);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Conv1dLongKDeterministic).InferShape(InferShapeConv1dLongKDeterministic);

} // namespace ops
