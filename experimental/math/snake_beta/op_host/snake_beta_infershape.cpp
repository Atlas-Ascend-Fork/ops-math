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
 * \file snake_beta_infershape.cpp
 * \brief y has the same [B, C, T] shape as x. The dtype inference lives in
 *        op_graph/snake_beta_graph_infer.cpp (op_graph is the mandated location for InferDataType;
 *        see docs/zh/develop/aicore_develop_guide.md).
 */

#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSnakeBeta(gert::InferShapeContext* ctx)
{
    const gert::Shape* xShape = ctx->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, xShape);
    gert::Shape* yShape = ctx->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, yShape);

    *yShape = *xShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SnakeBeta).InferShape(InferShapeSnakeBeta);

} // namespace ops
