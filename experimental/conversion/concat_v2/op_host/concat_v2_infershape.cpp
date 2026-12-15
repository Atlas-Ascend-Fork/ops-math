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
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file concat_v2_infer.cpp
 * \brief
 */
#include <algorithm>
#include <limits>
#include "graph/types.h"
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
static ge::graphStatus InferShapeConcatV2(gert::InferShapeContext* context)
{
    const auto* x1 = context->GetInputShape(0);
    const auto* x2 = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);

    const auto* attrs = context->GetAttrs();
    const auto* d = attrs != nullptr && attrs->GetAttrNum() > 0 ? attrs->GetInt(0) : nullptr;
    const int64_t axis = d == nullptr ? 0 : *d;
    if (axis < 0) {
        OP_LOGE(context, "ConcatV2 requires a nonnegative axis.");
        return GRAPH_FAILED;
    }
    const bool unknown1 = x1->GetDimNum() == 1 && x1->GetDim(0) == UNKNOWN_DIM_NUM;
    const bool unknown2 = x2->GetDimNum() == 1 && x2->GetDim(0) == UNKNOWN_DIM_NUM;
    if (unknown1 && unknown2) {
        *output = *x1;
        return GRAPH_SUCCESS;
    }
    const size_t rank = unknown1 ? x2->GetDimNum() : x1->GetDimNum();
    if ((!unknown2 && x2->GetDimNum() != rank) || static_cast<size_t>(axis) >= rank) {
        OP_LOGE(context, "ConcatV2 requires equal input ranks and an axis within the rank.");
        return GRAPH_FAILED;
    }

    gert::Shape result;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t left = unknown1 ? UNKNOWN_DIM : x1->GetDim(i);
        const int64_t right = unknown2 ? UNKNOWN_DIM : x2->GetDim(i);
        if (i == static_cast<size_t>(axis)) {
            if (left >= 0 && right > std::numeric_limits<int64_t>::max() - left) {
                OP_LOGE(context, "Concatenated dimension exceeds int64 range.");
                return GRAPH_FAILED;
            }
            result.AppendDim(left == UNKNOWN_DIM || right == UNKNOWN_DIM ? UNKNOWN_DIM : left + right);
        } else {
            if (left != UNKNOWN_DIM && right != UNKNOWN_DIM && left != right) {
                OP_LOGE(context, "ConcatV2 inputs disagree at non-concatenation dimension %zu.", i);
                return GRAPH_FAILED;
            }
            result.AppendDim(std::max(left, right));
        }
    }
    *output = result;
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConcatV2).InferShape(InferShapeConcatV2);
} // namespace ops
