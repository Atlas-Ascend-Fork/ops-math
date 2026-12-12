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
 * \file segsum_infershape.cpp
 * \brief Segsum 的 shape/dtype 推导：rank 任意（>=1），输出 rank = 输入 rank + 1，
 *        末维与输入末维相同；动态 rank（-2）透传，动态维（-1）按 -1 透传。
 */

#include <string>
#include "register/op_impl_registry.h"
#include "op_common/log/log.h"
#include "util/shape_util.h"

namespace ops {
constexpr int64_t UNKNOWN_DIM = -1;      // -1 动态维
constexpr int64_t UNKNOWN_RANK_DIM = -2; // -2 动态 rank

static ge::graphStatus InferShape4Segsum(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // 动态 rank（-2）：输出同形透传
    if (Ops::Base::IsUnknownRank(*xShape)) {
        yShape->SetDimNum(1);
        yShape->SetDim(0, UNKNOWN_RANK_DIM);
        return ge::GRAPH_SUCCESS;
    }

    const size_t dimNum = xShape->GetDimNum();
    OP_CHECK_IF(dimNum == 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(dimNum).c_str(),
                                                         "The shape dim of input x must be at least 1"),
                return ge::GRAPH_FAILED);
    // 静态维不允许负值（-1 动态维除外）
    for (size_t i = 0; i < dimNum; ++i) {
        const int64_t dim = xShape->GetDim(i);
        OP_CHECK_IF(
            dim < 0 && dim != UNKNOWN_DIM,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(*xShape).c_str(),
                                                  "shape dimensions must be non-negative"),
            return ge::GRAPH_FAILED);
    }

    // cumsum 语义：输出 rank = 输入 rank + 1，前 dimNum 维与输入一致，末维与输入末维一致
    yShape->SetDimNum(dimNum + 1);
    for (size_t i = 0; i < dimNum; ++i) {
        yShape->SetDim(i, xShape->GetDim(i));
    }
    yShape->SetDim(dimNum, xShape->GetDim(dimNum - 1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4Segsum(gert::InferDataTypeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Segsum).InferShape(InferShape4Segsum).InferDataType(InferDataType4Segsum);
} // namespace ops
