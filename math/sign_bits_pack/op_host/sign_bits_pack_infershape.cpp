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
 * \file sign_bits_pack_infershape.cpp
 * \brief SignBitsPack 算子 InferShape 实现
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "graph/ge_error_codes.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t PACK_SIZE = 8;

static bool CheckInputShapeAndSize(const gert::InferShapeContext* context, const gert::Shape* inputShape, int64_t size)
{
    const size_t dimNum = inputShape->GetDimNum();
    if (dimNum != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(dimNum),
                                                 "input x must be rank 1");
        return false;
    }
    if (size < 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "size", std::to_string(size),
                                              "size must be greater than or equal to 1");
        return false;
    }
    const int64_t n = inputShape->GetDim(IDX_0);
    if (n < ge::UNKNOWN_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(n),
                                                 "dimension must be non-negative or a supported unknown marker");
        return false;
    }
    return true;
}

static int64_t GetPackedLength(int64_t n) { return n / PACK_SIZE + ((n % PACK_SIZE) != 0 ? 1 : 0); }

static bool GetRequiredSizeAttr(const gert::InferShapeContext* context, int64_t& size)
{
    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "size", "missing",
                                              "required attribute size must be provided");
        return false;
    }
    const int64_t* sizePtr = attrs->GetAttrPointer<int64_t>(IDX_0);
    if (sizePtr == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "size", "missing",
                                              "required attribute size must be an integer");
        return false;
    }
    size = *sizePtr;
    return true;
}

static ge::graphStatus InferShape4SignBitsPack(gert::InferShapeContext* context)
{
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", "null",
                                              "required input shape metadata must not be null");
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape);

    int64_t size = 0;
    if (!GetRequiredSizeAttr(context, size)) {
        return ge::GRAPH_FAILED;
    }

    if (!CheckInputShapeAndSize(context, input_shape, size)) {
        return ge::GRAPH_FAILED;
    }

    bool is_unknown_rank = (input_shape->GetDim(IDX_0) == ge::UNKNOWN_DIM_NUM);
    if (is_unknown_rank) {
        output_shape->SetDimNum(0);
        output_shape->AppendDim(size);
        output_shape->AppendDim(ge::UNKNOWN_DIM);
        return ge::GRAPH_SUCCESS;
    }

    int64_t n = input_shape->GetDim(0);
    if (n == ge::UNKNOWN_DIM) {
        output_shape->SetDimNum(0);
        output_shape->AppendDim(size);
        output_shape->AppendDim(ge::UNKNOWN_DIM);
        return ge::GRAPH_SUCCESS;
    }

    int64_t packed_len = GetPackedLength(n);

    output_shape->SetDimNum(0);
    output_shape->AppendDim(size);
    output_shape->AppendDim(packed_len / size);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SignBitsPack).InferShape(InferShape4SignBitsPack);

} // namespace ops
