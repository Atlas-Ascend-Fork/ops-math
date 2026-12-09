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
 * \file segsum_infershape.cpp
 * \brief
 */
#include <string>
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/shape_util.h"
#include "log/log.h"

using namespace ge;
namespace ops {
constexpr size_t SEGSUM_INPUT_X_INDEX = 0;
constexpr size_t SEGSUM_OUTPUT_Y_INDEX = 0;
constexpr size_t SEGSUM_MIN_DIM_NUM = 3;
constexpr size_t SEGSUM_MAX_DIM_NUM = 4;

static ge::graphStatus InferShape4Segsum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4Segsum in ops-math");
    const gert::Shape* xShape = context->GetInputShape(SEGSUM_INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* yShape = context->GetOutputShape(SEGSUM_OUTPUT_Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // y has one more dim than x: dims equal x's dims, with a trailing dim repeating x's last dim.
    if (Ops::Base::IsUnknownRank(*xShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }
    const size_t xDimNum = xShape->GetDimNum();
    if (xDimNum < SEGSUM_MIN_DIM_NUM || xDimNum > SEGSUM_MAX_DIM_NUM) {
        std::string reasonMsg = "The dim num of x must be in [" + std::to_string(SEGSUM_MIN_DIM_NUM) + ", " +
                                std::to_string(SEGSUM_MAX_DIM_NUM) + "].";
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(xDimNum), reasonMsg);
        return ge::GRAPH_FAILED;
    }
    yShape->SetDimNum(xDimNum + 1);
    for (size_t i = 0; i < xDimNum; i++) {
        yShape->SetDim(i, xShape->GetDim(i));
    }
    yShape->SetDim(xDimNum, xShape->GetDim(xDimNum - 1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4Segsum(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4Segsum in ops-math");
    // Align with op_proto: output dtype is the same as input x.
    context->SetOutputDataType(SEGSUM_OUTPUT_Y_INDEX, context->GetInputDataType(SEGSUM_INPUT_X_INDEX));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Segsum).InferShape(InferShape4Segsum).InferDataType(InferDataType4Segsum);
} // namespace ops
