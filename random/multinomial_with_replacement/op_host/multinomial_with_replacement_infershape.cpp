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
 * \file multinomial_with_replacement_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
namespace {
constexpr size_t kDimNumMax = 2;
constexpr size_t kDimNumOne = 1;
// In REG_OP(MultinomialWithReplacement), numsamples is the 0th (Int) attribute.
constexpr size_t kAttrNumsamplesIndex = 0U;
} // namespace

static ge::graphStatus InferShape4MultinomialWithReplacement(gert::InferShapeContext* context)
{
    const char* opName = "MultinomialWithReplacement";
    const gert::Shape* inShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inShape);
    gert::Shape* outShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    auto dimNums = inShape->GetDimNum();
    if (dimNums > kDimNumMax) {
        OP_LOGE(opName, "Input shape must be 1 or 2 dim!");
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int* numsamples = attrs->GetAttrPointer<int>(kAttrNumsamplesIndex);
    OP_CHECK_NULL_WITH_CONTEXT(context, numsamples);

    *outShape = *inShape;
    if (dimNums == kDimNumOne) {
        outShape->SetDim(0, *numsamples);
    } else {
        outShape->SetDim(1, *numsamples);
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MultinomialWithReplacement).InferShape(InferShape4MultinomialWithReplacement);
} // namespace ops
