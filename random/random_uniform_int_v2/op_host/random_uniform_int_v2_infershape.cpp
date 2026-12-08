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
 * \file random_uniform_int_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {

static constexpr uint16_t IN_SHAPE_IDX = 0;

template <typename T>
ge::graphStatus RandomUniformIntV2InferShapeImpl(const T* shapeDims, gert::Shape& outputShape, size_t shapeSize,
                                                 const char* nodeName)
{
    if (shapeDims == nullptr) {
        OP_LOGW(nodeName, "x_shape const data is null, set output to unknown.");
        Ops::Base::SetUnknownShape(static_cast<int64_t>(shapeSize), outputShape);
        return ge::GRAPH_SUCCESS;
    }
    for (size_t i = 0U; i < shapeSize; i++) {
        if (shapeDims[i] < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(nodeName, "x_shape",
                                                  std::to_string(static_cast<int64_t>(shapeDims[i])).c_str(),
                                                  "dimension value must be non-negative");
            return ge::GRAPH_FAILED;
        }
    }
    outputShape.SetDimNum(shapeSize);
    for (size_t i = 0U; i < shapeSize; i++) {
        outputShape.SetDim(i, shapeDims[i]);
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForRandomUniformIntV2(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(IN_SHAPE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto outputShape = context->GetOutputShape(0);
    auto constShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, constShape);

    constShape->SetDimNum(1);
    constShape->SetDim(0, 1);

    auto xShapeSize = inputShape->GetShapeSize();
    if (Ops::Base::IsUnknownRank(*inputShape)) {
        OP_LOGI(context->GetNodeName(), "x_shape is unknown rank(-2), set output to unknown rank.");
        Ops::Base::SetUnknownRank(*outputShape);
        return ge::GRAPH_SUCCESS;
    }
    if (Ops::Base::IsUnknownShape(*inputShape)) {
        OP_LOGI(context->GetNodeName(), "x_shape is unknown shape(-1), set output to unknown shape.");
        Ops::Base::SetUnknownShape(static_cast<int64_t>(inputShape->GetDimNum()), *outputShape);
        return ge::GRAPH_SUCCESS;
    }
    if (xShapeSize < 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "x_shape", std::to_string(xShapeSize).c_str(),
                                                  "shape_size must be >= 0");
        return ge::GRAPH_FAILED;
    }

    auto xShapeTensor = context->GetInputTensor(IN_SHAPE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapeTensor);
    const auto* shapeDesc = context->GetInputDesc(IN_SHAPE_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeDesc);
    if (shapeDesc->GetDataType() == ge::DT_INT32) {
        auto xShapeData = xShapeTensor->GetData<int32_t>();
        return RandomUniformIntV2InferShapeImpl<int32_t>(xShapeData, *outputShape, static_cast<size_t>(xShapeSize),
                                                         context->GetNodeName());
    } else {
        auto xShapeData = xShapeTensor->GetData<int64_t>();
        return RandomUniformIntV2InferShapeImpl<int64_t>(xShapeData, *outputShape, static_cast<size_t>(xShapeSize),
                                                         context->GetNodeName());
    }
}

IMPL_OP_INFERSHAPE(RandomUniformIntV2).InputsDataDependency({IN_SHAPE_IDX}).InferShape(InferShapeForRandomUniformIntV2);
} // namespace ops
