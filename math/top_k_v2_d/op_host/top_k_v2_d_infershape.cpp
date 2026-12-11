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
 * \file topkv2d_infershape.cpp
 * \brief InferShape for TopKV2D operator: output shape = input shape with dim-th axis replaced by k
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "util/shape_util.h"
#include <string>

#include "log/log.h"

static constexpr int OUTPUT_VALUES_INDEX = 0;
static constexpr int OUTPUT_INDICES_INDEX = 1;
static constexpr int INPUT_X_INDEX = 0;

using namespace ge;
namespace ops {

static graphStatus InferShapeForTopKV2DCommon(gert::InferShapeContext* context, int64_t k, const int64_t* dim)
{
    const gert::Shape* input_x_shape = context->GetInputShape(INPUT_X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_x_shape);
    const char* opName = (context->GetNodeName() == nullptr) ? "TopKV2D" : context->GetNodeName();
    size_t dim_size = input_x_shape->GetDimNum();
    if (dim_size <= 0) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "x", std::to_string(static_cast<int64_t>(dim_size)).c_str(),
                                                 "the rank of x must be more than 0");
        return GRAPH_FAILED;
    }
    int64_t sorted_axis = dim_size - 1;

    if (dim != nullptr) {
        sorted_axis = *dim;
        if (sorted_axis < 0) {
            sorted_axis += dim_size;
        }
        if (sorted_axis < 0 || sorted_axis >= static_cast<int64_t>(dim_size)) {
            const std::string expectedRange = "[-" + std::to_string(dim_size) + ", " + std::to_string(dim_size) + ")";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "dim", std::to_string(*dim).c_str(), expectedRange.c_str());
            return GRAPH_FAILED;
        }
    }

    gert::Shape* output_values_shape = context->GetOutputShape(OUTPUT_VALUES_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_values_shape);
    gert::Shape* output_indices_shape = context->GetOutputShape(OUTPUT_INDICES_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_indices_shape);

    output_values_shape->SetDimNum(dim_size);
    output_indices_shape->SetDimNum(dim_size);
    for (size_t i = 0; i < dim_size; i++) {
        if (static_cast<int64_t>(i) == sorted_axis) {
            output_values_shape->SetDim(i, k);
            output_indices_shape->SetDim(i, k);
            continue;
        }
        output_values_shape->SetDim(i, input_x_shape->GetDim(i));
        output_indices_shape->SetDim(i, input_x_shape->GetDim(i));
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferShapeForTopKV2D(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do TopKV2D InferShape");
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const gert::Tensor* input_k_tensor = context->GetInputTensor(1U);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_k_tensor);
    const int32_t* topCountData = input_k_tensor->GetData<int32_t>();
    int64_t topCount = ge::UNKNOWN_DIM;
    if (topCountData == nullptr) {
        OP_LOGW(context->GetNodeName(),
                "Input k (index 1) has no data; infer the selected output dimension as unknown. "
                "Use Const k for a fixed value or provide k data before runtime shape inference.");
    } else {
        topCount = *topCountData;
        if (topCount < 0) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context->GetNodeName(), "k", std::to_string(topCount),
                                                   "k must be non-negative");
            return GRAPH_FAILED;
        }
    }
    const int64_t* dim = attrs->GetInt(1U);
    return InferShapeForTopKV2DCommon(context, topCount, dim);
}

// 与 V1 TopKInferCommon 行为对齐：values 跟随输入 x 的 dtype，indices 固定为 DT_INT32
static graphStatus InferDataTypeForTopKV2D(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(OUTPUT_VALUES_INDEX, context->GetInputDataType(INPUT_X_INDEX));
    context->SetOutputDataType(OUTPUT_INDICES_INDEX, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(TopKV2D)
    .InferShape(InferShapeForTopKV2D)
    .InputsDataDependency({1})
    .InferDataType(InferDataTypeForTopKV2D);

} // namespace ops
