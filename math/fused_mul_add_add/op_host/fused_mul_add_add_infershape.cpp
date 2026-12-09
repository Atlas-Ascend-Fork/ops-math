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
 * \file fused_mul_add_add_infershape.cpp
 * \brief
 */
#include <string>
#include "register/op_impl_registry.h"
#include "op_common/op_host/util/shape_util.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"

using namespace ge;
namespace ops {
constexpr size_t FUSED_MUL_ADD_ADD_INPUT_NUM = 4;
constexpr size_t FUSED_MUL_ADD_ADD_INPUT_X1_INDEX = 0;
constexpr size_t FUSED_MUL_ADD_ADD_OUTPUT_Y_INDEX = 0;
constexpr size_t FUSED_MUL_ADD_ADD_MAX_DIM_NUM = 8;
static const char* FUSED_MUL_ADD_ADD_INPUT_NAMES[FUSED_MUL_ADD_ADD_INPUT_NUM] = {"x1", "x2", "x3", "x4"};

// x must be broadcastable up to x1 (x1 carries the full output shape): right-aligned dims
// must be 1 or equal to x1's dim. Same constraint as tiling's BroadcastTiling DimensionCollapse.
static bool BroadcastableUpTo(const gert::Shape& xShape, const gert::Shape& x1Shape)
{
    const size_t xDimNum = xShape.GetDimNum();
    const size_t x1DimNum = x1Shape.GetDimNum();
    if (xDimNum > x1DimNum) {
        return false;
    }
    const size_t offset = x1DimNum - xDimNum;
    for (size_t i = 0; i < xDimNum; i++) {
        if (xShape.GetDim(i) != 1 && xShape.GetDim(i) != x1Shape.GetDim(offset + i)) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus InferShape4FusedMulAddAdd(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4FusedMulAddAdd in ops-math");
    const gert::Shape* inputShapes[FUSED_MUL_ADD_ADD_INPUT_NUM];
    for (size_t i = 0; i < FUSED_MUL_ADD_ADD_INPUT_NUM; i++) {
        inputShapes[i] = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputShapes[i]);
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    // Align with op_proto: dynamic shape is not supported.
    for (size_t i = 0; i < FUSED_MUL_ADD_ADD_INPUT_NUM; i++) {
        if (Ops::Base::IsUnknownRank(*inputShapes[i]) || Ops::Base::IsUnknownShape(*inputShapes[i])) {
            OP_LOGW(context->GetNodeName(), "Inputs do not support dynamic shape!");
            return ge::GRAPH_FAILED;
        }
        if (inputShapes[i]->GetDimNum() > FUSED_MUL_ADD_ADD_MAX_DIM_NUM) {
            std::string reasonMsg = "The dim num must be no more than " +
                                    std::to_string(FUSED_MUL_ADD_ADD_MAX_DIM_NUM) + ".";
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), FUSED_MUL_ADD_ADD_INPUT_NAMES[i],
                                                     std::to_string(inputShapes[i]->GetDimNum()), reasonMsg);
            return ge::GRAPH_FAILED;
        }
    }

    const gert::Shape* x1Shape = inputShapes[FUSED_MUL_ADD_ADD_INPUT_X1_INDEX];
    for (size_t i = 0; i < FUSED_MUL_ADD_ADD_INPUT_NUM; i++) {
        // 零维(空 tensor)与 tiling DimensionCollapse 的拒绝口径对齐, 在 Host 门显式拒绝。
        for (size_t d = 0; d < inputShapes[i]->GetDimNum(); d++) {
            OP_CHECK_IF(inputShapes[i]->GetDim(d) == 0,
                        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(),
                                                                 FUSED_MUL_ADD_ADD_INPUT_NAMES[i], std::to_string(d),
                                                                 "zero-length dim (empty tensor) is not supported"),
                        return ge::GRAPH_FAILED);
        }
    }
    for (size_t i = 1; i < FUSED_MUL_ADD_ADD_INPUT_NUM; i++) {
        if (!BroadcastableUpTo(*inputShapes[i], *x1Shape)) {
            std::string reasonMsg = "The shape of " + std::string(FUSED_MUL_ADD_ADD_INPUT_NAMES[i]) + " " +
                                    Ops::Base::ToString(*inputShapes[i]) +
                                    " can not be broadcasted up to the shape of x1 " + Ops::Base::ToString(*x1Shape) +
                                    ".";
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), FUSED_MUL_ADD_ADD_INPUT_NAMES[i],
                                                   Ops::Base::ToString(*inputShapes[i]).c_str(), reasonMsg);
            return ge::GRAPH_FAILED;
        }
    }

    // Align with op_proto: output shape equals x1 shape (no broadcast).
    *yShape = *x1Shape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4FusedMulAddAdd(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4FusedMulAddAdd in ops-math");
    // Align with op_proto: all inputs share one dtype within {float16, float32, int32}.
    const ge::DataType x1Dtype = context->GetInputDataType(FUSED_MUL_ADD_ADD_INPUT_X1_INDEX);
    if (x1Dtype != ge::DT_FLOAT16 && x1Dtype != ge::DT_FLOAT && x1Dtype != ge::DT_INT32) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x1",
                                              ge::TypeUtils::DataTypeToSerialString(x1Dtype).c_str(),
                                              "The dtype of x1 must be float16, float32 or int32.");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 1; i < FUSED_MUL_ADD_ADD_INPUT_NUM; i++) {
        const ge::DataType inputDtype = context->GetInputDataType(i);
        if (inputDtype != x1Dtype) {
            std::string reasonMsg = "The dtypes of x1, x2, x3 and x4 must all be the same. Got x1 " +
                                    ge::TypeUtils::DataTypeToSerialString(x1Dtype) + " and " +
                                    std::string(FUSED_MUL_ADD_ADD_INPUT_NAMES[i]) + " " +
                                    ge::TypeUtils::DataTypeToSerialString(inputDtype) + ".";
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), FUSED_MUL_ADD_ADD_INPUT_NAMES[i],
                                                  ge::TypeUtils::DataTypeToSerialString(inputDtype).c_str(), reasonMsg);
            return ge::GRAPH_FAILED;
        }
    }
    // Align with op_proto: output dtype is the same as input x1.
    context->SetOutputDataType(FUSED_MUL_ADD_ADD_OUTPUT_Y_INDEX, x1Dtype);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(FusedMulAddAdd).InferShape(InferShape4FusedMulAddAdd).InferDataType(InferDataType4FusedMulAddAdd);
} // namespace ops
