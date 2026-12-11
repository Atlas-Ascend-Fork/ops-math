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
 * \file reshape_infershape.cpp
 * \brief InferShape, InferDataType and InferFormat implementation for Reshape operator.
 */
#include <limits>
#include <vector>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "graph/infer_format_context.h"
#include "log/log.h"

using namespace ge;
namespace ops {
namespace {
// both operands must be non-negative
bool MulOverflow(const int64_t lhs, const int64_t rhs)
{
    return (lhs != 0) && (rhs != 0) && (lhs > (std::numeric_limits<int64_t>::max() / rhs));
}

ge::graphStatus InferNegOneDimForEmptyTensorX(const gert::Shape& x_shape, gert::Shape* y_shape, int64_t neg_index,
                                              bool target_has_zero, int64_t shape_des_size, const char* opName)
{
    // target has no 0: the -1 dim is the only dim that can make the output empty
    if (!target_has_zero) {
        y_shape->SetDim(static_cast<size_t>(neg_index), 0);
        return ge::GRAPH_SUCCESS;
    }
    // target contains 0: infer from the non-zero products, the remainder is discarded as RT1.0 does
    int64_t x_shape_size = 1;
    for (size_t i = 0U; i < x_shape.GetDimNum(); ++i) {
        if (x_shape.GetDim(i) < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x", Ops::Base::ToString(x_shape).c_str(),
                "contains a negative dim, cannot infer the -1 dim of shape for empty tensor x");
            return ge::GRAPH_FAILED;
        }
        if (x_shape.GetDim(i) != 0) {
            if (MulOverflow(x_shape_size, x_shape.GetDim(i))) {
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x", Ops::Base::ToString(x_shape).c_str(),
                                                          "the product of the dims of x overflows int64");
                return ge::GRAPH_FAILED;
            }
            x_shape_size = x_shape_size * x_shape.GetDim(i);
        }
    }
    const auto real_dim = (x_shape_size == shape_des_size) ? 0 : (x_shape_size / shape_des_size);
    y_shape->SetDim(static_cast<size_t>(neg_index), real_dim);
    return ge::GRAPH_SUCCESS;
}

template <typename T>
ge::graphStatus InferShapeForEmptyTensorX(const gert::Shape& x_shape, const T* reshape_data, const size_t reshape_size,
                                          gert::Shape* y_shape, const char* opName)
{
    int64_t neg_index = -1;
    int64_t num_of_neg_1 = 0;
    bool target_has_zero = false;
    int64_t shape_des_size = 1;
    y_shape->SetDimNum(reshape_size);
    for (size_t i = 0U; i < reshape_size; ++i) {
        y_shape->SetDim(i, reshape_data[i]);
        if (reshape_data[i] == -1) {
            neg_index = static_cast<int64_t>(i);
            ++num_of_neg_1;
            continue;
        }
        if (reshape_data[i] == 0) {
            target_has_zero = true;
        } else if (reshape_data[i] < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "shape",
                                                  std::to_string(static_cast<int64_t>(reshape_data[i])).c_str(),
                                                  "each dim of the target shape must be -1 or non-negative");
            return ge::GRAPH_FAILED;
        } else {
            if (MulOverflow(shape_des_size, static_cast<int64_t>(reshape_data[i]))) {
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    opName, "shape", std::to_string(static_cast<int64_t>(reshape_data[i])).c_str(),
                    (std::string("the product of the target dims overflows int64 at dim[") + std::to_string(i) + "]")
                        .c_str());
                return ge::GRAPH_FAILED;
            }
            shape_des_size = shape_des_size * reshape_data[i];
        }
    }
    // target contains 0 and no -1: keep the target dims as-is
    if ((num_of_neg_1 == 0) && target_has_zero) {
        return ge::GRAPH_SUCCESS;
    }
    // target contains one -1
    if (num_of_neg_1 == 1) {
        return InferNegOneDimForEmptyTensorX(x_shape, y_shape, neg_index, target_has_zero, shape_des_size, opName);
    }
    // more than one -1 in target
    if (num_of_neg_1 > 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "shape", std::to_string(num_of_neg_1).c_str(),
                                              "only one dim of the target shape can be -1");
        return ge::GRAPH_FAILED;
    }
    // no -1 and no 0 in target
    gert::Shape target_shape;
    target_shape.SetDimNum(reshape_size);
    for (size_t i = 0U; i < reshape_size; ++i) {
        target_shape.SetDim(i, static_cast<int64_t>(reshape_data[i]));
    }
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
        opName, "shape", Ops::Base::ToString(target_shape).c_str(),
        "the target shape must contain a 0 or -1 dim to infer shape for empty tensor x");
    return ge::GRAPH_FAILED;
}

// case 5 impl, see the case 5 comment in InferShapeForReshape for the 0/-1 semantics
template <typename T>
ge::graphStatus ReshapeInferShapeImpl(const gert::Shape& x_shape, const T* reshape_dims, const size_t reshape_size,
                                      const bool literal_zero, gert::Shape* y_shape, const char* opName)
{
    constexpr T kUnknownDim = -1;
    constexpr size_t kNoInferIndex = std::numeric_limits<size_t>::max();
    y_shape->SetDimNum(reshape_size);
    const auto x_shape_size = x_shape.GetShapeSize();
    // the sign of the size product cannot detect unknown dims: an even count of -1 dims
    // multiplies to a positive value ([-1,-1] -> 1), so the dims are checked dimension-wise
    bool x_is_dynamic = false;
    for (size_t i = 0U; i < x_shape.GetDimNum(); ++i) {
        if (x_shape.GetDim(i) < 0) {
            x_is_dynamic = true;
            break;
        }
    }
    int64_t output_shape_size = 1;
    size_t infer_index = kNoInferIndex;
    bool has_literal_zero = false;
    size_t dynamic_infer_idx = kNoInferIndex;
    int64_t dynamic_infer_product = 1;
    bool copied_unknown_dim[gert::Shape::kMaxDimNum] = {false};
    for (size_t i = 0U; i < reshape_size; ++i) {
        if (reshape_dims[i] == 0) {
            if (literal_zero) {
                y_shape->SetDim(i, 0);
                output_shape_size = 0;
                has_literal_zero = true;
                continue;
            }
            if (i >= x_shape.GetDimNum()) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "shape", std::to_string(i).c_str(),
                    (std::string("the dim of shape at this index is 0, but x has only ") +
                     std::to_string(x_shape.GetDimNum()) + " dims, cannot copy from the dim of x")
                        .c_str());
                return ge::GRAPH_FAILED;
            }
            if (x_shape.GetDim(i) < -1) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    opName, "shape", std::to_string(i).c_str(),
                    (std::string("the dim of shape at this index is 0, but x dim is ") +
                     std::to_string(x_shape.GetDim(i)) + ", cannot copy from the dim of x")
                        .c_str());
                return ge::GRAPH_FAILED;
            }
            const auto copied_dim = x_shape.GetDim(i);
            y_shape->SetDim(i, copied_dim);
            if (copied_dim == ge::UNKNOWN_DIM) {
                // the copied unknown dim counts as 1 in the size math (RT1.0)
                copied_unknown_dim[i] = true;
            } else if (x_is_dynamic) {
                if (MulOverflow(dynamic_infer_product, copied_dim)) {
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        opName, "shape", std::to_string(copied_dim).c_str(),
                        (std::string("the dynamic infer product overflows int64 when copying x dim[") +
                         std::to_string(i) + "]")
                            .c_str());
                    return ge::GRAPH_FAILED;
                }
                dynamic_infer_product *= copied_dim;
            } else {
                if (MulOverflow(output_shape_size, copied_dim)) {
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        opName, "shape", std::to_string(copied_dim).c_str(),
                        (std::string("the product of the target dims overflows int64 when copying x dim[") +
                         std::to_string(i) + "]")
                            .c_str());
                    return ge::GRAPH_FAILED;
                }
                output_shape_size *= copied_dim;
            }
        } else if (reshape_dims[i] == kUnknownDim) {
            if (x_is_dynamic) {
                if (dynamic_infer_idx != kNoInferIndex) {
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName, "shape", "-1",
                        (std::string("only one dim of the target shape can be -1, while both shape[") +
                         std::to_string(dynamic_infer_idx) + "] and shape[" + std::to_string(i) + "] are -1")
                            .c_str());
                    return ge::GRAPH_FAILED;
                }
                y_shape->SetDim(i, ge::UNKNOWN_DIM);
                dynamic_infer_idx = i;
            } else {
                if (infer_index != kNoInferIndex) {
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        opName, "shape", "-1",
                        (std::string("only one dim of the target shape can be -1, while both shape[") +
                         std::to_string(infer_index) + "] and shape[" + std::to_string(i) + "] are -1")
                            .c_str());
                    return ge::GRAPH_FAILED;
                }
                y_shape->SetDim(i, 1);
                infer_index = i;
            }
        } else if (reshape_dims[i] < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "shape",
                                                  std::to_string(static_cast<int64_t>(reshape_dims[i])).c_str(),
                                                  "each dim of the target shape must be -1 or non-negative");
            return ge::GRAPH_FAILED;
        } else {
            y_shape->SetDim(i, reshape_dims[i]);
            if (x_is_dynamic) {
                if (MulOverflow(dynamic_infer_product, static_cast<int64_t>(reshape_dims[i]))) {
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        opName, "shape", std::to_string(static_cast<int64_t>(reshape_dims[i])).c_str(),
                        (std::string("the dynamic infer product overflows int64 at target dim[") + std::to_string(i) +
                         "]")
                            .c_str());
                    return ge::GRAPH_FAILED;
                }
                dynamic_infer_product *= reshape_dims[i];
            } else {
                if (MulOverflow(output_shape_size, static_cast<int64_t>(reshape_dims[i]))) {
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        opName, "shape", std::to_string(static_cast<int64_t>(reshape_dims[i])).c_str(),
                        (std::string("the product of the target dims overflows int64 at target dim[") +
                         std::to_string(i) + "]")
                            .c_str());
                    return ge::GRAPH_FAILED;
                }
                output_shape_size *= reshape_dims[i];
            }
        }
    }
    // dynamic x skips the size check: a literal 0 dim is rejected, and the -1 dim is inferred
    // from the effective x size when the only unknown dims of x are the copied ones (RT1.0)
    if (x_is_dynamic) {
        if (has_literal_zero) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "shape", "0",
                                                  "a literal 0 dim is not allowed when x has unknown dims");
            return ge::GRAPH_FAILED;
        }
        int64_t effective_x_size = 1;
        bool x_effectively_static = true;
        for (size_t i = 0U; i < x_shape.GetDimNum(); ++i) {
            const auto x_dim = x_shape.GetDim(i);
            if ((x_dim < 0) && !copied_unknown_dim[i]) {
                x_effectively_static = false;
                break;
            }
            const auto dim_value = copied_unknown_dim[i] ? 1 : x_dim;
            if (MulOverflow(effective_x_size, dim_value)) {
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x", Ops::Base::ToString(x_shape).c_str(),
                                                          "the product of the dims of x overflows int64");
                return ge::GRAPH_FAILED;
            }
            effective_x_size *= dim_value;
        }
        if (!x_effectively_static || (dynamic_infer_idx == kNoInferIndex)) {
            return ge::GRAPH_SUCCESS;
        }
        if ((dynamic_infer_product <= 0) || ((effective_x_size % dynamic_infer_product) != 0)) {
            OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                opName, "x, shape",
                (std::string("x=") + std::to_string(effective_x_size) +
                 ", shape=" + std::to_string(dynamic_infer_product))
                    .c_str(),
                "the shape size of x cannot be divided by the known product of the target shape");
            return ge::GRAPH_FAILED;
        }
        y_shape->SetDim(dynamic_infer_idx, effective_x_size / dynamic_infer_product);
        return ge::GRAPH_SUCCESS;
    }
    if (infer_index == kNoInferIndex) {
        if (output_shape_size != x_shape_size) {
            OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
                opName, "x, shape",
                (std::string("x=") + std::to_string(x_shape_size) + ", shape=" + std::to_string(output_shape_size))
                    .c_str(),
                "the product of the target shape must equal the shape size of x");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
    // x is not an empty tensor here
    if (output_shape_size == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "shape", "0", "the target shape contains a 0 dim, cannot infer the -1 dim for the non-empty x");
        return ge::GRAPH_FAILED;
    }
    if ((x_shape_size % output_shape_size) == 0) {
        y_shape->SetDim(infer_index, x_shape_size / output_shape_size);
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON(
        opName, "x, shape",
        (std::string("x=") + std::to_string(x_shape_size) + ", shape=" + std::to_string(output_shape_size)).c_str(),
        "the shape size of x cannot be divided by the known product of the target shape");
    return ge::GRAPH_FAILED;
}
} // namespace

static ge::graphStatus InferShapeForReshape(gert::InferShapeContext* context)
{
    const auto x_shape = context->GetInputShape(0U);
    const auto shape_tensor = context->GetInputTensor(1U);
    auto y_shape = context->GetOutputShape(0U);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_tensor);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    const char* opName = (context->GetNodeName() == nullptr) ? "Reshape" : context->GetNodeName();

    // _allowzero is a private attr set by name by the ONNX plugin, materialized after the IR
    // segment (node value first, the default 1 as fallback), so it always sits at the last index
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    int64_t allowzero = 1;
    if (attrs->GetAttrNum() > 0U) {
        const auto attr_value = attrs->GetInt(attrs->GetAttrNum() - 1U);
        if (attr_value != nullptr) {
            allowzero = *attr_value;
        }
    }

    // case 1: shape data is not got on compile stage, infer output rank from the shape of shape
    // input, output dims are all unknown
    if (shape_tensor->GetTensorData().GetAddr() == nullptr) {
        const auto shape_input_shape = context->GetInputShape(1U);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape_input_shape);
        OP_LOGD(context, "Shape data is not got on compile stage. Infer output rank from the shape of shape input.");
        if (shape_input_shape->GetDimNum() > 1U) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "shape",
                                                     std::to_string(shape_input_shape->GetDimNum()).c_str(),
                                                     "the rank of the shape input must not be larger than 1");
            return ge::GRAPH_FAILED;
        }
        const auto y_rank = (shape_input_shape->GetDimNum() == 0U) ? 0 : shape_input_shape->GetDim(0U);
        if (y_rank < 0) {
            y_shape->SetDimNum(1U);
            y_shape->SetDim(0U, ge::UNKNOWN_DIM_NUM);
            return ge::GRAPH_SUCCESS;
        }
        if (y_rank > static_cast<int64_t>(gert::Shape::kMaxDimNum)) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "shape", std::to_string(y_rank).c_str(),
                                                     std::string("the element num of the shape input must not exceed "
                                                                 "kMaxDimNum (") +
                                                         std::to_string(gert::Shape::kMaxDimNum) + ")");
            return ge::GRAPH_FAILED;
        }
        y_shape->SetDimNum(static_cast<size_t>(y_rank));
        for (size_t i = 0U; i < static_cast<size_t>(y_rank); ++i) {
            y_shape->SetDim(i, ge::UNKNOWN_DIM);
        }
        return ge::GRAPH_SUCCESS;
    }

    const auto reshape_size = shape_tensor->GetShapeSize();
    // case 2: element num of shape input is invalid
    if (reshape_size < 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "shape", std::to_string(reshape_size).c_str(),
                                                  "the element num of the shape input cannot be less than 0");
        return ge::GRAPH_FAILED;
    }
    // case 3: shape input contains no element, output is scalar; x must be a scalar or dynamic
    if (reshape_size == 0) {
        bool has_unknown_dim = false;
        bool has_zero_dim = false;
        for (size_t i = 0U; i < x_shape->GetDimNum(); ++i) {
            const auto x_dim = x_shape->GetDim(i);
            if (x_dim < 0) {
                has_unknown_dim = true;
            } else if (x_dim == 0) {
                has_zero_dim = true;
            }
        }
        const auto x_size = x_shape->GetShapeSize();
        if (has_zero_dim || (!has_unknown_dim && (x_size != 1))) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x", std::to_string(x_size).c_str(),
                                                      "reshaping to scalar requires the x shape size to be 1");
            return ge::GRAPH_FAILED;
        }
        OP_LOGD(context, "Shape input contains no element. Set output shape as scalar.");
        y_shape->SetDimNum(0U);
        return ge::GRAPH_SUCCESS;
    }
    if (static_cast<uint64_t>(reshape_size) > gert::Shape::kMaxDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(opName, "shape", std::to_string(reshape_size).c_str(),
                                                 std::string("the element num of the shape input must not exceed "
                                                             "kMaxDimNum (") +
                                                     std::to_string(gert::Shape::kMaxDimNum) + ")");
        return ge::GRAPH_FAILED;
    }
    const auto target_size = static_cast<size_t>(reshape_size);

    // the data is about to be read, other dtypes would be misread as int64 or read out of range
    const auto shape_dtype = shape_tensor->GetDataType();
    if ((shape_dtype != ge::DT_INT32) && (shape_dtype != ge::DT_INT64)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "shape", Ops::Base::ToString(shape_dtype).c_str(),
                                              "supported dtypes are DT_INT32 and DT_INT64");
        return ge::GRAPH_FAILED;
    }

    // case 4: x is an empty tensor (shape size is 0)
    if (x_shape->GetShapeSize() == 0) {
        if (shape_dtype == ge::DT_INT32) {
            return InferShapeForEmptyTensorX(*x_shape, shape_tensor->GetData<int32_t>(), target_size, y_shape, opName);
        }
        return InferShapeForEmptyTensorX(*x_shape, shape_tensor->GetData<int64_t>(), target_size, y_shape, opName);
    }
    // case 5: normal or dynamic x, -1 as unknown dim; 0 copies the x dim when _allowzero is 0,
    // otherwise it is a literal dim value
    const bool literal_zero = (allowzero != 0);
    if (shape_dtype == ge::DT_INT32) {
        return ReshapeInferShapeImpl(*x_shape, shape_tensor->GetData<int32_t>(), target_size, literal_zero, y_shape,
                                     opName);
    }
    return ReshapeInferShapeImpl(*x_shape, shape_tensor->GetData<int64_t>(), target_size, literal_zero, y_shape,
                                 opName);
}

static ge::graphStatus InferDataTypeForReshape(gert::InferDataTypeContext* context)
{
    return context->SetOutputDataType(0, context->GetInputDataType(0));
}

// whether the format is a 4D/5D rank-bound format matching the tensor rank
static bool IsFormatMatchRank(const ge::Format format, const int64_t rank)
{
    const auto primaryFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(static_cast<int32_t>(format)));
    switch (primaryFormat) {
        case ge::FORMAT_NCHW:
        case ge::FORMAT_NHWC:
        case ge::FORMAT_CHWN:
        case ge::FORMAT_HWCN:
            return rank == 4;
        case ge::FORMAT_NDHWC:
        case ge::FORMAT_NCDHW:
        case ge::FORMAT_DHWCN:
        case ge::FORMAT_DHWNC:
            return rank == 5;
        default:
            return false;
    }
}

// primary storage format of a tensor desc, used by the RT1.0 rank check
static ge::Format GetPrimaryStorageFormat(const gert::StorageFormat* fmt)
{
    return static_cast<ge::Format>(ge::GetPrimaryFormat(static_cast<int32_t>(fmt->GetStorageFormat())));
}

// keep the rank-bound format only on a rank match, otherwise fall back to ND
static void NormalizeFormatToNd(gert::StorageFormat* fmt, const int64_t rank)
{
    if (!IsFormatMatchRank(GetPrimaryStorageFormat(fmt), rank)) {
        fmt->SetOriginFormat(ge::FORMAT_ND);
        fmt->SetStorageFormat(ge::FORMAT_ND);
    }
}

static int64_t GetInputRank(const gert::InferFormatContext* context, const size_t idx)
{
    // RT1.0 checks the rank on GeTensorDesc::GetShape(), i.e. the storage shape
    const auto tensor = context->GetInputTensor(idx);
    if (tensor != nullptr) {
        return static_cast<int64_t>(tensor->GetStorageShape().GetDimNum());
    }
    const auto shape = context->GetInputShape(idx);
    return (shape == nullptr) ? -1 : static_cast<int64_t>(shape->GetDimNum());
}

// OpDesc::DefaultInferFormat: the first non-ND origin format, inputs before outputs
static ge::Format GetFirstNonNdFormat(const std::vector<gert::StorageFormat*>& inputFmts,
                                      const std::vector<gert::StorageFormat*>& outputFmts)
{
    for (const auto* fmt : inputFmts) {
        if (fmt->GetOriginFormat() != ge::FORMAT_ND) {
            return fmt->GetOriginFormat();
        }
    }
    for (const auto* fmt : outputFmts) {
        if (fmt->GetOriginFormat() != ge::FORMAT_ND) {
            return fmt->GetOriginFormat();
        }
    }
    return ge::FORMAT_ND;
}

static void FloodFormat(const std::vector<gert::StorageFormat*>& fmts, const ge::Format format)
{
    for (auto* fmt : fmts) {
        if (fmt->GetOriginFormat() == ge::FORMAT_ND) {
            fmt->SetOriginFormat(format);
            fmt->SetStorageFormat(format);
        }
    }
}

// the y rank InferShape set: the element num of the shape input, or the dim of its shape
// when the data is absent (-1 when unknown)
static int64_t GetReshapeOutputRank(const gert::InferFormatContext* context, const size_t shapeIdx)
{
    const auto shape_tensor = context->GetInputTensor(shapeIdx);
    if ((shape_tensor != nullptr) && (shape_tensor->GetTensorData().GetAddr() != nullptr)) {
        return shape_tensor->GetShapeSize();
    }
    const auto shape_input_shape = context->GetInputShape(shapeIdx);
    if (shape_input_shape == nullptr) {
        return -1;
    }
    const auto dimNum = static_cast<int64_t>(shape_input_shape->GetDimNum());
    if (dimNum == 0) {
        return 0;
    }
    if (dimNum == 1) {
        return shape_input_shape->GetDim(0U);
    }
    return -1;
}

// V2 InferFormat of Reshape, kept in step with the RT1.0 ReshapeInferFormat:
//   1. normalize every input and output against its own rank (primary storage format);
//   2. run the OpDesc::DefaultInferFormat flood (first non-ND origin, inputs before outputs);
//   3. normalize every input and output again.
// The V2 compile bridge does not seed the output StorageFormat from OpDesc: the output
// tensor is zero-filled, so FORMAT_NCHW (0) would otherwise be mistaken for a real format.
// Read the real incoming output format from GetOutputDesc instead.
static ge::graphStatus InferFormatForReshape(gert::InferFormatContext* context)
{
    constexpr size_t kIdxShape = 1U;
    OP_CHECK_NULL_WITH_CONTEXT(context, context);

    const size_t inputNum = context->GetComputeNodeInputNum();
    const size_t outputNum = context->GetComputeNodeOutputNum();
    const int64_t yRank = GetReshapeOutputRank(context, kIdxShape);

    std::vector<gert::StorageFormat*> inputFmts;
    std::vector<int64_t> inputRanks;
    std::vector<gert::StorageFormat*> outputFmts;
    std::vector<int64_t> outputRanks;
    inputFmts.reserve(inputNum);
    inputRanks.reserve(inputNum);
    outputFmts.reserve(outputNum);
    outputRanks.reserve(outputNum);

    for (size_t i = 0U; i < inputNum; ++i) {
        auto fmt = context->GetInputFormat(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, fmt);
        inputFmts.push_back(fmt);
        inputRanks.push_back(GetInputRank(context, i));
    }
    for (size_t i = 0U; i < outputNum; ++i) {
        auto fmt = context->GetOutputFormat(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, fmt);
        const auto outDesc = context->GetOutputDesc(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outDesc);
        *fmt = outDesc->GetFormat();
        outputFmts.push_back(fmt);
        outputRanks.push_back((i == 0U) ? yRank : -1);
    }

    for (size_t i = 0U; i < inputFmts.size(); ++i) {
        NormalizeFormatToNd(inputFmts[i], inputRanks[i]);
    }
    for (size_t i = 0U; i < outputFmts.size(); ++i) {
        NormalizeFormatToNd(outputFmts[i], outputRanks[i]);
    }

    const ge::Format floodFormat = GetFirstNonNdFormat(inputFmts, outputFmts);
    if (floodFormat != ge::FORMAT_ND) {
        FloodFormat(inputFmts, floodFormat);
        FloodFormat(outputFmts, floodFormat);
    }

    for (size_t i = 0U; i < inputFmts.size(); ++i) {
        NormalizeFormatToNd(inputFmts[i], inputRanks[i]);
    }
    for (size_t i = 0U; i < outputFmts.size(); ++i) {
        NormalizeFormatToNd(outputFmts[i], outputRanks[i]);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Reshape)
    .InferShape(InferShapeForReshape)
    .InferDataType(InferDataTypeForReshape)
    .InferFormat(InferFormatForReshape)
    .InputsDataDependency({1U})
    .PrivateAttr("_allowzero", int64_t{1});
} // namespace ops
