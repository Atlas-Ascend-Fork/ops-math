/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software and you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file bias_infershape.cpp
 * \brief Bias InferShape: output shape = input x shape
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
static constexpr size_t BIAS_IN_X_IDX = 0;
static constexpr size_t BIAS_IN_BIAS_IDX = 1;
static constexpr int64_t DEFAULT_AXIS = 1;
static constexpr int64_t DEFAULT_NUM_AXES = 1;
static constexpr bool DEFAULT_BIAS_FROM_BLOB = true;
static constexpr int64_t UNKNOWN_DIM = -1;
// 与 kernel 侧 tiling data 的维度数组大小 BIAS_MAX_DIM_SIZE 一致，超出会导致 tiling 参数被截断
static constexpr size_t BIAS_MAX_DIM_NUM = 8;

// 与 tiling 侧 InferBiasShape 的属性默认值保持一致
static int64_t GetIntAttr(const gert::RuntimeAttrs* attrs, size_t index, int64_t defaultValue)
{
    const int64_t* value = attrs->GetAttrPointer<int64_t>(index);
    return value == nullptr ? defaultValue : *value;
}

static bool GetBoolAttr(const gert::RuntimeAttrs* attrs, size_t index, bool defaultValue)
{
    const bool* value = attrs->GetAttrPointer<bool>(index);
    return value == nullptr ? defaultValue : *value;
}

static int64_t GetDim(const gert::Shape& shape, size_t index)
{
    return index < shape.GetDimNum() ? shape.GetDim(index) : 1;
}

// 按属性推导 bias 对齐到 x 的逻辑形状，规则与 tiling 侧 InferBiasShape 相同。
static bool BuildBroadcastBiasShape(const gert::Shape& xShape, const gert::Shape& biasShape, int64_t axis,
                                    int64_t numAxes, bool biasFromBlob, gert::Shape& broadcastBiasShape)
{
    const int64_t xRank = static_cast<int64_t>(xShape.GetDimNum());
    const int64_t biasRank = static_cast<int64_t>(biasShape.GetDimNum());
    if (biasFromBlob) {
        if (numAxes == -1) {
            if (biasRank != xRank - axis) {
                return false;
            }
            for (int64_t i = 0; i < axis; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
            for (int64_t i = 0; i < biasRank; ++i) {
                broadcastBiasShape.AppendDim(GetDim(biasShape, i));
            }
        } else if (numAxes == 0) {
            if (biasRank != 1 || GetDim(biasShape, 0) != 1) {
                return false;
            }
            for (int64_t i = 0; i < xRank; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
        } else {
            if (axis + numAxes > xRank || biasRank != numAxes) {
                return false;
            }
            for (int64_t i = 0; i < axis; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
            for (int64_t i = 0; i < biasRank; ++i) {
                broadcastBiasShape.AppendDim(GetDim(biasShape, i));
            }
            for (int64_t i = 0; i < xRank - numAxes - axis; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
        }
    } else {
        if (biasRank != 1 && axis + biasRank > xRank) {
            return false;
        }
        if (biasRank == 1 && GetDim(biasShape, 0) == 1) {
            for (int64_t i = 0; i < xRank; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
        } else {
            if (axis + biasRank > xRank) {
                return false;
            }
            for (int64_t i = 0; i < axis; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
            for (int64_t i = 0; i < biasRank; ++i) {
                broadcastBiasShape.AppendDim(GetDim(biasShape, i));
            }
            for (int64_t i = 0; i < xRank - biasRank - axis; ++i) {
                broadcastBiasShape.AppendDim(1);
            }
        }
    }
    return broadcastBiasShape.GetDimNum() == static_cast<size_t>(xRank);
}

static bool IsBroadcastableTo(const gert::Shape& biasShape, const gert::Shape& xShape)
{
    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        const int64_t biasDim = GetDim(biasShape, i);
        const int64_t xDim = xShape.GetDim(i);
        // 动态 shape 用 -1 表示未知维度，无法在推理阶段判定，交由 tiling 校验
        const bool biasUnknown = biasDim == UNKNOWN_DIM;
        const bool xUnknown = xDim == UNKNOWN_DIM;
        if (!biasUnknown && !xUnknown && biasDim != 1 && biasDim != xDim) {
            return false;
        }
    }
    return true;
}

static ge::graphStatus InferShape4Bias(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4Bias");

    const gert::Shape* xShape = context->GetInputShape(BIAS_IN_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const gert::Shape* biasShape = context->GetInputShape(BIAS_IN_BIAS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, biasShape);
    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_IF(yShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(Ops::Base::GetOpInfo(context), "y"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        xShape->GetDimNum() > BIAS_MAX_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x", std::to_string(xShape->GetDimNum()).c_str(), "<= 8"),
        return ge::GRAPH_FAILED);
    // rank 未知（shape 为 [-2]）时无法校验属性与 bias 形状，输出原样透传，交由 tiling 按实际 shape 校验
    if (Ops::Base::IsUnknownRank(*xShape)) {
        *yShape = *xShape;
        return ge::GRAPH_SUCCESS;
    }
    // 0 维标量与 tiling 侧 EnsureNotScalar 口径一致，按单元素处理；输出保持 0 维
    if (xShape->GetDimNum() == 0) {
        yShape->SetDimNum(0);
        return ge::GRAPH_SUCCESS;
    }
    *yShape = *xShape;

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    int64_t axis = GetIntAttr(attrs, 0, DEFAULT_AXIS);
    const int64_t numAxes = GetIntAttr(attrs, 1, DEFAULT_NUM_AXES);
    const bool biasFromBlob = GetBoolAttr(attrs, 2, DEFAULT_BIAS_FROM_BLOB);
    const int64_t xRank = static_cast<int64_t>(xShape->GetDimNum());

    OP_CHECK_IF(numAxes < -1,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "num_axes", std::to_string(numAxes).c_str(), ">= -1"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        axis >= xRank || axis < -xRank,
        OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "axis", std::to_string(axis).c_str(),
                                  ("in [" + std::to_string(-xRank) + ", " + std::to_string(xRank - 1) + "]").c_str()),
        return ge::GRAPH_FAILED);
    if (axis < 0) {
        axis += xRank;
    }
    // 单独校验 axis + num_axes（仅 bias_from_blob=true 时 num_axes 参与计算，与 tiling 侧一致），
    // 使其错误码（EZ0024）与 tiling 侧及 README 错误码表一致，
    // 而不是落入下方通用的 bias 维度检查（EZ0011）
    OP_CHECK_IF(biasFromBlob && numAxes > 0 && numAxes > xRank - axis,
                OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "num_axes", std::to_string(numAxes),
                                          "at most " + std::to_string(xRank - axis) + " for normalized axis " +
                                              std::to_string(axis) + " and x rank " + std::to_string(xRank)),
                return ge::GRAPH_FAILED);

    // bias 的 rank 未知（shape 为 [-2]）时无法做广播校验；输出 shape 只取决于 x，可直接推导。
    // 属性校验只依赖 x 的 rank，已在上方完成
    if (Ops::Base::IsUnknownRank(*biasShape)) {
        return ge::GRAPH_SUCCESS;
    }
    // 标量 bias 与 tiling 侧 EnsureNotScalar 口径一致，按形状 [1] 参与广播推导
    gert::Shape scalarBiasShape;
    scalarBiasShape.AppendDim(1);
    const gert::Shape& normBiasShape = biasShape->IsScalar() ? scalarBiasShape : *biasShape;

    gert::Shape broadcastBiasShape;
    OP_CHECK_IF(
        !BuildBroadcastBiasShape(*xShape, normBiasShape, axis, numAxes, biasFromBlob, broadcastBiasShape),
        OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "bias", std::to_string(normBiasShape.GetDimNum()).c_str(),
                                     "matched with axis and num_axes"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!IsBroadcastableTo(broadcastBiasShape, *xShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context->GetNodeName(), "bias", Ops::Base::ToString(broadcastBiasShape).c_str(),
                    "Each broadcast bias dimension must be 1 or equal to x dimension."),
                return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End to do InferShape4Bias");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Bias).InferShape(InferShape4Bias);
} // namespace ops
