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
 * \file diag_v2_infershape.cpp
 * \brief
 */
#include <limits>
#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
// -------------------DiagV2 Ops START---------------------
static constexpr size_t DiagV2_IN_X_IDX = 0;
static constexpr size_t DiagV2_OUT_Y_IDX = 0;
static constexpr int64_t INT_DATA_2 = 2;
constexpr size_t kAxisAttrIdx = 0U;
static constexpr int64_t NEG_ONE = -1;
static constexpr int64_t NEG_TWO = -2;
static constexpr size_t DIM_ONE = 1;
static constexpr size_t DIM_TWO = 2;

static ge::graphStatus Infershape4DiagV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do DiagV2Infershape.");
    // 获取输入值shape
    const gert::Shape* input_x_shape = context->GetInputShape(DiagV2_IN_X_IDX);
    OP_CHECK_IF(input_x_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);

    size_t x_dim_num = input_x_shape->GetDimNum();
    if (x_dim_num > DIM_TWO) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(x_dim_num).c_str(),
                                                 "rank must be 1 or 2");
        return ge::GRAPH_FAILED;
    }

    // 获取属性值
    auto attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "diagonal", "null",
                                                      "required attribute is missing"),
                return ge::GRAPH_FAILED);
    auto pkAxisAttrIdx = attrs->GetInt(kAxisAttrIdx);
    OP_CHECK_IF(pkAxisAttrIdx == nullptr,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "diagonal", "null",
                                                      "required attribute is missing"),
                return ge::GRAPH_FAILED);
    int64_t diagonal = *pkAxisAttrIdx;

    // 端点保护：diagonal 取 INT64_MIN 时 std::abs(diagonal) 与 -diagonal 均有符号溢出（UB），
    // 会推导出非法负维；该值也远超公开合法域 -(m-1) <= diagonal <= (n-1)，直接拒绝。
    OP_CHECK_IF(
        diagonal == std::numeric_limits<int64_t>::min(),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "diagonal", std::to_string(diagonal).c_str(),
                                              "diagonal is out of the representable range"),
        return ge::GRAPH_FAILED);

    // 获取输出值shape
    gert::Shape* output_y_shape = context->GetOutputShape(DiagV2_OUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_y_shape);

    if (Ops::Base::IsUnknownRank(*input_x_shape)) {
        output_y_shape->SetDimNum(1);
        output_y_shape->SetDim(0, NEG_TWO);
    } else if (Ops::Base::IsUnknownShape(*input_x_shape)) {
        if (x_dim_num < DIM_TWO) {
            output_y_shape->SetDimNum(DIM_TWO);
            output_y_shape->SetDim(0, NEG_ONE);
            output_y_shape->SetDim(1, NEG_ONE);
        } else {
            output_y_shape->SetDimNum(1);
            output_y_shape->SetDim(0, NEG_ONE);
        }
    } else if (x_dim_num == 0) {
        // 公开契约声明输入 rank ∈ [1, 2]，rank=0 标量不得静默按 1D→2D 推导出方阵
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(x_dim_num).c_str(),
                                                 "rank must be 1 or 2");
        return ge::GRAPH_FAILED;
    } else if (x_dim_num < DIM_TWO) { // 1D->2D
        output_y_shape->SetDimNum(0);
        // 获取元素element的个数；GetShapeSize 溢出/异常时可能返回负值，显式拒绝
        const int64_t total_element_num = input_x_shape->GetShapeSize();
        // 输出边长上界与 aclnn 入口（CheckOverflow）及 arch35 tiling 委托的 diag_flat 一致：
        // floor(sqrt(INT64_MAX))，保证 outWidth * outWidth 不溢出 int64，并拒绝无法分配的巨维。
        // 上界量级仅 ~3e9，与 |diagonal| 的和值比较改为差值比较在 int64 域完成，无需宽整数：
        // numel + |diagonal| > MAX 等价于 numel > MAX - |diagonal|，且差值无溢出。
        constexpr int64_t MAX_OUT_WIDTH = 3037000499;
        const int64_t widthBound = diagonal >= 0 ? MAX_OUT_WIDTH - diagonal : MAX_OUT_WIDTH + diagonal;
        OP_CHECK_IF(total_element_num < 0 || total_element_num > widthBound,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context->GetNodeName(), "diagonal", std::to_string(diagonal).c_str(),
                        ("output width " + std::to_string(total_element_num) +
                         " + |diagonal| exceeds the supported bound " + std::to_string(MAX_OUT_WIDTH))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        // INT64_MIN 已在前置拒绝，-diagonal 安全；检查通过后 side <= MAX_OUT_WIDTH，无溢出
        const int64_t side = total_element_num + (diagonal >= 0 ? diagonal : -diagonal);
        for (int64_t k = 0; k < INT_DATA_2; k++) {
            output_y_shape->AppendDim(side);
        }
    } else { // 2D->1D
        output_y_shape->SetDimNum(1);
        // 取值域校验（与 arch22/arch35 tiling 一致，公开契约 -(m-1) <= diagonal <= (n-1)，
        // 边界值 diagonal == n / -m 保留产空输出语义）：原实现越界时仅静默产出空输出不报错。
        const int64_t xHeight = input_x_shape->GetDim(0);
        const int64_t xWidth = input_x_shape->GetDim(1);
        OP_CHECK_IF((diagonal >= 0 && diagonal > xWidth) || (diagonal < 0 && -diagonal > xHeight),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context->GetNodeName(), "diagonal", std::to_string(diagonal).c_str(),
                        ("diagonal must be within [-x_height, x_width], x_width=" + std::to_string(xWidth) +
                         ", x_height=" + std::to_string(xHeight))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        if (diagonal > 0) {
            output_y_shape->SetDim(0, std::min(xHeight, xWidth - diagonal));
            // 判断偏移量是否超出上限
            if (diagonal >= xWidth) {
                output_y_shape->SetDim(0, 0);
            }
        } else {
            output_y_shape->SetDim(0, std::min(xHeight + diagonal, xWidth));
            if (-diagonal >= xHeight) {
                output_y_shape->SetDim(0, 0);
            }
        }
    }

    OP_LOGD(context, "output_y_shape = %s.", Ops::Base::ToString(*output_y_shape).c_str());
    OP_LOGI(context, "DiagV2 output shape: %s.", Ops::Base::ToString(*output_y_shape).c_str());
    OP_LOGD(context, "End to do DiagV2Infershape.");

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4DiagV2(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(DiagV2_OUT_Y_IDX, context->GetInputDataType(DiagV2_IN_X_IDX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DiagV2).InferShape(Infershape4DiagV2).InferDataType(InferDataType4DiagV2);
// -------------------DiagV2 Ops END---------------------
} // namespace ops
