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
 * \file depth_to_space_infershape.cpp
 * \brief
 */
#include <limits>
#include <string>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
namespace {
constexpr size_t SUPPORTED_DIM_NUM = 4;
constexpr size_t DIM_IDX_0 = 0; ///< 输出第 0 维下标（N）
constexpr size_t DIM_IDX_1 = 1; ///< 输出第 1 维下标（NCHW 为 C，NHWC 为 H）
constexpr size_t DIM_IDX_2 = 2; ///< 输出第 2 维下标（NCHW 为 H，NHWC 为 W）
constexpr size_t DIM_IDX_3 = 3; ///< 输出第 3 维下标（NCHW 为 W，NHWC 为 C）
constexpr int64_t MIN_BLOCK_SIZE = 2;
constexpr size_t ATTR_INDEX_BLOCK_SIZE = 0;
constexpr size_t ATTR_INDEX_MODE = 1;
constexpr size_t ATTR_INDEX_DATA_FORMAT = 2;
} // namespace

static ge::graphStatus InferShape4DepthToSpace(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    auto y_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);

    // -2 透传：输入维数未知，输出维数未知
    if (Ops::Base::IsUnknownRank(*x_shape)) {
        Ops::Base::SetUnknownRank(*y_shape);
        return ge::GRAPH_SUCCESS;
    }

    // verify 并入：输入 rank >= 4
    OP_CHECK_IF(x_shape->GetDimNum() < SUPPORTED_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x",
                                                         std::to_string(x_shape->GetDimNum()).c_str(),
                                                         "The rank of x must be at least 4"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    // verify 并入：block_size >= 2
    auto block_size_ptr = attrs->GetAttrPointer<int64_t>(ATTR_INDEX_BLOCK_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context, block_size_ptr);
    const int64_t block_size = *block_size_ptr;
    OP_CHECK_IF(block_size < MIN_BLOCK_SIZE,
                OP_LOGE(context->GetNodeName(), "block_size must be >= 2, but got %ld.", block_size),
                return ge::GRAPH_FAILED);

    // verify 并入：block_size * block_size 不得溢出（RED-3）
    OP_CHECK_IF(block_size > std::numeric_limits<int64_t>::max() / block_size,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "block_size", std::to_string(block_size).c_str(),
                    "The value of block_size is too large: block_size * block_size would overflow int64"),
                return ge::GRAPH_FAILED);
    const int64_t block_area = block_size * block_size;

    // verify 并入：mode 仅支持 DCR / CRD
    auto mode = attrs->GetAttrPointer<char>(ATTR_INDEX_MODE);
    OP_CHECK_IF(
        mode == nullptr || (std::string(mode) != "DCR" && std::string(mode) != "CRD"),
        OP_LOGE(context->GetNodeName(), "mode must be DCR or CRD, but got %s.", (mode == nullptr ? "nullptr" : mode)),
        return ge::GRAPH_FAILED);

    // verify 并入：data_format 仅支持 NCHW / NHWC / NC1HWC0
    auto data_format = attrs->GetAttrPointer<char>(ATTR_INDEX_DATA_FORMAT);
    OP_CHECK_IF(data_format == nullptr || (std::string(data_format) != "NCHW" && std::string(data_format) != "NHWC" &&
                                           std::string(data_format) != "NC1HWC0"),
                OP_LOGE(context->GetNodeName(), "data_format must be NCHW, NHWC or NC1HWC0, but got %s.",
                        (data_format == nullptr ? "nullptr" : data_format)),
                return ge::GRAPH_FAILED);

    const bool is_nchw = (std::string(data_format) == "NCHW");

    // verify 并入：C 维可被 block_size * block_size 整除（仅 NCHW/NHWC 校验，-1 维跳过）
    if (std::string(data_format) != "NC1HWC0") {
        const size_t c_dim_idx = is_nchw ? DIM_IDX_1 : DIM_IDX_3;
        const int64_t c_dim = x_shape->GetDim(c_dim_idx);
        OP_CHECK_IF(c_dim != -1 && (c_dim % block_area) != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", std::to_string(c_dim).c_str(),
                                                          "The C of x must be divisible by block_size * block_size"),
                    return ge::GRAPH_FAILED);
    }

    // shape 计算：-1 维透传，其余维照算；输出固定 4 维（对齐 RT1.0 行为）
    y_shape->SetDimNum(SUPPORTED_DIM_NUM);
    y_shape->SetDim(DIM_IDX_0, x_shape->GetDim(DIM_IDX_0));
    if (is_nchw) {
        // NCHW: out = (N, C / b^2, H * b, W * b)
        y_shape->SetDim(DIM_IDX_1, x_shape->GetDim(DIM_IDX_1) == -1 ? -1 : x_shape->GetDim(DIM_IDX_1) / block_area);
        const int64_t h_dim = x_shape->GetDim(DIM_IDX_2);
        const int64_t w_dim = x_shape->GetDim(DIM_IDX_3);
        OP_CHECK_IF(h_dim != -1 && h_dim > std::numeric_limits<int64_t>::max() / block_size,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(h_dim).c_str(),
                                                             "The H dim multiplied by block_size would overflow int64"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(w_dim != -1 && w_dim > std::numeric_limits<int64_t>::max() / block_size,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(w_dim).c_str(),
                                                             "The W dim multiplied by block_size would overflow int64"),
                    return ge::GRAPH_FAILED);
        y_shape->SetDim(DIM_IDX_2, h_dim == -1 ? -1 : h_dim * block_size);
        y_shape->SetDim(DIM_IDX_3, w_dim == -1 ? -1 : w_dim * block_size);
    } else {
        // NHWC 及其他: out = (N, H * b, W * b, C / b^2)
        const int64_t h_dim = x_shape->GetDim(DIM_IDX_1);
        const int64_t w_dim = x_shape->GetDim(DIM_IDX_2);
        OP_CHECK_IF(h_dim != -1 && h_dim > std::numeric_limits<int64_t>::max() / block_size,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(h_dim).c_str(),
                                                             "The H dim multiplied by block_size would overflow int64"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(w_dim != -1 && w_dim > std::numeric_limits<int64_t>::max() / block_size,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x", std::to_string(w_dim).c_str(),
                                                             "The W dim multiplied by block_size would overflow int64"),
                    return ge::GRAPH_FAILED);
        y_shape->SetDim(DIM_IDX_1, h_dim == -1 ? -1 : h_dim * block_size);
        y_shape->SetDim(DIM_IDX_2, w_dim == -1 ? -1 : w_dim * block_size);
        y_shape->SetDim(DIM_IDX_3, x_shape->GetDim(DIM_IDX_3) == -1 ? -1 : x_shape->GetDim(DIM_IDX_3) / block_area);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DepthToSpace).InferShape(InferShape4DepthToSpace);
} // namespace ops
