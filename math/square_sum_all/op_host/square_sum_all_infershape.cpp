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
 * \file square_sum_all_infershape.cpp
 * \brief SquareSumAll shape inference.
 */

#include <cstdint>
#include <string>

#include "log/log.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

namespace ops {
namespace {
constexpr size_t X1_INDEX = 0;
constexpr size_t X2_INDEX = 1;
constexpr size_t Y1_INDEX = 0;
constexpr size_t Y2_INDEX = 1;
constexpr size_t MAX_RANK = 8;
constexpr size_t FOUR_DIM_RANK = 4;

bool IsFourDimFormat(ge::Format format) { return format == ge::FORMAT_NCHW || format == ge::FORMAT_NHWC; }

// Host 推理链直接校验 x1/x2 dtype：算子只受理 FLOAT。注册层会前置拦截，但本回调自身仍须拒绝。
ge::graphStatus ValidateInputDtypes(gert::InferShapeContext* context, const gert::CompileTimeTensorDesc* x1Desc,
                                    const gert::CompileTimeTensorDesc* x2Desc)
{
    const std::string inputDtypes = std::to_string(static_cast<int32_t>(x1Desc->GetDataType())) + ", " +
                                    std::to_string(static_cast<int32_t>(x2Desc->GetDataType()));
    OP_CHECK_IF(x1Desc->GetDataType() != ge::DT_FLOAT || x2Desc->GetDataType() != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x1, x2", inputDtypes,
                                                       "both inputs must use float32"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// 对可见 rank 的单个输入校验 rank 上限与 NCHW/NHWC 必须为 4 维的格式- rank 耦合。
ge::graphStatus ValidateSingleInputRank(const gert::Shape& shape, ge::Format format, const char* name,
                                        gert::InferShapeContext* context)
{
    const size_t rank = shape.GetDimNum();
    OP_CHECK_IF(rank > MAX_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), name, std::to_string(rank),
                                                         "input rank must be in [0, 8]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(IsFourDimFormat(format) && rank != FOUR_DIM_RANK,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), name, std::to_string(rank),
                                                         "NCHW and NHWC inputs must have rank 4"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}
} // namespace

static ge::graphStatus InferShapeForSquareSumAll(gert::InferShapeContext* context)
{
    const gert::Shape* x1Shape = context->GetInputShape(X1_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);
    const gert::Shape* x2Shape = context->GetInputShape(X2_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Shape);
    gert::Shape* y1Shape = context->GetOutputShape(Y1_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    gert::Shape* y2Shape = context->GetOutputShape(Y2_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);

    const gert::CompileTimeTensorDesc* x1Desc = context->GetInputDesc(X1_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Desc);
    const gert::CompileTimeTensorDesc* x2Desc = context->GetInputDesc(X2_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2Desc);

    OP_CHECK_IF(ValidateInputDtypes(context, x1Desc, x2Desc) != ge::GRAPH_SUCCESS,
                OP_LOGD(context->GetNodeName(), "input dtype validation failed"), return ge::GRAPH_FAILED);

    // 未知 rank（{-2}）输入跳过自身的 rank/格式校验，但另一输入的可见 rank 仍须独立检查，
    // 避免"任一输入未知 rank 就整体放行"的早期成功旁路。
    const bool x1UnknownRank = Ops::Base::IsUnknownRank(*x1Shape);
    const bool x2UnknownRank = Ops::Base::IsUnknownRank(*x2Shape);
    if (!x1UnknownRank) {
        OP_CHECK_IF(ValidateSingleInputRank(*x1Shape, x1Desc->GetOriginFormat(), "x1", context) != ge::GRAPH_SUCCESS,
                    OP_LOGD(context->GetNodeName(), "x1 rank validation failed"), return ge::GRAPH_FAILED);
    }
    if (!x2UnknownRank) {
        OP_CHECK_IF(ValidateSingleInputRank(*x2Shape, x2Desc->GetOriginFormat(), "x2", context) != ge::GRAPH_SUCCESS,
                    OP_LOGD(context->GetNodeName(), "x2 rank validation failed"), return ge::GRAPH_FAILED);
    }

    if (!x1UnknownRank && !x2UnknownRank) {
        const size_t x1Rank = x1Shape->GetDimNum();
        const size_t x2Rank = x2Shape->GetDimNum();
        const std::string actualRanks = std::to_string(x1Rank) + ", " + std::to_string(x2Rank);
        OP_CHECK_IF(x1Rank != x2Rank,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "x1, x2", actualRanks,
                                                              "input ranks must be equal"),
                    return ge::GRAPH_FAILED);

        const std::string inputShapes = Ops::Base::ToString(*x1Shape) + ", " + Ops::Base::ToString(*x2Shape);

        for (size_t i = 0; i < x1Rank; ++i) {
            const int64_t x1Dim = x1Shape->GetDim(i);
            const int64_t x2Dim = x2Shape->GetDim(i);
            OP_CHECK_IF(x1Dim == 0 || x2Dim == 0,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x1, x2", inputShapes,
                                                               "empty input tensors are unsupported"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(x1Dim < ge::UNKNOWN_DIM || x2Dim < ge::UNKNOWN_DIM,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x1, x2", inputShapes,
                                                               "only -1 may represent an unknown dimension"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(x1Dim > 0 && x2Dim > 0 && x1Dim != x2Dim,
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x1, x2", inputShapes,
                                                               "concrete input shapes must be identical"),
                        return ge::GRAPH_FAILED);
        }
    }

    y1Shape->SetDimNum(0);
    y2Shape->SetDimNum(0);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SquareSumAll).InferShape(InferShapeForSquareSumAll);
} // namespace ops
