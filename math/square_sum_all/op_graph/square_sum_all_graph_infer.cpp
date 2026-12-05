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
 * \file square_sum_all_graph_infer.cpp
 * \brief square_sum_all operator graph infer resource
 */
#include <cstdint>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static constexpr size_t SQUARE_SUM_ALL_IN_X1_IDX = 0;
static constexpr size_t SQUARE_SUM_ALL_IN_X2_IDX = 1;
static constexpr size_t SQUARE_SUM_ALL_OUT_Y1_IDX = 0;
static constexpr size_t SQUARE_SUM_ALL_OUT_Y2_IDX = 1;

// y1/y2 恒为 float32：算子只受理 float32 输入，两路平方和也只以 float32 输出。
// 输入 dtype 由本回调直接校验，不依赖注册层前置拦截（注册层会拦，但直接回调自身也须拒绝非法输入）。
static ge::graphStatus InferDataType4SquareSumAll(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4SquareSumAll");
    const ge::DataType x1Dtype = context->GetInputDataType(SQUARE_SUM_ALL_IN_X1_IDX);
    const ge::DataType x2Dtype = context->GetInputDataType(SQUARE_SUM_ALL_IN_X2_IDX);
    const std::string inputDtypes = std::to_string(static_cast<int32_t>(x1Dtype)) + ", " +
                                    std::to_string(static_cast<int32_t>(x2Dtype));
    OP_CHECK_IF(x1Dtype != ge::DT_FLOAT || x2Dtype != ge::DT_FLOAT,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x1, x2", inputDtypes,
                                                       "both inputs must use float32"),
                return ge::GRAPH_FAILED);
    auto ret = context->SetOutputDataType(SQUARE_SUM_ALL_OUT_Y1_IDX, ge::DT_FLOAT);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ret = context->SetOutputDataType(SQUARE_SUM_ALL_OUT_Y2_IDX, ge::DT_FLOAT);
    OP_LOGD(context->GetNodeName(), "End to do InferDataType4SquareSumAll");
    return ret;
}

IMPL_OP(SquareSumAll).InferDataType(InferDataType4SquareSumAll);

} // namespace ops
