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
 * \file bias_graph_infer.cpp
 * \brief bias operator graph infer resource
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "graph/utils/type_utils.h"

using namespace ge;
namespace ops {
static constexpr size_t BIAS_IN_X_IDX = 0;
static constexpr size_t BIAS_IN_BIAS_IDX = 1;
static constexpr size_t BIAS_OUT_Y_IDX = 0;

static bool IsSupportedDtype(const ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT16 || dtype == ge::DT_FLOAT || dtype == ge::DT_BF16;
}

ge::graphStatus InferDataTypeBias(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataTypeBias");

    const ge::DataType xDataType = context->GetInputDataType(BIAS_IN_X_IDX);
    const ge::DataType biasDataType = context->GetInputDataType(BIAS_IN_BIAS_IDX);
    OP_CHECK_IF(
        !IsSupportedDtype(xDataType),
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", TypeUtils::DataTypeToSerialString(xDataType).c_str(),
                                  "float16, float32 or bfloat16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(biasDataType != xDataType,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "x, bias",
                                                       (TypeUtils::DataTypeToSerialString(xDataType) + " and " +
                                                        TypeUtils::DataTypeToSerialString(biasDataType))
                                                           .c_str(),
                                                       "x and bias must have the same dtype"),
                return ge::GRAPH_FAILED);
    auto ret = context->SetOutputDataType(BIAS_OUT_Y_IDX, xDataType);

    OP_LOGD(context->GetNodeName(), "End to do InferDataTypeBias");
    return ret;
}

IMPL_OP(Bias).InferDataType(InferDataTypeBias);
}; // namespace ops
