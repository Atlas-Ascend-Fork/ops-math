/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {
static constexpr size_t INPUT_X_INDEX = 0;
static constexpr size_t INPUT_AXIS_INDEX = 1;
static constexpr size_t OUTPUT_Y_INDEX = 0;

// x 限 float32/float16，axis 限 int16/int32/int64；输入 dtype 由本回调直接校验，
// 不依赖注册层前置拦截（注册层会拦，但直接回调自身也须拒绝非法输入）。
static ge::graphStatus InferDataType4CumulativeLogsumexp(gert::InferDataTypeContext* context)
{
    OP_LOGI("Begin InferDataType4CumulativeLogsumexp");

    const ge::DataType xDtype = context->GetInputDataType(INPUT_X_INDEX);
    OP_CHECK_IF(xDtype != ge::DT_FLOAT && xDtype != ge::DT_FLOAT16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x",
                                                      std::to_string(static_cast<int32_t>(xDtype)).c_str(),
                                                      "x dtype must be float32 or float16."),
                return ge::GRAPH_FAILED);

    const ge::DataType axisDtype = context->GetInputDataType(INPUT_AXIS_INDEX);
    OP_CHECK_IF(axisDtype != ge::DT_INT32 && axisDtype != ge::DT_INT64 && axisDtype != ge::DT_INT16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "axis",
                                                      std::to_string(static_cast<int32_t>(axisDtype)).c_str(),
                                                      "axis dtype must be int16, int32 or int64."),
                return ge::GRAPH_FAILED);

    context->SetOutputDataType(OUTPUT_Y_INDEX, xDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(CumulativeLogsumexp).InferDataType(InferDataType4CumulativeLogsumexp);
} // namespace ops
