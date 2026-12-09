/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_RANDOM_UNIFORM_INT_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_RANDOM_UNIFORM_INT_GRAPH_INFER_INTERNAL_H

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace random_uniform_int_graph_infer_internal {
namespace {
constexpr size_t MIN_INPUT_IDX = 1U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// 对齐 RandomUniformIntV2 实际推导与融合 pass 门控：y dtype 取 min 输入的 dtype；
// min 为必选输入，dtype 取不到（DT_UNDEFINED）属构图异常，直接报错
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    const ge::DataType minDtype = context->GetInputDataType(MIN_INPUT_IDX);
    OP_CHECK_IF(minDtype == ge::DT_UNDEFINED,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "min",
                                                      std::to_string(static_cast<int32_t>(minDtype)).c_str(),
                                                      "Get dtype of input[min] failed."),
                return ge::GRAPH_FAILED);
    return context->SetOutputDataType(OUTPUT_IDX, minDtype);
}
} // namespace random_uniform_int_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_RANDOM_UNIFORM_INT_GRAPH_INFER_INTERNAL_H
