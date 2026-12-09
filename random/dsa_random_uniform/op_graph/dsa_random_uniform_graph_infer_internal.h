/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_DSA_RANDOM_UNIFORM_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_DSA_RANDOM_UNIFORM_GRAPH_INFER_INTERNAL_H

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace dsa_random_uniform_graph_infer_internal {
namespace {
constexpr size_t LOW_INPUT_IDX = 2U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// 输出 dtype 取输入 low 的 dtype；获取失败时回退 DT_FLOAT（proto 输出集合内的合法值，且与
// dsa_random_normal 回退行为及 random 族默认 dtype 惯例一致）
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    ge::DataType outDtype = context->GetInputDataType(LOW_INPUT_IDX);
    if (outDtype == ge::DT_UNDEFINED) {
        OP_LOGW(context->GetNodeName(), "Get dtype of input[low] failed, set output dtype to float.");
        outDtype = ge::DT_FLOAT;
    }
    return context->SetOutputDataType(OUTPUT_IDX, outDtype);
}
} // namespace dsa_random_uniform_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_DSA_RANDOM_UNIFORM_GRAPH_INFER_INTERNAL_H
