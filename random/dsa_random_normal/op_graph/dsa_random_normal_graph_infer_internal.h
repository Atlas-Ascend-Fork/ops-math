/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_DSA_RANDOM_NORMAL_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_DSA_RANDOM_NORMAL_GRAPH_INFER_INTERNAL_H

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace dsa_random_normal_graph_infer_internal {
namespace {
constexpr size_t MEAN_INPUT_IDX = 2U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// 输出 dtype 取输入 mean 的 dtype；获取失败时回退 DT_FLOAT（proto 输出集合 {float16, float32,
// bfloat16} 内的合法值；canndev 旧式回退 int64 不在集合内，属移植缺陷，此处修正）
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    ge::DataType outDtype = context->GetInputDataType(MEAN_INPUT_IDX);
    if (outDtype == ge::DT_UNDEFINED) {
        OP_LOGW(context->GetNodeName(), "Get dtype of input[mean] failed, set output dtype to float.");
        outDtype = ge::DT_FLOAT;
    }
    return context->SetOutputDataType(OUTPUT_IDX, outDtype);
}
} // namespace dsa_random_normal_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_DSA_RANDOM_NORMAL_GRAPH_INFER_INTERNAL_H
