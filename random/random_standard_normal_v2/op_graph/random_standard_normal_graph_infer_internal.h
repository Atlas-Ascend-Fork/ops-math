/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_RANDOM_STANDARD_NORMAL_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_RANDOM_STANDARD_NORMAL_GRAPH_INFER_INTERNAL_H

#include <set>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace random_standard_normal_graph_infer_internal {
namespace {
constexpr size_t DTYPE_IDX = 0U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// y dtype 取 dtype 属性（REQUIRED，支持 float16/float/double/bfloat16，与 proto 声明及融合链路一致）
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    auto* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* dtypeAttr = attrs->GetAttrPointer<int64_t>(DTYPE_IDX);
    if (dtypeAttr == nullptr) {
        // REQUIRED_ATTR 缺失属用户可纠正的参数错误，走正式参数类宏
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "dtype",
            "The required attribute dtype is missing, it should be float16, float, double or bfloat16.");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType outDtype = static_cast<ge::DataType>(*dtypeAttr);
    const std::set<ge::DataType>& supportDtype = {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_DOUBLE, ge::DT_BF16};
    OP_CHECK_IF(supportDtype.count(outDtype) == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "dtype", std::to_string(static_cast<int32_t>(outDtype)).c_str(),
                    "The dtype attribute only supports float16, float, double or bfloat16."),
                return ge::GRAPH_FAILED);
    return context->SetOutputDataType(OUTPUT_IDX, outDtype);
}
} // namespace random_standard_normal_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_RANDOM_STANDARD_NORMAL_GRAPH_INFER_INTERNAL_H
