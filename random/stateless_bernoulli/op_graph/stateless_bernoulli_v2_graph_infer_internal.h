/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_STATELESS_BERNOULLI_V2_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_STATELESS_BERNOULLI_V2_GRAPH_INFER_INTERNAL_H

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace stateless_bernoulli_v2_graph_infer_internal {
namespace {
constexpr size_t DTYPE_IDX = 0U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// 对齐 BernoulliFusionPass 实际解析与产物 proto 默认值：dtype 属性缺省或取值为 DT_UNDEFINED 时
// 均解析为 DT_FLOAT（非回退输入 x 的 dtype）
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    ge::DataType outDtype = ge::DT_FLOAT;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t* dtypeAttr = attrs->GetAttrPointer<int64_t>(DTYPE_IDX);
        if (dtypeAttr != nullptr && *dtypeAttr != static_cast<int64_t>(ge::DT_UNDEFINED)) {
            outDtype = static_cast<ge::DataType>(*dtypeAttr);
        }
    }
    return context->SetOutputDataType(OUTPUT_IDX, outDtype);
}
} // namespace stateless_bernoulli_v2_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_STATELESS_BERNOULLI_V2_GRAPH_INFER_INTERNAL_H
