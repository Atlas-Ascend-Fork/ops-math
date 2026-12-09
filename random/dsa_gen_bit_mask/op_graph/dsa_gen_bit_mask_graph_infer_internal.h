/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_DSA_GEN_BIT_MASK_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_DSA_GEN_BIT_MASK_GRAPH_INFER_INTERNAL_H

#include <cstring>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace dsa_gen_bit_mask_graph_infer_internal {
namespace {
constexpr size_t OUTPUT_DTYPE_IDX = 1U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// 输出 dtype 由 output_dtype 属性决定："uint1" 输出 uint1，"uint8"（缺省）输出 uint8，
// 与 infershape 的打包/按位分支保持一致（对齐 canndev 旧式 DSAGenBitMaskInfer 的 uint8/uint1 语义）
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    // 属性缺省（节点未显式设置或无属性）时按 proto 默认值 "uint8" 处理
    ge::DataType outDtype = ge::DT_UINT8;
    auto* attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const char* outputDtype = attrs->GetAttrPointer<char>(OUTPUT_DTYPE_IDX);
        if (outputDtype != nullptr && strcmp(outputDtype, "uint1") == 0) {
            outDtype = ge::DT_UINT1;
        } else if (outputDtype != nullptr && strcmp(outputDtype, "uint8") != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "output_dtype", outputDtype,
                                                  "output_dtype only supports uint8 or uint1.");
            return ge::GRAPH_FAILED;
        }
    }

    return context->SetOutputDataType(OUTPUT_IDX, outDtype);
}
} // namespace dsa_gen_bit_mask_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_DSA_GEN_BIT_MASK_GRAPH_INFER_INTERNAL_H
