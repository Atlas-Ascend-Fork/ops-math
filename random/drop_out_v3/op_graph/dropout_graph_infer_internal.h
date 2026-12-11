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
 * \file dropout_graph_infer_internal.h
 * \brief InferDataType implementation of the Dropout operator: y has the same dtype as x.
 *        A null context is rejected at the entry (CommonInferType convention). An unreadable
 *        x dtype (DT_UNDEFINED, the retrieval failure sentinel of GetInputDataType) means a
 *        malformed graph and is rejected with a formal error, following the RandomUniformInt
 *        convention; a missing node name falls back to the op type name (dfx_base convention).
 *        Registration is in op_graph/dropout_graph_infer.cpp; unit test is in
 *        tests/ut/op_graph/test_dropout_graph_infer_pass.cpp.
 */
#ifndef OPS_MATH_DROPOUT_GRAPH_INFER_INTERNAL_H
#define OPS_MATH_DROPOUT_GRAPH_INFER_INTERNAL_H

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_util.h"

namespace ops {
namespace dropout_graph_infer_internal {
namespace {
constexpr size_t X_INPUT_IDX = 0U;
constexpr size_t OUTPUT_IDX = 0U;
} // namespace

// x is a required input, so an unreadable dtype (DT_UNDEFINED) is a malformed graph: fail directly.
// A malformed node may also lack a name, so a nullptr node name falls back to the op type name.
inline ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const ge::DataType xDtype = context->GetInputDataType(X_INPUT_IDX);
    const char* nodeName = context->GetNodeName();
    OP_CHECK_IF(xDtype == ge::DT_UNDEFINED,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName != nullptr ? nodeName : "Dropout", "x",
                                                      Ops::Base::ToString(xDtype).c_str(),
                                                      "The dtype of required input x is not set in the graph; set or "
                                                      "infer the dtype of node x before InferDataType."),
                return ge::GRAPH_FAILED);
    return context->SetOutputDataType(OUTPUT_IDX, xDtype);
}
} // namespace dropout_graph_infer_internal
} // namespace ops

#endif // OPS_MATH_DROPOUT_GRAPH_INFER_INTERNAL_H
