/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"

namespace ops {
ge::graphStatus InferDataTypeNeg(gert::InferDataTypeContext* context);
} // namespace ops

TEST(NegGraphInfer, output_matches_input)
{
    for (const auto dtype : {ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16, ge::DT_INT8, ge::DT_INT32, ge::DT_INT64,
                             ge::DT_INT16, ge::DT_UINT8, ge::DT_DOUBLE, ge::DT_COMPLEX64, ge::DT_COMPLEX128}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("Neg").OpName("Neg").IONum(1, 1);
        builder.InputTensorDesc(0, dtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        ASSERT_NE(holder.GetContext(), nullptr);
        ASSERT_EQ(ops::InferDataTypeNeg(holder.GetContext()), ge::GRAPH_SUCCESS);
        EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), dtype);
    }
}

TEST(NegGraphInfer, missing_output_fails)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("Neg").OpName("Neg").IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    auto* raw = reinterpret_cast<gert::KernelContext*>(context)->GetContext();
    const auto outputSize = raw->output_size;
    raw->output_size = 0;
    EXPECT_EQ(ops::InferDataTypeNeg(context), ge::GRAPH_FAILED);
    raw->output_size = outputSize;
}
