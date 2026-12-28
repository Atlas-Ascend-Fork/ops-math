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
ge::graphStatus InferDataTypeCummax(gert::InferDataTypeContext* context);
} // namespace ops

class CummaxInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(CummaxInferDataTypeTest, PropagatesInputType)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("Cummax").OpName("Cummax").IONum(1, 2);
    builder.InputTensorDesc(0, GetParam(), ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_EQ(context->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(context->SetOutputDataType(1, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeCummax(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), GetParam());
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
    ASSERT_EQ(context->SetOutputDataType(1, ge::DT_INT64), ge::GRAPH_SUCCESS);
    ASSERT_EQ(ops::InferDataTypeCummax(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT64);
}

INSTANTIATE_TEST_SUITE_P(CummaxTypes, CummaxInferDataTypeTest,
                         testing::Values(ge::DT_FLOAT16, ge::DT_DOUBLE, ge::DT_BF16, ge::DT_INT64));
