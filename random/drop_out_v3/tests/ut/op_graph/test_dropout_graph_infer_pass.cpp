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
 * \file test_dropout_graph_infer_pass.cpp
 * \brief Dropout InferDataType unit test: the y dtype equals the x dtype (identity
 *        propagation instead of a fixed type); an x dtype of DT_UNDEFINED (the retrieval
 *        failure sentinel) makes the inference fail. Shape cases are in
 *        tests/ut/op_host/test_dropout_infershape.cpp.
 */
#include <gtest/gtest.h>
#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/dropout_graph_infer_internal.h"

class DropoutInferDataTypeTest : public testing::TestWithParam<ge::DataType> {};

TEST_P(DropoutInferDataTypeTest, dropout_inferdatatype_test)
{
    ge::DataType inputDtype = GetParam();
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("Dropout").OpName("dropout_dtype").IONum(1, 1);
    builder.InputTensorDesc(0, inputDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    ASSERT_EQ(holder.GetContext()->SetOutputDataType(0, ge::DT_UNDEFINED), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ops::dropout_graph_infer_internal::InferDataType(holder.GetContext()), ge::GRAPH_SUCCESS);
    EXPECT_EQ(holder.GetContext()->GetOutputDataType(0), inputDtype);
}

INSTANTIATE_TEST_SUITE_P(DropoutInferDataTypeSuite, DropoutInferDataTypeTest,
                         testing::Values(ge::DT_FLOAT, ge::DT_FLOAT16));

// x dtype is DT_UNDEFINED (the retrieval failure sentinel): the inference fails
// with a formal error instead of propagating an invalid dtype
class DropoutInferDataTypeUndefinedTest : public testing::Test {};

TEST_F(DropoutInferDataTypeUndefinedTest, dropout_inferdatatype_undefined_failed)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("Dropout").OpName("dropout_dtype").IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto holder = builder.Build();
    ASSERT_NE(holder.GetContext(), nullptr);
    EXPECT_EQ(ops::dropout_graph_infer_internal::InferDataType(holder.GetContext()), ge::GRAPH_FAILED);
}
