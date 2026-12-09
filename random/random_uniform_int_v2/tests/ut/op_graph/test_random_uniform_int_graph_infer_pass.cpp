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
 * \file test_random_uniform_int_graph_infer_pass.cpp
 * \brief RandomUniformInt 融合前源算子 InferDataType UT：y.dtype 取 min 输入 dtype。
 *        shape 用例见 tests/ut/op_host/test_random_uniform_int_infershape.cpp。
 */
#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/random_uniform_int_graph_infer_internal.h"

class RandomUniformIntGraphInferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RandomUniformIntGraphInferTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RandomUniformIntGraphInferTest TearDown" << std::endl; }
};

// y dtype 取 min 输入 dtype（int64）
TEST_F(RandomUniformIntGraphInferTest, random_uniform_int_inferdatatype_int64)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("RandomUniformInt").OpName("RandomUniformInt");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::random_uniform_int_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT64);
}

// y dtype 取 min 输入 dtype（int32）
TEST_F(RandomUniformIntGraphInferTest, random_uniform_int_inferdatatype_int32)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("RandomUniformInt").OpName("RandomUniformInt");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::random_uniform_int_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_INT32);
}

// min dtype 取不到（DT_UNDEFINED）：属构图异常，推导失败
TEST_F(RandomUniformIntGraphInferTest, random_uniform_int_inferdatatype_min_undefined)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("RandomUniformInt").OpName("RandomUniformInt");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::random_uniform_int_graph_infer_internal::InferDataType(context), ge::GRAPH_FAILED);
}
