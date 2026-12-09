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
 * \file test_dsa_random_uniform_graph_infer_pass.cpp
 * \brief DSARandomUniform 算子 InferDataType UT：输出 dtype 取输入 low 的 dtype。
 */
#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/dsa_random_uniform_graph_infer_internal.h"

class DSARandomUniformGraphInferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DSARandomUniformGraphInferTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DSARandomUniformGraphInferTest TearDown" << std::endl; }
};

// 输出 dtype 取输入 low(2) 的 dtype（float），high(3) 设为不同 dtype（bfloat16）以捕获下标错误
TEST_F(DSARandomUniformGraphInferTest, dsa_random_uniform_inferdatatype_float)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSARandomUniform").OpName("DSARandomUniform");
    builder.IONum(4, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_random_uniform_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// 输出 dtype 取输入 low(2) 的 dtype（bfloat16），high(3) 设为不同 dtype（float）以捕获下标错误
TEST_F(DSARandomUniformGraphInferTest, dsa_random_uniform_inferdatatype_bfloat16)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSARandomUniform").OpName("DSARandomUniform");
    builder.IONum(4, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_random_uniform_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

// low dtype 取不到（DT_UNDEFINED）：回退 proto 输出集合内的 DT_FLOAT
TEST_F(DSARandomUniformGraphInferTest, dsa_random_uniform_inferdatatype_low_undefined)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSARandomUniform").OpName("DSARandomUniform");
    builder.IONum(4, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_UNDEFINED, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_random_uniform_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}
