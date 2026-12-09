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
 * \file test_dsa_random_normal_graph_infer_pass.cpp
 * \brief DSARandomNormal 算子 InferDataType UT：输出 dtype 取输入 mean 的 dtype。
 */
#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/dsa_random_normal_graph_infer_internal.h"

class DSARandomNormalGraphInferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DSARandomNormalGraphInferTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DSARandomNormalGraphInferTest TearDown" << std::endl; }
};

// 输出 dtype 取输入 mean 的 dtype（float）
TEST_F(DSARandomNormalGraphInferTest, dsa_random_normal_inferdatatype_float)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSARandomNormal").OpName("DSARandomNormal");
    builder.IONum(4, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_random_normal_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// 输出 dtype 取输入 mean 的 dtype（bfloat16）
TEST_F(DSARandomNormalGraphInferTest, dsa_random_normal_inferdatatype_bfloat16)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSARandomNormal").OpName("DSARandomNormal");
    builder.IONum(4, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(3, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_random_normal_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

// mean dtype 取不到（DT_UNDEFINED）：回退 proto 输出集合内的 DT_FLOAT
TEST_F(DSARandomNormalGraphInferTest, dsa_random_normal_inferdatatype_mean_undefined)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSARandomNormal").OpName("DSARandomNormal");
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

    EXPECT_EQ(ops::dsa_random_normal_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}
