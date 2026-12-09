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
 * \file test_stateless_bernoulli_v2_graph_infer_pass.cpp
 * \brief StatelessBernoulliV2 融合前源算子 InferDataType UT：y.dtype 取 dtype 属性（缺省/DT_UNDEFINED
 *        时按融合规则解析为 DT_FLOAT）。
 *        shape 用例见 tests/ut/op_host/test_stateless_bernoulli_v2_infershape.cpp。
 */
#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/stateless_bernoulli_v2_graph_infer_internal.h"

class StatelessBernoulliV2GraphInferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessBernoulliV2GraphInferTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessBernoulliV2GraphInferTest TearDown" << std::endl; }
};

// dtype 属性缺省：按融合规则解析为 DT_FLOAT（x 为 float16 亦不回退，区分回退语义）
TEST_F(StatelessBernoulliV2GraphInferTest, stateless_bernoulli_v2_inferdatatype_default_float)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("StatelessBernoulliV2").OpName("StatelessBernoulliV2");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::stateless_bernoulli_v2_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// dtype 属性为 DT_UNDEFINED：同样按融合规则解析为 DT_FLOAT
TEST_F(StatelessBernoulliV2GraphInferTest, stateless_bernoulli_v2_inferdatatype_undefined_float)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("StatelessBernoulliV2").OpName("StatelessBernoulliV2");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(static_cast<int64_t>(ge::DT_UNDEFINED));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::stateless_bernoulli_v2_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// dtype 属性为 float16：输出 dtype 为 float16
TEST_F(StatelessBernoulliV2GraphInferTest, stateless_bernoulli_v2_inferdatatype_float16)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("StatelessBernoulliV2").OpName("StatelessBernoulliV2");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(static_cast<int64_t>(ge::DT_FLOAT16));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::stateless_bernoulli_v2_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT16);
}
