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
 * \file test_random_standard_normal_graph_infer_pass.cpp
 * \brief RandomStandardNormal 融合前源算子 InferDataType UT：y.dtype 取 dtype 属性（REQUIRED，支持
 *        float16/float/double/bfloat16）。
 *        shape 用例见 tests/ut/op_host/test_random_standard_normal_infershape.cpp。
 */
#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/random_standard_normal_graph_infer_internal.h"

class RandomStandardNormalGraphInferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RandomStandardNormalGraphInferTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RandomStandardNormalGraphInferTest TearDown" << std::endl; }
};

// dtype 属性为 float：输出 dtype 为 float（属性序：dtype(0)、seed(1)、seed2(2)）
TEST_F(RandomStandardNormalGraphInferTest, random_standard_normal_inferdatatype_float)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("RandomStandardNormal").OpName("RandomStandardNormal");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(static_cast<int64_t>(ge::DT_FLOAT));
    builder.AppendAttr(static_cast<int64_t>(0));
    builder.AppendAttr(static_cast<int64_t>(0));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::random_standard_normal_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_FLOAT);
}

// dtype 属性为 bfloat16：输出 dtype 为 bfloat16（融合链路 RandomStandardNormalFusionPass/V2 均支持）
TEST_F(RandomStandardNormalGraphInferTest, random_standard_normal_inferdatatype_bfloat16)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("RandomStandardNormal").OpName("RandomStandardNormal");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(static_cast<int64_t>(ge::DT_BF16));
    builder.AppendAttr(static_cast<int64_t>(0));
    builder.AppendAttr(static_cast<int64_t>(0));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::random_standard_normal_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_BF16);
}

// dtype 属性缺失（REQUIRED_ATTR）：推导失败
TEST_F(RandomStandardNormalGraphInferTest, random_standard_normal_inferdatatype_attr_missing)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("RandomStandardNormal").OpName("RandomStandardNormal");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::random_standard_normal_graph_infer_internal::InferDataType(context), ge::GRAPH_FAILED);
}
