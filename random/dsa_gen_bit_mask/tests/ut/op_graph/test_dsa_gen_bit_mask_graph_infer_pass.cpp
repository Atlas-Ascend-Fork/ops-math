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
 * \file test_dsa_gen_bit_mask_graph_infer_pass.cpp
 * \brief DSAGenBitMask 算子 InferDataType UT：输出 dtype 由 output_dtype 属性决定。
 */
#include <gtest/gtest.h>
#include <iostream>

#include "base/context_builder/op_infer_datatype_context_builder.h"
#include "../../../op_graph/dsa_gen_bit_mask_graph_infer_internal.h"

class DSAGenBitMaskGraphInferTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DSAGenBitMaskGraphInferTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DSAGenBitMaskGraphInferTest TearDown" << std::endl; }
};

// output_dtype="uint8"：输出 dtype 为 uint8
TEST_F(DSAGenBitMaskGraphInferTest, dsa_gen_bit_mask_inferdatatype_uint8)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSAGenBitMask").OpName("DSAGenBitMask");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    builder.AppendAttr(ge::AscendString("uint8"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_gen_bit_mask_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UINT8);
}

// output_dtype="uint1"：输出 dtype 为 uint1
TEST_F(DSAGenBitMaskGraphInferTest, dsa_gen_bit_mask_inferdatatype_uint1)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSAGenBitMask").OpName("DSAGenBitMask");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.AppendAttr(ge::AscendString("Philox"));
    builder.AppendAttr(ge::AscendString("uint1"));
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_gen_bit_mask_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UINT1);
}

// 不设置 output_dtype 属性：按 proto 缺省值 "uint8" 推导
TEST_F(DSAGenBitMaskGraphInferTest, dsa_gen_bit_mask_inferdatatype_default)
{
    gert::OpInferDataTypeContextBuilder builder;
    builder.OpType("DSAGenBitMask").OpName("DSAGenBitMask");
    builder.IONum(3, 1);
    builder.InputTensorDesc(0, ge::DT_INT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_UINT64, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
    auto contextHolder = builder.Build();
    auto* context = contextHolder.GetContext();
    ASSERT_NE(context, nullptr);

    EXPECT_EQ(ops::dsa_gen_bit_mask_graph_infer_internal::InferDataType(context), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetOutputDataType(0), ge::DT_UINT8);
}
