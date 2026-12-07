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
 * \file test_chunk_cat_infershape.cpp
 * \brief
 */

#include <iostream>
#include <vector>

#include <gtest/gtest.h>

#include "base/registry/op_impl_space_registry_v2.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"
#include "op_infer_datatype_context_builder.h"

class ChunkCatInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ChunkCatInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ChunkCatInfershapeTest TearDown" << std::endl; }
};

TEST_F(ChunkCatInfershapeTest, chunk_cat_infer_shape_fp16)
{
    gert::InfershapeContextPara infershapeContextPara("ChunkCat",
                                                      {
                                                          {{{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{4, 12}, {4, 12}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                          {"num_chunks", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                                      },
                                                      {3}, {1});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {4, 36},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ChunkCatInfershapeTest, chunk_cat_infer_shape_fp16_1)
{
    gert::InfershapeContextPara infershapeContextPara("ChunkCat",
                                                      {
                                                          {{{5, 2}, {5, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{5, 3}, {5, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                          {"num_chunks", Ops::Math::AnyValue::CreateFrom<int64_t>(5)},
                                                      },
                                                      {2}, {1});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {5, 5},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ChunkCatInfershapeTest, chunk_cat_infer_shape_invalid_num_chunks)
{
    gert::InfershapeContextPara infershapeContextPara("ChunkCat",
                                                      {
                                                          {{{5, 3}, {5, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                          {"num_chunks", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                      },
                                                      {1}, {1});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(ChunkCatInfershapeTest, chunk_cat_infer_dtype)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* impl = registry->GetOpImpl("ChunkCat");
    ASSERT_NE(impl, nullptr);
    ASSERT_NE(impl->infer_datatype, nullptr);

    const struct {
        ge::DataType input;
        ge::DataType requestedOutput;
        ge::DataType expectedOutput;
        ge::graphStatus expectedStatus;
    } cases[] = {
        {ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::DT_FLOAT16, ge::GRAPH_SUCCESS},
        {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT, ge::GRAPH_SUCCESS},
        {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_UNDEFINED, ge::GRAPH_FAILED},
    };

    for (const auto& test : cases) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("ChunkCat").OpName("ChunkCat");
        builder.IOInstanceNum({2}, {1});
        builder.InputTensorDesc(0, test.input, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(1, test.input, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.AppendAttr(int64_t{0}).AppendAttr(int64_t{2});

        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);
        auto* outputDesc = const_cast<gert::CompileTimeTensorDesc*>(context->GetOutputDesc(0));
        ASSERT_NE(outputDesc, nullptr);
        outputDesc->SetDataType(test.requestedOutput);
        EXPECT_EQ(impl->infer_datatype(context), test.expectedStatus);
        if (test.expectedStatus == ge::GRAPH_SUCCESS) {
            EXPECT_EQ(context->GetOutputDataType(0), test.expectedOutput);
        }
    }
}
