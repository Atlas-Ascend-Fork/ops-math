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
#include <iostream>
#include <string>
#include <cstdint>
#include <map>
#include <vector>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include "op_infer_datatype_context_builder.h"
#include "base/err_mgr.h"
#include "base/registry/op_impl_space_registry_v2.h"

class TopKV2DInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TopKV2DInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TopKV2DInfershape TearDown" << std::endl; }
};

static gert::InfershapeContextPara MakeTopKV2DPara(int32_t* topCount, int64_t dim = -1,
                                                   const std::vector<size_t>& nullInputIndices = {})
{
    return gert::InfershapeContextPara("TopKV2D",
                                       {
                                           {{{4, 6}, {4, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, topCount != nullptr, topCount},
                                           {{{4, 6}, {4, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       },
                                       {
                                           {{{4, 6}, {4, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                           {{{4, 6}, {4, 6}}, ge::DT_INT32, ge::FORMAT_ND},
                                       },
                                       {
                                           {"sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)},
                                           {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(dim)},
                                           {"largest", Ops::Math::AnyValue::CreateFrom<bool>(true)},
                                       },
                                       {}, {}, nullInputIndices);
}

TEST_F(TopKV2DInfershape, ConstK)
{
    int32_t topCount = 3;
    auto para = MakeTopKV2DPara(&topCount);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{4, 3}, {4, 3}});
}

TEST_F(TopKV2DInfershape, ConstKAlongFirstAxis)
{
    int32_t topCount = 2;
    auto para = MakeTopKV2DPara(&topCount, 0);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 6}, {2, 6}});
}

TEST_F(TopKV2DInfershape, NegativeKFails)
{
    for (int32_t topCount : {-1, -2}) {
        auto para = MakeTopKV2DPara(&topCount);
        ExecuteTestCase(para, ge::GRAPH_FAILED, {});
    }
}

TEST_F(TopKV2DInfershape, ZeroK)
{
    int32_t topCount = 0;
    auto para = MakeTopKV2DPara(&topCount);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{4, 0}, {4, 0}});
}

TEST_F(TopKV2DInfershape, RuntimeKWithoutData)
{
    auto para = MakeTopKV2DPara(nullptr);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{4, -1}, {4, -1}});
}

TEST_F(TopKV2DInfershape, RuntimeKWithoutDataAlongFirstAxis)
{
    auto para = MakeTopKV2DPara(nullptr, 0);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1, 6}, {-1, 6}});
}

TEST_F(TopKV2DInfershape, ConstKAlongNegativeAxis)
{
    int32_t topCount = 2;
    auto para = MakeTopKV2DPara(&topCount, -2);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 6}, {2, 6}});
}

TEST_F(TopKV2DInfershape, RuntimeKWithoutDataAlongNegativeAxis)
{
    auto para = MakeTopKV2DPara(nullptr, -2);
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{-1, 6}, {-1, 6}});
}

TEST_F(TopKV2DInfershape, MissingKTensorFails)
{
    auto para = MakeTopKV2DPara(nullptr, -1, {1});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

TEST_F(TopKV2DInfershape, DimOutOfRangeFails)
{
    int32_t topCount = 2;
    for (int64_t dim : {2, -3}) {
        auto para = MakeTopKV2DPara(&topCount, dim);
        ExecuteTestCase(para, ge::GRAPH_FAILED, {});
    }
}

TEST_F(TopKV2DInfershape, DimOutOfRangeReportsOneFormalError)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
    int32_t topCount = 2;
    auto para = MakeTopKV2DPara(&topCount, -3);
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
    const auto messages = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(messages.size(), 1U);
    const auto& message = messages.front();
    ASSERT_NE(message.error_id, nullptr);
    EXPECT_EQ(std::string(message.error_id.get()), "EZ0026");
    ASSERT_EQ(message.args_key.size(), 4U);
    ASSERT_EQ(message.args_value.size(), 4U);
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < message.args_key.size(); ++i) {
        ASSERT_NE(message.args_key[i], nullptr);
        ASSERT_NE(message.args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(message.args_key[i].get(), message.args_value[i].get()).second);
    }
    EXPECT_EQ(actual.at("param_name"), "dim");
    EXPECT_EQ(actual.at("op_name"), "TopKV2D");
    EXPECT_EQ(actual.at("incorrect_value"), "-3");
    EXPECT_EQ(actual.at("reason"), "[-2, 2)");
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// ===== InferDataType：values 跟随输入 x，indices 固定 DT_INT32（与 V1 TopKInferCommon 对齐） =====

TEST_F(TopKV2DInfershape, inferdatatype_values_follow_x_indices_int32)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("TopKV2D");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    for (const ge::DataType xDtype : {ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_INT32}) {
        gert::OpInferDataTypeContextBuilder builder;
        builder.OpType("TopKV2D").OpName("TopKV2D");
        builder.IONum(3, 2);
        builder.InputTensorDesc(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.InputTensorDesc(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(1, ge::FORMAT_ND, ge::FORMAT_ND);
        auto holder = builder.Build();
        auto* context = holder.GetContext();
        ASSERT_NE(context, nullptr);

        EXPECT_EQ(opImpl->infer_datatype(context), ge::GRAPH_SUCCESS);
        EXPECT_EQ(context->GetOutputDataType(0), xDtype);
        EXPECT_EQ(context->GetOutputDataType(1), ge::DT_INT32);
    }
}

TEST_F(TopKV2DInfershape, inferdatatype_null_context_fail)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* opImpl = registry->GetOpImpl("TopKV2D");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->infer_datatype, nullptr);

    EXPECT_EQ(opImpl->infer_datatype(nullptr), ge::GRAPH_FAILED);
}

// ===== InferShape 回归：k 取常量输入值，dim 缺省为最后一维 =====

TEST_F(TopKV2DInfershape, infershape_const_k_last_dim)
{
    int32_t kValue = 2;
    gert::InfershapeContextPara infershapeContextPara("TopKV2D",
                                                      {
                                                          {{{4, 6}, {4, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &kValue},
                                                          {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{4, 2}, {4, 2}});
}
