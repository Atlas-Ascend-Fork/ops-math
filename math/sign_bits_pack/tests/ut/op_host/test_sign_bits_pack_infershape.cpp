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
#include <map>
#include <string>
#include "base/err_mgr.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace ge;

class SignBitsPackTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SignBitsPackTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SignBitsPackTest TearDown" << std::endl; }
};

// 正常1D输入 N=16, size=1 → 输出 [1, 2]
TEST_F(SignBitsPackTest, sign_bits_pack_infershape_1d_test)
{
    gert::InfershapeContextPara infershapeContextPara("SignBitsPack",
                                                      {
                                                          {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 2},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 正常1D输入 N=64, size=8 → 输出 [8, 1]
TEST_F(SignBitsPackTest, sign_bits_pack_infershape_size8_test)
{
    gert::InfershapeContextPara infershapeContextPara("SignBitsPack",
                                                      {
                                                          {{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {8, 1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 空Tensor N=0, size=1 → 输出 [1, 0]
TEST_F(SignBitsPackTest, sign_bits_pack_infershape_empty_test)
{
    gert::InfershapeContextPara infershapeContextPara("SignBitsPack",
                                                      {
                                                          {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 0},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 非8倍数 N=17, size=1 → packed=3, 输出 [1, 3]
TEST_F(SignBitsPackTest, sign_bits_pack_infershape_non8_test)
{
    gert::InfershapeContextPara infershapeContextPara("SignBitsPack",
                                                      {
                                                          {{{17}, {17}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {1, 3},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_scalar_test)
{
    gert::InfershapeContextPara infershapeContextPara("SignBitsPack",
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)},
                                                      });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_unknown_rank_zero_size_test)
{
    gert::InfershapeContextPara infershapeContextPara("SignBitsPack",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {"size", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                      });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_rejects_illegal_negative_dim)
{
    gert::InfershapeContextPara context("SignBitsPack", {{{{-4}, {-4}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}});
    ExecuteTestCase(context, ge::GRAPH_FAILED, {});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_huge_dim_no_signed_overflow)
{
    constexpr int64_t kHuge = 9223372036854775801LL; // INT64_MAX - 6
    gert::InfershapeContextPara context("SignBitsPack", {{{{kHuge}, {kHuge}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{1, 1152921504606846976LL}});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_preserves_unknown_dim)
{
    gert::InfershapeContextPara context("SignBitsPack", {{{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, -1}});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_single_element)
{
    gert::InfershapeContextPara context("SignBitsPack", {{{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{1, 1}});
}

// 对齐 canndev 1.0/2.0 纯 shape 推导: InferShape 不再拦截整除(由 tiling 层兜底),
// ceil(17/8)=3, 3/2=1(截断除法)
TEST_F(SignBitsPackTest, sign_bits_pack_infershape_allows_indivisible_size)
{
    gert::InfershapeContextPara context("SignBitsPack", {{{{17}, {17}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, 1}});
}

// xshape=[-2](UNKNOWN_DIM_NUM) 与 -1 同按 unknown 推导, 输出 [size, UNKNOWN_DIM]
TEST_F(SignBitsPackTest, sign_bits_pack_infershape_preserves_unknown_rank)
{
    gert::InfershapeContextPara context("SignBitsPack", {{{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, -1}});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_int64_max_no_signed_overflow)
{
    constexpr int64_t kMax = 9223372036854775807LL;
    gert::InfershapeContextPara context("SignBitsPack", {{{{kMax}, {kMax}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{1, 1152921504606846976LL}});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_int64_max_rejects_zero_size)
{
    constexpr int64_t kMax = 9223372036854775807LL;
    gert::InfershapeContextPara context("SignBitsPack", {{{{kMax}, {kMax}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        {{"size", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}});
    ExecuteTestCase(context, ge::GRAPH_FAILED, {});
}

TEST_F(SignBitsPackTest, sign_bits_pack_infershape_missing_size_test)
{
    gert::InfershapeContextPara context("SignBitsPack", {{{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                        std::vector<gert::InfershapeContextPara::OpAttr>{});
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ExecuteTestCase(context, ge::GRAPH_FAILED, {});
    const auto reports = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    ASSERT_NE(reports[0].error_id.get(), nullptr);
    EXPECT_EQ(std::string(reports[0].error_id.get()), "EZ0026");
    ASSERT_EQ(reports[0].args_key.size(), 4U);
    ASSERT_EQ(reports[0].args_value.size(), 4U);
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < reports[0].args_key.size(); ++i) {
        ASSERT_NE(reports[0].args_key[i].get(), nullptr);
        ASSERT_NE(reports[0].args_value[i].get(), nullptr);
        args.emplace(reports[0].args_key[i].get(), reports[0].args_value[i].get());
    }
    EXPECT_EQ(args["param_name"], "size");
    EXPECT_EQ(args["incorrect_value"], "missing");
    EXPECT_EQ(args["reason"], "required attribute size must be provided");
}
