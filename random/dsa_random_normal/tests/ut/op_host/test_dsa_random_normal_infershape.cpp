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
 * \file test_dsa_random_normal_infershape.cpp
 * \brief DSARandomNormal 算子 infershape UT（InferDataType 用例见 tests/ut/op_graph/）：
 *        常量 count 输出一维 {count}、非常量 count 输出未知维、多元素 count 报错。
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class DSARandomNormalInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DSARandomNormalInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DSARandomNormalInfershapeTest TearDown" << std::endl; }
};

// count=20 常量输入：输出一维 {20}
TEST_F(DSARandomNormalInfershapeTest, dsa_random_normal_infershape_case_1)
{
    int64_t countValue[] = {20};
    gert::InfershapeContextPara infershapeContextPara(
        "DSARandomNormal",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{20}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count=2 常量输入：输出一维 {2}
TEST_F(DSARandomNormalInfershapeTest, dsa_random_normal_infershape_case_2)
{
    int64_t countValue[] = {2};
    gert::InfershapeContextPara infershapeContextPara(
        "DSARandomNormal",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count 非常量输入：输出一维未知维
TEST_F(DSARandomNormalInfershapeTest, dsa_random_normal_infershape_count_not_const)
{
    gert::InfershapeContextPara infershapeContextPara(
        "DSARandomNormal",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox"))},
        {}, {}, {0});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count 常量含 2 个元素：推导失败
TEST_F(DSARandomNormalInfershapeTest, dsa_random_normal_infershape_count_invalid_size)
{
    int64_t countValue[] = {2, 3};
    gert::InfershapeContextPara infershapeContextPara(
        "DSARandomNormal",
        {{gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// count 非常量且含 2 个元素：元素个数校验前置，推导失败（不再被非常量早退绕过）
TEST_F(DSARandomNormalInfershapeTest, dsa_random_normal_infershape_count_not_const_multi_elements)
{
    gert::InfershapeContextPara infershapeContextPara(
        "DSARandomNormal",
        {{gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// count 为负值：元素个数语义非法，推导失败（与 DSAGenBitMask 保持一致）
TEST_F(DSARandomNormalInfershapeTest, dsa_random_normal_infershape_count_negative)
{
    int64_t countValue[] = {-8};
    gert::InfershapeContextPara infershapeContextPara(
        "DSARandomNormal",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}
