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
 * \file test_dsa_gen_bit_mask_infershape.cpp
 * \brief DSAGenBitMask 算子 infershape UT（InferDataType 用例见 tests/ut/op_graph/）：
 *        uint8 打包输出 ceil(count/8)、uint1 按位输出 count、非常量 count 输出未知维、多元素 count 报错。
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class DSAGenBitMaskInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DSAGenBitMaskInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DSAGenBitMaskInfershapeTest TearDown" << std::endl; }
};

// count=16，output_dtype="uint8"（缺省默认）：输出 ceil(16/8)=2 个 8bit 打包随机数
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_uint8)
{
    int64_t countValue[] = {16};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count=17 非对齐，output_dtype="uint8"：输出 ceil(17/8)=3
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_uint8_not_aligned)
{
    int64_t countValue[] = {17};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count=16，output_dtype="uint1"：按位输出，shape 与 count 一致
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_uint1)
{
    int64_t countValue[] = {16};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT1, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint1"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{16}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count 非常量输入：输出一维未知维
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_count_not_const)
{
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))},
        {}, {}, {0});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// count 常量含 2 个元素：推导失败
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_count_invalid_size)
{
    int64_t countValue[] = {2, 3};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// count dtype 为 int32：proto 仅支持 int64，推导失败
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_count_int32)
{
    int32_t countValue[] = {16};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// count 非常量且含 2 个元素：元素个数校验前置，推导失败（不再被非常量早退绕过）
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_count_not_const_multi_elements)
{
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// count 为负值：元素个数语义非法，推导失败
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_count_negative)
{
    int64_t countValue[] = {-8};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// count 为 INT64_MAX：防溢出向上取整，输出 {INT64_MAX/8 + 1}
TEST_F(DSAGenBitMaskInfershapeTest, dsa_gen_bit_mask_infershape_count_int64_max)
{
    int64_t countValue[] = {9223372036854775807LL};
    gert::InfershapeContextPara infershapeContextPara(
        "DSAGenBitMask",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, countValue},
         {gert::StorageShape{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("random_algorithm",
                                             Ops::Math::AnyValue::CreateFrom<std::string>("Philox")),
         gert::InfershapeContextPara::OpAttr("output_dtype", Ops::Math::AnyValue::CreateFrom<std::string>("uint8"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1152921504606846976LL}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
