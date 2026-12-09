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
 * \file test_random_uniform_int_infershape.cpp
 * \brief RandomUniformInt 融合前源算子 UT：y.shape 取 shape 张量内容（min/max 不参与推导，取值校验
 *        延迟到运行时 aclnn，对齐融合 pass 与 RandomUniformIntV2 实际推导）。
 *        InferDataType 用例见 tests/ut/op_graph/test_random_uniform_int_graph_infer_pass.cpp。
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class RandomUniformIntInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RandomUniformIntInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RandomUniformIntInfershapeTest TearDown" << std::endl; }
};

// shape 常量 {3}，min/max 常量标量（int64）：输出 y shape 为 {3}
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_const)
{
    int64_t shapeValue[] = {3};
    int64_t minValue[] = {0};
    int64_t maxValue[] = {10};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, minValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// shape 常量 {3}，min/max 为 int32 常量标量：输出 y shape 为 {3}
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_int32)
{
    int64_t shapeValue[] = {3};
    int32_t minValue[] = {0};
    int32_t maxValue[] = {10};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT32, ge::FORMAT_ND, true, minValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT32, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// min >= max：不参与 shape 推导（取值校验延迟到运行时 aclnn），输出 y shape 仍为 {3}
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_min_ge_max)
{
    int64_t shapeValue[] = {3};
    int64_t minValue[] = {10};
    int64_t maxValue[] = {0};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, minValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// min 非标量：不参与 shape 推导，输出 y shape 仍为 {3}
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_min_not_scalar)
{
    int64_t shapeValue[] = {3};
    int64_t minValue[] = {0, 1};
    int64_t maxValue[] = {10};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue},
         {gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, minValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// min 非常量：不参与 shape 推导，输出 y shape 仍为 {3}
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_min_not_const)
{
    int64_t shapeValue[] = {3};
    int64_t maxValue[] = {10};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// shape 非常量：输出按 shape 张量的秩（1）置未知维
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_shape_not_const)
{
    int64_t minValue[] = {0};
    int64_t maxValue[] = {10};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, minValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// shape 张量长度未知（{-1}）：输出未知秩 {-2}，修复 rank 被错固定为一维的问题
TEST_F(RandomUniformIntInfershapeTest, random_uniform_int_infershape_shape_len_unknown)
{
    int64_t minValue[] = {0};
    int64_t maxValue[] = {10};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniformInt",
        {{gert::StorageShape{{-1}, {-1}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, minValue},
         {gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, maxValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
