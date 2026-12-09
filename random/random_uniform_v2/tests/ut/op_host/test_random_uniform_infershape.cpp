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
 * \file test_random_uniform_infershape.cpp
 * \brief RandomUniform 融合前源算子 UT：y.shape 取 shape 张量内容（int32/int64/非常量兜底）。
 *        InferDataType 用例见 tests/ut/op_graph/test_random_uniform_graph_infer_pass.cpp。
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class RandomUniformInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RandomUniformInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RandomUniformInfershapeTest TearDown" << std::endl; }
};

// shape 常量（int64）{2,3}：输出 y shape 为 {2,3}
TEST_F(RandomUniformInfershapeTest, random_uniform_infershape_const_int64)
{
    int64_t shapeValue[] = {2, 3};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniform", {{gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// shape 常量（int32）{2,3}：输出 y shape 为 {2,3}
TEST_F(RandomUniformInfershapeTest, random_uniform_infershape_const_int32)
{
    int32_t shapeValue[] = {2, 3};
    gert::InfershapeContextPara infershapeContextPara(
        "RandomUniform", {{gert::StorageShape{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, shapeValue}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// shape 非常量：输出按 shape 张量的秩（2）置未知维
TEST_F(RandomUniformInfershapeTest, random_uniform_infershape_shape_not_const)
{
    gert::InfershapeContextPara infershapeContextPara("RandomUniform",
                                                      {{gert::StorageShape{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND}},
                                                      {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// shape 张量长度未知（{-1}）：输出未知秩 {-2}，修复 rank 被错固定为一维的问题
TEST_F(RandomUniformInfershapeTest, random_uniform_infershape_shape_len_unknown)
{
    gert::InfershapeContextPara infershapeContextPara("RandomUniform",
                                                      {{gert::StorageShape{{-1}, {-1}}, ge::DT_INT64, ge::FORMAT_ND}},
                                                      {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
