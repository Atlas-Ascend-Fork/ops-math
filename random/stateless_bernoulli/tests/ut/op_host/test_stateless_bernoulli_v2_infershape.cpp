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
 * \file test_stateless_bernoulli_v2_infershape.cpp
 * \brief StatelessBernoulliV2 融合前源算子 UT：y.shape 与输入 x 一致（含未知维兜底）。
 *        InferDataType 用例见 tests/ut/op_graph/test_stateless_bernoulli_v2_graph_infer_pass.cpp。
 */
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class StatelessBernoulliV2InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessBernoulliV2InfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessBernoulliV2InfershapeTest TearDown" << std::endl; }
};

// x {4,5}：输出 y shape 与 x 一致
TEST_F(StatelessBernoulliV2InfershapeTest, stateless_bernoulli_v2_infershape_const)
{
    gert::InfershapeContextPara infershapeContextPara(
        "StatelessBernoulliV2",
        {{gert::StorageShape{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// x 含未知维 {4,-1}：按仓内 CommonInferShape 约定（任一维未知即按秩全置未知维，非逐维拷贝），输出 {-1,-1}
TEST_F(StatelessBernoulliV2InfershapeTest, stateless_bernoulli_v2_infershape_unknown_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "StatelessBernoulliV2",
        {{gert::StorageShape{{4, -1}, {4, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {gert::StorageShape{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{gert::StorageShape{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
