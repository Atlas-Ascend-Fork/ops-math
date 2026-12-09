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
 * \file test_conv1d_long_k_deterministic_infershape.cpp
 * \brief infershape UT for Conv1dLongKDeterministic: acc=[T, C_out], dtype always fp32.
 */

#include <iostream>
#include "gtest/gtest.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class Conv1dLongKDeterministicInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Conv1dLongKDeterministicInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "Conv1dLongKDeterministicInfershape TearDown" << std::endl; }
};

TEST_F(Conv1dLongKDeterministicInfershape, basic_test)
{
    gert::InfershapeContextPara para(
        "Conv1dLongKDeterministic",
        {
            {{{1024, 2048}, {1024, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // x
            {{{6144, 64}, {6144, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},     // weight = taps(3)*C_in
            {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},                   // bias
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, // acc
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1024, 64}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Conv1dLongKDeterministicInfershape, single_tap_test)
{
    gert::InfershapeContextPara para("Conv1dLongKDeterministic",
                                     {
                                         {{{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{512, 32}, {512, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{32}, {32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{512, 32}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Conv1dLongKDeterministicInfershape, small_shape_test)
{
    gert::InfershapeContextPara para("Conv1dLongKDeterministic",
                                     {
                                         {{{16, 128}, {16, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{640, 32}, {640, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{32}, {32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{16, 32}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(Conv1dLongKDeterministicInfershape, empty_t_test)
{
    gert::InfershapeContextPara para("Conv1dLongKDeterministic",
                                     {
                                         {{{0, 128}, {0, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{384, 64}, {384, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{0, 64}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
