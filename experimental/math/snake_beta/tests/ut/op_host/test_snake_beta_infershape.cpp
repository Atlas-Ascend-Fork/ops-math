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
 * \file test_snake_beta_infershape.cpp
 * \brief infershape UT for SnakeBeta: y has the same [B, C, T] shape as x; dtype fp16.
 */

#include <iostream>
#include "gtest/gtest.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class SnakeBetaInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SnakeBetaInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "SnakeBetaInfershape TearDown" << std::endl; }
};

TEST_F(SnakeBetaInfershape, basic_test)
{
    gert::InfershapeContextPara para("SnakeBeta",
                                     {
                                         {{{2, 512, 4096}, {2, 512, 4096}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // x
                                         {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // alpha
                                         {{{512}, {512}}, ge::DT_FLOAT, ge::FORMAT_ND},                     // inv_beta
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // y
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 512, 4096}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SnakeBetaInfershape, non_aligned_t_test)
{
    gert::InfershapeContextPara para(
        "SnakeBeta",
        {
            {{{1, 128, 308}, {1, 128, 308}}, ge::DT_FLOAT16, ge::FORMAT_ND}, // T not multiple of 16
            {{{128}, {128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{128}, {128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 128, 308}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SnakeBetaInfershape, small_test)
{
    gert::InfershapeContextPara para("SnakeBeta",
                                     {
                                         {{{1, 8, 16}, {1, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 8, 16}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(SnakeBetaInfershape, empty_test)
{
    gert::InfershapeContextPara para("SnakeBeta",
                                     {
                                         {{{0, 64, 128}, {0, 64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{0, 64, 128}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
