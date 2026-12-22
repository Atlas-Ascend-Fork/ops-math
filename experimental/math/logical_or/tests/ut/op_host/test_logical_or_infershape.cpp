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
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class LogicalOrInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LogicalOrInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "LogicalOrInfershape TearDown" << std::endl; }
};

TEST_F(LogicalOrInfershape, logical_or_infershape_same_shape)
{
    gert::InfershapeContextPara infershapeContextPara("LogicalOr",
                                                      {
                                                          {{{2, 3, 4}, {2, 3, 4}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                          {{{2, 3, 4}, {2, 3, 4}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(LogicalOrInfershape, logical_or_infershape_rank2)
{
    gert::InfershapeContextPara infershapeContextPara("LogicalOr",
                                                      {
                                                          {{{4, 5}, {4, 5}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                          {{{4, 5}, {4, 5}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(LogicalOrInfershape, logical_or_infershape_dynamic_shape)
{
    gert::InfershapeContextPara infershapeContextPara("LogicalOr",
                                                      {
                                                          {{{3, -1, 4}, {3, -1, 4}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                          {{{3, -1, 4}, {3, -1, 4}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, -1, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(LogicalOrInfershape, logical_or_broadcast_both_inputs)
{
    gert::InfershapeContextPara para(
        "LogicalOr", {{{{2, 1}, {2, 1}}, ge::DT_BOOL, ge::FORMAT_ND}, {{{1, 3}, {1, 3}}, ge::DT_BOOL, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND}});
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 3}});
}

TEST_F(LogicalOrInfershape, logical_or_broadcast_different_ranks)
{
    gert::InfershapeContextPara para(
        "LogicalOr", {{{{3}, {3}}, ge::DT_BOOL, ge::FORMAT_ND}, {{{2, 1, 1}, {2, 1, 1}}, ge::DT_BOOL, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND}});
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{2, 1, 3}});
}

TEST_F(LogicalOrInfershape, logical_or_incompatible_shapes)
{
    gert::InfershapeContextPara para(
        "LogicalOr", {{{{2, 3}, {2, 3}}, ge::DT_BOOL, ge::FORMAT_ND}, {{{2, 4}, {2, 4}}, ge::DT_BOOL, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}
