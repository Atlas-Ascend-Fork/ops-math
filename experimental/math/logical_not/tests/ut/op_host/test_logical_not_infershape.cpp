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

// LogicalNot 为逐元素算子，InferShape 直接透传输入形状：out.shape == self.shape。
class LogicalNotInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LogicalNotInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "LogicalNotInfershape TearDown" << std::endl; }
};

TEST_F(LogicalNotInfershape, logical_not_infershape_same_shape)
{
    gert::InfershapeContextPara infershapeContextPara("LogicalNot",
                                                      {
                                                          {{{2, 3, 4}, {2, 3, 4}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(LogicalNotInfershape, logical_not_infershape_rank2)
{
    gert::InfershapeContextPara infershapeContextPara("LogicalNot",
                                                      {
                                                          {{{4, 5}, {4, 5}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(LogicalNotInfershape, logical_not_infershape_dynamic_shape)
{
    gert::InfershapeContextPara infershapeContextPara("LogicalNot",
                                                      {
                                                          {{{3, -1, 4}, {3, -1, 4}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, -1, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
