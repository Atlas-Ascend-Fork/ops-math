/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jiamin <@zhou-jiamin-666>
 * - Su Tonghua <@sutonghua>
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class LinSpaceDInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "LinSpaceDInfershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "LinSpaceDInfershape TearDown" << std::endl; }
};

TEST_F(LinSpaceDInfershape, lin_space_d_infershape_normal)
{
    for (int64_t num : {0LL, 1LL, 5LL, 4294967295LL, 4294967296LL, 4294967297LL}) {
        SCOPED_TRACE(num);
        gert::InfershapeContextPara para("LinSpaceD",
                                         {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                          {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &num}},
                                         {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
        ExecuteTestCase(para, ge::GRAPH_SUCCESS, {{num}});
    }
}

// 测试错误情况：num为非int64类型（如float），形状推理失败
TEST_F(LinSpaceDInfershape, lin_space_d_infershape_invalid_num_type)
{
    gert::InfershapeContextPara infershapeContextPara("LinSpaceD",
                                                      {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                       {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                       // num为float类型（无效）
                                                       {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                                      {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    // 预期推理失败
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(LinSpaceDInfershape, lin_space_d_infershape_negative_num)
{
    int64_t num = -1;
    gert::InfershapeContextPara para("LinSpaceD",
                                     {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                      {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &num}},
                                     {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}
