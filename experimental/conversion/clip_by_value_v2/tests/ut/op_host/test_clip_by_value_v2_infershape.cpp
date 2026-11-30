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

// ClipByValueV2(x, clip_value_min, clip_value_max)，InferShape 透传 x 的形状：out.shape == x.shape。
class ClipByValueV2Infershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ClipByValueV2Infershape SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ClipByValueV2Infershape TearDown" << std::endl; }
};

TEST_F(ClipByValueV2Infershape, clip_by_value_v2_infershape_same_shape)
{
    gert::InfershapeContextPara infershapeContextPara("ClipByValueV2",
                                                      {
                                                          {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ClipByValueV2Infershape, clip_by_value_v2_infershape_rank2)
{
    gert::InfershapeContextPara infershapeContextPara("ClipByValueV2",
                                                      {
                                                          {{{4, 5}, {4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{4, 5}, {4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                          {{{4, 5}, {4, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ClipByValueV2Infershape, clip_by_value_v2_infershape_dynamic_shape)
{
    gert::InfershapeContextPara infershapeContextPara("ClipByValueV2",
                                                      {
                                                          {{{3, -1, 4}, {3, -1, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, -1, 4}, {3, -1, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{3, -1, 4}, {3, -1, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, -1, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
