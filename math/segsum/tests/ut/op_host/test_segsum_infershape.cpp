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
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

class SegsumInferShapeTest : public testing::Test {};

TEST_F(SegsumInferShapeTest, UnknownRank)
{
    // -2 动态 rank 透传
    gert::InfershapeContextPara contextPara("Segsum",
                                            {
                                                {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{-2}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SegsumInferShapeTest, StaticRankAppendsLastDim)
{
    // rank 任意（>=1）：输出 rank = 输入 rank + 1，末维与输入末维一致
    gert::InfershapeContextPara contextPara("Segsum",
                                            {
                                                {{{2, 4, 2228}, {2, 4, 2228}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{2, 4, 2228, 2228}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SegsumInferShapeTest, DynamicDimPassThrough)
{
    // -1 动态维透传（前 N-1 维与输入一致，末维与输入末维一致）
    gert::InfershapeContextPara contextPara("Segsum",
                                            {
                                                {{{2, -1, 16}, {2, -1, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{2, -1, 16, 16}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SegsumInferShapeTest, RankZeroRejected)
{
    // rank==0（标量）拒绝
    gert::InfershapeContextPara contextPara("Segsum",
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    ExecuteTestCase(contextPara, ge::GRAPH_FAILED, {});
}

TEST_F(SegsumInferShapeTest, RankOneToRankTwo)
{
    // rank==1 时 cumsum 输出 rank==2，两维与输入一致
    gert::InfershapeContextPara contextPara("Segsum",
                                            {
                                                {{{7}, {7}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{7, 7}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}
