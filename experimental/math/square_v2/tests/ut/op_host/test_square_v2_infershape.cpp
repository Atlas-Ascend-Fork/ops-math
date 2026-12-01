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

#include "experimental/math/ceil_v2/op_graph/ceil_v2_proto.h"
#include "experimental/math/square_v2/op_graph/square_v2_proto.h"
#include "experimental/math/trunc_v2/op_graph/trunc_v2_proto.h"
#include "math/div/op_graph/div_proto.h"

// All prototypes must remain available in the same translation unit.
static_assert(sizeof(ge::op::CeilV2) > 0);
static_assert(sizeof(ge::op::SquareV2) > 0);
static_assert(sizeof(ge::op::TruncV2) > 0);
static_assert(sizeof(ge::op::Div) > 0);

class SquareV2InferShapeTest : public testing::Test {};

TEST_F(SquareV2InferShapeTest, FloatStaticShape)
{
    gert::InfershapeContextPara contextPara("SquareV2",
                                            {
                                                {{{2, 3, 5}, {2, 3, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{2, 3, 5}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SquareV2InferShapeTest, Float16Vector)
{
    gert::InfershapeContextPara contextPara("SquareV2",
                                            {
                                                {{{7}, {7}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{7}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SquareV2InferShapeTest, Scalar)
{
    gert::InfershapeContextPara contextPara("SquareV2",
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SquareV2InferShapeTest, DynamicDimension)
{
    gert::InfershapeContextPara contextPara("SquareV2",
                                            {
                                                {{{-1, 4}, {-1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{-1, 4}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SquareV2InferShapeTest, UnknownRank)
{
    gert::InfershapeContextPara contextPara("SquareV2",
                                            {
                                                {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{-2}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}

TEST_F(SquareV2InferShapeTest, EmptyTensor)
{
    gert::InfershapeContextPara contextPara("SquareV2",
                                            {
                                                {{{0, 3, 4}, {0, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            },
                                            {
                                                {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            });
    std::vector<std::vector<int64_t>> expectedOutputShapes = {{0, 3, 4}};
    ExecuteTestCase(contextPara, ge::GRAPH_SUCCESS, expectedOutputShapes);
}
