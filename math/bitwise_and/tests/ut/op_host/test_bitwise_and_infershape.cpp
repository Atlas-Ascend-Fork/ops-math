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

class BitwiseAndTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BitwiseAndTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BitwiseAndTest TearDown" << std::endl; }
};

TEST_F(BitwiseAndTest, bitwise_and_infer_shape_0)
{
    gert::StorageShape shape = {{2, 100}, {2, 100}};
    gert::StorageShape yShape = {{2, 100}, {2, 100}};
    gert::InfershapeContextPara::TensorDescription x1(shape, ge::DT_INT32, ge::FORMAT_ND);
    gert::InfershapeContextPara::TensorDescription x2(shape, ge::DT_INT32, ge::FORMAT_ND);
    gert::InfershapeContextPara::TensorDescription y(yShape, ge::DT_INT32, ge::FORMAT_ND);
    gert::InfershapeContextPara infershapeContextPara("BitwiseAnd", {x1, x2}, {y});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 100},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BitwiseAndTest, bitwise_and_infer_shape_broadcast)
{
    gert::StorageShape x1Shape = {{2, 100}, {2, 100}};
    gert::StorageShape x2Shape = {{100}, {100}};
    gert::StorageShape yShape = {{2, 100}, {2, 100}};
    gert::InfershapeContextPara::TensorDescription x1(x1Shape, ge::DT_INT32, ge::FORMAT_ND);
    gert::InfershapeContextPara::TensorDescription x2(x2Shape, ge::DT_INT32, ge::FORMAT_ND);
    gert::InfershapeContextPara::TensorDescription y(yShape, ge::DT_INT32, ge::FORMAT_ND);
    gert::InfershapeContextPara infershapeContextPara("BitwiseAnd", {x1, x2}, {y});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {2, 100},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 动态shape：x1/x2 维度未知（-1）→ 输出维度保持未知（-1）。
TEST_F(BitwiseAndTest, bitwise_and_infer_shape_dynamic)
{
    gert::InfershapeContextPara infershapeContextPara("BitwiseAnd",
                                                      {
                                                          {{{-1, -1}, {-1, -1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-1, -1}, {-1, -1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, -1},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 未知rank：x1/x2 rank未知（-2）→ 输出rank未知（-2）。
TEST_F(BitwiseAndTest, bitwise_and_infer_shape_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara("BitwiseAnd",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-2},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
