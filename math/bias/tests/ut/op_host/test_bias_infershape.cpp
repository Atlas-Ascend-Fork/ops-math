/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class BiasInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BiasInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BiasInfershape TearDown" << std::endl; }
};

TEST_F(BiasInfershape, infer_shape_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, infer_shape_bf16_non_last_broadcast)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{3, 1}, {3, 1}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, infer_shape_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara("Bias",
                                                      {
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                          {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// ---- Host 推理阶段应拒绝的 shape / 属性异常 ----

TEST_F(BiasInfershape, reject_axis_out_of_range_positive)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 1, 1, 2}, {2, 1, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(99)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_axis_out_of_range_negative)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(-9)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_num_axes_less_than_minus_one)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-2)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_axis_plus_num_axes_exceeds_rank)
{
    // axis = -1 归一化为 2，2 + 3 > rank(x) = 3
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(3)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_bias_rank_mismatch_with_num_axes_minus_one)
{
    // num_axes = -1 时要求 rank(bias) = rank(x) - axis = 4，实际为 2
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{1, 1, 1, 1, 8}, {1, 1, 1, 1, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5, 5}, {5, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_bias_dim_neither_one_nor_equal_to_x)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{5, 4}, {5, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_num_axes_zero_requires_single_element_bias)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, reject_bias_not_broadcastable_without_blob)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(false))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// ---- 合法输入须继续通过 ----

TEST_F(BiasInfershape, accept_axis_zero_full_shape_bias)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{1, 5}, {1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 5}, {1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, accept_bias_without_blob)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(false))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, accept_scalar_bias_with_num_axes_zero)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, accept_dynamic_x_dim)
{
    // x 含 -1 动态维度：输出原样透传，-1 维不做逐维比对
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{-1, 3, 4}, {-1, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, 3, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, accept_dynamic_bias_dim)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, reject_rank_exceeds_max_dim_num)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(BiasInfershape, accept_rank_equals_max_dim_num)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 1, 1, 1, 1, 1, 1, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, accept_scalar_x)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, reject_axis_plus_bias_rank_exceeds_rank_without_blob)
{
    // bias_from_blob = false 时 num_axes 不参与计算，拒绝原因是 axis + rank(bias) = 1 + 2 > rank(x) = 2
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 4}, {2, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(false))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(BiasInfershape, accept_unknown_rank_x_with_default_axis)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, accept_unknown_rank_bias)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BiasInfershape, reject_invalid_axis_when_bias_rank_unknown)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(5)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(true))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

TEST_F(BiasInfershape, accept_num_axes_ignored_without_blob)
{
    gert::InfershapeContextPara infershapeContextPara(
        "Bias",
        {
            {{{6, 2, 5}, {6, 2, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
         gert::InfershapeContextPara::OpAttr("num_axes", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("bias_from_blob", Ops::Math::AnyValue::CreateFrom<bool>(false))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{6, 2, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
