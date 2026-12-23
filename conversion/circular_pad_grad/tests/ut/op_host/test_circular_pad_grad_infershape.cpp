/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR
 * PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class CircularPadGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CircularPadGradInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CircularPadGradInfershape TearDown" << std::endl; }
};

// 基线：4D 输入 + 8 元素 paddings（每维一对，前导维为 0），末 2 维反推
TEST_F(CircularPadGradInfershape, circular_pad_grad_infershape_const_paddings_2d)
{
    std::vector<int64_t> paddings = {0, 0, 0, 0, 1, 2, 1, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "CircularPadGrad",
        {{{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, paddings.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 5, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 基线：5D 输入 + 10 元素 paddings，末 3 维反推
TEST_F(CircularPadGradInfershape, circular_pad_grad_infershape_const_paddings_3d)
{
    std::vector<int64_t> paddings = {0, 0, 0, 0, 1, 1, 1, 2, 1, 2};
    gert::InfershapeContextPara infershapeContextPara(
        "CircularPadGrad",
        {{{{2, 3, 4, 8, 6}, {2, 3, 4, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{10}, {10}}, ge::DT_INT64, ge::FORMAT_ND, true, paddings.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 2, 5, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 负 padding 表示裁剪（与正向一致）：反推得到的输出维放大
TEST_F(CircularPadGradInfershape, circular_pad_grad_infershape_negative_paddings)
{
    std::vector<int64_t> paddings = {0, 0, 0, 0, 0, 0, -1, -1};
    gert::InfershapeContextPara infershapeContextPara(
        "CircularPadGrad",
        {{{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, paddings.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 8, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 两侧均为 INT64_MIN：x - INT64_MIN - INT64_MIN 两次回绕后恰等于 x，不得据此推出 y == x
TEST_F(CircularPadGradInfershape, circular_pad_grad_infershape_paddings_int64_min_both_sides)
{
    std::vector<int64_t> paddings = {0, 0, 0, 0, 0, 0, INT64_MIN, INT64_MIN};
    gert::InfershapeContextPara infershapeContextPara(
        "CircularPadGrad",
        {{{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, paddings.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// 单侧 INT64_MIN：x - INT64_MIN 自身即溢出
TEST_F(CircularPadGradInfershape, circular_pad_grad_infershape_paddings_int64_min_single_side)
{
    std::vector<int64_t> paddings = {0, 0, 0, 0, 0, 0, INT64_MIN, 0};
    gert::InfershapeContextPara infershapeContextPara(
        "CircularPadGrad",
        {{{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, paddings.data()}},
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, expectOutputShape);
}

// paddings 非 const（无 host 数据，GetData() 为空）：读取失败时输出各维降级为未知维度（-1）且推理成功，
// 该路径即动态图下值依赖输入无 host 数据时走到的路径
TEST_F(CircularPadGradInfershape, circular_pad_grad_infershape_paddings_without_host_data_fallback)
{
    gert::InfershapeContextPara infershapeContextPara(
        "CircularPadGrad",
        {{{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND}, {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND}},
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1, -1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
