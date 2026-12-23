/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class PadV3GradReplicationInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "PadV3GradReplicationInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "PadV3GradReplicationInfershapeTest TearDown" << std::endl; }
};

// 统一构造：x {2,3,8,6}，paddings 形状 {8}；paddingsValues 为 nullptr 表示 paddings 非 const（无 host 数据）
static gert::InfershapeContextPara BuildCase(ge::DataType paddingsDtype, void* paddingsValues)
{
    return gert::InfershapeContextPara(
        "PadV3GradReplication",
        {
            {{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8}, {8}}, paddingsDtype, ge::FORMAT_ND, paddingsValues != nullptr, paddingsValues},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });
}

// paddings 每维一对（前导维为 0）：输出 = x - pad_front - pad_back = {2, 3, 8-1-2, 6-1-2}
TEST_F(PadV3GradReplicationInfershapeTest, const_paddings_int32)
{
    std::vector<int32_t> paddings = {0, 0, 0, 0, 1, 2, 1, 2};
    auto para = BuildCase(ge::DT_INT32, paddings.data());

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 5, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(PadV3GradReplicationInfershapeTest, const_paddings_int64)
{
    std::vector<int64_t> paddings = {0, 0, 0, 0, 1, 2, 1, 2};
    auto para = BuildCase(ge::DT_INT64, paddings.data());

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3, 5, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// paddings 非 const（无 host 数据，GetData() 为空）：读取失败时输出各维降级为未知维度（-1）且推理成功，
// 该路径即动态图下值依赖输入无 host 数据时走到的路径
TEST_F(PadV3GradReplicationInfershapeTest, paddings_without_host_data_fallback)
{
    auto para = BuildCase(ge::DT_INT64, nullptr);

    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1, -1, -1}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(PadV3GradReplicationInfershapeTest, negative_output_dim_fails)
{
    // 最后一维：6 - 5 - 5 = -4，输出形状不能包含负值
    std::vector<int32_t> paddings = {0, 0, 0, 0, 0, 0, 5, 5};
    auto para = BuildCase(ge::DT_INT32, paddings.data());

    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(PadV3GradReplicationInfershapeTest, paddings_element_count_mismatch_fails)
{
    // paddings 元素数必须为 x 维数的两倍（8），此处为 6
    std::vector<int32_t> paddings = {0, 0, 0, 0, 1, 2};
    gert::InfershapeContextPara para("PadV3GradReplication",
                                     {
                                         {{{2, 3, 8, 6}, {2, 3, 8, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{6}, {6}}, ge::DT_INT32, ge::FORMAT_ND, true, paddings.data()},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });

    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(PadV3GradReplicationInfershapeTest, unknown_rank_input)
{
    std::vector<int32_t> paddings = {0, 0};
    gert::InfershapeContextPara para("PadV3GradReplication",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, paddings.data()},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
