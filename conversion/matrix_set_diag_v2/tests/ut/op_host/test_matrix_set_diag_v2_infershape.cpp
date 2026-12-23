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

class MatrixSetDiagV2InfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MatrixSetDiagV2InfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MatrixSetDiagV2InfershapeTest TearDown" << std::endl; }
};

// 统一构造：input {3,3}；diagonal 形状与 k 的形状、dtype、取值由调用方指定；
// kValues 为 nullptr 表示 k 非 const（无 host 数据）
static gert::InfershapeContextPara BuildCase(const gert::StorageShape& diagonalShape, const gert::StorageShape& kShape,
                                             ge::DataType kDtype, void* kValues)
{
    return gert::InfershapeContextPara("MatrixSetDiagV2",
                                       {
                                           {{{3, 3}, {3, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {diagonalShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {kShape, kDtype, ge::FORMAT_ND, kValues != nullptr, kValues},
                                       },
                                       {
                                           {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                       });
}

// k = [0]：主对角线，diagonal 长度 = min(3, 3) = 3，输出形状与 input 相同
TEST_F(MatrixSetDiagV2InfershapeTest, const_k_int32_single)
{
    std::vector<int32_t> kValues = {0};
    auto para = BuildCase({{3}, {3}}, {{1}, {1}}, ge::DT_INT32, kValues.data());

    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// k = [-1, 1]：三条对角线，diagonal 形状为 [对角线条数, 对角线长度]
TEST_F(MatrixSetDiagV2InfershapeTest, const_k_int32_pair)
{
    std::vector<int32_t> kValues = {-1, 1};
    auto para = BuildCase({{3, 3}, {3, 3}}, {{2}, {2}}, ge::DT_INT32, kValues.data());

    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// k[1] = 3 不小于最后一轴长度 3：k 取值校验拒绝
TEST_F(MatrixSetDiagV2InfershapeTest, const_k_upper_out_of_range_fails)
{
    std::vector<int32_t> kValues = {3};
    auto para = BuildCase({{3}, {3}}, {{1}, {1}}, ge::DT_INT32, kValues.data());

    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

// k 为 const 但读取失败时，本算子的 k 取值校验无法进行，推理直接失败。
// 当前 UT 框架无法构造"有 device 地址但无 host 数据"的输入，这里以不支持的 dtype 触发同一条读取失败路径
TEST_F(MatrixSetDiagV2InfershapeTest, const_k_unsupported_dtype_fails)
{
    std::vector<float> kValues = {0.0f};
    auto para = BuildCase({{3}, {3}}, {{1}, {1}}, ge::DT_FLOAT, kValues.data());

    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(MatrixSetDiagV2InfershapeTest, nonconst_k_relaxed_check_success)
{
    // k 非 const（编译期无 host 数据）：跳过依赖 k 取值的校验，仅做形状维度校验，推理成功
    auto para = BuildCase({{3}, {3}}, {{1}, {1}}, ge::DT_INT32, nullptr);

    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(MatrixSetDiagV2InfershapeTest, unknown_rank_input)
{
    std::vector<int32_t> kValues = {0};
    gert::InfershapeContextPara para("MatrixSetDiagV2",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                         {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, kValues.data()},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                     });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
