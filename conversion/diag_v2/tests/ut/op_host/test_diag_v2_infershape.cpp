/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include "infershape_context_faker.h"
#include "base/registry/op_impl_space_registry_v2.h"

class DiagV2 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DiagV2 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DiagV2 TearDown" << std::endl; }
};

static std::vector<int64_t> ToVector(const gert::Shape& shape)
{
    size_t shapeSize = shape.GetDimNum();
    std::vector<int64_t> shapeVec(shapeSize, 0);
    for (size_t i = 0; i < shapeSize; i++) {
        shapeVec[i] = shape.GetDim(i);
    }
    return shapeVec;
}

static void ExeTestCase(std::vector<std::vector<int64_t> > expectResults,
                        const std::vector<gert::StorageShape>& inputShapes, // 存储所有输入StorageShape参数
                        const std::vector<ge::DataType>& dtypes,            // 存储所有DataType参数
                        gert::StorageShape& outStorageShape, ge::graphStatus testCaseResult = ge::GRAPH_SUCCESS,
                        int64_t diagonal = 0)
{
    // 从vector中取出对应参数（保持原顺序）
    const auto& x1StorageShape = inputShapes[0];

    ge::DataType input1Dtype = dtypes[0];
    ge::DataType outputDtype = dtypes[0];

    /* make infershape context */
    std::vector<gert::Tensor*> inputTensors = {(gert::Tensor*)&x1StorageShape};
    std::vector<gert::StorageShape*> outputShapes = {&outStorageShape};
    auto contextHolder = gert::InferShapeContextFaker()
                             .SetOpType("DiagV2")
                             .NodeIoNum(1, 1)
                             .NodeInputTd(0, input1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .NodeOutputTd(0, outputDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                             .Attr("diagonal", diagonal)
                             .InputTensors(inputTensors)
                             .OutputShapes(outputShapes)
                             .Build();

    /* get infershape func */
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    auto inferShapeFunc = spaceRegistry->GetOpImpl("DiagV2")->infer_shape;
    ASSERT_NE(inferShapeFunc, nullptr);

    /* do infershape */
    EXPECT_EQ(inferShapeFunc(contextHolder.GetContext()), testCaseResult);
    for (size_t i = 0; i < expectResults.size(); i++) {
        EXPECT_EQ(ToVector(*contextHolder.GetContext()->GetOutputShape(i)), expectResults[i]);
    }
}

TEST_F(DiagV2, DiagV2_infershape_case_0)
{
    // 用vector存储同类型参数（顺序与原参数列表一致）
    std::vector<gert::StorageShape> inputShapes = {{{8, 8}, {8, 8}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT16, // input1Dtype
                                        ge::DT_FLOAT16};

    std::vector<int64_t> expectResult = {8};
    gert::StorageShape outStorageShape = {};

    // 简化后的函数调用
    ExeTestCase({expectResult}, inputShapes, dtypes, outStorageShape, ge::GRAPH_SUCCESS);
}

// 1D 输入 + 正向 diagonal：输出边长 = numel + diagonal
TEST_F(DiagV2, DiagV2_infershape_case_1d_positive_diagonal)
{
    std::vector<gert::StorageShape> inputShapes = {{{5}, {5}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    std::vector<int64_t> expectResult = {7, 7};
    gert::StorageShape outStorageShape = {};

    ExeTestCase({expectResult}, inputShapes, dtypes, outStorageShape, ge::GRAPH_SUCCESS, 2);
}

// 1D 输入 + 负向 diagonal：输出边长 = numel + |diagonal|（下三角填充）
TEST_F(DiagV2, DiagV2_infershape_case_1d_negative_diagonal)
{
    std::vector<gert::StorageShape> inputShapes = {{{5}, {5}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    std::vector<int64_t> expectResult = {7, 7};
    gert::StorageShape outStorageShape = {};

    ExeTestCase({expectResult}, inputShapes, dtypes, outStorageShape, ge::GRAPH_SUCCESS, -2);
}

// 1D 输入 + diagonal 取 INT64_MAX：旧实现 numel + |diagonal| 有符号溢出回绕为负维（UB），须拒绝
TEST_F(DiagV2, DiagV2_infershape_case_1d_int64_max_rejected)
{
    std::vector<gert::StorageShape> inputShapes = {{{8}, {8}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    gert::StorageShape outStorageShape = {};

    ExeTestCase({}, inputShapes, dtypes, outStorageShape, ge::GRAPH_FAILED, std::numeric_limits<int64_t>::max());
}

// 1D 输入 + diagonal 取 INT64_MIN：|diagonal| 无法用 int64 正值表示（UB 端点），须拒绝
TEST_F(DiagV2, DiagV2_infershape_case_1d_int64_min_rejected)
{
    std::vector<gert::StorageShape> inputShapes = {{{8}, {8}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    gert::StorageShape outStorageShape = {};

    ExeTestCase({}, inputShapes, dtypes, outStorageShape, ge::GRAPH_FAILED, std::numeric_limits<int64_t>::min());
}

// 1D 输入 + diagonal 巨值（求和未溢出 int64 但超上界 3037000499）：须拒绝无法分配的巨维
TEST_F(DiagV2, DiagV2_infershape_case_1d_giant_width_rejected)
{
    std::vector<gert::StorageShape> inputShapes = {{{8}, {8}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    gert::StorageShape outStorageShape = {};

    ExeTestCase({}, inputShapes, dtypes, outStorageShape, ge::GRAPH_FAILED, 1099511627776LL);
}

// 1D 输入维度为负（GetShapeSize 溢出/异常返回负值的载体）：total_element_num < 0 须拒绝
TEST_F(DiagV2, DiagV2_infershape_case_1d_negative_numel_rejected)
{
    std::vector<gert::StorageShape> inputShapes = {{{-3}, {-3}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    gert::StorageShape outStorageShape = {};

    ExeTestCase({}, inputShapes, dtypes, outStorageShape, ge::GRAPH_FAILED, 0);
}

// 2D 输入 + diagonal 正向越界（diagonal > n）：对齐 arch22/arch35 tiling 域校验，须拒绝
TEST_F(DiagV2, DiagV2_infershape_case_2d_positive_out_of_range_rejected)
{
    std::vector<gert::StorageShape> inputShapes = {{{3, 3}, {3, 3}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    gert::StorageShape outStorageShape = {};

    ExeTestCase({}, inputShapes, dtypes, outStorageShape, ge::GRAPH_FAILED, 5);
}

// 2D 输入 + diagonal 负向越界（-diagonal > m）：须拒绝
TEST_F(DiagV2, DiagV2_infershape_case_2d_negative_out_of_range_rejected)
{
    std::vector<gert::StorageShape> inputShapes = {{{3, 3}, {3, 3}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    gert::StorageShape outStorageShape = {};

    ExeTestCase({}, inputShapes, dtypes, outStorageShape, ge::GRAPH_FAILED, -5);
}

// 2D 输入 + diagonal 恰在正边界（diagonal == n）：保留空输出语义（与 tiling 一致）
TEST_F(DiagV2, DiagV2_infershape_case_2d_positive_boundary_empty_output)
{
    std::vector<gert::StorageShape> inputShapes = {{{3, 4}, {3, 4}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    std::vector<int64_t> expectResult = {0};
    gert::StorageShape outStorageShape = {};

    ExeTestCase({expectResult}, inputShapes, dtypes, outStorageShape, ge::GRAPH_SUCCESS, 4);
}

// 2D 输入 + diagonal 恰在负边界（-diagonal == m）：保留空输出语义（与 tiling 一致）
TEST_F(DiagV2, DiagV2_infershape_case_2d_negative_boundary_empty_output)
{
    std::vector<gert::StorageShape> inputShapes = {{{4, 3}, {4, 3}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    std::vector<int64_t> expectResult = {0};
    gert::StorageShape outStorageShape = {};

    ExeTestCase({expectResult}, inputShapes, dtypes, outStorageShape, ge::GRAPH_SUCCESS, -4);
}

// 2D 输入 + 域内正向 diagonal：输出长度 = min(m, n - diagonal)
TEST_F(DiagV2, DiagV2_infershape_case_2d_in_domain_positive)
{
    std::vector<gert::StorageShape> inputShapes = {{{3, 4}, {3, 4}}};
    std::vector<ge::DataType> dtypes = {ge::DT_FLOAT, ge::DT_FLOAT};

    std::vector<int64_t> expectResult = {3};
    gert::StorageShape outStorageShape = {};

    ExeTestCase({expectResult}, inputShapes, dtypes, outStorageShape, ge::GRAPH_SUCCESS, 1);
}
