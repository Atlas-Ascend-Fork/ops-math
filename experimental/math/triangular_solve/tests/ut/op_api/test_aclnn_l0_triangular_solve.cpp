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
#include <memory>
#include <vector>

#include "opdev/make_op_executor.h"
#include "opdev/shape_utils.h"
#include "../../../op_api/triangular_solve.h"

constexpr int64_t DATA_SIZE = 64;

class TriangularSolveTest : public ::testing::Test {
public:
    aclTensor* CreateContiguousAclTensor(const std::vector<int64_t>& viewShape, aclDataType dtype)
    {
        std::vector<int64_t> stride(viewShape.size(), 1);
        for (int64_t i = static_cast<int64_t>(viewShape.size()) - 2; i >= 0; i--) {
            stride[i] = stride[i + 1] * viewShape[i + 1];
        }
        auto* tensor = aclCreateTensor(viewShape.data(), viewShape.size(), dtype, stride.data(), 0, ACL_FORMAT_ND,
                                       viewShape.data(), viewShape.size(), data_);
        if (tensor != nullptr) {
            tensors_.push_back(tensor);
        }
        return tensor;
    }

    void SetUp() override
    {
        aclOpExecutor* rawExecutor = nullptr;
        auto uniqueExecutor = CREATE_EXECUTOR();
        ASSERT_NE(uniqueExecutor.get(), nullptr);
        uniqueExecutor.ReleaseTo(&rawExecutor);
        l0Executor_.reset(rawExecutor);
    }

    void TearDown() override
    {
        l0Executor_.reset();
        for (auto* tensor : tensors_) {
            aclDestroyTensor(tensor);
        }
        tensors_.clear();
    }

    std::unique_ptr<aclOpExecutor> l0Executor_;
    std::vector<aclTensor*> tensors_;
    int64_t data_[DATA_SIZE] = {0};
};

TEST_F(TriangularSolveTest, RectangularContiguousStrides)
{
    auto* tensor = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT);
    ASSERT_NE(tensor, nullptr);
    ASSERT_EQ(tensor->GetViewStrides().size(), 3U);
    EXPECT_EQ(tensor->GetViewStrides()[0], 12);
    EXPECT_EQ(tensor->GetViewStrides()[1], 4);
    EXPECT_EQ(tensor->GetViewStrides()[2], 1);
}

TEST_F(TriangularSolveTest, TriangularSolve_float_upper_false)
{
    auto self = CreateContiguousAclTensor({3, 4}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({3, 4}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = false;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_float_upper_true)
{
    auto self = CreateContiguousAclTensor({3, 4}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({3, 4}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_transpose_true)
{
    auto self = CreateContiguousAclTensor({3, 4}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({3, 4}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = true;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_double)
{
    auto self = CreateContiguousAclTensor({3, 4}, ACL_DOUBLE);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_DOUBLE);
    auto xOut = CreateContiguousAclTensor({3, 4}, ACL_DOUBLE);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_complex64)
{
    auto self = CreateContiguousAclTensor({3, 4}, ACL_COMPLEX64);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_COMPLEX64);
    auto xOut = CreateContiguousAclTensor({3, 4}, ACL_COMPLEX64);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_complex128)
{
    auto self = CreateContiguousAclTensor({3, 4}, ACL_COMPLEX128);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_COMPLEX128);
    auto xOut = CreateContiguousAclTensor({3, 4}, ACL_COMPLEX128);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_batch)
{
    auto self = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({2, 3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({2, 3, 4}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({2, 3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_4d_batch)
{
    auto self = CreateContiguousAclTensor({1, 1, 3, 4}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({1, 1, 3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({1, 1, 3, 4}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({1, 1, 3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_single_col)
{
    auto self = CreateContiguousAclTensor({3, 1}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({3, 1}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({3, 1});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}

TEST_F(TriangularSolveTest, TriangularSolve_empty_batch)
{
    auto self = CreateContiguousAclTensor({0, 3, 4}, ACL_FLOAT);
    auto aTensor = CreateContiguousAclTensor({0, 3, 3}, ACL_FLOAT);
    auto xOut = CreateContiguousAclTensor({0, 3, 4}, ACL_FLOAT);
    ASSERT_NE(self, nullptr);
    ASSERT_NE(aTensor, nullptr);
    ASSERT_NE(xOut, nullptr);
    bool upper = true;
    bool transpose = false;
    auto result = l0op::TriangularSolve(self, aTensor, upper, transpose, xOut, l0Executor_.get());
    ASSERT_NE(result, nullptr);

    op::ShapeVector expectShape({0, 3, 4});
    EXPECT_EQ(op::ToShapeVector(result->GetViewShape()), expectShape);
}
