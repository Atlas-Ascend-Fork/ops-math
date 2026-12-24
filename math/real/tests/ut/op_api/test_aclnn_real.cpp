/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_real.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

namespace {
constexpr int64_t REAL_TEST_MATRIX_ROWS = 2;
constexpr int64_t REAL_TEST_MATRIX_COLS = 3;
constexpr int64_t REAL_TEST_SQUARE_SIDE = 16;
} // namespace

class l2_real_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_real_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_real_test TearDown" << std::endl; }
};

// complex64输入, float输出
TEST_F(l2_real_test, real_complex64_to_float)
{
    auto self = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// float输入, float输出
TEST_F(l2_real_test, real_float_to_float)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// float16输入, float16输出
TEST_F(l2_real_test, real_float16_to_float16)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 不同shape
TEST_F(l2_real_test, real_different_shape)
{
    auto self = TensorDesc({3, 4, 5}, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 1维tensor
TEST_F(l2_real_test, real_1d)
{
    auto self = TensorDesc({5}, ACL_COMPLEX64, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空指针校验: self为空
TEST_F(l2_real_test, real_self_nullptr)
{
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnReal, INPUT((aclTensor*)nullptr), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 空指针校验: out为空
TEST_F(l2_real_test, real_out_nullptr)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT((aclTensor*)nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// 不支持的数据类型
TEST_F(l2_real_test, real_unsupported_dtype)
{
    auto self = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// self和out shape不匹配
TEST_F(l2_real_test, real_shape_mismatch)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({3, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 非连续tensor
TEST_F(l2_real_test, real_non_contiguous)
{
    auto self = TensorDesc({5, 4}, ACL_COMPLEX64, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-2, 2);
    auto out = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空tensor
TEST_F(l2_real_test, real_empty_tensor)
{
    auto self = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 超过8维
TEST_F(l2_real_test, real_big_dim)
{
    auto self = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto out = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_real_test, complex_half_transpose)
{
    auto self = TensorDesc({4, 3}, ACL_COMPLEX32, ACL_FORMAT_ND, {1, 4}, 0, {3, 4});
    auto out = TensorDesc({4, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t bytes = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_SUCCESS);
}

TEST_F(l2_real_test, complex_half_slice_offset)
{
    auto self = TensorDesc({2, 2}, ACL_COMPLEX32, ACL_FORMAT_ND, {4, 2}, 1, {3, 4});
    auto out = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t bytes = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_SUCCESS);
}

TEST_F(l2_real_test, complex_half_broadcast)
{
    auto self = TensorDesc({2, 2}, ACL_COMPLEX32, ACL_FORMAT_ND, {0, 1}, 4, {3, 4});
    auto out = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t bytes = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_SUCCESS);
}

TEST_F(l2_real_test, ascend950_private_format_rejected)
{
    auto originalSoc = GetCurrentPlatformInfo().GetSocVersion();
    SetPlatformSocVersion(SocVersion::ASCEND950);
    {
        auto self = TensorDesc({REAL_TEST_SQUARE_SIDE, REAL_TEST_SQUARE_SIDE}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
        auto out = TensorDesc({REAL_TEST_SQUARE_SIDE, REAL_TEST_SQUARE_SIDE}, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
        uint64_t bytes = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_ERR_PARAM_INVALID);
    }
    {
        auto self = TensorDesc({REAL_TEST_SQUARE_SIDE, REAL_TEST_SQUARE_SIDE}, ACL_FLOAT, ACL_FORMAT_ND);
        auto out = TensorDesc({REAL_TEST_SQUARE_SIDE, REAL_TEST_SQUARE_SIDE}, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ);
        auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
        uint64_t bytes = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_ERR_PARAM_INVALID);
    }
    SetPlatformSocVersion(originalSoc);
}

TEST_F(l2_real_test, ascend950_float_and_complex64_success)
{
    auto originalSoc = GetCurrentPlatformInfo().GetSocVersion();
    SetPlatformSocVersion(SocVersion::ASCEND950);
    {
        auto self = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_FLOAT, ACL_FORMAT_ND);
        auto out = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
        uint64_t bytes = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_SUCCESS);
    }
    {
        auto self = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_COMPLEX64, ACL_FORMAT_ND);
        auto out = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
        uint64_t bytes = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_SUCCESS);
    }
    SetPlatformSocVersion(originalSoc);
}

TEST_F(l2_real_test, ascend910_legacy_aicpu_path_success)
{
    auto originalSoc = GetCurrentPlatformInfo().GetSocVersion();
    SetPlatformSocVersion(SocVersion::ASCEND910);
    auto self = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto out = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t bytes = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_SUCCESS);
    SetPlatformSocVersion(originalSoc);
}

TEST_F(l2_real_test, real_output_dtype_mismatch_rejected)
{
    auto self = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto out = TensorDesc({REAL_TEST_MATRIX_ROWS, REAL_TEST_MATRIX_COLS}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnReal, INPUT(self), OUTPUT(out));
    uint64_t bytes = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&bytes), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_real_test, real_launch_null_executor) { EXPECT_NE(aclnnReal(nullptr, 0, nullptr, nullptr), ACL_SUCCESS); }
