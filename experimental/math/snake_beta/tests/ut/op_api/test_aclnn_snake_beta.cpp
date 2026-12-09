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

#include "../../../op_api/aclnn_snake_beta.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_snake_beta_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "snake_beta_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "snake_beta_test TearDown" << endl; }
};

// *** positive: x fp16 [B,C,T], alpha/inv_beta fp32 [C] -> y fp16 [B,C,T] ***
TEST_F(l2_snake_beta_test, case_basic)
{
    auto x = TensorDesc({2, 512, 4096}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 2.0f);
    auto ib = TensorDesc({512}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 2.0f);
    auto y = TensorDesc({2, 512, 4096}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_snake_beta_test, case_non_aligned_t)
{
    auto x = TensorDesc({1, 128, 308}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 2.0f);
    auto ib = TensorDesc({128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(0.1f, 2.0f);
    auto y = TensorDesc({1, 128, 308}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// *** negative: null x must surface ACLNN_ERR_PARAM_NULLPTR (161001), not 161002 ***
TEST_F(l2_snake_beta_test, case_x_nullptr)
{
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT((aclTensor*)nullptr, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// *** negative: null output must surface ACLNN_ERR_PARAM_NULLPTR ***
TEST_F(l2_snake_beta_test, case_y_nullptr)
{
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT((aclTensor*)nullptr));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// *** negative: null coefficient tensors must surface ACLNN_ERR_PARAM_NULLPTR ***
TEST_F(l2_snake_beta_test, case_alpha_nullptr)
{
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, (aclTensor*)nullptr, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_snake_beta_test, case_inv_beta_nullptr)
{
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, (aclTensor*)nullptr), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// *** negative: x wrong dtype ***
TEST_F(l2_snake_beta_test, case_x_wrong_dtype)
{
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1); // must be fp16
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: alpha length mismatch ***
TEST_F(l2_snake_beta_test, case_alpha_len_mismatch)
{
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND); // should be 64
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: y shape mismatch ***
TEST_F(l2_snake_beta_test, case_y_shape_mismatch)
{
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 256}, ACL_FLOAT16, ACL_FORMAT_ND); // should be [1,64,128]

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** platform: DAV_2201 (ascend910b / ascend910_93) is the only registered arch ***
TEST_F(l2_snake_beta_test, case_arch_dav_2201_supported)
{
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// *** platform: an unregistered arch must be rejected with a clear PARAM_INVALID ***
TEST_F(l2_snake_beta_test, case_arch_unsupported_rejected)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto x = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto a = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ib = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto y = TensorDesc({1, 64, 128}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSnakeBeta, INPUT(x, a, ib), OUTPUT(y));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    op::SetPlatformNpuArch(NpuArch::DAV_2201); // restore for any later test
}
