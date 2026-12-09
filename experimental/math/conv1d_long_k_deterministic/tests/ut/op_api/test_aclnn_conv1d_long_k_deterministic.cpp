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

#include "../../../op_api/aclnn_conv1d_long_k_deterministic.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_conv1d_long_k_deterministic_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "conv1d_long_k_deterministic_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "conv1d_long_k_deterministic_test TearDown" << endl; }
};

// *** positive: x fp16, weight fp16, bias fp32 -> fp32 acc ***
TEST_F(l2_conv1d_long_k_deterministic_test, case_basic)
{
    auto x = TensorDesc({1024, 2048}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto w = TensorDesc({6144, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1); // taps=3
    auto b = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({1024, 64}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 1, true), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_conv1d_long_k_deterministic_test, case_single_tap)
{
    auto x = TensorDesc({512, 512}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto w = TensorDesc({512, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1); // taps=1
    auto b = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto acc = TensorDesc({512, 32}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.01, 0.01);

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 0, true), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// *** negative: wrong dtype ***
TEST_F(l2_conv1d_long_k_deterministic_test, case_x_wrong_dtype)
{
    auto x = TensorDesc({16, 128}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1); // must be fp16
    auto w = TensorDesc({384, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto acc = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 1, true), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_conv1d_long_k_deterministic_test, case_acc_wrong_dtype)
{
    auto x = TensorDesc({16, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto w = TensorDesc({384, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto acc = TensorDesc({16, 64}, ACL_FLOAT16, ACL_FORMAT_ND); // must be fp32

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 1, true), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: weight rows not a multiple of C_in ***
TEST_F(l2_conv1d_long_k_deterministic_test, case_weight_rows_not_multiple)
{
    auto x = TensorDesc({16, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto w = TensorDesc({300, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1); // 300 % 128 != 0
    auto b = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto acc = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 1, true), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: bias length mismatch ***
TEST_F(l2_conv1d_long_k_deterministic_test, case_bias_len_mismatch)
{
    auto x = TensorDesc({16, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto w = TensorDesc({384, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto b = TensorDesc({32}, ACL_FLOAT, ACL_FORMAT_ND); // should be 64
    auto acc = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 1, true), OUTPUT(acc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// *** negative: pad out of range (pad > taps) ***
TEST_F(l2_conv1d_long_k_deterministic_test, case_pad_out_of_range)
{
    auto x = TensorDesc({16, 128}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto w = TensorDesc({128, 64}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-1, 1); // taps=1
    auto b = TensorDesc({64}, ACL_FLOAT, ACL_FORMAT_ND);
    auto acc = TensorDesc({16, 64}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnConv1dLongKDeterministic, INPUT(x, w, b, 5, true), OUTPUT(acc)); // pad=5 > taps=1
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
