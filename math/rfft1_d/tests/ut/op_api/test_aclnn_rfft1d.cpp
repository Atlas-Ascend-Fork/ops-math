/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <gtest/gtest.h>
#include "math/rfft1_d/op_host/op_api/acl_rfft1d.h"
#include "op_api_ut_common/inner/types.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

namespace {
constexpr int64_t RFFT1D_TEST_N_4 = 4;
constexpr int64_t RFFT1D_TEST_N_7 = 7;
constexpr int64_t RFFT1D_TEST_N_8 = 8;
constexpr int64_t RFFT1D_TEST_N_16 = 16;
constexpr int64_t RFFT1D_TEST_N_48 = 48;
constexpr int64_t RFFT1D_TEST_N_120 = 120;
constexpr int64_t RFFT1D_TEST_N_4111 = 4111;
constexpr int64_t RFFT1D_TEST_N_200000 = 200000;
constexpr int64_t RFFT1D_TEST_N_MAX_PLUS_ONE = 262145;
constexpr int64_t RFFT1D_TEST_COMPLEX_DIM = 2;
constexpr int64_t RFFT1D_TEST_BATCH_DIM = 2;
constexpr int64_t RFFT1D_TEST_SPECTRUM_HALF_DIVISOR = 2;
constexpr int64_t RFFT1D_TEST_FREQ_4 = RFFT1D_TEST_N_4 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_7 = RFFT1D_TEST_N_7 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_8 = RFFT1D_TEST_N_8 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_16 = RFFT1D_TEST_N_16 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_48 = RFFT1D_TEST_N_48 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_120 = RFFT1D_TEST_N_120 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_4111 = RFFT1D_TEST_N_4111 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_FREQ_200000 = RFFT1D_TEST_N_200000 / RFFT1D_TEST_SPECTRUM_HALF_DIVISOR + 1;
constexpr int64_t RFFT1D_TEST_NORM_NONE = 1;
constexpr int64_t RFFT1D_TEST_NORM_BACKWARD = 2;
constexpr int64_t RFFT1D_TEST_NORM_ORTHO = 3;
constexpr int64_t RFFT1D_TEST_INVALID_DIM = 5;
const std::vector<int64_t> RFFT1D_TEST_MAX_RANK_INPUT_SHAPE = {1, 2, 3, 4, 5, 6, 7, 8};
const std::vector<int64_t> RFFT1D_TEST_MAX_RANK_OUTPUT_SHAPE = {1, 2, 3, 4, 5, 6, 7, 5, 2};
} // namespace

class L2Rfft1dTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "rfft1d_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "rfft1d_test TearDown" << endl; }
};

static aclnnStatus RunRfft1D(const TensorDesc& self, int64_t n, int64_t dim, int64_t norm, const TensorDesc& out)
{
    auto ut = OP_API_UT(aclRfft1D, INPUT(self, n, dim, norm, out), OUTPUT());
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(L2Rfft1dTest, null_self_rejected)
{
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t n = RFFT1D_TEST_N_8;
    int64_t dim = -1;
    int64_t norm = 1;
    auto ut = OP_API_UT(aclRfft1D, INPUT(static_cast<aclTensor*>(nullptr), n, dim, norm, out), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(L2Rfft1dTest, null_out_rejected)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t n = RFFT1D_TEST_N_8;
    int64_t dim = -1;
    int64_t norm = 1;
    auto ut = OP_API_UT(aclRfft1D, INPUT(self, n, dim, norm, static_cast<aclTensor*>(nullptr)), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(L2Rfft1dTest, empty_tensor_success)
{
    auto self = TensorDesc({0, RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({0, RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, empty_tensor_non_nd_format_logged)
{
    auto self = TensorDesc({0, RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_NHWC);
    auto out = TensorDesc({0, RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, unsupported_dtype_rejected)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_DOUBLE, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, invalid_n_zero_rejected)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, 0, -1, 1, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, invalid_n_too_large_rejected)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_MAX_PLUS_ONE, -1, 1, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, invalid_norm_rejected)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 0, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, invalid_dim_rejected)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, RFFT1D_TEST_INVALID_DIM, RFFT1D_TEST_NORM_NONE, out),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, rank_exceeds_max_rejected)
{
    auto self = TensorDesc(RFFT1D_TEST_MAX_RANK_INPUT_SHAPE, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc(RFFT1D_TEST_MAX_RANK_OUTPUT_SHAPE, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, small_dft_n8_success)
{
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, dft_n16_norm2_success)
{
    auto self = TensorDesc({RFFT1D_TEST_N_16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_16, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_16, -1, RFFT1D_TEST_NORM_BACKWARD, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, bluestein_n7_norm3_success)
{
    auto self = TensorDesc({RFFT1D_TEST_N_7}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_7, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_7, -1, RFFT1D_TEST_NORM_ORTHO, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, dft_n48_success)
{
    auto self = TensorDesc({RFFT1D_TEST_N_48}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_48, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_48, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, dft_n120_norm3_success)
{
    auto self = TensorDesc({RFFT1D_TEST_N_120}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_120, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_120, -1, RFFT1D_TEST_NORM_ORTHO, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, n_minus_one_reaches_shape_check)
{
    auto self = TensorDesc({1, RFFT1D_TEST_N_16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, RFFT1D_TEST_FREQ_16, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, -1, -1, 1, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, two_dim_input_dim_neg_success)
{
    auto self = TensorDesc({RFFT1D_TEST_BATCH_DIM, RFFT1D_TEST_N_16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_BATCH_DIM, RFFT1D_TEST_FREQ_16, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT,
                          ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_16, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, pad_input_when_n_larger_than_last_dim)
{
    auto self = TensorDesc({1, RFFT1D_TEST_N_4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, slice_input_when_n_smaller_than_last_dim)
{
    auto self = TensorDesc({1, RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, RFFT1D_TEST_FREQ_4, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_4, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, two_dim_input_dim_zero)
{
    auto self = TensorDesc({RFFT1D_TEST_BATCH_DIM, RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_BATCH_DIM, RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT,
                          ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, 0, 1, out), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2Rfft1dTest, terminator_matrix_n4111)
{
    auto self = TensorDesc({RFFT1D_TEST_N_4111}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_4111, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_4111, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, unsupported_platform_910_rejected)
{
    auto originalSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    auto self = TensorDesc({RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACLNN_ERR_PARAM_INVALID);
    op::SetPlatformSocVersion(originalSoc);
}

TEST_F(L2Rfft1dTest, non_nd_input_format_logged)
{
    auto self = TensorDesc({1, RFFT1D_TEST_N_8}, ACL_FLOAT, ACL_FORMAT_NHWC);
    auto out = TensorDesc({1, RFFT1D_TEST_FREQ_8, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_8, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, terminator_matrix_n4111_norm2)
{
    auto self = TensorDesc({RFFT1D_TEST_N_4111}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_4111, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_4111, -1, RFFT1D_TEST_NORM_BACKWARD, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, terminator_matrix_n200000_bluestein_special)
{
    auto self = TensorDesc({RFFT1D_TEST_N_200000}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({RFFT1D_TEST_FREQ_200000, RFFT1D_TEST_COMPLEX_DIM}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ(RunRfft1D(self, RFFT1D_TEST_N_200000, -1, 1, out), ACL_SUCCESS);
}

TEST_F(L2Rfft1dTest, launch_null_executor) { EXPECT_NE(aclRfft1D(nullptr, 0, nullptr, nullptr), ACL_SUCCESS); }
