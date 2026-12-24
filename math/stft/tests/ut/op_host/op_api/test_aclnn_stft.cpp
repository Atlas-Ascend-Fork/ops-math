/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_aclnn_stft.cpp
 * \brief
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "../../../../op_host/op_api/acl_stft.h"

#include "op_api_ut_common/inner/types.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

namespace {
constexpr int64_t BATCH_SIZE = 16;
constexpr int64_t SMALL_BATCH_SIZE = 2;
constexpr int64_t INPUT_FRAMES = 25000L;
constexpr int64_t SMALL_INPUT_FRAMES = 1000L;
constexpr int64_t SHORT_INPUT_FRAMES = 25L;
constexpr int64_t N_FFT = 400L;
constexpr int64_t N_FFT_VARIANT = 500L;
constexpr int64_t LARGE_N_FFT = 20000L;
constexpr int64_t EXCESSIVE_N_FFT = 40000L;
constexpr int64_t HOP_LENGTH = 160L;
constexpr int64_t ALT_HOP_LENGTH = 100L;
constexpr int64_t WIN_LENGTH = 400L;
constexpr int64_t MISMATCH_WIN_LENGTH = 300L;
constexpr int64_t SHORT_WIN_LENGTH = 100L;
constexpr int64_t COMPLEX_DIM = 2L;
constexpr int64_t SPECTRUM_HALF_DIVISOR = 2L;
constexpr int64_t INVALID_SHAPE_DIM = 2L;
constexpr int PLAN_CACHE_ITERATIONS = 5;
} // namespace

class l2_stft_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "stft_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "stft_test TearDown" << endl; }
};

TEST_F(l2_stft_test, ascend910B2_case_aicpu)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_DOUBLE, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_stft_test, ascend910B2_case_aiccore)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_normallize_case_aiccore)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT_VARIANT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_complex_case_aiccore)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_COMPLEX64, ACL_FORMAT_ND);
    int64_t nFft = N_FFT_VARIANT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc({BATCH_SIZE, nFft, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
                                    ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend310P_normallize_case_aiccore)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT_VARIANT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_case_self_nullptr)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_DOUBLE, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(static_cast<aclTensor*>(nullptr), static_cast<aclTensor*>(nullptr), outTensorDesc, nFft,
                              hopLength, winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_stft_test, ascend910B2_case_out_nullptr)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_DOUBLE, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), static_cast<aclTensor*>(nullptr), nFft,
                              hopLength, winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_dtype)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_INT32, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_format)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_DOUBLE, ACL_FORMAT_HWCN);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_DOUBLE, ACL_FORMAT_HWCN);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_out_less_shape)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, SHORT_INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc({BATCH_SIZE}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_out_more_shape)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, SHORT_INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {SMALL_BATCH_SIZE, INVALID_SHAPE_DIM, INVALID_SHAPE_DIM, INVALID_SHAPE_DIM, INVALID_SHAPE_DIM}, ACL_FLOAT,
        ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, ascend910B2_case_plan_cache)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    for (int i = 0; i < PLAN_CACHE_ITERATIONS; i++) {
        auto ut = OP_API_UT(aclStft,
                            INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                                  winLength, normalized, onesided, returnComplex),
                            OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(aclRet, ACL_SUCCESS);

        // SAMPLE: precision simulate
        // ut.TestPrecision();
    }
}

TEST_F(l2_stft_test, ascend910B3_case_plan_cache)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    for (int i = 0; i < PLAN_CACHE_ITERATIONS; i++) {
        auto ut = OP_API_UT(aclStft,
                            INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                                  winLength, normalized, onesided, returnComplex),
                            OUTPUT());

        // SAMPLE: only test GetWorkspaceSize
        uint64_t workspaceSize = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
        EXPECT_EQ(aclRet, ACL_SUCCESS);

        // SAMPLE: precision simulate
        // ut.TestPrecision();
    }
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_nfft)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = 0;
    int64_t hopLength = ALT_HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / HOP_LENGTH + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_hop_length)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = 0L;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / HOP_LENGTH + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_win_length)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = 0L;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - WIN_LENGTH) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_win_length_with_window)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    auto winTensorDesc = TensorDesc({SHORT_WIN_LENGTH}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = MISMATCH_WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, winTensorDesc, outTensorDesc, nFft, hopLength, winLength, normalized,
                              onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);

    // SAMPLE: precision simulate
    // ut.TestPrecision();
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_input_length)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    auto winTensorDesc = TensorDesc({SHORT_WIN_LENGTH}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = EXCESSIVE_N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = MISMATCH_WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, winTensorDesc, outTensorDesc, nFft, hopLength, winLength, normalized,
                              onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, ascend910B2_case_invalid_onesided)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto winTensorDesc = TensorDesc({SHORT_WIN_LENGTH}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = LARGE_N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = MISMATCH_WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, winTensorDesc, outTensorDesc, nFft, hopLength, winLength, normalized,
                              onesided, returnComplex),
                        OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, complex_input_onesided_rejected)
{
    auto selfTensorDesc = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_COMPLEX64, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc({BATCH_SIZE, nFft + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM},
                                    ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_stft_test, empty_self_tensor_success)
{
    auto selfTensorDesc = TensorDesc({0, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM}, ACL_FLOAT,
        ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}

TEST_F(l2_stft_test, return_complex_with_batch_success)
{
    auto selfTensorDesc = TensorDesc({SMALL_BATCH_SIZE, SMALL_INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = true;
    bool returnComplex = true;
    auto outTensorDesc = TensorDesc(
        {SMALL_BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (SMALL_INPUT_FRAMES - winLength) / hopLength + 1},
        ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_stft_test, double_input_return_complex_success)
{
    auto selfTensorDesc = TensorDesc({SMALL_BATCH_SIZE, SMALL_INPUT_FRAMES}, ACL_DOUBLE, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = true;
    auto outTensorDesc = TensorDesc({SMALL_BATCH_SIZE, nFft, (SMALL_INPUT_FRAMES - winLength) / hopLength + 1},
                                    ACL_COMPLEX128, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_stft_test, complex64_input_twosided_complex_success)
{
    auto selfTensorDesc = TensorDesc({SMALL_BATCH_SIZE, SMALL_INPUT_FRAMES}, ACL_COMPLEX64, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = true;
    auto outTensorDesc = TensorDesc({SMALL_BATCH_SIZE, nFft, (SMALL_INPUT_FRAMES - winLength) / hopLength + 1},
                                    ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_stft_test, complex128_input_twosided_real_success)
{
    auto selfTensorDesc = TensorDesc({SMALL_BATCH_SIZE, SMALL_INPUT_FRAMES}, ACL_COMPLEX128, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    bool normalized = false;
    bool onesided = false;
    bool returnComplex = false;
    auto outTensorDesc = TensorDesc(
        {SMALL_BATCH_SIZE, nFft, (SMALL_INPUT_FRAMES - winLength) / hopLength + 1, COMPLEX_DIM}, ACL_DOUBLE,
        ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft,
                        INPUT(selfTensorDesc, static_cast<aclTensor*>(nullptr), outTensorDesc, nFft, hopLength,
                              winLength, normalized, onesided, returnComplex),
                        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_stft_test, unsupported_platform_910_rejected)
{
    auto originalSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    auto self = TensorDesc({BATCH_SIZE, INPUT_FRAMES}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    auto out = TensorDesc(
        {BATCH_SIZE, nFft / SPECTRUM_HALF_DIVISOR + 1, (INPUT_FRAMES - nFft) / hopLength + 1, COMPLEX_DIM}, ACL_FLOAT,
        ACL_FORMAT_ND);
    auto ut = OP_API_UT(
        aclStft, INPUT(self, static_cast<aclTensor*>(nullptr), out, nFft, hopLength, winLength, false, true, false),
        OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    op::SetPlatformSocVersion(originalSoc);
}

TEST_F(l2_stft_test, complex_window_and_onesided_false_success)
{
    auto self = TensorDesc({SMALL_BATCH_SIZE, SMALL_INPUT_FRAMES}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto window = TensorDesc({WIN_LENGTH}, ACL_COMPLEX64, ACL_FORMAT_ND);
    int64_t nFft = N_FFT;
    int64_t hopLength = HOP_LENGTH;
    int64_t winLength = WIN_LENGTH;
    auto out = TensorDesc({SMALL_BATCH_SIZE, nFft, (SMALL_INPUT_FRAMES - winLength) / hopLength + 1}, ACL_COMPLEX64,
                          ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclStft, INPUT(self, window, out, nFft, hopLength, winLength, false, false, true), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_stft_test, launch_null_executor) { EXPECT_NE(aclStft(nullptr, 0, nullptr, nullptr), ACL_SUCCESS); }
