/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

#include "../../../../op_host/op_api/aclnn_exp_segsum_backward.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace op;
using namespace std;

namespace {
constexpr int64_t EXP_SEGSUM_GRAD_TEST_BATCH = 1;
constexpr int64_t EXP_SEGSUM_GRAD_TEST_HEAD = 2;
constexpr int64_t EXP_SEGSUM_GRAD_TEST_SEQ = 3;
constexpr int64_t EXP_SEGSUM_GRAD_TEST_LAST = 3;
constexpr int64_t EXP_SEGSUM_GRAD_TEST_MISMATCH_DIM = 4;
} // namespace

class l2_exp_segsum_backward_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "exp_segsum_backward_test_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "exp_segsum_backward_test_test TearDown" << endl; }
};

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_4D_valid)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_5D_valid)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_3D_invalid)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_6D_invalid)
{
    auto gradOutput_desc = TensorDesc({1, 1, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 1, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 1, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_half_valid)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_bfloat16_valid)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_BF16, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_BF16, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 2}, ACL_BF16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_shape_invalid_1)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 3, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_shape_invalid_2)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 3, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_shape_invalid_3)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 3, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_format_invalid_1)
{
    auto gradOutput_desc = TensorDesc({1, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto gradSelf_desc = TensorDesc({1, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);
    auto gradInput_desc = TensorDesc({1, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, ascend910B2_case_format_invalid_2)
{
    auto gradOutput_desc = TensorDesc({1, 2, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelf_desc = TensorDesc({1, 3, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInput_desc = TensorDesc({1, 2, 3, 2}, ACL_FLOAT, ACL_FORMAT_NCHW);

    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutput_desc, gradSelf_desc), OUTPUT(gradInput_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_unsupported_grad_output_dtype)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_INT32, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_INT32, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ},
                                    ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_unsupported_grad_self_dtype)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_INT32, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ},
                                    ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_self_dtype_mismatch)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT16, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ},
                                    ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_input_dtype_mismatch)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ},
                                    ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_self_rank_mismatch)
{
    auto gradOutputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ,
                                      EXP_SEGSUM_GRAD_TEST_LAST, EXP_SEGSUM_GRAD_TEST_LAST},
                                     ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_input_rank_not_reduced)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_input_shape_mismatch)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_MISMATCH_DIM, EXP_SEGSUM_GRAD_TEST_SEQ}, ACL_FLOAT,
        ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_self_format_mismatch)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_NCHW);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ},
                                    ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, rejects_grad_input_format_mismatch)
{
    auto gradOutputDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc(
        {EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ, EXP_SEGSUM_GRAD_TEST_LAST},
        ACL_FLOAT, ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, EXP_SEGSUM_GRAD_TEST_SEQ},
                                    ACL_FLOAT, ACL_FORMAT_NCHW);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_exp_segsum_backward_test, accepts_empty_tensors)
{
    auto gradOutputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, 0, 0}, ACL_FLOAT,
                                     ACL_FORMAT_ND);
    auto gradSelfDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, 0, 0}, ACL_FLOAT,
                                   ACL_FORMAT_ND);
    auto gradInputDesc = TensorDesc({EXP_SEGSUM_GRAD_TEST_BATCH, EXP_SEGSUM_GRAD_TEST_HEAD, 0}, ACL_FLOAT,
                                    ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnExpSegsumBackward, INPUT(gradOutputDesc, gradSelfDesc), OUTPUT(gradInputDesc));
    uint64_t workspaceSize = UINT64_MAX;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0U);
}
