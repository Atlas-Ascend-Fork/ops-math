/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "math/kl_div_v2/op_api/aclnn_kl_div.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

class kl_div_empty_output_test : public testing::Test {};

TEST_F(kl_div_empty_output_test, rejects_nonempty_output_for_empty_unreduced_input)
{
    auto selfDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnKlDiv, INPUT(selfDesc, targetDesc, int64_t(0), false), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(kl_div_empty_output_test, rejects_wrong_empty_output_shape)
{
    auto selfDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnKlDiv, INPUT(selfDesc, targetDesc, int64_t(0), false), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(kl_div_empty_output_test, accepts_empty_unreduced_broadcast_output)
{
    auto selfDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnKlDiv, INPUT(selfDesc, targetDesc, int64_t(0), false), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(kl_div_empty_output_test, rejects_nonbroadcastable_empty_inputs)
{
    auto selfDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto targetDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnKlDiv, INPUT(selfDesc, targetDesc, int64_t(0), false), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
