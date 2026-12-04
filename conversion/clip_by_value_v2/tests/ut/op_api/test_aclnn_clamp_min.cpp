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
#include <array>
#include "gtest/gtest.h"

#include "conversion/clip_by_value_v2/op_api/aclnn_clamp.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_clamp_min_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "clamp_min_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "clamp_min_test TearDown" << endl; }
};

// Empty input: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_clamp_min_test, case_clamp_min_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto out_desc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto other_desc = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnClampMin, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Empty input: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_clamp_min_test, case_clamp_min_tensor_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto min_desc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto out_desc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnClampMinTensor, INPUT(self_desc, min_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Empty input: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_clamp_min_test, case_inplace_clamp_min_tensor_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto min_desc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});

    auto ut = OP_API_UT(aclnnInplaceClampMinTensor, INPUT(self_desc, min_desc), OUTPUT());
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}
