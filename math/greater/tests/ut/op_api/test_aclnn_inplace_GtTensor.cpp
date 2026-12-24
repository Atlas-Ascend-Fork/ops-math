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

#include "math/greater/op_api/aclnn_gt_tensor.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_inplace_gt_tensor_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "gt_tensor_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "gt_tensor_test TearDown" << endl; }
};

// Empty selfRef/other with consistent shapes: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_inplace_gt_tensor_test, test_inplace_gt_tensor_input_is_empty)
{
    auto tensor_self = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto tensor_other = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});

    auto ut = OP_API_UT(aclnnInplaceGtTensor, INPUT(tensor_self, tensor_other), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Doc claim (aclnnGtTensor&aclnnInplaceGtTensor.md): selfRef rank is 0-8; rank 8 is accepted and rank 9 is rejected.
TEST_F(l2_inplace_gt_tensor_test, test_inplace_gt_tensor_rank_exceeds_8_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};
    auto ut9 = OP_API_UT(
        aclnnInplaceGtTensor,
        INPUT(TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND)), OUTPUT());
    uint64_t workspace_size = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);

    auto ut8 = OP_API_UT(
        aclnnInplaceGtTensor,
        INPUT(TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND)), OUTPUT());
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}
