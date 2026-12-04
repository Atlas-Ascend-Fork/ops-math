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

#include "math/bitwise_and/op_api/aclnn_bitwiseand.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_bitwise_and_tensor_out_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "bitwise_and_tensor_out_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "bitwise_and_tensor_out_test TearDown" << endl; }
};

// Empty input: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_bitwise_and_tensor_out_test, case_bitwise_and_tensor_out_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});
    auto other_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});
    auto out_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnBitwiseAndTensorOut, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Empty input: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_bitwise_and_tensor_out_test, case_inplace_bitwise_and_tensor_out_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});
    auto other_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});

    auto ut = OP_API_UT(aclnnInplaceBitwiseAndTensorOut, INPUT(self_desc, other_desc), OUTPUT());
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}
