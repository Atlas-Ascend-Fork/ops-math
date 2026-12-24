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

#include "math/greater_equal/op_api/aclnn_ge_tensor.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_ge_tensor_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "ge_tensor_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "ge_tensor_test TearDown" << endl; }
};

// Empty self/other/out with consistent shapes: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_ge_tensor_test, test_aclnnGeTensor_all_empty)
{
    auto tensor_self = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto tensor_other = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto tensor_out = TensorDesc({2, 0}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGeTensor, INPUT(tensor_self, tensor_other), OUTPUT(tensor_out));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Doc claim (aclnnGeTensor&aclnnInplaceGeTensor.md): the self/other data types are
// DOUBLE/F16/F32/INT32/UINT32/INT64/UINT64/INT16/UINT16/INT8/UINT8/BOOL/BF16。
TEST_F(l2_ge_tensor_test, test_ge_tensor_doc_dtype_list_accepted)
{
    for (aclDataType dataType : {ACL_DOUBLE, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_UINT32, ACL_INT64, ACL_UINT64,
                                 ACL_INT16, ACL_UINT16, ACL_INT8, ACL_UINT8, ACL_BOOL, ACL_BF16}) {
        auto tensor_self = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 1);
        auto tensor_other = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 1);
        auto tensor_out = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnGeTensor, INPUT(tensor_self, tensor_other), OUTPUT(tensor_out));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
}

// Doc claim (aclnnGeTensor&aclnnInplaceGeTensor.md): the out data types are
// DOUBLE/BF16/F16/F32/INT32/UINT32/INT64/UINT64/INT16/UINT16/INT8/UINT8/BOOL/COMPLEX64/COMPLEX128。
TEST_F(l2_ge_tensor_test, test_ge_tensor_doc_out_dtype_list_accepted)
{
    for (aclDataType dataType :
         {ACL_DOUBLE, ACL_BF16, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_UINT32, ACL_INT64, ACL_UINT64, ACL_INT16,
          ACL_UINT16, ACL_INT8, ACL_UINT8, ACL_BOOL, ACL_COMPLEX64, ACL_COMPLEX128}) {
        auto tensor_self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
        auto tensor_other = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
        auto tensor_out = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnGeTensor, INPUT(tensor_self, tensor_other), OUTPUT(tensor_out));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
}

// Doc claim (aclnnGeTensor&aclnnInplaceGeTensor.md): self/other/out rank is 0-8; rank 8 is accepted and rank 9 is
// rejected.
TEST_F(l2_ge_tensor_test, test_ge_tensor_rank_exceeds_8_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};
    auto ut9 = OP_API_UT(
        aclnnGeTensor,
        INPUT(TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND)),
        OUTPUT(TensorDesc(shape9, ACL_BOOL, ACL_FORMAT_ND)));
    uint64_t workspace_size = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);

    auto ut8 = OP_API_UT(
        aclnnGeTensor,
        INPUT(TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND), TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND)),
        OUTPUT(TensorDesc(shape8, ACL_BOOL, ACL_FORMAT_ND)));
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// Doc claim (aclnnGeTensor&aclnnInplaceGeTensor.md): self/other rank is 0-8, so a 0-dim scalar tensor is accepted.
TEST_F(l2_ge_tensor_test, test_ge_tensor_zero_dim_accepted)
{
    auto tensor_self = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensor_other = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto tensor_out = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGeTensor, INPUT(tensor_self, tensor_other), OUTPUT(tensor_out));

    uint64_t workspace_size = 5;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// Empty self with broadcastable other of shape {1,0}: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_ge_tensor_test, test_aclnnGeTensor_self_empty_other_broadcast)
{
    auto tensor_self = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto tensor_other = TensorDesc({1, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto tensor_out = TensorDesc({2, 0}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGeTensor, INPUT(tensor_self, tensor_other), OUTPUT(tensor_out));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}
