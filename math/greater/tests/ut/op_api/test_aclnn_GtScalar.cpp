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

#include "math/greater/op_api/aclnn_gt_scalar.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace std;

class l2_gt_scalar_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "gt_scalar_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "gt_scalar_test TearDown" << endl; }
};

// Doc claim: other must satisfy the data type deduction rules with self, so the scalar is built with the same data type
// as self.
static ScalarDesc MakeScalarOf(aclDataType dataType)
{
    switch (dataType) {
        case ACL_INT8:
            return ScalarDesc(static_cast<int8_t>(0));
        case ACL_UINT8:
            return ScalarDesc(static_cast<uint8_t>(0));
        case ACL_INT16:
            return ScalarDesc(static_cast<int16_t>(0));
        case ACL_UINT16:
            return ScalarDesc(static_cast<uint16_t>(0));
        case ACL_INT32:
            return ScalarDesc(static_cast<int32_t>(0));
        case ACL_UINT32:
            return ScalarDesc(static_cast<uint32_t>(0));
        case ACL_INT64:
            return ScalarDesc(static_cast<int64_t>(0));
        case ACL_UINT64:
            return ScalarDesc(static_cast<uint64_t>(0));
        case ACL_BOOL:
            return ScalarDesc(false);
        case ACL_DOUBLE:
            return ScalarDesc(0.5);
        default:
            return ScalarDesc(0.5f);
    }
}

// Empty input: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_gt_scalar_test, test_aclnnGtScalar_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND, {}, 0, {});
    auto other_desc = ScalarDesc(0.5f);
    auto out_desc = TensorDesc({2, 0}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Doc claim (aclnnGtScalar&aclnnInplaceGtScalar.md): on Ascend 950PR the self data types are
// DOUBLE/BF16/F16/F32/INT32/UINT32/INT64/UINT64/INT16/UINT16/INT8/UINT8/BOOL/FLOAT8_E4M3FN/FLOAT8_E5M2。
TEST_F(l2_gt_scalar_test, test_gt_scalar_doc_dtype_list_accepted)
{
    op::SetPlatformNpuArch(Ops::Base::DAV_3510);
    for (aclDataType dataType :
         {ACL_DOUBLE, ACL_BF16, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_UINT32, ACL_INT64, ACL_UINT64, ACL_INT16,
          ACL_UINT16, ACL_INT8, ACL_UINT8, ACL_BOOL, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2}) {
        auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(-1, 1);
        auto other_desc = MakeScalarOf(dataType);
        auto out_desc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnGtScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformNpuArch(Ops::Base::DAV_2201);
}

// Doc claim (aclnnGtScalar&aclnnInplaceGtScalar.md): out adds COMPLEX64/COMPLEX128 on top of the input data types.
TEST_F(l2_gt_scalar_test, test_gt_scalar_doc_out_dtype_list_accepted)
{
    op::SetPlatformNpuArch(Ops::Base::DAV_3510);
    for (aclDataType dataType : {ACL_DOUBLE, ACL_BF16, ACL_FLOAT16, ACL_FLOAT, ACL_INT32, ACL_UINT32, ACL_INT64,
                                 ACL_UINT64, ACL_INT16, ACL_UINT16, ACL_INT8, ACL_UINT8, ACL_BOOL, ACL_COMPLEX64,
                                 ACL_COMPLEX128, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E5M2}) {
        auto self_desc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
        auto other_desc = ScalarDesc(0.5f);
        auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnGtScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformNpuArch(Ops::Base::DAV_2201);
}

// Doc claim (aclnnGtScalar&aclnnInplaceGtScalar.md): self/out rank is 0-8; rank 8 is accepted and rank 9 is rejected.
TEST_F(l2_gt_scalar_test, test_gt_scalar_rank_exceeds_8_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};
    auto ut9 = OP_API_UT(aclnnGtScalar, INPUT(TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND), ScalarDesc(0.5f)),
                         OUTPUT(TensorDesc(shape9, ACL_BOOL, ACL_FORMAT_ND)));
    uint64_t workspace_size = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);

    auto ut8 = OP_API_UT(aclnnGtScalar, INPUT(TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND), ScalarDesc(0.5f)),
                         OUTPUT(TensorDesc(shape8, ACL_BOOL, ACL_FORMAT_ND)));
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// Doc claim (aclnnGtScalar&aclnnInplaceGtScalar.md): self/out rank is 0-8, so a 0-dim scalar tensor is accepted.
TEST_F(l2_gt_scalar_test, test_gt_scalar_zero_dim_accepted)
{
    auto self_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto other_desc = ScalarDesc(0.5f);
    auto out_desc = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(self_desc, other_desc), OUTPUT(out_desc));

    uint64_t workspace_size = 5;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}
