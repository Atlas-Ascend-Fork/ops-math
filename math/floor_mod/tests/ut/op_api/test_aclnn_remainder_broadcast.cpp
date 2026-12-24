/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>

#include "gtest/gtest.h"

#include "math/floor_mod/op_api/aclnn_remainder.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

class l2_remainder_tensor_tensor_broadcast_test : public testing::Test {
protected:
    void TearDown() override { SetPlatformNpuArch(Ops::Base::DAV_2201); }
};

TEST_F(l2_remainder_tensor_tensor_broadcast_test, non_regbase_3d_broadcast)
{
    SetPlatformNpuArch(Ops::Base::DAV_2201);
    auto self = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-15, -10);
    auto out = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.00001, 0.00001);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, non_regbase_3d_broadcast_other_larger)
{
    SetPlatformNpuArch(Ops::Base::DAV_2201);
    auto self = TensorDesc({1, 3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({2, 3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 15);
    auto out = TensorDesc({2, 3, 3}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, non_regbase_2d_broadcast)
{
    SetPlatformNpuArch(Ops::Base::DAV_2201);
    auto self = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({5, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-15, -10);
    auto out = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.00001, 0.00001);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, non_regbase_2d_broadcast_other_larger)
{
    SetPlatformNpuArch(Ops::Base::DAV_2201);
    auto self = TensorDesc({5, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 15);
    auto out = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, non_regbase_zero_dim_broadcast)
{
    SetPlatformNpuArch(Ops::Base::DAV_2201);
    auto self = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-15, -10);
    auto out = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.00001, 0.00001);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, non_regbase_tensor_broadcast_zero_dim)
{
    SetPlatformNpuArch(Ops::Base::DAV_2201);
    auto self = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 15);
    auto out = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, regbase_3d_broadcast)
{
    SetPlatformNpuArch(Ops::Base::DAV_3510);
    auto self = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-15, -10);
    auto out = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.00001, 0.00001);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, regbase_2d_broadcast)
{
    SetPlatformNpuArch(Ops::Base::DAV_3510);
    auto self = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({5, 1}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 15);
    auto out = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, regbase_zero_dim_broadcast)
{
    SetPlatformNpuArch(Ops::Base::DAV_3510);
    auto self = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-15, -10);
    auto out = TensorDesc({2, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.00001, 0.00001);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, regbase_tensor_broadcast_zero_dim)
{
    SetPlatformNpuArch(Ops::Base::DAV_3510);
    auto self = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other = TensorDesc({}, ACL_INT32, ACL_FORMAT_ND).ValueRange(1, 15);
    auto out = TensorDesc({5, 4}, ACL_INT32, ACL_FORMAT_ND).Precision(0.0, 0.0);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_remainder_tensor_tensor_broadcast_test, rejects_non_broadcastable_inputs)
{
    SetPlatformNpuArch(Ops::Base::DAV_3510);
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto other = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRemainderTensorTensor, INPUT(self, other), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
