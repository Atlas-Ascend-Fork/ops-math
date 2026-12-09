/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../op_api/aclnn_ones.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_ones_test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "l2_ones_test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "l2_ones_test TearDown" << std::endl; }

    void TearDown() override
    {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
        op::SetPlatformNpuArch(NpuArch::DAV_2201);
    }
};

// self为空指针
TEST_F(l2_ones_test, l2_ones_test_self_nullptr)
{
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT((aclTensor*)nullptr), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

// self为空tensor
TEST_F(l2_ones_test, l2_ones_test_self_empty)
{
    auto selfDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 用例不支持，complex64
TEST_F(l2_ones_test, l2_ones_test_dtype_complex64)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 用例不支持，complex128
TEST_F(l2_ones_test, l2_ones_test_dtype_complex128)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_COMPLEX128, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 测试bfloat16
TEST_F(l2_ones_test, ascend910b_l2_ones_test_dtype_bfloat16)
{
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
    auto selfDesc = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 测试bfloat16
TEST_F(l2_ones_test, ascend910_l2_ones_test_dtype_bfloat16)
{
    op::SetPlatformNpuArch(NpuArch::DAV_1001);
    auto selfDesc = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 用例不支持，shape=9
TEST_F(l2_ones_test, l2_ones_test_shape9)
{
    auto selfDesc = TensorDesc({2, 3, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 正常路径，float16，aicore
TEST_F(l2_ones_test, l2_ones_test_dtype_float16)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，float32，aicore
TEST_F(l2_ones_test, l2_ones_test_dtype_float32)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，int8，aicore
TEST_F(l2_ones_test, l2_ones_test_dtype_int8)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，int32，aicore
TEST_F(l2_ones_test, l2_ones_test_dtype_int32)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    // ut.TestPrecision();
}

// A2 supports uint16 through the AICPU path.
TEST_F(l2_ones_test, ascend910b_l2_ones_test_dtype_uint16)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// A3 supports uint16 through the AICPU path.
TEST_F(l2_ones_test, ascend910_93_l2_ones_test_dtype_uint16)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_ones_test, ascend950_l2_ones_test_dtype_uint16)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
}

// A2 supports uint32 through the same-width signed dtype view.
TEST_F(l2_ones_test, ascend910b_l2_ones_test_dtype_uint32)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// A2 supports uint64 through the same-width signed dtype view.
TEST_F(l2_ones_test, ascend910b_l2_ones_test_dtype_uint64)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// The dtype view must preserve uint32 strides and a nonzero offset.
TEST_F(l2_ones_test, ascend910b_l2_ones_test_uint32_non_contiguous)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    auto selfDesc = TensorDesc({2, 2}, ACL_UINT32, ACL_FORMAT_ND, {4, 1}, 5, {4, 4});
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// The dtype view must preserve uint64 strides and a nonzero offset.
TEST_F(l2_ones_test, ascend910b_l2_ones_test_uint64_non_contiguous)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    auto selfDesc = TensorDesc({2, 2}, ACL_UINT64, ACL_FORMAT_ND, {4, 1}, 5, {4, 4});
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// A3 uses the same uint32 dtype-view path.
TEST_F(l2_ones_test, ascend910_93_l2_ones_test_dtype_uint32)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// A3 uses the same uint64 dtype-view path.
TEST_F(l2_ones_test, ascend910_93_l2_ones_test_dtype_uint64)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// The new dtype-view path must not expand uint32 support on older products.
TEST_F(l2_ones_test, ascend910_l2_ones_test_dtype_uint32_rejected)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// The new dtype-view path must not expand uint64 support on older products.
TEST_F(l2_ones_test, ascend910_l2_ones_test_dtype_uint64_rejected)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 正常路径，uint8，aicore
TEST_F(l2_ones_test, l2_ones_test_dtype_uint8)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_UINT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，double，aicpu
// TEST_F(l2_ones_test, l2_ones_test_dtype_double)
// {
//     auto selfDesc = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
//     uint64_t workspaceSize = 0;
//     aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
//     EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
//     // ut.TestPrecision();
// }

// 正常路径，int16，aicpu
// TEST_F(l2_ones_test, l2_ones_test_dtype_int16)
// {
//     auto selfDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
//     uint64_t workspaceSize = 0;
//     aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
//     EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
//     // ut.TestPrecision();
// }

// 正常路径，int64，aicpu
// TEST_F(l2_ones_test, l2_ones_test_dtype_int64)
// {
//     auto selfDesc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
//     auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
//     uint64_t workspaceSize = 0;
//     aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
//     EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
//     // ut.TestPrecision();
// }

// 正常路径，bool，aicpu
TEST_F(l2_ones_test, l2_ones_test_dtype_bool)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，double，aicpu
TEST_F(l2_ones_test, l2_ones_test_dtype_double)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，int16，aicpu
TEST_F(l2_ones_test, l2_ones_test_dtype_int16)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，int64，910B/910_93无int64 AICore kernel/tiling，保持AICPU回退
TEST_F(l2_ones_test, ascend910b_l2_ones_test_dtype_int64)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
    auto selfDesc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// === Ascend 950 RegBase dtype gate ===
// int64 AICore仅RegBase(Ascend 950等)支持，用例显式切ASCEND950并在结束还原ASCEND910B
TEST_F(l2_ones_test, ascend950_l2_ones_test_dtype_int64)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto selfDesc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
}

// 910_93侧int64同样保持AICPU回退
TEST_F(l2_ones_test, ascend910_93_l2_ones_test_dtype_int64)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
    auto selfDesc = TensorDesc({2, 3}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试1D tensor
TEST_F(l2_ones_test, l2_ones_test_shape_1d)
{
    auto selfDesc = TensorDesc({16}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试3D tensor
TEST_F(l2_ones_test, l2_ones_test_shape_3d)
{
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试4D tensor
TEST_F(l2_ones_test, l2_ones_test_shape_4d)
{
    auto selfDesc = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试5D tensor
TEST_F(l2_ones_test, l2_ones_test_shape_5d)
{
    auto selfDesc = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试大shape tensor
TEST_F(l2_ones_test, l2_ones_test_shape_large)
{
    auto selfDesc = TensorDesc({1024, 1024}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试小shape tensor
TEST_F(l2_ones_test, l2_ones_test_shape_small)
{
    auto selfDesc = TensorDesc({1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试连续tensor
TEST_F(l2_ones_test, l2_ones_test_contiguous)
{
    auto selfDesc = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试非连续tensor
TEST_F(l2_ones_test, l2_ones_test_non_contiguous)
{
    auto selfDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5});
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试0维tensor
TEST_F(l2_ones_test, l2_ones_test_scalar)
{
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 测试ASCEND910_93平台bfloat16
TEST_F(l2_ones_test, ascend910_93_l2_ones_test_dtype_bfloat16)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910_93);
    auto selfDesc = TensorDesc({2, 3}, ACL_BF16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnInplaceOne, INPUT(selfDesc), OUTPUT());
    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}
