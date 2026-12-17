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
#include "../../../op_api/aclnn_complex.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

class complex_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "complex_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "complex_test TearDown" << endl; }

    // 用例内切换的架构是进程级全局状态，复位为框架默认值，避免影响同进程的其它用例。
    void TearDown() override { op::SetPlatformNpuArch(NpuArch::DAV_2201); }
};

TEST_F(complex_test, ascend910B2_complex_test_complex64)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(complex_test, ascend910B2_complex_test_complex32)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(complex_test, ascend910B2_complex_test_complex128)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX128, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(complex_test, ascend910B2_complex_test_output_check)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_DOUBLE, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 测试空tensor
TEST_F(complex_test, ascend910B2_case_empty_tensors)
{
    auto self_tensor_desc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto other_tensor_desc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out_tensor_desc = TensorDesc({3, 0}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(self_tensor_desc, other_tensor_desc), OUTPUT(out_tensor_desc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 空 tensor 也必须在早退前完成 dtype/形状/rank 校验，非法入参应返回 ACLNN_ERR_PARAM_INVALID
TEST_F(complex_test, ascend910B2_case_empty_out_shape_mismatch)
{
    auto tensor_real = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 4}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(complex_test, ascend910B2_case_empty_dtype_pair_invalid)
{
    auto tensor_real = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({0, 4}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(complex_test, ascend910B2_case_empty_rank_too_large)
{
    auto tensor_real = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1, 4}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(complex_test, ascend910B2_case_empty_broadcast_incompatible)
{
    auto tensor_real = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 4}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ascend960dt/ascend960pr 上 float32/complex64 走 AICore。
TEST_F(complex_test, ascend960_case_float_to_complex64)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        // UT 桩的 SocVersion 无 960 枚举，且 SetPlatformNpuArch 对 9201/9202 不改型号。
        // 先置型号为 ASCEND350（非 950、非 910B），再置 960 架构，使被测代码越过按 950 型号的分支、
        // 由 960 架构分支判定。float32/complex64 在非 AICore 路径（AiCPU）下同样成功，
        // 本用例不构成对 960 架构分支的失败型回归。
        op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
        op::SetPlatformNpuArch(arch);
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACL_SUCCESS);
    }
}

// ascend960dt/ascend960pr 上 float16/complex32 走 AICore。
TEST_F(complex_test, ascend960_case_float16_to_complex32)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        // UT 桩的 SocVersion 无 960 枚举，且 SetPlatformNpuArch 对 9201/9202 不改型号。
        // 先置型号为 ASCEND350（非 950、非 910B），再置 960 架构，使被测代码越过按 950 型号的分支、
        // 由 960 架构分支判定；去掉该架构分支时本用例失败。
        op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
        op::SetPlatformNpuArch(arch);
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACL_SUCCESS);
    }
}

// ascend960dt/ascend960pr 上空 tensor 直接成功返回，并将 workspaceSize 置 0。
TEST_F(complex_test, ascend960_case_empty_tensors)
{
    auto tensor_real = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({3, 0}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        // UT 桩的 SocVersion 无 960 枚举，且 SetPlatformNpuArch 对 9201/9202 不改型号。
        // 先置型号为 ASCEND350（非 950、非 910B），再置 960 架构。空 tensor 在参数校验后即早退返回，
        // 不进入 kernel 分派，本用例不构成对 960 架构分支的失败型回归。
        op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
        op::SetPlatformNpuArch(arch);
        // 初值取非 0，确保断言到的是被测代码写入的 0，而非初值。
        workspace_size = 1;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACL_SUCCESS);
        EXPECT_EQ(workspace_size, 0U);
    }
}

// ascend960dt/ascend960pr 上空 tensor 的非法 dtype 配对在早退前被拦截。
TEST_F(complex_test, ascend960_case_empty_dtype_pair_invalid)
{
    auto tensor_real = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({0, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({0, 4}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        // UT 桩的 SocVersion 无 960 枚举，且 SetPlatformNpuArch 对 9201/9202 不改型号。
        // 先置型号为 ASCEND350（非 950、非 910B），再置 960 架构。非法 dtype 配对在 dtype 校验阶段即被拒绝，
        // 不进入 kernel 分派，本用例不构成对 960 架构分支的失败型回归。
        op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
        op::SetPlatformNpuArch(arch);
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
}

// ascend960dt/ascend960pr 上私有格式 NC1HWC0 被格式校验拦截。
TEST_F(complex_test, ascend960_case_private_format_unsupported)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto tensor_imag = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_NC1HWC0);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX64, ACL_FORMAT_NC1HWC0);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        // UT 桩的 SocVersion 无 960 枚举，且 SetPlatformNpuArch 对 9201/9202 不改型号。
        // 先置型号为 ASCEND350（非 950、非 910B），再置 960 架构，使被测代码越过按 950 型号的分支、
        // 由 960 架构分支判定；去掉该架构分支时本用例失败。
        op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
        op::SetPlatformNpuArch(arch);
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    }
}

// ascend350 未使能，保持原 AiCPU 路径：float16/complex32 在非 AICore 路径上返回空指针，
// 由 aclnn 层的空指针校验映射为 ACLNN_ERR_INNER_NULLPTR。
TEST_F(complex_test, ascend350_case_float16_to_complex32_not_aicore)
{
    auto tensor_real = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_imag = TensorDesc({2, 3}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto tensor_out = TensorDesc({2, 3}, ACL_COMPLEX32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnComplex, INPUT(tensor_real, tensor_imag), OUTPUT(tensor_out));
    uint64_t workspace_size = 0;
    op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_INNER_NULLPTR);
}
