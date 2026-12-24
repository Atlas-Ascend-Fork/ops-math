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

using namespace std;

class inplaceGtScalar_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "inplaceGtScalar_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "inplaceGtScalar_test TearDown" << endl; }

    void SetUp() override { origNpuArch_ = NpuArch(op::GetCurrentPlatformInfo().GetCurNpuArch()); }

    void TearDown() override { op::SetPlatformNpuArch(origNpuArch_); }

private:
    NpuArch origNpuArch_ = NpuArch::DAV_2201;
};

TEST_F(inplaceGtScalar_test, case_norm_float32)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_norm_float16)
{
    auto tensor_desc = TensorDesc({1, 16}, ACL_FLOAT16, ACL_FORMAT_NCHW);
    auto scalar_desc = ScalarDesc(2.0f); // 当前scalar不支持float16

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_norm_int64)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_INT64, ACL_FORMAT_NHWC).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(static_cast<int64_t>(0));

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_norm_int32)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_INT32, ACL_FORMAT_HWCN)
                           .Value(vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
    auto scalar_desc = ScalarDesc(static_cast<int32_t>(5));

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_norm_int8)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_INT8, ACL_FORMAT_ND)
                           .Value(vector<int8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
    int8_t val = 5;
    auto scalar_desc = ScalarDesc(val);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_norm_uint8)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1, 1}, ACL_UINT8, ACL_FORMAT_NDHWC).ValueRange(0, 100);
    uint8_t val = 10;
    auto scalar_desc = ScalarDesc(val);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_nullptr_self)
{
    auto tensor_desc = nullptr;
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(inplaceGtScalar_test, case_nullptr_other)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = nullptr;

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(inplaceGtScalar_test, case_dtype_invalid_self)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_COMPLEX64, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(8.0f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(inplaceGtScalar_test, case_format_internal)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_NC1HWC0).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(8.0f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_empty_tensor)
{
    auto tensor_desc = TensorDesc({1, 16, 0, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(8.0f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_dim_invalid)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(8.0f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(inplaceGtScalar_test, case_format_abnormal)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT, ACL_FORMAT_UNDEFINED).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_dtype_abnormal)
{
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_DT_UNDEFINED, ACL_FORMAT_NHWC);
    auto scalar_desc = ScalarDesc(static_cast<int32_t>(5));

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(inplaceGtScalar_test, case_strided)
{
    auto tensor_desc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {4, 2});
    auto scalar_desc = ScalarDesc(0.0f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// FP8输入：RegBase(950)平台支持，kernel内FP8提升FP32比较；out=BOOL为主路径
TEST_F(inplaceGtScalar_test, case_norm_float8_e4m3fn_out_bool)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(inplaceGtScalar_test, case_norm_float8_e5m2_out_bool)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// out=FP8 正向：BOOL->FP16->FP8 两段 Cast 链（各段均在 cast 算子 REGBASE 支持表与 950 binary 中）
TEST_F(inplaceGtScalar_test, case_float8_input_with_float8_out)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// 标量越界拒绝：E4M3FN 有限值域 ±448，标量 1000 超出后量化会得 NaN，参数层拒绝
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_scalar_overflow_rejected)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(1000.0f);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// NaN 标量放行：量化为 FP8 NaN 参与比较（全 false），参数检查通过
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_scalar_nan_passthrough)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(std::numeric_limits<float>::quiet_NaN());

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// e5m2 标量 Inf 放行：原生可表示 ±Inf，参数检查通过
TEST_F(inplaceGtScalar_test, case_float8_e5m2_scalar_inf_passthrough)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(std::numeric_limits<float>::infinity());

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// e5m2 标量 NaN 放行：NaN 量化为 FP8 NaN 参与比较（全 false），参数检查通过
TEST_F(inplaceGtScalar_test, case_float8_e5m2_scalar_nan_passthrough)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(std::numeric_limits<float>::quiet_NaN());

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// e5m2 标量 -Inf 放行：原生可表示 -Inf（x>-Inf 恒 true），参数检查通过
TEST_F(inplaceGtScalar_test, case_float8_e5m2_scalar_neg_inf_passthrough)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(-std::numeric_limits<float>::infinity());

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// e5m2 标量越界拒绝：有限值超 57344 量化会变 Inf 失真，参数层拒绝
TEST_F(inplaceGtScalar_test, case_float8_e5m2_scalar_overflow_rejected)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(60000.0f);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// e4m3fn 标量 Inf 拒绝：e4m3fn 无 Inf 编码，±Inf 量化会静默变 NaN，参数层拒绝
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_scalar_inf_rejected)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(std::numeric_limits<float>::infinity());

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// e4m3fn 标量 -Inf 拒绝：e4m3fn 无 Inf 编码，-Inf 量化变 NaN，参数层拒绝
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_scalar_neg_inf_rejected)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(-std::numeric_limits<float>::infinity());

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// e4m3fn 边界值 448：恰等于有限值域上限，参数检查通过
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_scalar_max_boundary)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(448.0f);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// e4m3fn 标量 -448 边界：负下界恰等于有限值域下限，参数检查通过
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_scalar_neg_max_boundary)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto out_tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto scalar_desc = ScalarDesc(-448.0f);

    auto ut = OP_API_UT(aclnnGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT(out_tensor_desc));

    // 仅校验 GetWorkspaceSize 阶段
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// inplace+FP8 在 RegBase 平台的正向：out=selfRef 为 FP8，经 BOOL->FP16->FP8 两段 Cast 回写
TEST_F(inplaceGtScalar_test, case_inplace_fp8_regbase_supported)
{
    op::SetPlatformNpuArch(NpuArch::DAV_3510);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// FP8 在 960DT 支持：DAV_9201 为 RegBase，与 950 同路径放行
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_960dt_supported)
{
    op::SetPlatformNpuArch(NpuArch::DAV_9201);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// FP8 在 960PR 支持：DAV_9202 为 RegBase，与 950 同路径放行
TEST_F(inplaceGtScalar_test, case_float8_e5m2_960pr_supported)
{
    op::SetPlatformNpuArch(NpuArch::DAV_9202);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// FP8输入在910B平台不支持，参数检查阶段拒绝
TEST_F(inplaceGtScalar_test, case_float8_e4m3fn_910b_not_support)
{
    op::SetPlatformNpuArch(NpuArch::DAV_2201);
    auto tensor_desc = TensorDesc({1, 16, 1, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 文档声明（aclnnGtScalar&aclnnInplaceGtScalar.md）：selfRef rank 为0-8；8 接受。
TEST_F(inplaceGtScalar_test, test_inplace_gt_scalar_rank_8_accepted)
{
    auto tensor_desc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// 文档声明（aclnnGtScalar&aclnnInplaceGtScalar.md）：selfRef rank 为0-8，接受0维标量张量。
TEST_F(inplaceGtScalar_test, test_inplace_gt_scalar_zero_dim_accepted)
{
    auto tensor_desc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto scalar_desc = ScalarDesc(0.5f);

    auto ut = OP_API_UT(aclnnInplaceGtScalar, INPUT(tensor_desc, scalar_desc), OUTPUT());

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}
