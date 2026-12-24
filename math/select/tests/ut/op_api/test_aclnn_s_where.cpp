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
#include "../../../op_api/aclnn_s_where.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace std;

class l2_s_where_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_s_where_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_s_where_test TearDown" << endl; }

    void SetUp() override { origSocVersion_ = op::GetCurrentPlatformInfo().GetSocVersion(); }

    void TearDown() override { op::SetPlatformSocVersion(origSocVersion_); }

private:
    op::SocVersion origSocVersion_ = op::SocVersion::ASCEND910B;
};

// UINT8 condition is accepted at the aclnn entry and cast to BOOL internally (non-zero is true, zero is false).
TEST_F(l2_s_where_test, uint8_condition_get_workspace_size_success)
{
    auto conditionDesc = TensorDesc({4, 1}, ACL_UINT8, ACL_FORMAT_ND).Value(vector<uint8_t>{0, 1, 2, 255});
    auto selfDesc = TensorDesc({4, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto otherDesc = TensorDesc({4, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

TEST_F(l2_s_where_test, unsupported_type_promotion_returns_param_invalid)
{
    const aclDataType pairs[][2] = {{ACL_UINT16, ACL_FLOAT}, {ACL_FLOAT, ACL_UINT16}, {ACL_BF16, ACL_UINT64},
                                    {ACL_UINT64, ACL_BF16},  {ACL_UINT32, ACL_BF16},  {ACL_BF16, ACL_UINT32}};
    for (const auto& pair : pairs) {
        for (const auto& shape : {vector<int64_t>{2, 2}, vector<int64_t>{0}}) {
            auto conditionDesc = TensorDesc(shape, ACL_BOOL, ACL_FORMAT_ND);
            auto selfDesc = TensorDesc(shape, pair[0], ACL_FORMAT_ND);
            auto otherDesc = TensorDesc(shape, pair[1], ACL_FORMAT_ND);
            auto outDesc = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));
            uint64_t workspaceSize = 0;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(l2_s_where_test, bool_inputs_cast_to_output_dtype)
{
    for (aclDataType outType : {ACL_BOOL, ACL_INT8, ACL_FLOAT, ACL_INT32}) {
        auto conditionDesc = TensorDesc({4, 1}, ACL_BOOL, ACL_FORMAT_ND);
        auto selfDesc = TensorDesc({4, 1}, ACL_BOOL, ACL_FORMAT_ND);
        auto otherDesc = TensorDesc({4, 1}, ACL_BOOL, ACL_FORMAT_ND);
        auto outDesc = TensorDesc({4, 1}, outType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

TEST_F(l2_s_where_test, bool_inputs_broadcast_to_noncontiguous_output)
{
    for (aclDataType outType : {ACL_BOOL, ACL_INT8, ACL_FLOAT, ACL_INT32}) {
        auto conditionDesc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
        auto selfDesc = TensorDesc({2, 1}, ACL_BOOL, ACL_FORMAT_ND);
        auto otherDesc = TensorDesc({1, 3}, ACL_BOOL, ACL_FORMAT_ND);
        auto outDesc = TensorDesc({2, 3}, outType, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
        auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
    }
}

// condition为空指针
TEST_F(l2_s_where_test, l2_s_where_test_nullptr_condition)
{
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(nullptr, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// self为空指针
TEST_F(l2_s_where_test, l2_s_where_test_nullptr_self)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, nullptr, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// other为空指针
TEST_F(l2_s_where_test, l2_s_where_test_nullptr_other)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, nullptr), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// out为空指针
TEST_F(l2_s_where_test, l2_s_where_test_nullptr_out)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(nullptr));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// 正常路径，float32
TEST_F(l2_s_where_test, l2_s_where_test_dtype_float32)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 正常路径，float16
TEST_F(l2_s_where_test, l2_s_where_test_dtype_float16)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 正常路径，int32
TEST_F(l2_s_where_test, l2_s_where_test_dtype_int32)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 正常路径，int64
TEST_F(l2_s_where_test, l2_s_where_test_dtype_int64)
{
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_INT64, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 正常路径，3维输入
TEST_F(l2_s_where_test, l2_s_where_test_3d)
{
    auto conditionDesc = TensorDesc({2, 3, 4}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({2, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// self为空tensor
TEST_F(l2_s_where_test, l2_s_where_test_empty_tensor)
{
    auto conditionDesc = TensorDesc({4, 0}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto otherDesc = TensorDesc({4, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({4, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 用例不支持，最大维度超过8
TEST_F(l2_s_where_test, l2_s_where_test_dimension)
{
    auto conditionDesc = TensorDesc({2, 2, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 2, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto otherDesc = TensorDesc({2, 2, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 2, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// Ascend950 上的 FP8 e4m3fn 三元组：按字节选择，out 保持 fp8 位模式
TEST_F(l2_s_where_test, fp8_e4m3fn_triplet_succeeds_on_950)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// Ascend950 上的 FP8 e5m2 三元组
TEST_F(l2_s_where_test, fp8_e5m2_triplet_succeeds_on_950)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// Ascend950 上 FP8 输入配 fp16 输出：三元组须同一种 fp8，拒绝
TEST_F(l2_s_where_test, fp8_input_with_fp16_out_rejected_on_950)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// Ascend950 上跨 fp8 格式（e4m3fn x e5m2）：拒绝
TEST_F(l2_s_where_test, fp8_cross_form_rejected_on_950)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E5M2, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// Ascend950 上 FP8 与 fp32 混合：仅支持同格式三元组，拒绝
TEST_F(l2_s_where_test, fp8_mixed_with_fp32_rejected_on_950)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 910B 平台拒绝 FP8 输入
TEST_F(l2_s_where_test, fp8_input_rejected_on_910b)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 非 RegBase 平台（310P/910B）拒绝 FP8 输入：入口按 arch 选白名单，非 RegBase 列表不含 FP8
TEST_F(l2_s_where_test, fp8_input_rejected_on_non_regbase_arch)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND310P);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// DAV_9201（RegBase，UT 桩无对应 soc 枚举，按 arch 设）：FP8 三元组通过入口校验
TEST_F(l2_s_where_test, fp8_triplet_succeeds_on_960dt)
{
    op::SetPlatformNpuArch(NpuArch::DAV_9201);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// Ascend350（DAV_3510，RegBase）：FP8 三元组通过入口校验
TEST_F(l2_s_where_test, fp8_triplet_succeeds_on_350)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
    auto conditionDesc = TensorDesc({4, 2}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto outDesc = TensorDesc({4, 2}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 文档声明（docs/aclnnSWhere.md）：self (2,4) 与 other (1,4) 可广播，但 condition (2,3) 无法广播 → 返回161002。
TEST_F(l2_s_where_test, condition_not_broadcastable_with_self_other_rejected)
{
    auto conditionDesc = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto otherDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto outDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnSWhere, INPUT(conditionDesc, selfDesc, otherDesc), OUTPUT(outDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 文档声明（docs/aclnnSWhere.md）：rank 不超过8；8 接受，9 拒绝。
TEST_F(l2_s_where_test, rank_exceeds_8_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};

    auto ut9 = OP_API_UT(
        aclnnSWhere,
        INPUT(TensorDesc(shape9, ACL_BOOL, ACL_FORMAT_ND), TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND),
              TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND)),
        OUTPUT(TensorDesc(shape9, ACL_FLOAT, ACL_FORMAT_ND)));
    uint64_t workspaceSize = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);

    auto ut8 = OP_API_UT(
        aclnnSWhere,
        INPUT(TensorDesc(shape8, ACL_BOOL, ACL_FORMAT_ND), TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND),
              TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND)),
        OUTPUT(TensorDesc(shape8, ACL_FLOAT, ACL_FORMAT_ND)));
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}
