/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_minimum.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

namespace op {
extern SocVersion g_socVersion;
extern NpuArch g_npuArchOverride;
} // namespace op

class l2_minimum_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "minimum_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "minimum_test TearDown" << endl; }
};

// DOUBLE 输入时，连续广播轴/非广播轴合并后共 6 段，超过 broadcast_relationship.md 的限制，第一阶段应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_027_aclnnMinimum_double_broadcast_6_segments_invalid)
{
    const vector<int64_t>& selfShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType selfDtype = ACL_DOUBLE;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {32, 1, 7, 1, 1, 3, 1, 1};
    aclDataType otherDtype = ACL_DOUBLE;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType outDtype = ACL_DOUBLE;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(-1, 1);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(-1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// DOUBLE 输入时，广播合并后为 5 段，未超过限制，应正常放行
TEST_F(l2_minimum_test, aclnnMinimum_028_aclnnMinimum_double_broadcast_5_segments_success)
{
    const vector<int64_t>& selfShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType selfDtype = ACL_DOUBLE;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {32, 1, 7, 1, 1, 3, 1, 7};
    aclDataType otherDtype = ACL_DOUBLE;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType outDtype = ACL_DOUBLE;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(-1, 1);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(-1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// INT16 输入同样受广播分段限制，6 段时应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_029_aclnnMinimum_int16_broadcast_6_segments_invalid)
{
    const vector<int64_t>& selfShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType selfDtype = ACL_INT16;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {32, 1, 7, 1, 1, 3, 1, 1};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// 保存/恢复平台 mock 字段（SocVersion、NpuArch 覆盖值）的守卫：
// SetPlatformSocVersion 会复位 NpuArch 覆盖值、SetPlatformNpuArch 会连带改写 SocVersion，
// 析构时直接写回两个全局量以精确保留「进入时是否存在 arch 覆盖」的状态，
// 异常路径（ASSERT 失败即 return）也能完整还原。
class MaxMinSocGuard {
public:
    MaxMinSocGuard() : originSoc_(op::g_socVersion), originArch_(op::g_npuArchOverride)
    {
        op::SetPlatformNpuArch(NpuArch::DAV_3510);
    }
    ~MaxMinSocGuard()
    {
        op::g_socVersion = originSoc_;
        op::g_npuArchOverride = originArch_;
    }

private:
    op::SocVersion originSoc_;
    NpuArch originArch_;
};

// INT8 张量 x 0 维 INT16 输入、广播合并后 6 段（默认平台）：推导 dtype 为 INT16，应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_mixed_int8_tensor_int16_scalar_broadcast_6_segments_invalid)
{
    auto selfTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT8, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 950 INT8 张量 x 0 维 INT16 输入、广播合并后 6 段：computeType 按张量侧取 INT8 不受限，与 master 一致放行
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_mixed_int8_tensor_int16_scalar_broadcast_6_segments_success)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT8, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 950 同 dtype INT16 输入、广播合并后 6 段：段数限制按输入 dtype 判定，不随 INT16->INT32
// 计算类型变化而放宽，应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_broadcast_6_segments_invalid)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({32, 1, 7, 1, 1, 3, 1, 1}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 950 同 dtype INT16 输入、广播合并后 5 段：未超限制，应正常放行
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_broadcast_5_segments_success)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({32, 1, 7, 1, 1, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 950 混合 dtype INT8/INT16 推导为 INT16、广播合并后 6 段：按推导 dtype 判定，应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_mixed_int8_int16_broadcast_6_segments_invalid)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT8, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({32, 1, 7, 1, 1, 3, 1, 1}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 950同dtype整型窄化组合：min-then-cast语义，INT32按输入类型计算后转换到INT16
// 本层仅覆盖参数校验与GetWorkspaceSize链路；min-then-cast数值语义由ST上板用例验证
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_same_dtype_narrow_semantics)
{
    MaxMinSocGuard socGuard;

    const vector<int64_t>& selfShape = {2};
    aclDataType selfDtype = ACL_INT32;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2};
    aclDataType otherDtype = ACL_INT32;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    // 期望：min(65536,-1)=-1；min(65535,2)=2（按输入类型INT32计算，结果转换INT16）
    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<int32_t>{65536, 65535});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<int32_t>{-1, 2});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Value(vector<int16_t>{-1, 2});

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 950同dtype(INT16)输入+INT16输出：按输入INT16计算，结果不Cast
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_same_dtype_aicore_route)
{
    MaxMinSocGuard socGuard;

    const vector<int64_t>& selfShape = {2};
    aclDataType selfDtype = ACL_INT16;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    // 期望：min(300,100)=100；min(-5,3)=-5（INT16值域内无窄化）
    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<int16_t>{300, -5});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<int16_t>{100, 3});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Value(vector<int16_t>{100, -5});

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 混合dtype(INT8/INT16)输入+INT16输出：推导类型INT16，按INT16计算
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int8_int16_mixed_dtype_aicore_route)
{
    MaxMinSocGuard socGuard;

    const vector<int64_t>& selfShape = {2};
    aclDataType selfDtype = ACL_INT8;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    // 期望：min(-5,3)=-5；min(100,1000)=100（INT16值域内无窄化）
    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<int8_t>{-5, 100});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<int16_t>{3, 1000});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Value(vector<int16_t>{-5, 100});

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// GetComputeType 分支矩阵：覆盖同dtype窄化/变号、INT16计算、混合dtype、BOOL/DOUBLE与非法组合的返回码
struct ComputeTypeCase {
    aclDataType selfDtype;
    aclDataType otherDtype;
    aclDataType outDtype;
    aclnnStatus expected;
    const char* branch; // GetComputeType 命中的分支
    const char* note;   // 预期 computeType
};

// 分支矩阵用例：仅断言 GetWorkspaceSize 返回码，数值语义由 ST 上板用例验证
class MinimumComputeTypeMatrix : public l2_minimum_test, public testing::WithParamInterface<ComputeTypeCase> {};

TEST_P(MinimumComputeTypeMatrix, get_workspace_size_route)
{
    MaxMinSocGuard socGuard;
    const auto& p = GetParam();
    SCOPED_TRACE(testing::Message() << p.branch << " | " << p.note);

    const vector<int64_t> shape = {2, 3};
    const bool isBool = p.selfDtype == ACL_BOOL && p.otherDtype == ACL_BOOL;
    TensorDesc selfTensorDesc(shape, p.selfDtype, ACL_FORMAT_ND);
    TensorDesc otherTensorDesc(shape, p.otherDtype, ACL_FORMAT_ND);
    if (!isBool) {
        selfTensorDesc.ValueRange(-5, 5);
        otherTensorDesc.ValueRange(-5, 5);
    }
    TensorDesc outTensorDesc(shape, p.outDtype, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), p.expected);
}

INSTANTIATE_TEST_SUITE_P(
    RegBaseDtypeMatrix, MinimumComputeTypeMatrix,
    testing::Values(
        // 同 dtype · 不窄化：computeType = inDtype，needOutputCast = false
        ComputeTypeCase{ACL_INT8, ACL_INT8, ACL_INT8, ACL_SUCCESS, "same-dtype", "computeType=INT8, no cast"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_INT32, ACL_SUCCESS, "same-dtype", "computeType=INT32, no cast"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=FLOAT, no cast"},
        // 同 dtype · 整型窄化：按输入类型计算后结果 Cast
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_INT8, ACL_SUCCESS, "same-dtype", "computeType=INT16->cast INT8"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_INT16, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast INT16"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_INT8, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast INT8"},
        ComputeTypeCase{ACL_INT64, ACL_INT64, ACL_INT32, ACL_SUCCESS, "same-dtype", "computeType=INT64->cast INT32"},
        // 同 dtype · 变号（signed->unsigned）：按输入类型计算后结果 Cast
        ComputeTypeCase{ACL_INT8, ACL_INT8, ACL_UINT8, ACL_SUCCESS, "same-dtype", "computeType=INT8->cast UINT8"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_UINT8, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast UINT8"},
        // 同 dtype · INT16：按输入 INT16 计算
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_INT16, ACL_SUCCESS, "same-dtype", "computeType=INT16, no cast"},
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=INT16->cast FLOAT"},
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_INT32, ACL_SUCCESS, "same-dtype", "computeType=INT16->cast INT32"},
        // 同 dtype · 整型->浮点：按输入类型计算后结果 Cast
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast FLOAT"},
        ComputeTypeCase{ACL_INT64, ACL_INT64, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=INT64->cast FLOAT"},
        ComputeTypeCase{ACL_UINT8, ACL_UINT8, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=UINT8->cast FLOAT"},
        // 同 dtype · 浮点->浮点窄化
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_FLOAT16, ACL_SUCCESS, "same-dtype",
                        "computeType=FLOAT->cast FLOAT16"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_BF16, ACL_SUCCESS, "same-dtype", "computeType=FLOAT->cast BF16"},
        // 同 dtype · DOUBLE / BOOL：DOUBLE 保持原类型（AICPU 参考实现支持），BOOL 走 LogicalAnd
        ComputeTypeCase{ACL_DOUBLE, ACL_DOUBLE, ACL_DOUBLE, ACL_SUCCESS, "same-dtype", "computeType=DOUBLE, no cast"},
        ComputeTypeCase{ACL_DOUBLE, ACL_DOUBLE, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=DOUBLE->cast FLOAT"},
        ComputeTypeCase{ACL_BOOL, ACL_BOOL, ACL_BOOL, ACL_SUCCESS, "same-dtype", "computeType=BOOL -> LogicalAnd"},
        // 混合 dtype · 推导 INT16：按 INT16 计算
        ComputeTypeCase{ACL_INT8, ACL_INT16, ACL_INT16, ACL_SUCCESS, "mixed-dtype",
                        "promote=INT16->computeType=INT32->cast INT16"},
        ComputeTypeCase{ACL_INT16, ACL_INT8, ACL_INT16, ACL_SUCCESS, "mixed-dtype",
                        "promote=INT16->computeType=INT32->cast INT16"},
        ComputeTypeCase{ACL_INT8, ACL_INT16, ACL_INT8, ACL_SUCCESS, "mixed-dtype",
                        "promote=INT16->computeType=INT32->cast INT8"},
        // 混合 dtype · 推导 INT32 / INT64 / FLOAT
        ComputeTypeCase{ACL_INT8, ACL_INT32, ACL_INT32, ACL_SUCCESS, "mixed-dtype", "promote=INT32, no cast"},
        ComputeTypeCase{ACL_INT8, ACL_INT32, ACL_INT64, ACL_SUCCESS, "mixed-dtype", "promote=INT32->cast INT64"},
        ComputeTypeCase{ACL_INT32, ACL_INT64, ACL_INT64, ACL_SUCCESS, "mixed-dtype", "promote=INT64, no cast"},
        ComputeTypeCase{ACL_INT32, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, "mixed-dtype", "promote=FLOAT, no cast"},
        ComputeTypeCase{ACL_INT8, ACL_FLOAT16, ACL_FLOAT, ACL_SUCCESS, "mixed-dtype", "promote=FLOAT16->cast FLOAT"},
        ComputeTypeCase{ACL_BOOL, ACL_INT32, ACL_INT32, ACL_SUCCESS, "mixed-dtype", "promote=INT32, no cast"},
        // 非法组合 · 浮点提升结果不可 Cast 到整型 out
        ComputeTypeCase{ACL_INT32, ACL_FLOAT, ACL_INT32, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "promote=FLOAT cannot cast to INT32"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_INT32, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "FLOAT cannot cast to INT32"},
        ComputeTypeCase{ACL_FLOAT16, ACL_INT8, ACL_INT8, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "promote=FLOAT16 cannot cast to INT8"},
        // 非法组合 · 非 BOOL 提升结果不可 Cast 到 BOOL out
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_BOOL, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "INT32 cannot cast to BOOL"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_BOOL, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "FLOAT cannot cast to BOOL"},
        // 非法组合 · dtype 不在支持列表
        ComputeTypeCase{ACL_UINT16, ACL_UINT16, ACL_UINT16, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "UINT16 not in support list"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_UINT16, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "UINT16 out not in support list"}));

// 同 dtype · 0-dim 标量：self 与 other（标量）同为 INT16，走同 dtype 分支按 INT16 计算
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_tensor_int16_scalar_same_dtype)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto otherTensorDesc = TensorDesc({}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto outTensorDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 混合 dtype · 0-dim 标量 + 窄化 out：标量 INT8 与张量 INT16 推导 INT16，结果 Cast 到 INT8
TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_tensor_int8_scalar_narrow)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto otherTensorDesc = TensorDesc({}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto outTensorDesc = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}
