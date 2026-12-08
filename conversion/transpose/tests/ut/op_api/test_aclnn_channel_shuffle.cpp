/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_channel_shuffle.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_channel_shuffle_test : public testing::Test {
protected:
    void SetUp() override
    {
        prevNpuArch_ = GetCurrentPlatformInfo().GetCurNpuArch();
        SetPlatformNpuArch(NpuArch::DAV_3510);
    }

    // 还原进入测试前的 NpuArch，避免污染同进程内后续其他算子的 UT
    void TearDown() override { SetPlatformNpuArch(prevNpuArch_); }

private:
    NpuArch prevNpuArch_ = NpuArch::DAV_2201;
};

namespace {
void VerifyChannelShuffle(const vector<int64_t>& selfShape, const vector<int64_t>& outShape, aclDataType selfDtype,
                          aclDataType outDtype, int64_t groups, aclnnStatus expectRet, aclFormat fmt = ACL_FORMAT_ND,
                          bool expectZeroWorkspace = false)
{
    auto self = TensorDesc(selfShape, selfDtype, fmt);
    auto out = TensorDesc(outShape, outDtype, fmt);
    auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(self, groups), OUTPUT(out));
    uint64_t workspaceSize = expectZeroWorkspace ? 1U : 0U;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expectRet)
        << "selfDtype=" << selfDtype << ", outDtype=" << outDtype << ", groups=" << groups << ", fmt=" << fmt;
    if (expectZeroWorkspace && expectRet == ACL_SUCCESS) {
        EXPECT_EQ(workspaceSize, 0U);
    }
}
} // namespace

// 覆盖全部支持的数据类型（float16/float/double/bf16/int8/uint8/int16/int32/int64/bool/complex64/complex128）
TEST_F(l2_channel_shuffle_test, case_supported_dtypes)
{
    const initializer_list<aclDataType> supportedDtypes = {
        ACL_BF16,  ACL_FLOAT16, ACL_FLOAT, ACL_DOUBLE, ACL_UINT8,     ACL_INT8,
        ACL_INT16, ACL_INT32,   ACL_INT64, ACL_BOOL,   ACL_COMPLEX64, ACL_COMPLEX128,
    };
    for (aclDataType dtype : supportedDtypes) {
        VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, dtype, dtype, 2, ACL_SUCCESS);
    }
}

// 覆盖合法维数边界（3D ~ 7D）与 groups 边界（1 与 channels）
TEST_F(l2_channel_shuffle_test, case_valid_dims_and_groups)
{
    VerifyChannelShuffle({2, 4, 3}, {2, 4, 3}, ACL_FLOAT, ACL_FLOAT, 1, ACL_SUCCESS);
    VerifyChannelShuffle({2, 4, 3}, {2, 4, 3}, ACL_FLOAT, ACL_FLOAT, 2, ACL_SUCCESS);
    VerifyChannelShuffle({2, 4, 3}, {2, 4, 3}, ACL_FLOAT, ACL_FLOAT, 4, ACL_SUCCESS);
    VerifyChannelShuffle({2, 6, 2, 2, 2}, {2, 6, 2, 2, 2}, ACL_FLOAT16, ACL_FLOAT16, 3, ACL_SUCCESS);
    VerifyChannelShuffle({1, 4, 2, 2, 2, 2, 2}, {1, 4, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FLOAT, 4, ACL_SUCCESS);
}

// 覆盖非 ND 格式（NCHW）
TEST_F(l2_channel_shuffle_test, case_nchw_format)
{
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_FLOAT, ACL_FLOAT, 2, ACL_SUCCESS, ACL_FORMAT_NCHW);
}

// 覆盖非连续输入与非连续输出（验证 Contiguous 与 ViewCopy 链路）
TEST_F(l2_channel_shuffle_test, case_non_contiguous_in_out)
{
    auto nonContigSelf = TensorDesc({1, 4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {16, 4, 1, 2}, 0, {1, 4, 2, 2});
    auto nonContigOut = TensorDesc({1, 4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND, {16, 4, 1, 2}, 0, {1, 4, 2, 2});
    auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(nonContigSelf, static_cast<int64_t>(2)), OUTPUT(nonContigOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 空 tensor 场景：校验返回成功且 workspaceSize 清零
TEST_F(l2_channel_shuffle_test, case_empty_tensor)
{
    VerifyChannelShuffle({1, 4, 0, 2}, {1, 4, 0, 2}, ACL_FLOAT, ACL_FLOAT, 2, ACL_SUCCESS, ACL_FORMAT_ND, true);
}

// 特殊 NpuArch：DAV_2201 下保持正常
TEST_F(l2_channel_shuffle_test, case_arch_dav2201)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_BF16, ACL_BF16, 2, ACL_SUCCESS);
}

// self 空指针
TEST_F(l2_channel_shuffle_test, case_self_nullptr)
{
    auto self = nullptr;
    auto out = TensorDesc({1, 4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t groups = 2;

    auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(self, groups), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

// out 空指针
TEST_F(l2_channel_shuffle_test, case_out_nullptr)
{
    auto self = TensorDesc({1, 4, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = nullptr;
    int64_t groups = 2;

    auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(self, groups), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

// 非法 groups（<= 0 或不能整除 channels）
TEST_F(l2_channel_shuffle_test, case_invalid_groups)
{
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_FLOAT, ACL_FLOAT, 0, ACLNN_ERR_PARAM_INVALID);
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_FLOAT, ACL_FLOAT, -1, ACLNN_ERR_PARAM_INVALID);
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_FLOAT, ACL_FLOAT, 3, ACLNN_ERR_PARAM_INVALID);
}

// 维数越界（> 7 或 < 3）
TEST_F(l2_channel_shuffle_test, case_invalid_dims)
{
    VerifyChannelShuffle({1, 4, 2, 2, 2, 2, 2, 2}, {1, 4, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FLOAT, 2,
                         ACLNN_ERR_PARAM_INVALID);
    VerifyChannelShuffle({1, 4}, {1, 4}, ACL_FLOAT, ACL_FLOAT, 2, ACLNN_ERR_PARAM_INVALID);
}

// dtype 不一致与不支持的 dtype
TEST_F(l2_channel_shuffle_test, case_invalid_dtype)
{
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_FLOAT, ACL_FLOAT16, 2, ACLNN_ERR_PARAM_INVALID);
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 2, 2}, ACL_UINT16, ACL_UINT16, 2, ACLNN_ERR_PARAM_INVALID);
}

// shape 不一致（含单侧空 tensor）
TEST_F(l2_channel_shuffle_test, case_invalid_shape)
{
    VerifyChannelShuffle({1, 4, 2, 2}, {1, 4, 4, 1}, ACL_FLOAT, ACL_FLOAT, 2, ACLNN_ERR_PARAM_INVALID);
    VerifyChannelShuffle({1, 4, 0, 2}, {1, 4, 2, 2}, ACL_FLOAT, ACL_FLOAT, 2, ACLNN_ERR_PARAM_INVALID);
}
