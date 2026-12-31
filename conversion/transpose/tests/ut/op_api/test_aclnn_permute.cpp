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

#include "../../../op_api/aclnn_permute.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_transpose_permute_test : public testing::Test {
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
void VerifyPermute(const vector<int64_t>& selfShape, const vector<int64_t>& dimsVec, const vector<int64_t>& outShape,
                   aclDataType selfDtype, aclDataType outDtype, aclnnStatus expectRet, aclFormat fmt = ACL_FORMAT_ND,
                   bool expectZeroWorkspace = false)
{
    auto self = TensorDesc(selfShape, selfDtype, fmt);
    auto dims = IntArrayDesc(dimsVec);
    auto out = TensorDesc(outShape, outDtype, fmt);
    auto ut = OP_API_UT(aclnnPermute, INPUT(self, dims), OUTPUT(out));
    uint64_t workspaceSize = expectZeroWorkspace ? 1U : 0U;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expectRet)
        << "rank=" << selfShape.size() << ", selfDtype=" << selfDtype << ", outDtype=" << outDtype << ", fmt=" << fmt;
    if (expectZeroWorkspace && expectRet == ACL_SUCCESS) {
        EXPECT_EQ(workspaceSize, 0U);
    }
}
} // namespace

// 覆盖常规支持的数据类型（在默认 DAV_3510 下包含 BF16）
TEST_F(l2_transpose_permute_test, case_supported_dtypes)
{
    const initializer_list<aclDataType> supportedDtypes = {
        ACL_FLOAT,  ACL_FLOAT16, ACL_INT8, ACL_INT16,  ACL_INT32,     ACL_INT64,      ACL_UINT8, ACL_UINT16,
        ACL_UINT32, ACL_UINT64,  ACL_BOOL, ACL_DOUBLE, ACL_COMPLEX64, ACL_COMPLEX128, ACL_BF16,
    };
    for (aclDataType dtype : supportedDtypes) {
        VerifyPermute({4, 2}, {1, 0}, {2, 4}, dtype, dtype, ACL_SUCCESS);
    }
}

// 覆盖 1D ~ 8D 转置
TEST_F(l2_transpose_permute_test, case_ranks_1d_to_8d)
{
    VerifyPermute({6}, {0}, {6}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({2, 3, 4}, {0, 2, 1}, {2, 4, 3}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({2, 3, 4, 5}, {0, 2, 1, 3}, {2, 4, 3, 5}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({2, 2, 3, 4, 5}, {0, 1, 2, 4, 3}, {2, 2, 3, 5, 4}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({1, 2, 3, 4, 5, 6}, {0, 1, 2, 3, 5, 4}, {1, 2, 3, 4, 6, 5}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({1, 2, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 6, 5}, {1, 2, 3, 4, 5, 7, 6}, ACL_FLOAT, ACL_FLOAT,
                  ACL_SUCCESS);
    VerifyPermute({1, 2, 3, 4, 5, 6, 7, 8}, {0, 1, 2, 3, 4, 5, 7, 6}, {1, 2, 3, 4, 5, 6, 8, 7}, ACL_FLOAT, ACL_FLOAT,
                  ACL_SUCCESS);
}

// 0D 标量：全支持 dtype 与 NCHW 格式
TEST_F(l2_transpose_permute_test, case_0d_scalar_supported_dtypes)
{
    const initializer_list<aclDataType> scalarDtypes = {
        ACL_FLOAT,  ACL_FLOAT16, ACL_INT8, ACL_INT16,  ACL_INT32,     ACL_INT64,      ACL_UINT8, ACL_UINT16,
        ACL_UINT32, ACL_UINT64,  ACL_BOOL, ACL_DOUBLE, ACL_COMPLEX64, ACL_COMPLEX128, ACL_BF16,
    };
    for (aclDataType dtype : scalarDtypes) {
        VerifyPermute({}, {}, {}, dtype, dtype, ACL_SUCCESS);
    }
    VerifyPermute({}, {}, {}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, ACL_FORMAT_NCHW);
}

// 0D 标量：带 storageOffset 的 0D 视图
TEST_F(l2_transpose_permute_test, case_0d_scalar_offset_view)
{
    auto offsetSelf = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND, {}, 7, {10});
    auto emptyDims = IntArrayDesc(vector<int64_t>{});
    auto offsetOut = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND, {}, 4, {6});
    auto ut = OP_API_UT(aclnnPermute, INPUT(offsetSelf, emptyDims), OUTPUT(offsetOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 0D 标量：原地 self == out 同一张量指针
TEST_F(l2_transpose_permute_test, case_0d_scalar_inplace)
{
    auto inplaceScalar = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto emptyDims = IntArrayDesc(vector<int64_t>{}).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    aclnnStatus aclRet = aclnnPermuteGetWorkspaceSize(inplaceScalar.get(), emptyDims.get(), inplaceScalar.get(),
                                                      &workspaceSize, &executor);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
    if (executor != nullptr) {
        delete executor;
    }
}

// 0D 标量：非法入参组合
TEST_F(l2_transpose_permute_test, case_0d_scalar_invalid_params)
{
    VerifyPermute({}, {0}, {}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({}, {}, {1}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({1}, {}, {}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({}, {}, {}, ACL_FLOAT, ACL_INT32, ACLNN_ERR_PARAM_INVALID);
}

// 0D 标量：DAV_2002 不支持 BF16
TEST_F(l2_transpose_permute_test, case_0d_scalar_arch_dav2002_bf16_unsupported)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    VerifyPermute({}, {}, {}, ACL_BF16, ACL_BF16, ACLNN_ERR_PARAM_INVALID);
}

// 覆盖常用 3D 与 4D 轴重排组合
TEST_F(l2_transpose_permute_test, case_3d_and_4d_permutations)
{
    struct PermCase {
        vector<int64_t> inShape;
        vector<int64_t> perm;
        vector<int64_t> outShape;
    };
    const vector<PermCase> cases = {
        {{2, 3, 4}, {0, 2, 1}, {2, 4, 3}},          {{2, 3, 4}, {1, 0, 2}, {3, 2, 4}},
        {{2, 3, 4}, {2, 0, 1}, {4, 2, 3}},          {{2, 3, 4}, {2, 1, 0}, {4, 3, 2}},
        {{2, 3, 4}, {1, 2, 0}, {3, 4, 2}},          {{2, 3, 4}, {0, 1, 2}, {2, 3, 4}},
        {{2, 3, 4, 5}, {3, 0, 1, 2}, {5, 2, 3, 4}}, {{2, 3, 4, 5}, {0, 1, 3, 2}, {2, 3, 5, 4}},
        {{2, 3, 4, 5}, {0, 3, 1, 2}, {2, 5, 3, 4}}, {{2, 3, 4, 5}, {1, 0, 3, 2}, {3, 2, 5, 4}},
        {{2, 3, 4, 5}, {2, 1, 0, 3}, {4, 3, 2, 5}}, {{2, 3, 4, 5}, {3, 2, 1, 0}, {5, 4, 3, 2}},
    };
    for (const auto& c : cases) {
        VerifyPermute(c.inShape, c.perm, c.outShape, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    }
}

// 覆盖负轴与正负混合轴
TEST_F(l2_transpose_permute_test, case_negative_dims)
{
    VerifyPermute({4, 2, 3}, {-1, -2, -3}, {3, 2, 4}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({2, 3, 4}, {-3, 2, -2}, {2, 4, 3}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
}

// 覆盖恒等置换与边界 shape
TEST_F(l2_transpose_permute_test, case_identity_and_boundary_shapes)
{
    VerifyPermute({4, 2}, {0, 1}, {4, 2}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({1, 1}, {1, 0}, {1, 1}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({1, 4}, {1, 0}, {4, 1}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({100, 200}, {1, 0}, {200, 100}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
    VerifyPermute({1000, 1000}, {1, 0}, {1000, 1000}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS);
}

// 覆盖空 tensor（校验返回成功且 workspaceSize 清零）
TEST_F(l2_transpose_permute_test, case_empty_tensor)
{
    VerifyPermute({4, 0, 2}, {0, 2, 1}, {4, 2, 0}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, ACL_FORMAT_ND, true);
    VerifyPermute({0}, {0}, {0}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, ACL_FORMAT_ND, true);
    // 空 tensor + 负 dim：覆盖 ProcessEmptyTensor 的负值转正分支
    VerifyPermute({4, 0, 2}, {-1, -3, -2}, {2, 4, 0}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, ACL_FORMAT_ND, true);
}

// 覆盖非 ND 格式（NCHW）
TEST_F(l2_transpose_permute_test, case_nchw_format)
{
    VerifyPermute({2, 3, 4, 5}, {0, 2, 3, 1}, {2, 4, 5, 3}, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, ACL_FORMAT_NCHW);
}

// 覆盖非连续输入与非连续输出 view
TEST_F(l2_transpose_permute_test, case_non_contiguous_in_out)
{
    auto nonContigSelf = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
    auto dims = IntArrayDesc(vector<int64_t>{1, 0});
    auto nonContigOut = TensorDesc({3, 2}, ACL_FLOAT, ACL_FORMAT_ND, {1, 3}, 0, {2, 3});
    auto ut = OP_API_UT(aclnnPermute, INPUT(nonContigSelf, dims), OUTPUT(nonContigOut));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 特殊 NpuArch：DAV_3510 支持 BF16
TEST_F(l2_transpose_permute_test, case_arch_dav3510_bf16)
{
    SetPlatformNpuArch(NpuArch::DAV_3510);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_BF16, ACL_BF16, ACL_SUCCESS);
}

// 特殊 NpuArch：DAV_2201 支持 BF16 与专属 TransposeV2AiCore 3D/4D 路径（021 / 102 / 0213）
TEST_F(l2_transpose_permute_test, case_arch_dav2201_bf16_and_transpose_v2)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_BF16, ACL_BF16, ACL_SUCCESS);
    VerifyPermute({2, 4, 4}, {0, 2, 1}, {2, 4, 4}, ACL_FLOAT16, ACL_FLOAT16, ACL_SUCCESS);
    VerifyPermute({1024, 32, 32}, {1, 0, 2}, {32, 1024, 32}, ACL_FLOAT16, ACL_FLOAT16, ACL_SUCCESS);
    VerifyPermute({2, 2, 4, 4}, {0, 2, 1, 3}, {2, 4, 2, 4}, ACL_FLOAT16, ACL_FLOAT16, ACL_SUCCESS);
}

// 特殊 NpuArch：DAV_9201 支持 BF16
TEST_F(l2_transpose_permute_test, case_arch_dav9201_bf16)
{
    SetPlatformNpuArch(NpuArch::DAV_9201);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_BF16, ACL_BF16, ACL_SUCCESS);
}

// 特殊 NpuArch：DAV_3003（Kirin）int64 回退 AiCpu 路径与拒绝 BF16
TEST_F(l2_transpose_permute_test, case_arch_dav3003_kirin_aicpu_and_bf16)
{
    SetPlatformNpuArch(NpuArch::DAV_3003);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_INT64, ACL_INT64, ACL_SUCCESS);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_BF16, ACL_BF16, ACLNN_ERR_PARAM_INVALID);
}

// 特殊 NpuArch：DAV_2002 不支持 BF16
TEST_F(l2_transpose_permute_test, case_arch_dav2002_bf16_unsupported)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_BF16, ACL_BF16, ACLNN_ERR_PARAM_INVALID);
}

// 空指针校验
TEST_F(l2_transpose_permute_test, case_nullptr_params)
{
    auto validSelf = TensorDesc({4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto validDims = IntArrayDesc(vector<int64_t>{1, 0});
    auto validOut = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    uint64_t workspaceSize = 0;

    auto utSelfNull = OP_API_UT(aclnnPermute, INPUT(nullptr, validDims), OUTPUT(validOut));
    EXPECT_EQ(utSelfNull.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto utDimsNull = OP_API_UT(aclnnPermute, INPUT(validSelf, nullptr), OUTPUT(validOut));
    EXPECT_EQ(utDimsNull.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto utOutNull = OP_API_UT(aclnnPermute, INPUT(validSelf, validDims), OUTPUT(nullptr));
    EXPECT_EQ(utOutNull.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

// 非法 dims 长度、范围、重复与超维数校验
TEST_F(l2_transpose_permute_test, case_invalid_dims)
{
    VerifyPermute({4, 2}, {1}, {2, 4}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2}, {1, 3}, {2, 4}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2}, {1, -3}, {2, 4}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2, 3}, {0, 0, 1}, {4, 4, 2}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2}, {-1, 1}, {2, 4}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({1, 2, 3, 1, 2, 3, 1, 2, 3}, {0, 1, 2, 3, 4, 5, 6, 7, 8}, {1, 2, 3, 1, 2, 3, 1, 2, 3}, ACL_FLOAT,
                  ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
}

// 非法 shape 与 dtype 校验
TEST_F(l2_transpose_permute_test, case_invalid_shape_and_dtype)
{
    VerifyPermute({4, 2}, {1, 0}, {3, 4}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2}, {1, 0, 2}, {2, 4, 1}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_FLOAT, ACL_INT32, ACLNN_ERR_PARAM_INVALID);
    VerifyPermute({4, 2}, {1, 0}, {2, 4}, ACL_STRING, ACL_STRING, ACLNN_ERR_PARAM_INVALID);
}

// 空输入搭配非空输出：空输入 permute 后必然为空，与传入的非空 out 形状不一致，
// 由 CheckShapeAndScalarSame 拦截，返回 ACLNN_ERR_PARAM_INVALID
TEST_F(l2_transpose_permute_test, case_empty_input_non_empty_output)
{
    VerifyPermute({4, 0, 2}, {0, 2, 1}, {4, 2, 1}, ACL_FLOAT, ACL_FLOAT, ACLNN_ERR_PARAM_INVALID);
}
