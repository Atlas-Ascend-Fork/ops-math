/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <vector>
#include <gtest/gtest.h>

#include "conversion/npu_format_cast/op_host/op_api/aclnn_npu_format_cast.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
using Dims = std::vector<int64_t>;
constexpr int64_t FRACTAL_N0 = 16;
constexpr int64_t C0_2 = 2;
constexpr int64_t C0_4 = 4;
constexpr int64_t C0_8 = 8;
constexpr int64_t C0_16 = 16;
constexpr int64_t C0_32 = 32;
constexpr int64_t C0_64 = 64;

class NpuFormatCastRegBaseTest : public testing::TestWithParam<NpuArch> {
protected:
    void SetUp() override { op::SetPlatformNpuArch(GetParam()); }
    void TearDown() override { op::SetPlatformSocVersion(previousSoc_); }

private:
    const op::SocVersion previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
};

INSTANTIATE_TEST_SUITE_P(Ascend950, NpuFormatCastRegBaseTest, testing::Values(NpuArch::DAV_3510));
INSTANTIATE_TEST_SUITE_P(Ascend960, NpuFormatCastRegBaseTest, testing::Values(NpuArch::DAV_9201));

void CheckQuery(const aclTensor* src, aclFormat requested, int dtype, aclFormat expectedFormat, const Dims& expected)
{
    int64_t* shape = nullptr;
    uint64_t rank = 0;
    int format = ACL_FORMAT_UNDEFINED;
    const auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(src, requested, dtype, &shape, &rank, &format);
    const std::unique_ptr<int64_t[]> storage(shape);
    ASSERT_EQ(ret, ACLNN_SUCCESS);
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(rank, expected.size());
    EXPECT_EQ(Dims(shape, shape + rank), expected);
    EXPECT_EQ(format, expectedFormat);
}

void RejectQuery(const aclTensor* src, int dtype, int requested = ACL_FORMAT_FRACTAL_NZ,
                 aclnnStatus expected = ACLNN_ERR_PARAM_INVALID)
{
    int64_t* shape = nullptr;
    uint64_t rank = 0;
    int format = ACL_FORMAT_UNDEFINED;
    const auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(src, requested, dtype, &shape, &rank, &format);
    const std::unique_ptr<int64_t[]> storage(shape);
    EXPECT_EQ(ret, expected);
    EXPECT_EQ(shape, nullptr);
    EXPECT_EQ(rank, 0U);
}

void CheckWorkspace(const aclTensor* src, aclTensor* dst, aclnnStatus expected)
{
    uint64_t workspace = 0;
    aclOpExecutor* executor = nullptr;
    const auto ret = aclnnNpuFormatCastGetWorkspaceSize(src, dst, &workspace, &executor);
    if (ret != expected && executor != nullptr) {
        aclDestroyAclOpExecutor(executor);
    }
    ASSERT_EQ(ret, expected);
    if (expected == ACLNN_SUCCESS) {
        ASSERT_NE(executor, nullptr);
        EXPECT_EQ(aclnnNpuFormatCast(nullptr, workspace, executor, nullptr), ACLNN_SUCCESS);
    } else {
        EXPECT_EQ(executor, nullptr);
    }
}

TEST_P(NpuFormatCastRegBaseTest, NzToNdDtypeAndBlockSize)
{
    const struct {
        aclDataType dtype;
        aclFormat format;
        int64_t c0;
    } cases[] = {
        {ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, C0_64},   {ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, C0_32},
        {ACL_INT8, ACL_FORMAT_FRACTAL_NZ, C0_32},          {ACL_INT8, ACL_FORMAT_FRACTAL_NZ_C0_16, C0_16},
        {ACL_INT8, ACL_FORMAT_FRACTAL_NZ_C0_32, C0_32},    {ACL_UINT8, ACL_FORMAT_FRACTAL_NZ, C0_32},
        {ACL_UINT8, ACL_FORMAT_FRACTAL_NZ_C0_16, C0_16},   {ACL_UINT8, ACL_FORMAT_FRACTAL_NZ_C0_32, C0_32},
        {ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, C0_32}, {ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, C0_16},
        {ACL_BF16, ACL_FORMAT_FRACTAL_NZ, C0_16},          {ACL_INT32, ACL_FORMAT_FRACTAL_NZ, C0_8},
        {ACL_INT32, ACL_FORMAT_FRACTAL_NZ_C0_2, C0_2},     {ACL_INT32, ACL_FORMAT_FRACTAL_NZ_C0_4, C0_4},
        {ACL_INT32, ACL_FORMAT_FRACTAL_NZ_C0_16, C0_16},   {ACL_INT32, ACL_FORMAT_FRACTAL_NZ_C0_32, C0_32},
        {ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, C0_8},          {ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ_C0_2, C0_2},
        {ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ_C0_4, C0_4},     {ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ_C0_16, C0_16},
        {ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ_C0_32, C0_32},
    };
    const Dims view{2, 17, 66};
    for (const auto& tc : cases) {
        SCOPED_TRACE(testing::Message() << "dtype=" << tc.dtype << ", format=" << tc.format);
        const Dims nz{2, (view.back() - 1) / tc.c0 + 1, 2, FRACTAL_N0, tc.c0};
        auto src = TensorDesc(view, tc.dtype, tc.format, {}, 0, nz).ToAclType();
        ASSERT_NO_FATAL_FAILURE(CheckQuery(src.get(), ACL_FORMAT_ND, -1, ACL_FORMAT_ND, view));
        auto dst = TensorDesc(view, tc.dtype, ACL_FORMAT_ND).ToAclType();
        CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS);
    }
}

TEST_P(NpuFormatCastRegBaseTest, NzToNdRejectsMismatchedBatchAndBlocksAfterQuery)
{
    const Dims view{2, 17, 33};
    // 先保证 C0 合法、查询成功，再独立校验秩、批次、C1 和 N1。
    for (const auto& nz : {Dims{3, 2, FRACTAL_N0, C0_16}, Dims{1, 3, 2, FRACTAL_N0, C0_16},
                           Dims{2, 2, 2, FRACTAL_N0, C0_16}, Dims{2, 3, 1, FRACTAL_N0, C0_16}}) {
        SCOPED_TRACE(testing::PrintToString(nz));
        auto src = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, nz).ToAclType();
        ASSERT_NO_FATAL_FAILURE(CheckQuery(src.get(), ACL_FORMAT_ND, -1, ACL_FORMAT_ND, view));
        auto dst = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(NpuFormatCastRegBaseTest, NonQuantMatmulChecksKAndRank)
{
    for (const auto& view : {Dims{1, 33}, Dims{2, 2, 2, 2, 2, 17, 33}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        auto src = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        RejectQuery(src.get(), -1);
    }
    auto src = TensorDesc({2, 2, 2, 2, 17, 33}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, {2, 2, 2, 2, 3, 2, FRACTAL_N0, C0_16});
}

TEST_P(NpuFormatCastRegBaseTest, RejectsUnsupportedNzDtypePairAfterSuccessfulQuery)
{
    const Dims view{17, 33};
    auto src = TensorDesc(view, ACL_BF16, ACL_FORMAT_FRACTAL_NZ_C0_16, {}, 0, {3, 2, FRACTAL_N0, C0_16}).ToAclType();
    ASSERT_NO_FATAL_FAILURE(CheckQuery(src.get(), ACL_FORMAT_ND, -1, ACL_FORMAT_ND, view));
    auto dst = TensorDesc(view, ACL_BF16, ACL_FORMAT_ND).ToAclType();
    CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(NpuFormatCastRegBaseTest, Hifloat4SourceOnlySupportedOn960)
{
    auto src = TensorDesc({17, 66}, ACL_HIFLOAT4, ACL_FORMAT_ND).ToAclType();
    if (GetParam() == NpuArch::DAV_3510) {
        RejectQuery(src.get(), -1);
        return;
    }
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, {2, 2, FRACTAL_N0, C0_64});
}

TEST_P(NpuFormatCastRegBaseTest, AdditionalDtypeControlsNzFormat)
{
    auto src = TensorDesc({2, 17, 65}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, ACL_BF16, ACL_FORMAT_FRACTAL_NZ_C0_16, {2, 5, 2, FRACTAL_N0, C0_16});
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, ACL_INT8, ACL_FORMAT_FRACTAL_NZ_C0_32, {2, 3, 2, FRACTAL_N0, C0_32});
    RejectQuery(src.get(), ACL_UINT8);
}

TEST_P(NpuFormatCastRegBaseTest, E8m0PreservesPrefixAndRoundsUpN)
{
    auto ncl = TensorDesc({3, 17, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_NCL).ToAclType();
    CheckQuery(ncl.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, {2, 3, FRACTAL_N0, C0_2});
    const Dims view{5, 3, 17, 2};
    auto src = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, {5, 2, 3, FRACTAL_N0, C0_2});
    for (const auto& nz :
         {Dims{4, 2, 3, FRACTAL_N0, C0_2}, Dims{5, 1, 3, FRACTAL_N0, C0_2}, Dims{5, 2, 3, FRACTAL_N0, 1},
          Dims{2, 3, FRACTAL_N0, C0_2}, Dims{5, 2, 2, FRACTAL_N0, C0_2}, Dims{5, 2, 3, 8, C0_2}}) {
        SCOPED_TRACE(testing::PrintToString(nz));
        auto dst = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, {}, 0, nz).ToAclType();
        CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
    }
    auto dst = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, {}, 0, {5, 2, 3, FRACTAL_N0, C0_2}).ToAclType();
    CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, RejectsInvalidE8m0Shape)
{
    for (const auto& view : {Dims{3, 2}, Dims{3, 0, 2}, Dims{3, 17, 1}, Dims{2, 5, 3, 17, 2}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        auto src = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
        RejectQuery(src.get(), -1);
    }
}

TEST_P(NpuFormatCastRegBaseTest, ExplicitC016RejectsStridedNdSource)
{
    const struct {
        Dims strides;
        aclnnStatus expected;
    } cases[] = {
        {{128, 1}, ACLNN_SUCCESS},
        {{256, 2}, ACLNN_ERR_PARAM_INVALID},
        {{1, 64}, ACLNN_ERR_PARAM_INVALID},
    };
    for (const auto& [strides, expected] : cases) {
        SCOPED_TRACE(testing::PrintToString(strides));
        auto src = TensorDesc({64, 128}, ACL_INT32, ACL_FORMAT_ND, strides, 0, {64, 256}).ToAclType();
        auto dst = TensorDesc({64, 128}, ACL_INT32, ACL_FORMAT_FRACTAL_NZ_C0_16, {}, 0, {8, 4, FRACTAL_N0, C0_16})
                       .ToAclType();
        CheckWorkspace(src.get(), dst.get(), expected);
    }
}

TEST_P(NpuFormatCastRegBaseTest, RejectsNullWorkspaceTensors)
{
    auto nd = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    CheckWorkspace(nullptr, nd.get(), ACLNN_ERR_PARAM_NULLPTR);
    CheckWorkspace(nd.get(), nullptr, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(NpuFormatCastRegBaseTest, RejectsInvalidNzArguments)
{
    auto nd = TensorDesc({17, 33}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    RejectQuery(nd.get(), ACL_DOUBLE);
    RejectQuery(nd.get(), -1, ACL_FORMAT_UNDEFINED);
    auto invalid = TensorDesc({17, 33}, ACL_DOUBLE, ACL_FORMAT_ND).ToAclType();
    RejectQuery(invalid.get(), -1);
    auto nz = TensorDesc({17, 33}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 2, FRACTAL_N0, C0_16}).ToAclType();
    CheckWorkspace(invalid.get(), nz.get(), ACLNN_ERR_PARAM_INVALID);
    auto out = TensorDesc({17, 33}, ACL_DOUBLE, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 2, FRACTAL_N0, C0_16}).ToAclType();
    CheckWorkspace(nd.get(), out.get(), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(NpuFormatCastRegBaseTest, RejectsIncompatibleNdToNzFormatsAndRanks)
{
    const struct {
        Dims view;
        aclFormat format;
        aclDataType dtype;
        Dims storage;
    } cases[] = {
        {{2, 3, 17, 33}, ACL_FORMAT_NCHW, ACL_FLOAT16, {2, 3, 3, 2, FRACTAL_N0, C0_16}},
        {{2, 17, 33}, ACL_FORMAT_NCL, ACL_INT32, {2, 5, 2, FRACTAL_N0, C0_8}},
        {{2, 3, 17, 33}, ACL_FORMAT_ND, ACL_INT32, {2, 3, 5, 2, FRACTAL_N0, C0_8}},
        {{17, 33}, ACL_FORMAT_ND, ACL_INT32, {1, 1, 5, 2, FRACTAL_N0, C0_8}},
        {{17, 33}, ACL_FORMAT_ND, ACL_FLOAT16, {2, FRACTAL_N0, C0_16}},
        {{33}, ACL_FORMAT_ND, ACL_INT8, {2, 1, FRACTAL_N0, C0_32}},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(testing::PrintToString(tc.storage));
        auto src = TensorDesc(tc.view, tc.dtype, tc.format).ToAclType();
        auto dst = TensorDesc(tc.view, tc.dtype, ACL_FORMAT_FRACTAL_NZ, {}, 0, tc.storage).ToAclType();
        CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(NpuFormatCastRegBaseTest, E8m0ChecksWorkspaceIndependentlyOfShapeQuery)
{
    auto dst = TensorDesc({3, 16, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, {}, 0, {1, 3, FRACTAL_N0, C0_2})
                   .ToAclType();
    for (const auto& view : {Dims{16, 2}, Dims{3, 0, 2}, Dims{3, 16, 1}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        auto src = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
        CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
    }
    auto src = TensorDesc({3, 16, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, RejectsUnsupportedLayoutsEvenWhenShapeCanBeInferred)
{
    // 950/960 不支持以下布局对，但公共查询接口仍可推导形状。
    const struct {
        aclFormat plain;
        aclFormat blocked;
        Dims view;
        Dims storage;
    } cases[] = {
        {ACL_FORMAT_NCHW, ACL_FORMAT_NC1HWC0, {17, 33, 2, 3}, {17, 3, 2, 3, C0_16}},
        {ACL_FORMAT_NHWC, ACL_FORMAT_NC1HWC0, {17, 2, 3, 33}, {17, 3, 2, 3, C0_16}},
        {ACL_FORMAT_NCHW, ACL_FORMAT_FRACTAL_Z, {17, 33, 2, 3}, {18, 2, FRACTAL_N0, C0_16}},
        {ACL_FORMAT_HWCN, ACL_FORMAT_FRACTAL_Z, {2, 3, 33, 17}, {18, 2, FRACTAL_N0, C0_16}},
        {ACL_FORMAT_NCDHW, ACL_FORMAT_NDC1HWC0, {17, 33, 5, 2, 3}, {17, 5, 3, 2, 3, C0_16}},
        {ACL_FORMAT_NDHWC, ACL_FORMAT_NDC1HWC0, {17, 5, 2, 3, 33}, {17, 5, 3, 2, 3, C0_16}},
        {ACL_FORMAT_NCDHW, ACL_FRACTAL_Z_3D, {17, 33, 5, 2, 3}, {90, 2, FRACTAL_N0, C0_16}},
        {static_cast<aclFormat>(op::Format::FORMAT_DHWCN),
         ACL_FRACTAL_Z_3D,
         {5, 2, 3, 33, 17},
         {90, 2, FRACTAL_N0, C0_16}},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(testing::Message() << tc.plain << " <-> " << tc.blocked);
        auto badPlain = TensorDesc({2, 3, 4}, ACL_FLOAT16, tc.plain).ToAclType();
        auto badBlocked = TensorDesc({2, 3, 4}, ACL_FLOAT16, tc.blocked, {}, 0, tc.storage).ToAclType();
        RejectQuery(badPlain.get(), -1, tc.blocked, ACLNN_ERR_RUNTIME_ERROR);
        RejectQuery(badBlocked.get(), -1, tc.plain, ACLNN_ERR_RUNTIME_ERROR);

        auto plain = TensorDesc(tc.view, ACL_FLOAT16, tc.plain).ToAclType();
        auto blocked = TensorDesc(tc.view, ACL_FLOAT16, tc.blocked, {}, 0, tc.storage).ToAclType();
        RejectQuery(plain.get(), -1, ACL_FORMAT_NCL, ACLNN_ERR_RUNTIME_ERROR);
        RejectQuery(blocked.get(), -1, ACL_FORMAT_NCL, ACLNN_ERR_RUNTIME_ERROR);
        ASSERT_NO_FATAL_FAILURE(CheckQuery(plain.get(), tc.blocked, -1, tc.blocked, tc.storage));
        CheckWorkspace(plain.get(), blocked.get(), ACLNN_ERR_INNER_NULLPTR);

        // GetWorkspaceSize 可能修改张量视图，逆向测试独立构造输入。
        auto src = TensorDesc(tc.view, ACL_FLOAT16, tc.blocked, {}, 0, tc.storage).ToAclType();
        auto dst = TensorDesc(tc.view, ACL_FLOAT16, tc.plain).ToAclType();
        // 反向查询成功后，执行阶段仍须拒绝不支持的格式。
        int64_t* shape = nullptr;
        uint64_t rank = 0;
        int format = ACL_FORMAT_UNDEFINED;
        auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(src.get(), tc.plain, -1, &shape, &rank, &format);
        const std::unique_ptr<int64_t[]> storage(shape);
        ASSERT_EQ(ret, ACLNN_SUCCESS);
        ASSERT_NE(shape, nullptr);
        ASSERT_EQ(rank, tc.view.size());
        EXPECT_EQ(format, tc.plain);
        // NHWC 逆向查询的轴顺序存在差异，不将现有顺序固定为预期。
        if (tc.plain != ACL_FORMAT_NHWC) {
            EXPECT_EQ(Dims(shape, shape + rank), tc.view);
        }
        CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_INNER_NULLPTR);
    }
}

TEST_P(NpuFormatCastRegBaseTest, QuantizedQueryChecksSourceAndAdditionalDtypeTogether)
{
    const Dims view{17, 65};
    auto fp32 = TensorDesc(view, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto int8 = TensorDesc(view, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    for (auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(dtype);
        CheckQuery(fp32.get(), ACL_FORMAT_FRACTAL_NZ, dtype, ACL_FORMAT_FRACTAL_NZ_C0_16, {5, 2, FRACTAL_N0, C0_16});
        CheckQuery(int8.get(), ACL_FORMAT_FRACTAL_NZ, dtype, ACL_FORMAT_FRACTAL_NZ_C0_16, {5, 2, FRACTAL_N0, C0_16});
    }
    for (auto dtype : {ACL_FLOAT8_E4M3FN, ACL_HIFLOAT8, ACL_UINT8}) {
        SCOPED_TRACE(dtype);
        CheckQuery(fp32.get(), ACL_FORMAT_FRACTAL_NZ, dtype, ACL_FORMAT_FRACTAL_NZ_C0_32, {3, 2, FRACTAL_N0, C0_32});
        CheckQuery(int8.get(), ACL_FORMAT_FRACTAL_NZ, dtype, ACL_FORMAT_FRACTAL_NZ_C0_32, {3, 2, FRACTAL_N0, C0_32});
    }
    RejectQuery(fp32.get(), ACL_INT8);
    RejectQuery(int8.get(), ACL_INT32);
    auto highRank = TensorDesc({2, 3, 17, 65}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    RejectQuery(highRank.get(), ACL_FLOAT16);
    auto oneDim = TensorDesc({65}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    RejectQuery(oneDim.get(), -1);
}

TEST_P(NpuFormatCastRegBaseTest, NzToNdRejectsCorruptStorageBeforeExecution)
{
    const Dims view{17, 33};
    for (const auto& nz : {Dims{2, FRACTAL_N0, C0_16}, Dims{3, 2, 0, C0_16}, Dims{3, 2, FRACTAL_N0, C0_32},
                           Dims{1, 1, 1, 1, 1, 3, 2, FRACTAL_N0, C0_16}}) {
        SCOPED_TRACE(testing::PrintToString(nz));
        auto src = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, nz).ToAclType();
        auto dst = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        RejectQuery(src.get(), -1, ACL_FORMAT_ND);
        CheckWorkspace(src.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(NpuFormatCastRegBaseTest, EmptyNzMustMatchLogicalShapeInBothDirections)
{
    const Dims view{0, 33};
    const Dims nz{3, 0, FRACTAL_N0, C0_16};
    auto emptyNd = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto emptyNz = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, nz).ToAclType();
    auto nonempty = TensorDesc({16, 33}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto wrong = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    CheckWorkspace(emptyNz.get(), nonempty.get(), ACLNN_ERR_PARAM_INVALID);
    CheckWorkspace(emptyNz.get(), wrong.get(), ACLNN_ERR_PARAM_INVALID);
    for (const auto& storage : {Dims{3, 0, FRACTAL_N0, C0_8}, Dims{3, 0, 0, C0_16}, Dims{2, 0, FRACTAL_N0, C0_16}}) {
        SCOPED_TRACE(testing::PrintToString(storage));
        auto bad = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, storage).ToAclType();
        CheckWorkspace(emptyNd.get(), bad.get(), ACLNN_ERR_PARAM_INVALID);
    }
    CheckWorkspace(emptyNd.get(), emptyNz.get(), ACLNN_SUCCESS);
    CheckWorkspace(emptyNz.get(), emptyNd.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, UnquantizedFloatUsesEightElementsPerBlock)
{
    const Dims view{17, 65};
    auto src = TensorDesc(view, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    const Dims storage{9, 2, FRACTAL_N0, C0_8};
    ASSERT_NO_FATAL_FAILURE(CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, storage));
    auto dst = TensorDesc(view, ACL_FLOAT, ACL_FORMAT_FRACTAL_NZ, {}, 0, storage).ToAclType();
    CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, QuantizedViewsKeepBatchAxesInNz)
{
    const struct {
        aclFormat format;
        Dims view;
        Dims nz;
    } cases[] = {
        {ACL_FORMAT_NCL, {2, 17, 65}, {2, 3, 2, FRACTAL_N0, C0_32}},
        {ACL_FORMAT_NCHW, {2, 3, 17, 65}, {2, 3, 3, 2, FRACTAL_N0, C0_32}},
        {ACL_FORMAT_NCDHW, {2, 3, 4, 17, 65}, {2, 3, 4, 3, 2, FRACTAL_N0, C0_32}},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.format);
        auto src = TensorDesc(tc.view, ACL_INT8, tc.format).ToAclType();
        auto dst = TensorDesc(tc.view, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, tc.nz).ToAclType();
        ASSERT_NO_FATAL_FAILURE(CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, tc.nz));
        ASSERT_NO_FATAL_FAILURE(CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS));
        EXPECT_EQ(dst->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
        EXPECT_EQ(dst->GetViewShape(), src->GetViewShape());
        ASSERT_EQ(dst->GetStorageShape().GetDimNum(), tc.nz.size());
        for (size_t i = 0; i < tc.nz.size(); ++i) {
            EXPECT_EQ(dst->GetStorageShape().GetDim(i), tc.nz[i]);
        }
    }
    auto nhwc = TensorDesc({2, 3, 17, 65}, ACL_INT8, ACL_FORMAT_NHWC).ToAclType();
    RejectQuery(nhwc.get(), -1, ACL_FORMAT_FRACTAL_NZ, ACLNN_ERR_RUNTIME_ERROR);
}

TEST_P(NpuFormatCastRegBaseTest, QueryRejectsNullSourceAndOutOfRangeFormat)
{
    RejectQuery(nullptr, -1);
    auto src = TensorDesc({17, 65}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    RejectQuery(src.get(), -1, static_cast<int>(op::Format::FORMAT_END));
    auto vectorInput = TensorDesc({65}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    RejectQuery(vectorInput.get(), -1);
    auto int32Weight = TensorDesc({17, 65}, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    RejectQuery(int32Weight.get(), -1);
    RejectQuery(int32Weight.get(), ACL_INT32);
    CheckQuery(int32Weight.get(), ACL_FORMAT_FRACTAL_NZ, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ_C0_16,
               {5, 2, FRACTAL_N0, C0_16});
}

TEST_P(NpuFormatCastRegBaseTest, QuantizedRanksAndNzStorageHaveIndependentUpperBounds)
{
    const Dims rankSix{1, 2, 1, 3, 17, 33};
    const Dims rankSeven{1, 1, 2, 1, 3, 17, 33};
    const Dims rankEight{1, 2, 1, 3, 2, 2, FRACTAL_N0, C0_32};
    const Dims rankNine{1, 1, 2, 1, 3, 2, 2, FRACTAL_N0, C0_32};
    auto src = TensorDesc(rankSix, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto high = TensorDesc(rankSeven, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto out = TensorDesc(rankSix, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, rankEight).ToAclType();
    auto tooMany = TensorDesc(rankSix, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, rankNine).ToAclType();
    RejectQuery(high.get(), -1);
    CheckWorkspace(high.get(), out.get(), ACLNN_ERR_PARAM_INVALID);
    CheckWorkspace(src.get(), tooMany.get(), ACLNN_ERR_PARAM_INVALID);
    ASSERT_NO_FATAL_FAILURE(CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, rankEight));
    CheckWorkspace(src.get(), out.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, EmptySourceRejectsNonemptyAndMismatchedNzViews)
{
    auto nd = TensorDesc({0, 33}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto filled = TensorDesc({16, 33}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 1, FRACTAL_N0, C0_16})
                      .ToAclType();
    auto wrong = TensorDesc({0, 34}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 0, FRACTAL_N0, C0_16}).ToAclType();
    CheckWorkspace(nd.get(), filled.get(), ACLNN_ERR_PARAM_INVALID);
    CheckWorkspace(nd.get(), wrong.get(), ACLNN_ERR_PARAM_INVALID);
}

TEST_P(NpuFormatCastRegBaseTest, NzToNdRejectsUnsupportedSourceAndDestinationTypes)
{
    const Dims view{17, 33};
    auto src = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 2, FRACTAL_N0, C0_16}).ToAclType();
    auto dst = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    for (auto type : {ACL_DOUBLE, ACL_UINT32}) {
        SCOPED_TRACE(type);
        auto badSrc = TensorDesc(view, type, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 2, FRACTAL_N0, C0_16}).ToAclType();
        auto badDst = TensorDesc(view, type, ACL_FORMAT_ND).ToAclType();
        CheckWorkspace(badSrc.get(), dst.get(), ACLNN_ERR_PARAM_INVALID);
        CheckWorkspace(src.get(), badDst.get(), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_P(NpuFormatCastRegBaseTest, E8m0QueryChecksAdditionalTypeAndSourceLayout)
{
    const Dims view{2, 3, 17, 2};
    auto nchw = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_NCHW).ToAclType();
    CheckQuery(nchw.get(), ACL_FORMAT_FRACTAL_NZ, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ, {2, 2, 3, FRACTAL_N0, C0_2});
    auto nd = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND).ToAclType();
    RejectQuery(nd.get(), ACL_INT32);
    RejectQuery(nd.get(), -1, ACL_FORMAT_ND, ACLNN_ERR_RUNTIME_ERROR);
    auto nhwc = TensorDesc(view, ACL_FLOAT8_E8M0, ACL_FORMAT_NHWC).ToAclType();
    RejectQuery(nhwc.get(), -1, ACL_FORMAT_FRACTAL_NZ, ACLNN_ERR_RUNTIME_ERROR);
}

TEST_P(NpuFormatCastRegBaseTest, QuantizedNchwCannotChangeAdditionalDtype)
{
    auto src = TensorDesc({2, 3, 4, 5}, ACL_INT8, ACL_FORMAT_NCHW).ToAclType();
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {2, 3, 1, 1, FRACTAL_N0, C0_32});
    RejectQuery(src.get(), ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, ACLNN_ERR_RUNTIME_ERROR);
}

TEST_P(NpuFormatCastRegBaseTest, OutputParametersMustBeProvidedBeforeBuildingExecutor)
{
    auto nd = TensorDesc({17, 33}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto nz = TensorDesc({17, 33}, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 2, FRACTAL_N0, C0_16}).ToAclType();
    uint64_t workspace = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnNpuFormatCastGetWorkspaceSize(nd.get(), nz.get(), nullptr, &executor), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(aclnnNpuFormatCastGetWorkspaceSize(nd.get(), nz.get(), &workspace, nullptr), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_P(NpuFormatCastRegBaseTest, MixedDtypesCannotBypassLayoutChecks)
{
    const Dims view{2, 17, 33};
    for (auto type : {ACL_INT8, ACL_UINT8, ACL_HIFLOAT8, ACL_FLOAT8_E4M3FN}) {
        SCOPED_TRACE(type);
        auto ncl = TensorDesc(view, type, ACL_FORMAT_NCL).ToAclType();
        auto nz = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 3, 2, FRACTAL_N0, C0_16}).ToAclType();
        CheckWorkspace(ncl.get(), nz.get(), ACLNN_ERR_PARAM_INVALID);
    }
    auto src = TensorDesc(view, ACL_INT32, ACL_FORMAT_ND).ToAclType();
    auto dst = TensorDesc(view, ACL_INT32, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 5, 2, FRACTAL_N0, C0_8}).ToAclType();
    CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, FourBitE1M2UsesSixtyFourElementsPerBlock)
{
    auto src = TensorDesc({17, 66}, ACL_FLOAT4_E1M2, ACL_FORMAT_ND).ToAclType();
    CheckQuery(src.get(), ACL_FORMAT_FRACTAL_NZ, -1, ACL_FORMAT_FRACTAL_NZ, {2, 2, FRACTAL_N0, C0_64});
    auto packed = TensorDesc({17, 66}, ACL_FLOAT4_E1M2, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 2, FRACTAL_N0, C0_64})
                      .ToAclType();
    CheckWorkspace(src.get(), packed.get(), ACLNN_SUCCESS);
}

TEST_P(NpuFormatCastRegBaseTest, RejectsIncompatibleImageLayoutsForNzWorkspace)
{
    const Dims view{2, 3, 17, 65};
    for (auto fmt : {ACL_FORMAT_NHWC, ACL_FORMAT_NCHW}) {
        SCOPED_TRACE(fmt);
        auto src = TensorDesc(view, ACL_INT8, fmt).ToAclType();
        auto nz = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 3, 5, 2, FRACTAL_N0, C0_16})
                      .ToAclType();
        CheckWorkspace(src.get(), nz.get(), ACLNN_ERR_INNER_NULLPTR);
    }
    auto nhwc = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_NHWC).ToAclType();
    auto nz = TensorDesc(view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {2, 3, 5, 2, FRACTAL_N0, C0_16}).ToAclType();
    CheckWorkspace(nhwc.get(), nz.get(), ACLNN_ERR_INNER_NULLPTR);
}

TEST_P(NpuFormatCastRegBaseTest, NzToBaseFormatChecksAllPrefixDimensions)
{
    const struct {
        aclFormat format;
        Dims view;
        Dims storage;
    } cases[] = {
        {ACL_FORMAT_NCL, {2, 17, 33}, {2, 3, 2, FRACTAL_N0, C0_16}},
        {ACL_FORMAT_NCHW, {2, 3, 17, 33}, {2, 3, 3, 2, FRACTAL_N0, C0_16}},
        {ACL_FORMAT_NCDHW, {2, 3, 4, 17, 33}, {2, 3, 4, 3, 2, FRACTAL_N0, C0_16}},
    };
    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.format);
        auto src = TensorDesc(tc.view, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, tc.storage).ToAclType();
        auto wrong = tc.view;
        ++wrong[wrong.size() - 3];
        auto bad = TensorDesc(wrong, ACL_FLOAT16, tc.format).ToAclType();
        CheckWorkspace(src.get(), bad.get(), ACLNN_ERR_PARAM_INVALID);
        auto dst = TensorDesc(tc.view, ACL_FLOAT16, tc.format).ToAclType();
        CheckWorkspace(src.get(), dst.get(), ACLNN_SUCCESS);
    }
}
} // namespace
