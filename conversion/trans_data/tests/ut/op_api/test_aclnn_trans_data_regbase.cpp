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

#include "aclnn_kernels/transdata.h"
#include "conversion/trans_data/op_api/aclnn_trans_convolution_weight.h"
#include "conversion/trans_data/op_api/aclnn_trans_matmul_weight.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
constexpr int64_t FRACTAL_N0 = 16;
constexpr int64_t C0_2 = 2;
constexpr int64_t C0_4 = 4;
constexpr int64_t C0_16 = 16;
constexpr int64_t C0_32 = 32;

// 17 行、33 列均有尾块，FP16/BF16 与 INT8 按不同的 C0 补齐列数。
constexpr int64_t MATRIX_ROWS = 17;
constexpr int64_t MATRIX_COLS = 33;
constexpr int64_t PADDED_ROWS = 32;
constexpr int64_t PADDED_COLS_FP16 = 48;
constexpr int64_t PADDED_COLS_INT8 = 64;

constexpr int64_t OVERFLOW_ROWS = 1LL << 31;
constexpr int64_t OVERFLOW_COLS = (1LL << 32) - 1;

class TransDataRegBaseTest : public testing::TestWithParam<NpuArch> {
protected:
    void SetUp() override { op::SetPlatformNpuArch(GetParam()); }
    void TearDown() override { op::SetPlatformSocVersion(previousSoc_); }

private:
    const op::SocVersion previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
};

INSTANTIATE_TEST_SUITE_P(Ascend950, TransDataRegBaseTest, testing::Values(NpuArch::DAV_3510));
INSTANTIATE_TEST_SUITE_P(Ascend960, TransDataRegBaseTest, testing::Values(NpuArch::DAV_9201));

using ShapePtr = std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)>;

ShapePtr MakeShape(const std::vector<int64_t>& dims)
{
    return ShapePtr(aclCreateIntArray(dims.data(), dims.size()), aclDestroyIntArray);
}

TEST_P(TransDataRegBaseTest, SizeAlignsLastTwoAxesByDtype)
{
    constexpr uint64_t fp16Size = PADDED_ROWS * PADDED_COLS_FP16;
    constexpr uint64_t int8Size = PADDED_ROWS * PADDED_COLS_INT8;
    auto shape = MakeShape({MATRIX_ROWS, MATRIX_COLS});
    uint64_t size = 0;
    ASSERT_EQ(aclnnCalculateMatmulWeightSize(shape.get(), &size), ACLNN_SUCCESS);
    EXPECT_EQ(size, fp16Size);
    for (auto dtype : {ACL_FLOAT16, ACL_BF16, ACL_INT8}) {
        SCOPED_TRACE(dtype);
        size = 0;
        ASSERT_EQ(aclnnCalculateMatmulWeightSizeV2(shape.get(), dtype, &size), ACLNN_SUCCESS);
        EXPECT_EQ(size, dtype == ACL_INT8 ? int8Size : fp16Size);
    }
}

TEST_P(TransDataRegBaseTest, OnlyV2SupportsBatch)
{
    constexpr int64_t batches = 2;
    constexpr int64_t groups = 3;
    auto shape = MakeShape({batches, groups, MATRIX_ROWS, MATRIX_COLS});
    uint64_t size = 1;
    EXPECT_EQ(aclnnCalculateMatmulWeightSize(shape.get(), &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(size, 1U);
    ASSERT_EQ(aclnnCalculateMatmulWeightSizeV2(shape.get(), ACL_INT8, &size), ACLNN_SUCCESS);
    constexpr uint64_t expectedSize = batches * groups * PADDED_ROWS * PADDED_COLS_INT8;
    EXPECT_EQ(size, expectedSize);
}

TEST_P(TransDataRegBaseTest, RejectsOverflowAfterAlignment)
{
    // 原始乘积小于 2^63，按 16 或 32 补齐后恰好达到 2^63。
    auto shape = MakeShape({OVERFLOW_ROWS, OVERFLOW_COLS});
    uint64_t size = 1;
    EXPECT_EQ(aclnnCalculateMatmulWeightSize(shape.get(), &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(size, 1U);
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(shape.get(), ACL_INT8, &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(size, 1U);
    constexpr int64_t maxAlignedCols = (OVERFLOW_COLS / C0_32) * C0_32;
    auto below = MakeShape({OVERFLOW_ROWS, maxAlignedCols});
    ASSERT_EQ(aclnnCalculateMatmulWeightSizeV2(below.get(), ACL_INT8, &size), ACLNN_SUCCESS);
    constexpr uint64_t maxAlignedSize = OVERFLOW_ROWS * maxAlignedCols;
    EXPECT_EQ(size, maxAlignedSize);
}

TEST_P(TransDataRegBaseTest, V2RejectsZeroDimsAndUnsupportedDtype)
{
    uint64_t size = 1;
    auto empty = MakeShape({2, 0, MATRIX_COLS});
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(empty.get(), ACL_INT8, &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(size, 1U);
    auto shape = MakeShape({MATRIX_ROWS, MATRIX_COLS});
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(shape.get(), ACL_FLOAT, &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(size, 1U);
}

// 公共平台桩不提供设备块大小。普通 NZ 校验分块关系，固定块宽由显式 C0 格式用例校验。
void CheckNzMatrixShape(const op::Shape& storage, int64_t rows, int64_t cols)
{
    ASSERT_EQ(storage.GetDimNum(), 4U);
    const int64_t c0 = storage[3];
    ASSERT_GT(c0, 0);
    EXPECT_EQ(storage[0], (cols - 1) / c0 + 1);
    EXPECT_EQ(storage[1], (rows - 1) / FRACTAL_N0 + 1);
    EXPECT_EQ(storage[2], FRACTAL_N0);
}

TEST_P(TransDataRegBaseTest, SixteenBitWeightPreservesUnalignedView)
{
    for (auto dtype : {ACL_FLOAT16, ACL_BF16}) {
        SCOPED_TRACE(dtype);
        auto weight = TensorDesc({MATRIX_ROWS, MATRIX_COLS}, dtype, ACL_FORMAT_ND, {}, 0,
                                 {PADDED_ROWS, PADDED_COLS_FP16})
                          .ToAclType();
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        ASSERT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspace, &executor), ACLNN_SUCCESS);
        ASSERT_NE(executor, nullptr);
        EXPECT_EQ(weight->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
        EXPECT_EQ(weight->GetViewShape(), (op::Shape{MATRIX_ROWS, MATRIX_COLS}));
        CheckNzMatrixShape(weight->GetStorageShape(), MATRIX_ROWS, MATRIX_COLS);
        EXPECT_EQ(aclDestroyAclOpExecutor(executor), ACLNN_SUCCESS);
    }
}

TEST_P(TransDataRegBaseTest, EmptyWeightNeedsNoWorkspace)
{
    auto weight = TensorDesc({0, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspace = 1;
    aclOpExecutor* executor = nullptr;
    ASSERT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspace, &executor), ACLNN_SUCCESS);
    EXPECT_EQ(workspace, 0U);
    EXPECT_EQ(weight->GetStorageFormat(), op::Format::FORMAT_ND);
    ASSERT_NE(executor, nullptr);
    EXPECT_EQ(aclnnTransMatmulWeight(nullptr, workspace, executor, nullptr), ACLNN_SUCCESS);
}

TEST_P(TransDataRegBaseTest, ConvertsNdViewsToNz)
{
    const std::vector<int64_t> shape{64, 96};
    for (const auto& desc :
         {TensorDesc(shape, ACL_INT8, ACL_FORMAT_ND), TensorDesc(shape, ACL_INT8, ACL_FORMAT_ND, {1, 64}, 0, {96, 64}),
          TensorDesc(shape, ACL_INT8, ACL_FORMAT_ND, {192, 2}, 1, {64, 192})}) {
        auto weight = desc.ToAclType();
        SCOPED_TRACE(weight->GetViewStrides()[0]);
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        ASSERT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspace, &executor), ACLNN_SUCCESS);
        ASSERT_NE(executor, nullptr);
        EXPECT_EQ(weight->GetStorageFormat(), op::Format::FORMAT_FRACTAL_NZ);
        EXPECT_EQ(weight->GetViewShape(), (op::Shape{64, 96}));
        CheckNzMatrixShape(weight->GetStorageShape(), 64, 96);
        EXPECT_EQ(aclDestroyAclOpExecutor(executor), ACLNN_SUCCESS);
    }
}

TEST_P(TransDataRegBaseTest, RejectsConvolutionWeightOnUnsupportedArch)
{
    auto shape = MakeShape({16, 4, 5, 5});
    uint64_t size = 1;
    EXPECT_EQ(aclnnCalculateConvolutionWeightSize(shape.get(), false, 1, ACL_FLOAT16, &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(size, 1U);
    auto input = TensorDesc({16, 4, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto output = TensorDesc({16, 4, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW, {}, 0, {25, 1, FRACTAL_N0, C0_16})
                      .ToAclType();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnTransConvolutionWeightGetWorkspaceSize(input.get(), false, 1, output.get(), &size, &executor),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
}

TEST_P(TransDataRegBaseTest, RejectsNullAndInvalidSizeArguments)
{
    uint64_t size = 1;
    auto shape = MakeShape({MATRIX_ROWS, MATRIX_COLS});
    EXPECT_EQ(aclnnCalculateMatmulWeightSize(nullptr, &size), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnCalculateMatmulWeightSize(shape.get(), nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(nullptr, ACL_INT8, &size), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(shape.get(), ACL_INT8, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    for (const auto& dims : {std::vector<int64_t>{MATRIX_ROWS}, std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7}}) {
        SCOPED_TRACE(testing::PrintToString(dims));
        auto invalid = MakeShape(dims);
        EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(invalid.get(), ACL_INT8, &size), ACLNN_ERR_PARAM_INVALID);
    }
    EXPECT_EQ(size, 1U);
}

TEST_P(TransDataRegBaseTest, RejectsInvalidWeightsBeforeConversion)
{
    aclOpExecutor* executor = nullptr;
    uint64_t workspace = 0;
    EXPECT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(nullptr, &workspace, &executor), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
    for (const auto& desc :
         {TensorDesc({16, 32}, ACL_DOUBLE, ACL_FORMAT_ND), TensorDesc({1, 2, 16, 32}, ACL_FLOAT16, ACL_FORMAT_NCHW),
          TensorDesc({2, 16, 32}, ACL_BF16, ACL_FORMAT_ND), TensorDesc({32}, ACL_INT8, ACL_FORMAT_ND),
          TensorDesc({1, 2, 3, 4, 5, 6, 7}, ACL_INT8, ACL_FORMAT_ND),
          TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_INT8, ACL_FORMAT_ND)}) {
        auto weight = desc.ToAclType();
        ASSERT_NE(weight.get(), nullptr);
        SCOPED_TRACE(weight->GetViewShape().GetDimNum());
        EXPECT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspace, &executor), ACLNN_ERR_PARAM_INVALID);
        ASSERT_EQ(executor, nullptr);
    }
}

TEST_P(TransDataRegBaseTest, ConvolutionChecksArgumentsBeforeArch)
{
    auto shape = MakeShape({16, 4, 5, 5});
    auto shortShape = MakeShape({16, 4, 5});
    uint64_t size = 1;
    EXPECT_EQ(aclnnCalculateConvolutionWeightSize(nullptr, false, 1, ACL_FLOAT16, &size), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnCalculateConvolutionWeightSize(shape.get(), false, 1, ACL_FLOAT16, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnCalculateConvolutionWeightSize(shortShape.get(), false, 1, ACL_FLOAT16, &size),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(aclnnCalculateConvolutionWeightSize(shape.get(), true, 1, ACL_FLOAT16, &size), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(aclnnCalculateConvolutionWeightSize(shape.get(), false, 0, ACL_FLOAT16, &size), ACLNN_ERR_PARAM_INVALID);
    auto weight = TensorDesc({16, 4, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnTransConvolutionWeightGetWorkspaceSize(nullptr, false, 1, weight.get(), &size, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnTransConvolutionWeightGetWorkspaceSize(weight.get(), false, 1, nullptr, &size, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(size, 1U);
}

using Format = op::Format;
using ExecutorPtr = std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)>;

ExecutorPtr MakeExecutor()
{
    UniqueExecutor owner(__func__);
    aclOpExecutor* executor = nullptr;
    if (owner.get() != nullptr) {
        owner.ReleaseTo(&executor);
    }
    return ExecutorPtr(executor, aclDestroyAclOpExecutor);
}

TEST_P(TransDataRegBaseTest, ReformatChecksRankAndPreservesSourceWhenCreatingView)
{
    auto x = TensorDesc({2, MATRIX_ROWS, MATRIX_COLS}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto executor = MakeExecutor();
    ASSERT_NE(executor.get(), nullptr);
    EXPECT_EQ(l0op::ReFormat(x.get(), Format::FORMAT_NCHW, executor.get()), nullptr);
    auto view = l0op::ReFormat(x.get(), Format::FORMAT_NCL, executor.get());
    ASSERT_NE(view, nullptr);
    EXPECT_NE(view, x.get());
    EXPECT_EQ(x->GetStorageFormat(), Format::FORMAT_ND);
    EXPECT_EQ(view->GetStorageFormat(), Format::FORMAT_NCL);
    EXPECT_EQ(view->GetViewFormat(), Format::FORMAT_NCL);
    EXPECT_EQ(view->GetOriginalFormat(), Format::FORMAT_NCL);
    EXPECT_EQ(view->GetViewShape(), x->GetViewShape());
    EXPECT_EQ(l0op::ReFormat(x.get(), Format::FORMAT_NCL), x.get());
    EXPECT_EQ(x->GetStorageFormat(), Format::FORMAT_NCL);
    EXPECT_EQ(l0op::ReFormat(x.get(), Format::FORMAT_ND), x.get());
    EXPECT_EQ(x->GetStorageFormat(), Format::FORMAT_ND);
}

TEST_P(TransDataRegBaseTest, L0RejectsBadFormatAndRankAndReturnsIdentity)
{
    auto nd = TensorDesc({MATRIX_ROWS, MATRIX_COLS}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto bad = TensorDesc({MATRIX_ROWS, MATRIX_COLS}, ACL_FLOAT16, ACL_FORMAT_NCL).ToAclType();
    auto executor = MakeExecutor();
    ASSERT_NE(executor.get(), nullptr);
    for (auto convert : {l0op::TransData, l0op::TransDataSpecial}) {
        EXPECT_EQ(convert(nullptr, Format::FORMAT_ND, 1, executor.get()), nullptr);
        EXPECT_EQ(convert(nd.get(), Format::FORMAT_ND, 1, executor.get()), nd.get());
        EXPECT_EQ(convert(nd.get(), Format::FORMAT_NC1HWC0, 1, executor.get()), nullptr);
        EXPECT_EQ(convert(nd.get(), Format::FORMAT_NC, 1, executor.get()), nullptr);
        EXPECT_EQ(convert(bad.get(), Format::FORMAT_FRACTAL_NZ, 1, executor.get()), nullptr);
    }
}

TEST_P(TransDataRegBaseTest, L0NzRoundTripPreservesShapeAndDtype)
{
    for (auto dtype : {ACL_FLOAT, ACL_INT32, ACL_FLOAT16, ACL_INT8}) {
        SCOPED_TRACE(dtype);
        auto x = TensorDesc({MATRIX_ROWS, MATRIX_COLS}, dtype, ACL_FORMAT_ND).ToAclType();
        auto executor = MakeExecutor();
        ASSERT_NE(executor.get(), nullptr);
        for (bool special : {false, true}) {
            SCOPED_TRACE(special);
            auto convert = special ? l0op::TransDataSpecial : l0op::TransData;
            auto nz = convert(x.get(), Format::FORMAT_FRACTAL_NZ, 1, executor.get());
            ASSERT_NE(nz, nullptr);
            EXPECT_EQ(op::GetPrimaryFormat(nz->GetStorageFormat()), Format::FORMAT_FRACTAL_NZ);
            EXPECT_EQ(nz->GetDataType(), x->GetDataType());
            CheckNzMatrixShape(nz->GetStorageShape(), MATRIX_ROWS, MATRIX_COLS);
            auto nd = convert(nz, Format::FORMAT_ND, 1, executor.get());
            ASSERT_NE(nd, nullptr);
            EXPECT_EQ(nd->GetStorageFormat(), Format::FORMAT_ND);
            EXPECT_EQ(nd->GetDataType(), x->GetDataType());
            EXPECT_EQ(nd->GetStorageShape(), x->GetStorageShape());
        }
    }
}

TEST_P(TransDataRegBaseTest, L0HonorsExplicitNzBlockSize)
{
    auto x = TensorDesc({2, MATRIX_ROWS, MATRIX_COLS}, ACL_INT32, ACL_FORMAT_NCL).ToAclType();
    auto executor = MakeExecutor();
    ASSERT_NE(executor.get(), nullptr);
    for (auto fmt : {Format::FORMAT_FRACTAL_NZ_C0_16, Format::FORMAT_FRACTAL_NZ_C0_32}) {
        SCOPED_TRACE(fmt);
        auto nz = l0op::TransData(x.get(), fmt, 1, executor.get());
        ASSERT_NE(nz, nullptr);
        const op::Shape expected = fmt == Format::FORMAT_FRACTAL_NZ_C0_16 ? op::Shape{2, 3, 2, FRACTAL_N0, C0_16} :
                                                                            op::Shape{2, 2, 2, FRACTAL_N0, C0_32};
        EXPECT_EQ(op::GetPrimaryFormat(nz->GetStorageFormat()), fmt);
        EXPECT_EQ(nz->GetStorageShape(), expected);
    }
}

TEST_P(TransDataRegBaseTest, L0NzToNdRestoresLogicalTail)
{
    const struct {
        aclFormat format;
        int64_t c0;
    } cases[] = {{ACL_FORMAT_FRACTAL_NZ_C0_2, C0_2},
                 {ACL_FORMAT_FRACTAL_NZ_C0_4, C0_4},
                 {ACL_FORMAT_FRACTAL_NZ_C0_16, C0_16},
                 {ACL_FORMAT_FRACTAL_NZ_C0_32, C0_32}};
    for (const auto& tc : cases) {
        SCOPED_TRACE(tc.c0);
        auto src = TensorDesc({2, MATRIX_ROWS, MATRIX_COLS}, ACL_INT32, tc.format, {}, 0,
                              {2, (MATRIX_COLS - 1) / tc.c0 + 1, 2, FRACTAL_N0, tc.c0})
                       .ToAclType();
        src->SetOriginalFormat(Format::FORMAT_ND);
        src->SetOriginalShape(src->GetViewShape());
        auto executor = MakeExecutor();
        ASSERT_NE(executor.get(), nullptr);
        auto dst = l0op::TransData(src.get(), Format::FORMAT_ND, 1, executor.get());
        ASSERT_NE(dst, nullptr);
        EXPECT_EQ(dst->GetStorageFormat(), Format::FORMAT_ND);
        EXPECT_EQ(dst->GetStorageShape(), (op::Shape{2, MATRIX_ROWS, MATRIX_COLS}));
    }
}

TEST_P(TransDataRegBaseTest, L0FourBitNzShapeMatchesEncodedBlockSize)
{
    for (auto convert : {l0op::TransData, l0op::TransDataSpecial}) {
        auto x = TensorDesc({32, 128}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND).ToAclType();
        auto executor = MakeExecutor();
        ASSERT_NE(executor.get(), nullptr);
        auto nz = convert(x.get(), Format::FORMAT_FRACTAL_NZ, 1, executor.get());
        ASSERT_NE(nz, nullptr);
        const auto format = static_cast<int32_t>(nz->GetStorageFormat());
        ASSERT_TRUE(op::HasC0Format(format));
        EXPECT_EQ(op::GetPrimaryFormat(nz->GetStorageFormat()), Format::FORMAT_FRACTAL_NZ);
        EXPECT_EQ(nz->GetDataType(), x->GetDataType());
        ASSERT_NO_FATAL_FAILURE(CheckNzMatrixShape(nz->GetStorageShape(), 32, 128));
        EXPECT_EQ(nz->GetStorageShape()[3], op::GetC0Format(format));
    }
}

TEST_P(TransDataRegBaseTest, L0RejectsUnrecognizedPrimaryFormats)
{
    auto executor = MakeExecutor();
    ASSERT_NE(executor.get(), nullptr);
    auto nd = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    for (auto format : {Format::FORMAT_NC, Format::FORMAT_MAX}) {
        SCOPED_TRACE(format);
        auto invalid = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        invalid->SetStorageFormat(format);
        for (auto convert : {l0op::TransData, l0op::TransDataSpecial}) {
            EXPECT_EQ(convert(nd.get(), format, 1, executor.get()), nullptr);
            EXPECT_EQ(convert(invalid.get(), Format::FORMAT_ND, 1, executor.get()), nullptr);
        }
    }
}

TEST_P(TransDataRegBaseTest, L0ValidatesOriginalShapeIndependentlyOfStorage)
{
    auto executor = MakeExecutor();
    ASSERT_NE(executor.get(), nullptr);
    auto src = TensorDesc({2, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    src->SetOriginalFormat(Format::FORMAT_NCHW);
    src->SetOriginalShape(op::Shape{2, 16, 32});
    for (auto convert : {l0op::TransData, l0op::TransDataSpecial}) {
        EXPECT_EQ(convert(src.get(), Format::FORMAT_FRACTAL_NZ, 1, executor.get()), nullptr);
    }
}

TEST_P(TransDataRegBaseTest, L0NzUsesMatrixAxesForHigherRankOriginalFormats)
{
    for (auto format : {Format::FORMAT_NCHW, Format::FORMAT_NCDHW}) {
        SCOPED_TRACE(format);
        auto executor = MakeExecutor();
        ASSERT_NE(executor.get(), nullptr);
        bool fiveDims = format == Format::FORMAT_NCDHW;
        const std::vector<int64_t> dims = fiveDims ? std::vector<int64_t>{2, 3, 4, 16, 32} :
                                                     std::vector<int64_t>{2, 3, 16, 32};
        auto src = TensorDesc(dims, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
        src->SetOriginalFormat(format);
        src->SetOriginalShape(src->GetViewShape());
        auto dst = l0op::TransData(src.get(), Format::FORMAT_FRACTAL_NZ_C0_16, 1, executor.get());
        ASSERT_NE(dst, nullptr);
        EXPECT_EQ(op::GetPrimaryFormat(dst->GetStorageFormat()), Format::FORMAT_FRACTAL_NZ_C0_16);
        EXPECT_EQ(dst->GetOriginalFormat(), format);
        const op::Shape expected = fiveDims ? op::Shape{2, 3, 4, 2, 1, FRACTAL_N0, C0_16} :
                                              op::Shape{2, 3, 2, 1, FRACTAL_N0, C0_16};
        EXPECT_EQ(dst->GetStorageShape(), expected);
    }
}

TEST_P(TransDataRegBaseTest, ReformatPreservesShapeForMatrixFormat)
{
    auto x = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    auto executor = MakeExecutor();
    ASSERT_NE(executor.get(), nullptr);
    auto nc = l0op::ReFormat(x.get(), Format::FORMAT_NC, executor.get());
    ASSERT_NE(nc, nullptr);
    EXPECT_EQ(nc->GetStorageFormat(), Format::FORMAT_NC);
    EXPECT_EQ(nc->GetViewShape(), (op::Shape{16, 32}));
    EXPECT_EQ(x->GetStorageFormat(), Format::FORMAT_ND);
}

TEST_P(TransDataRegBaseTest, WeightConversionsRequireBothWorkspaceOutputs)
{
    auto weight = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    auto convInput = TensorDesc({16, 4, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    auto convOutput = TensorDesc({16, 4, 5, 5}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    uint64_t workspace = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), nullptr, &executor), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspace, nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(
        aclnnTransConvolutionWeightGetWorkspaceSize(convInput.get(), false, 1, convOutput.get(), nullptr, &executor),
        ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(
        aclnnTransConvolutionWeightGetWorkspaceSize(convInput.get(), false, 1, convOutput.get(), &workspace, nullptr),
        ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(weight->GetStorageFormat(), Format::FORMAT_ND);
}

TEST_P(TransDataRegBaseTest, Int8WorkspaceRejectsAlignedSizeOverflowWithoutChangingWeight)
{
    // 只构造描述符，末维补齐到 32 后乘积为 2^63。
    auto weight = TensorDesc({OVERFLOW_ROWS, OVERFLOW_COLS}, ACL_INT8, ACL_FORMAT_ND).ToAclType();
    uint64_t workspace = 0;
    aclOpExecutor* executor = nullptr;
    EXPECT_EQ(aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspace, &executor), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
    EXPECT_EQ(weight->GetStorageFormat(), Format::FORMAT_ND);
    EXPECT_EQ(weight->GetViewShape(), (op::Shape{OVERFLOW_ROWS, OVERFLOW_COLS}));
}
} // namespace
