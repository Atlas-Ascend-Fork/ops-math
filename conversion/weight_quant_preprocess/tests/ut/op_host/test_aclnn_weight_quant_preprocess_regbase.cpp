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

#include "conversion/weight_quant_preprocess/op_host/op_api/aclnn_weight_quant_preprocess.h"
#include "conversion/weight_quant_preprocess/op_host/op_api/weight_quant_preprocess_registry.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

namespace {
using Dims = std::vector<int64_t>;
using WeightQuantPreprocess::NZ_16;
using WeightQuantPreprocess::NZ_C0_16;
using WeightQuantPreprocess::NZ_C0_2;
using WeightQuantPreprocess::NZ_C0_32;
using WeightQuantPreprocess::NZ_C0_64;

template <NpuArch Arch>
class WeightQuantPreprocessArchTest : public testing::Test {
protected:
    void SetUp() override { op::SetPlatformNpuArch(Arch); }
    void TearDown() override { op::SetPlatformSocVersion(previousSoc_); }

private:
    const op::SocVersion previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
};

using WeightQuantPreprocess950Test = WeightQuantPreprocessArchTest<NpuArch::DAV_3510>;
using WeightQuantPreprocess960Test = WeightQuantPreprocessArchTest<NpuArch::DAV_9201>;

// 输入和输出独立构造，避免照搬输入步长掩盖输出布局校验。每次调用重建张量，隔离接口对视图的修改。
struct PreprocessCase {
    TensorDesc weight;
    TensorDesc scale;
    TensorDesc outWeight;
    TensorDesc outScale;
    int64_t groupSize = 0;
    aclDataType xType = ACL_FLOAT16;
    aclDataType xScaleType = ACL_DT_UNDEFINED;

    aclnnStatus Query(const aclTensor* offset = nullptr, aclTensor* outOffset = nullptr,
                      const aclTensor* bias = nullptr, aclTensor* outBias = nullptr) const
    {
        auto aclWeight = weight.ToAclType();
        auto aclScale = scale.ToAclType();
        auto aclOutWeight = outWeight.ToAclType();
        auto aclOutScale = outScale.ToAclType();
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        auto status = aclnnWeightQuantPreprocessGetWorkspaceSize(
            aclWeight.get(), aclScale.get(), offset, bias, xType, xScaleType, groupSize, aclOutWeight.get(),
            aclOutScale.get(), outOffset, outBias, &workspace, &executor);
        const std::unique_ptr<aclOpExecutor, decltype(&aclDestroyAclOpExecutor)> guard(executor,
                                                                                       aclDestroyAclOpExecutor);
        EXPECT_EQ(executor != nullptr, status == ACLNN_SUCCESS);
        return status;
    }
};

TEST_F(WeightQuantPreprocess950Test, MxScaleTailNeedsPaddedNzStorage)
{
    // 129 个输出通道按 16 分块，尾部的 1 个通道也需要一个完整的 NZ 块。
    constexpr int64_t unpaddedNzBlocks = 8;
    constexpr int64_t paddedNzBlocks = 9;
    const TensorDesc weight({128, 129}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {129, 128});
    const TensorDesc scale({2, 129, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {129, 2, 2});
    const TensorDesc outWeight({128, 129}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {1, 128}, 0,
                               {4, paddedNzBlocks, NZ_16, NZ_C0_32});
    auto query = [&](int64_t blocks) {
        const TensorDesc outScale({2, 129, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {2, 4, 1}, 0,
                                  {blocks, 2, NZ_16, NZ_C0_2});
        return PreprocessCase{weight, scale, outWeight, outScale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query();
    };
    EXPECT_EQ(query(unpaddedNzBlocks), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(query(paddedNzBlocks), ACLNN_SUCCESS);
}

TEST_F(WeightQuantPreprocess950Test, RejectsOddOutputOffsetForPackedInt4)
{
    const TensorDesc weight({128, 64}, ACL_INT4, ACL_FORMAT_ND, {}, 0, {129, 64});
    const TensorDesc scale({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_INT4, ACL_FORMAT_ND, {}, 1, {129, 64});
    EXPECT_EQ((PreprocessCase{weight, scale, weight, scale}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, GmmScaleCopyRejectsDifferentContiguity)
{
    const TensorDesc weight({2, 64, 128}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {8192, 1, 64}, 0, {2, 128, 64});
    const TensorDesc outWeight({2, 64, 128}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {}, 0,
                               {2, 2, 8, NZ_16, NZ_C0_32});
    const TensorDesc scale({2, 1, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {512, 256, 2, 1}, 0, {2, 1, 256, 2});
    const TensorDesc contiguous({2, 1, 128, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {}, 0, {2, 1, 256, 2});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, contiguous, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, Int8PerGroupRequiresNdCopy)
{
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({2, 64}, ACL_BF16, ACL_FORMAT_ND);
    const TensorDesc nz({128, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {4, 4, NZ_16, NZ_C0_32});
    EXPECT_EQ((PreprocessCase{weight, scale, weight, scale, 64}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, nz, scale, 64}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, MxScaleRejectsNonTransposedInput)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {1, 128}, 0,
                               {4, 4, NZ_16, NZ_C0_32});
    const TensorDesc scale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc outScale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {}, 0, {4, 2, NZ_16, NZ_C0_2});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, outScale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, MxA8WeightUsesC064AndCopiesScale)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc scale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc wrong({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {4, 4, NZ_16, NZ_C0_32});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, wrong, scale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, Hifloat4SupportsA8AndA16)
{
    const TensorDesc weight({128, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc scale({2, 64}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_HIFLOAT4, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale, 32}.Query()), ACLNN_SUCCESS);
}

TEST_F(WeightQuantPreprocess960Test, AlignedPerChannelRequiresEncodedScale)
{
    const TensorDesc weight({128, 64}, ACL_INT4, ACL_FORMAT_ND);
    const TensorDesc scale({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc encoded({64}, ACL_UINT64, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, encoded}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, Int4TensorAndUnalignedChannelUseC016)
{
    const TensorDesc weight({128, 96}, ACL_INT4, ACL_FORMAT_ND, {1, 128}, 0, {96, 128});
    const TensorDesc outWeight({128, 96}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {6, 8, NZ_16, NZ_C0_16});
    for (int64_t elements : {1, 96}) {
        SCOPED_TRACE(elements);
        const TensorDesc scale({elements}, ACL_FLOAT16, ACL_FORMAT_ND);
        auto offset = scale.ToAclType();
        auto outOffset = scale.ToAclType();
        EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale}.Query(offset.get(), outOffset.get())),
                  ACLNN_SUCCESS);
    }
}

TEST_F(WeightQuantPreprocess960Test, GroupedFourBitWeightsSelectC064OrC016)
{
    const TensorDesc scale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale, 64}.Query()), ACLNN_SUCCESS);
    for (auto dtype : {ACL_INT4, ACL_FLOAT4_E2M1}) {
        SCOPED_TRACE(dtype);
        const TensorDesc unalignedWeight({128, 96}, dtype, ACL_FORMAT_ND);
        const TensorDesc unalignedScale({2, 96}, ACL_FLOAT16, ACL_FORMAT_ND);
        const TensorDesc nz({128, 96}, dtype, ACL_FORMAT_FRACTAL_NZ, {}, 0, {6, 8, NZ_16, NZ_C0_16});
        EXPECT_EQ((PreprocessCase{unalignedWeight, unalignedScale, nz, unalignedScale, 64}.Query()), ACLNN_SUCCESS);
    }
}

TEST_F(WeightQuantPreprocess960Test, MxScalePacksOddGroupsAndChecksStrides)
{
    const TensorDesc weight({96, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 96}, 0, {64, 96});
    const TensorDesc outWeight({96, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 96}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc flat({3, 64}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc packed({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {64, 2, 2});
    const TensorDesc truncated({1, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 2, 1}, 0, {64, 1, 2});
    EXPECT_EQ((PreprocessCase{weight, flat, outWeight, packed, 32}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, flat, outWeight, truncated, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc ncl({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_NCL);
    const TensorDesc packedNcl({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_NCL, {2, 4, 1}, 0, {64, 2, 2});
    const TensorDesc holes({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {4, 8, 1}, 0, {64, 2, 4});
    EXPECT_EQ((PreprocessCase{weight, ncl, outWeight, packedNcl, 32}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, packed, outWeight, packed, 32}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, holes, outWeight, packed, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, Int8GroupAlignmentAndOffsetDetermineLayout)
{
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({2, 64}, ACL_BF16, ACL_FORMAT_ND);
    const TensorDesc nz32({128, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {4, 4, NZ_16, NZ_C0_32});
    const TensorDesc nz16({128, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 8, NZ_16, NZ_C0_16});
    EXPECT_EQ((PreprocessCase{weight, scale, nz32, scale, 64}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, nz16, scale, 64}.Query()), ACLNN_ERR_PARAM_INVALID);
    auto offset = scale.ToAclType();
    auto outOffset = scale.ToAclType();
    EXPECT_EQ((PreprocessCase{weight, scale, nz16, scale, 64}.Query(offset.get(), outOffset.get())), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, nz32, scale, 64}.Query(offset.get(), outOffset.get())),
              ACLNN_ERR_PARAM_INVALID);
    // K 不能被 128 整除时回退到 C0=16。
    const TensorDesc partial({192, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc partialNz({192, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 12, NZ_16, NZ_C0_16});
    EXPECT_EQ((PreprocessCase{partial, scale, partialNz, scale, 128}.Query()), ACLNN_SUCCESS);
    const TensorDesc groups({4, 64}, ACL_BF16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{weight, groups, nz16, groups, 32}.Query()), ACLNN_SUCCESS);
}

TEST_F(WeightQuantPreprocess960Test, UnalignedNSeparatesFp8AndInt8)
{
    const TensorDesc scale({2, 48}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc int8({256, 48}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc fp8({256, 48}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc nz16({256, 48}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {3, 16, NZ_16, NZ_C0_16});
    const TensorDesc nz32({256, 48}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_FRACTAL_NZ, {1, 256}, 0, {8, 3, NZ_16, NZ_C0_32});
    EXPECT_EQ((PreprocessCase{int8, scale, nz16, scale, 128}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{fp8, scale, nz32, scale, 128}.Query()), ACLNN_SUCCESS);
}

TEST_F(WeightQuantPreprocess960Test, DirectCopyPreservesScaleAndOffsetLayout)
{
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc scalar({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{weight, scalar, weight, scalar}.Query()), ACLNN_SUCCESS);
    const TensorDesc scale({1, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 1}, 0, {64, 1});
    const TensorDesc contiguous({1, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto offset = scale.ToAclType();
    auto outOffset = scale.ToAclType();
    EXPECT_EQ((PreprocessCase{weight, scale, weight, scale}.Query(offset.get(), outOffset.get())), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, weight, contiguous}.Query()), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc fp8({128, 64}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{fp8, contiguous, fp8, contiguous}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{fp8, contiguous, fp8, contiguous}.Query(offset.get(), outOffset.get())),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, RejectsWrongWeightAndScaleStrides)
{
    const TensorDesc weight({256, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc outWeight({256, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 256}, 0, {8, 4, NZ_16, NZ_C0_32});
    const TensorDesc stridedWeight({256, 64}, ACL_INT8, ACL_FORMAT_ND, {128, 2}, 0, {256, 128});
    const TensorDesc invalidOutWeight({256, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {8, 4, NZ_16, NZ_C0_32});
    const TensorDesc transposedScale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 2}, 0, {64, 2});
    EXPECT_EQ((PreprocessCase{weight, transposedScale, outWeight, scale, 128}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{stridedWeight, scale, outWeight, scale, 128}.Query()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, scale, invalidOutWeight, scale, 128}.Query()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, transposedScale, 128}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, RejectsMissingRequiredArguments)
{
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto aclWeight = weight.ToAclType();
    auto aclScale = scale.ToAclType();
    auto aclOutWeight = weight.ToAclType();
    auto aclOutScale = scale.ToAclType();
    uint64_t workspace = 0;
    aclOpExecutor* executor = nullptr;
    auto query = [](const aclTensor* input, const aclTensor* inputScale, aclTensor* output, aclTensor* outputScale,
                    uint64_t* size, aclOpExecutor** handle) {
        return aclnnWeightQuantPreprocessGetWorkspaceSize(input, inputScale, nullptr, nullptr, ACL_FLOAT16,
                                                          ACL_DT_UNDEFINED, 0, output, outputScale, nullptr, nullptr,
                                                          size, handle);
    };
    EXPECT_EQ(query(nullptr, aclScale.get(), aclOutWeight.get(), aclOutScale.get(), &workspace, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(query(aclWeight.get(), nullptr, aclOutWeight.get(), aclOutScale.get(), &workspace, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(query(aclWeight.get(), aclScale.get(), nullptr, aclOutScale.get(), &workspace, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(query(aclWeight.get(), aclScale.get(), aclOutWeight.get(), nullptr, &workspace, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    // L2_DFX_PHASE_1 在进入算子校验前检查 workspaceSize 和 executor。
    EXPECT_EQ(query(aclWeight.get(), aclScale.get(), aclOutWeight.get(), aclOutScale.get(), nullptr, &executor),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(query(aclWeight.get(), aclScale.get(), aclOutWeight.get(), aclOutScale.get(), &workspace, nullptr),
              ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(WeightQuantPreprocess950Test, BiasCopyRequiresPairedAndMatchingTensors)
{
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    const PreprocessCase testCase{weight, scale, weight, scale};
    const TensorDesc bias({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto inputBias = bias.ToAclType();
    auto outputBias = bias.ToAclType();
    EXPECT_EQ(testCase.Query(nullptr, nullptr, inputBias.get(), outputBias.get()), ACLNN_SUCCESS);
    EXPECT_EQ(testCase.Query(nullptr, nullptr, inputBias.get(), nullptr), ACLNN_ERR_PARAM_NULLPTR);
    EXPECT_EQ(testCase.Query(nullptr, nullptr, nullptr, outputBias.get()), ACLNN_ERR_PARAM_NULLPTR);
    for (const auto& bad :
         {TensorDesc({0}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({32}, ACL_FLOAT16, ACL_FORMAT_ND),
          TensorDesc({64}, ACL_BF16, ACL_FORMAT_ND), TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND, {}, 0, {128}),
          TensorDesc({64}, ACL_FLOAT16, ACL_FORMAT_ND, {2}, 0, {128})}) {
        auto invalidOutBias = bad.ToAclType();
        EXPECT_EQ(testCase.Query(nullptr, nullptr, inputBias.get(), invalidOutBias.get()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(WeightQuantPreprocess950Test, MxScaleChecksAllAxesAndGroupSize)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {1, 128}, 0,
                               {4, 4, NZ_16, NZ_C0_32});
    const TensorDesc scale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {64, 2, 2});
    const TensorDesc outScale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {2, 4, 1}, 0,
                              {4, 2, NZ_16, NZ_C0_2});
    for (const auto& view : {Dims{2, 64}, Dims{0, 64, 2}, Dims{1, 64, 2}, Dims{2, 63, 2}, Dims{2, 64, 1}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        const TensorDesc bad(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        EXPECT_EQ((PreprocessCase{weight, bad, outWeight, outScale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
                  ACLNN_ERR_PARAM_INVALID);
    }
    const PreprocessCase valid{weight, scale, outWeight, outScale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0};
    EXPECT_EQ(valid.Query(), ACLNN_SUCCESS);
    auto offset = scale.ToAclType();
    EXPECT_EQ(valid.Query(offset.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(valid.Query(nullptr, offset.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, outScale, 64, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, MxPacksTransposedFlatScaleAndRejectsInvalidOutput)
{
    const TensorDesc weight({96, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 96}, 0, {64, 96});
    const TensorDesc outWeight({96, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 96}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc scale({3, 64}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {1, 3}, 0, {64, 3});
    const TensorDesc packed({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {64, 2, 2});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, packed, 32}.Query()), ACLNN_SUCCESS);
    for (const auto& view : {Dims{2, 64, 1}, Dims{2, 63, 2}, Dims{3, 64, 2}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        const TensorDesc bad(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {view[2], view[0] * view[2], 1}, 0,
                             {view[1], view[0], view[2]});
        EXPECT_EQ((PreprocessCase{weight, scale, outWeight, bad, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
    for (const auto& view : {Dims{64}, Dims{1, 1, 64, 2}, Dims{0, 64}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        const TensorDesc bad(view, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
        EXPECT_EQ((PreprocessCase{weight, bad, outWeight, packed, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(WeightQuantPreprocess960Test, Int8OffsetMustMatchScaleLayoutAndOutput)
{
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 8, NZ_16, NZ_C0_16});
    const PreprocessCase testCase{weight, scale, outWeight, scale, 64};
    auto offset = scale.ToAclType();
    auto outOffset = scale.ToAclType();
    EXPECT_EQ(testCase.Query(offset.get(), outOffset.get()), ACLNN_SUCCESS);
    EXPECT_EQ(testCase.Query(offset.get(), nullptr), ACLNN_ERR_INNER_NULLPTR);
    for (const auto& desc :
         {TensorDesc({0, 64}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({2, 64}, ACL_BF16, ACL_FORMAT_ND),
          TensorDesc({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {1, 2}, 0, {64, 2}),
          TensorDesc({2, 64}, ACL_FLOAT16, ACL_FORMAT_NCL), TensorDesc({2, 63}, ACL_FLOAT16, ACL_FORMAT_ND)}) {
        auto bad = desc.ToAclType();
        EXPECT_EQ(testCase.Query(offset.get(), bad.get()), ACLNN_ERR_PARAM_INVALID);
    }
    for (const auto& desc : {TensorDesc({1}, ACL_FLOAT16, ACL_FORMAT_ND),
                             TensorDesc({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND, {128, 2}, 0, {2, 128}),
                             TensorDesc({2, 64}, ACL_FLOAT16, ACL_FORMAT_NCL)}) {
        auto bad = desc.ToAclType();
        EXPECT_EQ(testCase.Query(bad.get(), outOffset.get()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(WeightQuantPreprocess960Test, ChecksNzStorageAndScaleSeparately)
{
    const TensorDesc weight({256, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc scale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc outWeight({256, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 256}, 0, {8, 4, NZ_16, NZ_C0_32});
    for (const auto& storage : {Dims{8, 4, NZ_16 * NZ_C0_32}, Dims{7, 4, NZ_16, NZ_C0_32}, Dims{8, 3, NZ_16, NZ_C0_32},
                                Dims{8, 4, 8, NZ_C0_32}, Dims{8, 4, NZ_16, NZ_C0_16}}) {
        SCOPED_TRACE(testing::PrintToString(storage));
        const TensorDesc bad({256, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 256}, 0, storage);
        EXPECT_EQ((PreprocessCase{weight, scale, bad, scale, 128}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
    for (const auto& desc :
         {TensorDesc({2, 64}, ACL_FLOAT16, ACL_FORMAT_NCL), TensorDesc({2, 64}, ACL_FLOAT, ACL_FORMAT_ND),
          TensorDesc({2, 63}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({2, 64, 1}, ACL_FLOAT16, ACL_FORMAT_ND),
          TensorDesc({128}, ACL_FLOAT16, ACL_FORMAT_ND), TensorDesc({2, 0}, ACL_FLOAT16, ACL_FORMAT_ND)}) {
        EXPECT_EQ((PreprocessCase{weight, scale, outWeight, desc, 128}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(WeightQuantPreprocess950Test, SingleOutputChannelAcceptsVectorAndMatrixScale)
{
    const TensorDesc weight({128, 1}, ACL_INT8, ACL_FORMAT_ND);
    for (const auto& view : {Dims{1}, Dims{1, 1}}) {
        SCOPED_TRACE(testing::PrintToString(view));
        const TensorDesc scale(view, ACL_BF16, ACL_FORMAT_ND);
        EXPECT_EQ((PreprocessCase{weight, scale, weight, scale, 0, ACL_BF16}.Query()), ACLNN_SUCCESS);
    }
}

TEST_F(WeightQuantPreprocess960Test, ChannelScaleAndOffsetFollowWeightOrientation)
{
    const TensorDesc scale({1, 64}, ACL_BF16, ACL_FORMAT_ND);
    const TensorDesc transposedScale({1, 64}, ACL_BF16, ACL_FORMAT_ND, {1, 1}, 0, {64, 1});
    for (auto dtype : {ACL_INT8, ACL_FLOAT8_E4M3FN, ACL_HIFLOAT8}) {
        SCOPED_TRACE(dtype);
        const TensorDesc weight({128, 64}, dtype, ACL_FORMAT_ND);
        const TensorDesc transposedWeight({128, 64}, dtype, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
        EXPECT_EQ((PreprocessCase{weight, scale, weight, scale, 0, ACL_BF16}.Query()), ACLNN_SUCCESS);
        EXPECT_EQ((PreprocessCase{transposedWeight, scale, transposedWeight, transposedScale, 0, ACL_BF16}.Query()),
                  ACLNN_SUCCESS);
        EXPECT_EQ((PreprocessCase{transposedWeight, scale, transposedWeight, scale, 0, ACL_BF16}.Query()),
                  ACLNN_ERR_PARAM_INVALID);
    }
    const TensorDesc weight({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const PreprocessCase testCase{weight, scale, weight, scale, 0, ACL_BF16};
    auto offset = scale.ToAclType();
    auto outOffset = scale.ToAclType();
    auto mismatchedOffset = transposedScale.ToAclType();
    EXPECT_EQ(testCase.Query(offset.get(), outOffset.get()), ACLNN_SUCCESS);
    EXPECT_EQ(testCase.Query(offset.get(), mismatchedOffset.get()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(testCase.Query(nullptr, outOffset.get()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, FourBitGroupSizeControlsBlockWidth)
{
    // 192 虽对齐 64，但分组 128 有尾组，分组 32 也不适用 C0=64。
    constexpr struct {
        int64_t groupSize;
        aclnnStatus expectedNz16;
        aclnnStatus expectedNz64;
    } cases[] = {
        {32, ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID},
        {64, ACLNN_ERR_PARAM_INVALID, ACLNN_SUCCESS},
        {128, ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID},
    };
    for (auto dtype : {ACL_INT4, ACL_FLOAT4_E2M1}) {
        SCOPED_TRACE(dtype);
        const TensorDesc weight({192, 64}, dtype, ACL_FORMAT_ND);
        const TensorDesc nz16({192, 64}, dtype, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 12, NZ_16, NZ_C0_16});
        const TensorDesc nz64({192, 64}, dtype, ACL_FORMAT_FRACTAL_NZ, {1, 192}, 0, {3, 4, NZ_16, NZ_C0_64});
        for (const auto& [group, expectedNz16, expectedNz64] : cases) {
            SCOPED_TRACE(group);
            const TensorDesc scale({(192 + group - 1) / group, 64}, ACL_BF16, ACL_FORMAT_ND);
            EXPECT_EQ((PreprocessCase{weight, scale, nz16, scale, group, ACL_BF16}.Query()), expectedNz16);
            EXPECT_EQ((PreprocessCase{weight, scale, nz64, scale, group, ACL_BF16}.Query()), expectedNz64);
        }
    }
}

TEST_F(WeightQuantPreprocess960Test, RejectsIncompatibleMxTypes)
{
    const TensorDesc weight({128, 64}, ACL_HIFLOAT4, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc outWeight({128, 64}, ACL_HIFLOAT4, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc scale({2, 64}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    const TensorDesc e8m0Scale({2, 64}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{weight, e8m0Scale, outWeight, e8m0Scale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, e8m0Scale, outWeight, e8m0Scale, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale, 32, ACL_FLOAT16, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, scale, 32, ACL_FLOAT}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, MxScaleOutputMustMatchFormatAndLogicalShape)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc scale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {64, 2, 2});
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {1, 128}, 0,
                               {4, 4, NZ_16, NZ_C0_32});
    const TensorDesc packedScale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {2, 4, 1}, 0,
                                 {4, 2, NZ_16, NZ_C0_2});
    auto query = [&](const TensorDesc& outScale) {
        return PreprocessCase{weight, scale, outWeight, outScale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query();
    };
    ASSERT_EQ(query(packedScale), ACLNN_SUCCESS);
    EXPECT_EQ(query(scale), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc empty({2, 0, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {}, 0, {0, 2, NZ_16, NZ_C0_2});
    EXPECT_EQ(query(empty), ACLNN_ERR_PARAM_INVALID);
    // 63 和 64 的 NZ 存储块数相同，仍须检查逻辑形状。
    const TensorDesc shorter({2, 63, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {2, 4, 1}, 0,
                             {4, 2, NZ_16, NZ_C0_2});
    EXPECT_EQ(query(shorter), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, RejectsActivationScaleForNonMxWeights)
{
    const TensorDesc channel({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc groups({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    for (auto type : {ACL_INT4, ACL_INT8, ACL_FLOAT8_E4M3FN, ACL_HIFLOAT8}) {
        SCOPED_TRACE(type);
        const TensorDesc weight({128, 64}, type, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
        ASSERT_EQ((PreprocessCase{weight, channel, weight, channel}.Query()), ACLNN_SUCCESS);
        EXPECT_EQ((PreprocessCase{weight, channel, weight, channel, 0, ACL_FLOAT16, ACL_FLOAT8_E8M0}.Query()),
                  ACLNN_ERR_PARAM_INVALID);
    }
    const TensorDesc fp4({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_16, {}, 0, {4, 8, NZ_16, NZ_C0_16});
    ASSERT_EQ((PreprocessCase{fp4, groups, outWeight, groups, 64}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{fp4, groups, outWeight, groups, 64, ACL_FLOAT16, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, RejectsUnsupportedWeightAndScaleRanks)
{
    const TensorDesc scale({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    for (auto type : {ACL_INT4, ACL_INT8, ACL_FLOAT4_E2M1, ACL_FLOAT8_E4M3FN}) {
        SCOPED_TRACE(type);
        const TensorDesc batched({2, 128, 64}, type, ACL_FORMAT_ND);
        EXPECT_EQ((PreprocessCase{batched, scale, batched, scale}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
    const TensorDesc weight({128, 1}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc rankThree({2, 1, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{weight, rankThree, weight, rankThree}.Query()), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc fp8({128, 1}, ACL_FLOAT8_E4M3FN, ACL_FORMAT_ND);
    const TensorDesc multiple({2, 1}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{fp8, multiple, fp8, multiple, 64}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, NonTransposedPackedInputsRequireExplicitC016)
{
    const TensorDesc weight({128, 64}, ACL_INT4, ACL_FORMAT_ND);
    const TensorDesc nz({128, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ_C0_16, {}, 0, {4, 8, NZ_16, NZ_C0_16});
    for (const auto& dims : {Dims{64}, Dims{2, 64}}) {
        SCOPED_TRACE(testing::PrintToString(dims));
        const TensorDesc scale(dims, ACL_FLOAT16, ACL_FORMAT_ND);
        const int64_t group = dims.size() == 1 ? 0 : 64;
        EXPECT_EQ((PreprocessCase{weight, scale, nz, scale, group}.Query()), ACLNN_SUCCESS);
        EXPECT_EQ((PreprocessCase{weight, scale, weight, scale, group}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
    const TensorDesc fp4({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    const TensorDesc mx({4, 64}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{fp4, mx, fp4, mx, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, RejectsNonDensePackedViews)
{
    const TensorDesc scale({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    // 次末维步长为 1 仍不足以证明严格转置，末维不能带有额外 padding。
    const TensorDesc padded({128, 64}, ACL_INT4, ACL_FORMAT_ND, {1, 130}, 0, {64, 130});
    EXPECT_EQ((PreprocessCase{padded, scale, padded, scale}.Query()), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc groupScale({2, 64}, ACL_BF16, ACL_FORMAT_ND);
    for (const auto& strides : {Dims{128, 2}, Dims{128, 1}}) {
        SCOPED_TRACE(testing::PrintToString(strides));
        const TensorDesc holes({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, strides, 0, {128, 128});
        EXPECT_EQ((PreprocessCase{holes, groupScale, holes, groupScale, 64, ACL_FLOAT8_E4M3FN}.Query()),
                  ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(WeightQuantPreprocess960Test, MxInputAndOutputCheckThreeDimensionalFormat)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc nz({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc flat({4, 64}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND);
    const TensorDesc packed({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_NCL, {2, 4, 1}, 0, {64, 2, 2});
    const TensorDesc blocked({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {2, 4, 1}, 0,
                             {4, 2, NZ_16, NZ_C0_2});
    // 偶数组打包无需给最后一组补零。
    ASSERT_EQ((PreprocessCase{weight, flat, nz, packed, 32}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, flat, nz, blocked, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, blocked, nz, packed, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, packed, nz, flat, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, MxRejectsConflictingInputAndScaleTypes)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc nz({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc scale({2, 64}, ACL_HIFLOAT4_SCALE, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{weight, scale, nz, scale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
    const TensorDesc channel({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc int4({128, 64}, ACL_INT4, ACL_FORMAT_ND);
    const TensorDesc int4OutWeight({128, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc encoded({64}, ACL_UINT64, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{int4, channel, int4OutWeight, encoded, 0, ACL_BF16}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, Int4OffsetAndKAlignmentSelectC016)
{
    const TensorDesc scale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto offset = scale.ToAclType();
    auto outOffset = scale.ToAclType();
    const TensorDesc weight({128, 64}, ACL_INT4, ACL_FORMAT_ND);
    const TensorDesc nz16({128, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 8, NZ_16, NZ_C0_16});
    const TensorDesc nz64({128, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    EXPECT_EQ((PreprocessCase{weight, scale, nz64, scale, 64}.Query()), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, nz16, scale, 64}.Query(offset.get(), outOffset.get())), ACLNN_SUCCESS);
    EXPECT_EQ((PreprocessCase{weight, scale, nz64, scale, 64}.Query(offset.get(), outOffset.get())),
              ACLNN_ERR_PARAM_INVALID);

    const TensorDesc tail({96, 64}, ACL_INT4, ACL_FORMAT_ND);
    const TensorDesc tailNz({96, 64}, ACL_INT4, ACL_FORMAT_FRACTAL_NZ, {}, 0, {4, 6, NZ_16, NZ_C0_16});
    EXPECT_EQ((PreprocessCase{tail, scale, tailNz, scale, 64}.Query()), ACLNN_SUCCESS);
}

TEST_F(WeightQuantPreprocess950Test, RejectsMxWhenOnlyOneActivationTypeMatches)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc scale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {64, 2, 2});
    const TensorDesc outWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ_C0_32, {1, 128}, 0,
                               {4, 4, NZ_16, NZ_C0_32});
    const TensorDesc outScale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_FRACTAL_NZ_C0_2, {2, 4, 1}, 0,
                              {4, 2, NZ_16, NZ_C0_2});
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, outScale, 32, ACL_FLOAT8_E4M3FN, ACL_FLOAT16}.Query()),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ((PreprocessCase{weight, scale, outWeight, outScale, 32, ACL_FLOAT16, ACL_FLOAT8_E8M0}.Query()),
              ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess950Test, RejectsUnsupportedFp8ActivationAndScaleTypes)
{
    const TensorDesc channel({64}, ACL_FLOAT16, ACL_FORMAT_ND);
    const TensorDesc wrong({64}, ACL_INT32, ACL_FORMAT_ND);
    for (auto type : {ACL_INT8, ACL_FLOAT8_E4M3FN, ACL_HIFLOAT8}) {
        SCOPED_TRACE(type);
        const TensorDesc weight({128, 64}, type, ACL_FORMAT_ND);
        EXPECT_EQ((PreprocessCase{weight, channel, weight, channel, 0, ACL_FLOAT}.Query()), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ((PreprocessCase{weight, wrong, weight, wrong}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
    const TensorDesc batch({2, 128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    const TensorDesc groups({2, 64}, ACL_BF16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{batch, groups, batch, groups, 64, ACL_FLOAT8_E4M3FN}.Query()), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(WeightQuantPreprocess960Test, MxScaleRejectsGapsInEachStride)
{
    const TensorDesc weight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND, {1, 128}, 0, {64, 128});
    const TensorDesc nz({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc outScale({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, {2, 4, 1}, 0, {64, 2, 2});
    for (const auto& strides : {Dims{2, 8, 1}, Dims{2, 4, 2}, Dims{128, 4, 1}, Dims{128, 2, 2}}) {
        SCOPED_TRACE(testing::PrintToString(strides));
        const TensorDesc bad({2, 64, 2}, ACL_FLOAT8_E8M0, ACL_FORMAT_ND, strides, 0, {2, 64, 4});
        EXPECT_EQ((PreprocessCase{weight, bad, nz, outScale, 32}.Query()), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(WeightQuantPreprocess960Test, RejectsUnsupportedPerGroupScaleTypes)
{
    const TensorDesc int8({128, 64}, ACL_INT8, ACL_FORMAT_ND);
    const TensorDesc nz({128, 64}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0, {4, 4, NZ_16, NZ_C0_32});
    const TensorDesc scale({2, 64}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{int8, scale, nz, scale, 64, ACL_FLOAT}.Query()), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc fp32({2, 64}, ACL_FLOAT, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{int8, fp32, nz, fp32, 64}.Query()), ACLNN_ERR_PARAM_INVALID);
    const TensorDesc fp4({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_ND);
    const TensorDesc fp4OutWeight({128, 64}, ACL_FLOAT4_E2M1, ACL_FORMAT_FRACTAL_NZ, {1, 128}, 0,
                                  {2, 4, NZ_16, NZ_C0_64});
    const TensorDesc scalar({1}, ACL_FLOAT16, ACL_FORMAT_ND);
    EXPECT_EQ((PreprocessCase{fp4, scalar, fp4OutWeight, scalar}.Query()), ACLNN_ERR_PARAM_INVALID);
}
} // namespace
