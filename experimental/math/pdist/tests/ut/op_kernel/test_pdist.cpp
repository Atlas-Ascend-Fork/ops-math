/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_pdist.cpp
 * \brief Pdist op_kernel UT on Ascend910B1 CPU simulator.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "any_value.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

#include "../../../op_kernel/pdist_tiling_data.h"

extern "C" __global__ __aicore__ void pdist_ut_fp32(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
extern "C" __global__ __aicore__ void pdist_ut_fp16(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);

namespace {
constexpr size_t SYS_WORKSPACE_BYTES = 16U * 1024U * 1024U;
constexpr size_t GM_ALIGN_BYTES = 32U;
constexpr uint8_t SENTINEL_BYTE = 0x5AU;
constexpr uint64_t HOST_CORE_NUM = 24ULL;
constexpr uint64_t HOST_UB_BYTES = 196608ULL;
constexpr uint64_t HOST_TILING_CAPACITY = 4096ULL;

struct PdistUtCompileInfo {};

size_t RoundUpBytes(size_t bytes) { return ((bytes + GM_ALIGN_BYTES - 1U) / GM_ALIGN_BYTES) * GM_ALIGN_BYTES; }

PdistTilingData MakeSingleCoreTiling(uint32_t rows, uint32_t cols, float pVal, uint32_t tilingKey,
                                     uint32_t reduceBufSize = 1024U, uint32_t ubTensorEachLoop = 64U)
{
    const uint64_t outCount = static_cast<uint64_t>(rows) * (rows - 1U) / 2U;
    PdistTilingData tilingData{};
    tilingData.rows = rows;
    tilingData.cols = cols;
    tilingData.pValue = pVal;
    tilingData.computeNum = outCount;
    tilingData.ubTensorEachLoop = ubTensorEachLoop;
    tilingData.coreNumVar = 1U;
    tilingData.tilingKey = tilingKey;
    tilingData.reduceBufSize = reduceBufSize;
    tilingData.numBlockEachCore = outCount / 8U;
    tilingData.lastNumsBlocks = 0U;
    tilingData.lastNumsNoneFullBlock = outCount % 8U;
    return tilingData;
}

std::vector<float> RunPdistFp32WithTiling(const std::vector<float>& input, uint32_t outCount,
                                          const uint8_t* rawTilingBytes, size_t rawTilingSize, uint32_t blockDim)
{
    const size_t inBytes = RoundUpBytes(input.size() * sizeof(float));
    const size_t outBytes = RoundUpBytes(static_cast<size_t>(outCount) * sizeof(float));
    const size_t tilingBytes = RoundUpBytes(rawTilingSize);
    uint8_t* inputGm = static_cast<uint8_t*>(AscendC::GmAlloc(inBytes));
    uint8_t* outputGm = static_cast<uint8_t*>(AscendC::GmAlloc(outBytes));
    uint8_t* workspaceGm = static_cast<uint8_t*>(AscendC::GmAlloc(SYS_WORKSPACE_BYTES));
    uint8_t* tilingGm = static_cast<uint8_t*>(AscendC::GmAlloc(tilingBytes));
    if (inputGm == nullptr || outputGm == nullptr || workspaceGm == nullptr || tilingGm == nullptr) {
        ADD_FAILURE() << "GmAlloc failed in RunPdistFp32WithTiling";
        if (inputGm != nullptr) {
            AscendC::GmFree(inputGm);
        }
        if (outputGm != nullptr) {
            AscendC::GmFree(outputGm);
        }
        if (workspaceGm != nullptr) {
            AscendC::GmFree(workspaceGm);
        }
        if (tilingGm != nullptr) {
            AscendC::GmFree(tilingGm);
        }
        return {};
    }

    std::copy(input.begin(), input.end(), reinterpret_cast<float*>(inputGm));
    std::fill_n(outputGm, outBytes, SENTINEL_BYTE);
    std::copy_n(rawTilingBytes, rawTilingSize, tilingGm);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(pdist_ut_fp32, blockDim, inputGm, outputGm, workspaceGm, tilingGm);

    const float* outputPtr = reinterpret_cast<const float*>(outputGm);
    std::vector<float> out(outputPtr, outputPtr + outCount);

    AscendC::GmFree(inputGm);
    AscendC::GmFree(outputGm);
    AscendC::GmFree(workspaceGm);
    AscendC::GmFree(tilingGm);
    return out;
}

std::vector<float> RunPdistFp32(const std::vector<float>& input, uint32_t rows, uint32_t cols, float pVal,
                                uint32_t tilingKey, uint32_t reduceBufSize = 1024U, uint32_t ubTensorEachLoop = 64U)
{
    const uint32_t outCount = rows * (rows - 1U) / 2U;
    const PdistTilingData tilingData = MakeSingleCoreTiling(rows, cols, pVal, tilingKey, reduceBufSize,
                                                            ubTensorEachLoop);
    return RunPdistFp32WithTiling(input, outCount, reinterpret_cast<const uint8_t*>(&tilingData), sizeof(tilingData),
                                  1U);
}

std::vector<float> RunPdistFp32HostToKernel(const std::vector<float>& input, uint32_t rows, uint32_t cols, float pVal)
{
    const uint32_t outCount = rows * (rows - 1U) / 2U;
    PdistUtCompileInfo compileInfo{};
    gert::StorageShape xShape = {{static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
                                 {static_cast<int64_t>(rows), static_cast<int64_t>(cols)}};
    gert::StorageShape yShape = {{static_cast<int64_t>(outCount)}, {static_cast<int64_t>(outCount)}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs({{xShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputs({{yShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back({"p", Ops::Math::AnyValue::CreateFrom<float>(pVal)});

    gert::TilingContextPara para("Pdist", inputs, outputs, attrs, &compileInfo, HOST_CORE_NUM, HOST_UB_BYTES,
                                 HOST_TILING_CAPACITY);
    TilingInfo tilingInfo;
    if (!ExecuteTiling(para, tilingInfo) || tilingInfo.tilingData == nullptr ||
        tilingInfo.tilingDataSize < sizeof(PdistTilingData) || tilingInfo.blockNum == 0U) {
        ADD_FAILURE() << "ExecuteTiling failed in RunPdistFp32HostToKernel for p=" << pVal;
        return {};
    }
    return RunPdistFp32WithTiling(input, outCount, tilingInfo.tilingData.get(), sizeof(PdistTilingData),
                                  static_cast<uint32_t>(tilingInfo.blockNum));
}

std::vector<half> RunPdistFp16(const std::vector<half>& input, uint32_t rows, uint32_t cols, float pVal,
                               uint32_t tilingKey)
{
    const uint32_t outCount = rows * (rows - 1U) / 2U;
    const size_t inBytes = RoundUpBytes(input.size() * sizeof(half));
    const size_t outBytes = RoundUpBytes(static_cast<size_t>(outCount) * sizeof(half));
    uint8_t* inputGm = static_cast<uint8_t*>(AscendC::GmAlloc(inBytes));
    uint8_t* outputGm = static_cast<uint8_t*>(AscendC::GmAlloc(outBytes));
    uint8_t* workspaceGm = static_cast<uint8_t*>(AscendC::GmAlloc(SYS_WORKSPACE_BYTES));
    uint8_t* tilingGm = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(PdistTilingData)));
    if (inputGm == nullptr || outputGm == nullptr || workspaceGm == nullptr || tilingGm == nullptr) {
        ADD_FAILURE() << "GmAlloc failed in RunPdistFp16";
        if (inputGm != nullptr) {
            AscendC::GmFree(inputGm);
        }
        if (outputGm != nullptr) {
            AscendC::GmFree(outputGm);
        }
        if (workspaceGm != nullptr) {
            AscendC::GmFree(workspaceGm);
        }
        if (tilingGm != nullptr) {
            AscendC::GmFree(tilingGm);
        }
        return {};
    }

    std::copy(input.begin(), input.end(), reinterpret_cast<half*>(inputGm));
    std::fill_n(outputGm, outBytes, SENTINEL_BYTE);
    *reinterpret_cast<PdistTilingData*>(tilingGm) = MakeSingleCoreTiling(rows, cols, pVal, tilingKey);

    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(pdist_ut_fp16, 1U, inputGm, outputGm, workspaceGm, tilingGm);

    const half* outputPtr = reinterpret_cast<const half*>(outputGm);
    std::vector<half> out(outputPtr, outputPtr + outCount);

    AscendC::GmFree(inputGm);
    AscendC::GmFree(outputGm);
    AscendC::GmFree(workspaceGm);
    AscendC::GmFree(tilingGm);
    return out;
}
} // namespace

TEST(PdistKernelTest, fp32_general_p_nan_propagation)
{
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> input = {qnan, 0.0f, 1.0f, 0.0f, 2.0f, 0.0f};
    for (float p : {3.0f, 0.5f, 2.0f}) {
        const auto out = RunPdistFp32(input, 3U, 2U, p, 1U);
        ASSERT_EQ(out.size(), 3U);
        EXPECT_TRUE(std::isnan(out[0])) << "p=" << p;
        EXPECT_TRUE(std::isnan(out[1])) << "p=" << p;
        EXPECT_NEAR(out[2], 1.0f, 1e-4f) << "p=" << p;
    }

    const std::vector<float> mixed = {qnan, 1.0f, 2.0f, 1.0f, 2.0f, 1.0f};
    const auto mixedOut = RunPdistFp32(mixed, 3U, 2U, 3.0f, 1U);
    ASSERT_EQ(mixedOut.size(), 3U);
    EXPECT_TRUE(std::isnan(mixedOut[0]));
    EXPECT_TRUE(std::isnan(mixedOut[1]));
    EXPECT_FLOAT_EQ(mixedOut[2], 0.0f);
}

TEST(PdistKernelTest, fp32_general_p_zero_diff_no_ln0_nan)
{
    const std::vector<float> input = {1.0f, -0.0f, 1.0f, 0.0f, 4.0f, 0.0f};
    for (float p : {3.0f, 0.5f, 2.0f}) {
        const auto out = RunPdistFp32(input, 3U, 2U, p, 1U);
        ASSERT_EQ(out.size(), 3U);
        EXPECT_FLOAT_EQ(out[0], 0.0f) << "p=" << p;
        EXPECT_NEAR(out[1], 3.0f, 1e-4f) << "p=" << p;
        EXPECT_NEAR(out[2], 3.0f, 1e-4f) << "p=" << p;
    }
}

TEST(PdistKernelTest, fp32_p0_and_pinf_nan_propagation)
{
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const std::vector<float> input = {qnan, 0.0f, 1.0f, 2.0f, 1.0f, 0.0f};

    const auto outP0 = RunPdistFp32(input, 3U, 2U, 0.0f, 0U);
    ASSERT_EQ(outP0.size(), 3U);
    EXPECT_TRUE(std::isnan(outP0[0]));
    EXPECT_TRUE(std::isnan(outP0[1]));
    EXPECT_FLOAT_EQ(outP0[2], 1.0f);

    const auto outPinf = RunPdistFp32(input, 3U, 2U, pinf, 2U);
    ASSERT_EQ(outPinf.size(), 3U);
    EXPECT_TRUE(std::isnan(outPinf[0]));
    EXPECT_TRUE(std::isnan(outPinf[1]));
    EXPECT_FLOAT_EQ(outPinf[2], 2.0f);

    // Multi-chunk (cols=70 > ubTensorEachLoop=64): NaN in chunk 0 and chunk 1 must propagate for p=inf.
    const uint32_t cols = 70U;
    std::vector<float> multi(3U * cols, 0.0f);
    multi[0U] = qnan;
    multi[cols + 68U] = 3.0f;
    multi[2U * cols + 68U] = qnan;
    const auto outMultiInf = RunPdistFp32(multi, 3U, cols, pinf, 2U);
    ASSERT_EQ(outMultiInf.size(), 3U);
    EXPECT_TRUE(std::isnan(outMultiInf[0]));
    EXPECT_TRUE(std::isnan(outMultiInf[1]));
    EXPECT_TRUE(std::isnan(outMultiInf[2]));
}

TEST(PdistKernelTest, host_tiling_to_kernel_e2e_p2_and_pinf)
{
    const float pinf = std::numeric_limits<float>::infinity();
    const std::vector<float> input = {0.0f, 0.0f, 3.0f, 4.0f, 3.0f, 0.0f};

    const auto outP2 = RunPdistFp32HostToKernel(input, 3U, 2U, 2.0f);
    ASSERT_EQ(outP2.size(), 3U);
    EXPECT_NEAR(outP2[0], 5.0f, 1e-4f);
    EXPECT_NEAR(outP2[1], 3.0f, 1e-4f);
    EXPECT_NEAR(outP2[2], 4.0f, 1e-4f);

    const auto outPinf = RunPdistFp32HostToKernel(input, 3U, 2U, pinf);
    ASSERT_EQ(outPinf.size(), 3U);
    EXPECT_FLOAT_EQ(outPinf[0], 4.0f);
    EXPECT_FLOAT_EQ(outPinf[1], 3.0f);
    EXPECT_FLOAT_EQ(outPinf[2], 4.0f);

    // Multi-repeat (cols=200 > 64) through real PdistTilingFunc exercises ReduceMax Level-2 workBuf + tail.
    const uint32_t wideCols = 200U;
    std::vector<float> wideInput(3U * wideCols, 0.0f);
    wideInput[10U] = 3.0f;
    wideInput[wideCols + 10U] = 0.0f;
    wideInput[wideCols + 195U] = 4.0f;
    wideInput[2U * wideCols + 195U] = 10.0f;

    const auto wideP2 = RunPdistFp32HostToKernel(wideInput, 3U, wideCols, 2.0f);
    ASSERT_EQ(wideP2.size(), 3U);
    EXPECT_NEAR(wideP2[0], 5.0f, 1e-4f);
    EXPECT_NEAR(wideP2[1], std::sqrt(109.0f), 1e-3f);
    EXPECT_NEAR(wideP2[2], 6.0f, 1e-4f);

    const auto widePinf = RunPdistFp32HostToKernel(wideInput, 3U, wideCols, pinf);
    ASSERT_EQ(widePinf.size(), 3U);
    EXPECT_FLOAT_EQ(widePinf[0], 4.0f);
    EXPECT_FLOAT_EQ(widePinf[1], 10.0f);
    EXPECT_FLOAT_EQ(widePinf[2], 6.0f);
}

TEST(PdistKernelTest, host_tiling_to_kernel_e2e_large_cols_over_uint16_bytes)
{
    // cols=20000 => 80000 bytes (> UINT16_MAX=65535) in a single FP32 UB tile (ubTensorEachLoop=23616 on 192KiB UB).
    // Placing signal at col 19999 fails immediately if DataCopyParams::blockLen truncates 80000 -> 14464 bytes.
    const float pinf = std::numeric_limits<float>::infinity();
    const uint32_t largeCols = 20000U;
    std::vector<float> input(3U * largeCols, 0.0f);
    input[0U] = 3.0f;
    input[largeCols + 19999U] = 4.0f;
    input[2U * largeCols + 19999U] = 10.0f;

    const auto outP2 = RunPdistFp32HostToKernel(input, 3U, largeCols, 2.0f);
    ASSERT_EQ(outP2.size(), 3U);
    EXPECT_NEAR(outP2[0], 5.0f, 1e-4f);
    EXPECT_NEAR(outP2[1], std::sqrt(109.0f), 1e-3f);
    EXPECT_NEAR(outP2[2], 6.0f, 1e-4f);

    const auto outPinf = RunPdistFp32HostToKernel(input, 3U, largeCols, pinf);
    ASSERT_EQ(outPinf.size(), 3U);
    EXPECT_FLOAT_EQ(outPinf[0], 4.0f);
    EXPECT_FLOAT_EQ(outPinf[1], 10.0f);
    EXPECT_FLOAT_EQ(outPinf[2], 6.0f);

    const auto outP0 = RunPdistFp32HostToKernel(input, 3U, largeCols, 0.0f);
    ASSERT_EQ(outP0.size(), 3U);
    EXPECT_FLOAT_EQ(outP0[0], 2.0f);
    EXPECT_FLOAT_EQ(outP0[1], 2.0f);
    EXPECT_FLOAT_EQ(outP0[2], 1.0f);

    const auto outP3 = RunPdistFp32HostToKernel(input, 3U, largeCols, 3.0f);
    ASSERT_EQ(outP3.size(), 3U);
    EXPECT_NEAR(outP3[0], std::cbrt(91.0f), 1e-3f);
    EXPECT_NEAR(outP3[1], std::cbrt(1027.0f), 1e-2f);
    EXPECT_NEAR(outP3[2], 6.0f, 1e-3f);
}

TEST(PdistKernelTest, kernel_accepts_zero_reduce_buf_size_without_aliasing)
{
    const float pinf = std::numeric_limits<float>::infinity();
    const uint32_t cols = 130U;
    std::vector<float> input(3U * cols, 0.0f);
    input[5U] = 3.0f;
    input[cols + 129U] = 4.0f;
    input[2U * cols + 129U] = 9.0f;

    const auto outP2 = RunPdistFp32(input, 3U, cols, 2.0f, 1U, 0U, 256U);
    ASSERT_EQ(outP2.size(), 3U);
    EXPECT_NEAR(outP2[0], 5.0f, 1e-4f);
    EXPECT_NEAR(outP2[1], std::sqrt(90.0f), 1e-3f);
    EXPECT_NEAR(outP2[2], 5.0f, 1e-4f);

    const auto outPinf = RunPdistFp32(input, 3U, cols, pinf, 2U, 0U, 256U);
    ASSERT_EQ(outPinf.size(), 3U);
    EXPECT_FLOAT_EQ(outPinf[0], 4.0f);
    EXPECT_FLOAT_EQ(outPinf[1], 9.0f);
    EXPECT_FLOAT_EQ(outPinf[2], 5.0f);
}

TEST(PdistKernelTest, fp32_tiny_positive_p_unit_distance_no_nan)
{
    const float minSubnorm = std::numeric_limits<float>::denorm_min();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const std::vector<float> unitInput = {0.0f, 1.0f, 1.0f, qnan};
    for (float p : {1.0e-40f, minSubnorm}) {
        const auto out = RunPdistFp32HostToKernel(unitInput, 4U, 1U, p);
        ASSERT_EQ(out.size(), 6U);
        // pair (0,1): |0-1| = 1 -> 1.0f (must not become NaN via Ln(1) * (+inf))
        EXPECT_FLOAT_EQ(out[0], 1.0f) << "p=" << p;
        // pair (0,2): |0-1| = 1 -> 1.0f
        EXPECT_FLOAT_EQ(out[1], 1.0f) << "p=" << p;
        // pair (0,3): |0-NaN| -> NaN
        EXPECT_TRUE(std::isnan(out[2])) << "p=" << p;
        // pair (1,2): |1-1| = 0 -> 0.0f
        EXPECT_FLOAT_EQ(out[3], 0.0f) << "p=" << p;
        // pair (1,3) & (2,3): NaN
        EXPECT_TRUE(std::isnan(out[4])) << "p=" << p;
        EXPECT_TRUE(std::isnan(out[5])) << "p=" << p;
    }

    // Two nonzero coordinates with tiny p => sum = 2.0f => 2^(1/p) = +inf (must not be clamped to 1.0f).
    const std::vector<float> twoDim = {0.0f, 0.0f, 1.0f, 1.0f};
    for (float p : {1.0e-40f, minSubnorm}) {
        const auto out = RunPdistFp32HostToKernel(twoDim, 2U, 2U, p);
        ASSERT_EQ(out.size(), 1U);
        EXPECT_TRUE(std::isinf(out[0]) && out[0] > 0.0f) << "p=" << p;
    }
}

TEST(PdistKernelTest, fp16_general_p_zero_and_fractional)
{
    const std::vector<half> input = {static_cast<half>(1.0f), static_cast<half>(1.0f), static_cast<half>(1.0f),
                                     static_cast<half>(1.0f), static_cast<half>(2.0f), static_cast<half>(2.0f)};
    const auto outP3 = RunPdistFp16(input, 3U, 2U, 3.0f, 1U);
    ASSERT_EQ(outP3.size(), 3U);
    EXPECT_FLOAT_EQ(static_cast<float>(outP3[0]), 0.0f);
    EXPECT_NEAR(static_cast<float>(outP3[1]), std::cbrt(2.0f), 2e-2f);
    EXPECT_NEAR(static_cast<float>(outP3[2]), std::cbrt(2.0f), 2e-2f);
}
