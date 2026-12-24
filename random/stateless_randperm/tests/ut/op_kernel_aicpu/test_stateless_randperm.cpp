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
#ifndef private
#define private public
#define protected public
#endif
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "utils/aicpu_test_utils.h"
#undef private
#undef protected

#include <algorithm>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "Eigen/Core"

namespace aicpu {
namespace {
class StatelessRandpermUtTest : public testing::Test {};

struct RandpermAttr {
    bool hasLayout = false;
    int64_t layout = 0;
    bool hasDtype = false;
    DataType dtype = DT_INT64;
};

uint32_t RunRandpermKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                           const std::vector<NodeDefBuilder::InputOutputNode>& outputs, const RandpermAttr& attr)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "StatelessRandperm", "StatelessRandperm");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    if (attr.hasLayout) {
        builder.Attr("layout", attr.layout);
    }
    if (attr.hasDtype) {
        builder.Attr("dtype", attr.dtype);
    }
    std::string nodeDefStr;
    nodeDef->SerializeToString(nodeDefStr);
    CpuKernelContext ctx(HOST);
    EXPECT_EQ(ctx.Init(nodeDef.get()), KERNEL_STATUS_OK);
    return CpuKernelRegister::Instance().RunCpuKernel(ctx);
}

// The kernel generates a permutation of [0, n) with std::mt19937_64(finalSeed) and std::shuffle,
// so the result is reproducible for a fixed seed.
template <typename T>
std::vector<T> ExpectedPermutation(int64_t n, int64_t finalSeed)
{
    std::vector<T> temp;
    std::mt19937_64 gen(finalSeed);
    for (int64_t i = 0; i < n; i++) {
        temp.push_back(static_cast<T>(i));
    }
    std::shuffle(temp.begin(), temp.end(), gen);
    return temp;
}

std::vector<int64_t> MakeInputs(int64_t n, int64_t seed, int64_t offset, int64_t* nBuf, int64_t* seedBuf,
                                int64_t* offsetBuf)
{
    *nBuf = n;
    *seedBuf = seed;
    *offsetBuf = offset;
    return {1};
}

template <typename T>
void ExpectDtypePermutation(DataType dtype, int64_t n, int64_t finalSeed)
{
    int64_t nBuf = n;
    int64_t seedBuf = 0;
    int64_t offsetBuf = finalSeed;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {n};
    std::vector<T> output(static_cast<size_t>(n), static_cast<T>(0));
    RandpermAttr attr;
    attr.hasDtype = true;
    attr.dtype = dtype;

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", dtype, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK)
        << "dtype = " << static_cast<int>(dtype);
    const std::vector<T> expected = ExpectedPermutation<T>(n, finalSeed);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference permutation";
    }
}
} // namespace

TEST_F(StatelessRandpermUtTest, INT64_DEFAULT_DTYPE)
{
    int64_t nBuf = 0;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 0;
    const std::vector<int64_t> scalarShape = MakeInputs(8, 0, 1, &nBuf, &seedBuf, &offsetBuf);
    const std::vector<int64_t> outShape = {8};
    int64_t output[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    // When offset is non-zero, finalSeed is offset, so the seed is fixed at 1.
    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_OK);

    const std::vector<int64_t> expected = ExpectedPermutation<int64_t>(8, 1);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference permutation";
    }
}

TEST_F(StatelessRandpermUtTest, FLOAT_DTYPE)
{
    int64_t nBuf = 0;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 0;
    const std::vector<int64_t> scalarShape = MakeInputs(6, 42, 0, &nBuf, &seedBuf, &offsetBuf);
    const std::vector<int64_t> outShape = {6};
    float output[6] = {-1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F};
    RandpermAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    // When offset is 0 and seed is not -1, finalSeed is seed.
    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_FLOAT, outShape, output}}, attr),
              KERNEL_STATUS_OK);

    const std::vector<float> expected = ExpectedPermutation<float>(6, 42);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_FLOAT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference permutation";
    }
}

TEST_F(StatelessRandpermUtTest, FLOAT16_DTYPE)
{
    int64_t nBuf = 0;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 0;
    const std::vector<int64_t> scalarShape = MakeInputs(6, 7, 0, &nBuf, &seedBuf, &offsetBuf);
    const std::vector<int64_t> outShape = {6};
    Eigen::half output[6] = {Eigen::half(-1.0F), Eigen::half(-1.0F), Eigen::half(-1.0F),
                             Eigen::half(-1.0F), Eigen::half(-1.0F), Eigen::half(-1.0F)};
    RandpermAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT16;

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_FLOAT16, outShape, output}}, attr),
              KERNEL_STATUS_OK);

    const std::vector<float> expected = ExpectedPermutation<float>(6, 7);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output[i], static_cast<Eigen::half>(expected[i]))
            << "output[" << i << "] mismatches the reference permutation";
    }
}

TEST_F(StatelessRandpermUtTest, BFLOAT16_DTYPE)
{
    int64_t nBuf = 0;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 0;
    const std::vector<int64_t> scalarShape = MakeInputs(6, 7, 0, &nBuf, &seedBuf, &offsetBuf);
    const std::vector<int64_t> outShape = {6};
    Eigen::bfloat16 output[6] = {Eigen::bfloat16(-1.0F), Eigen::bfloat16(-1.0F), Eigen::bfloat16(-1.0F),
                                 Eigen::bfloat16(-1.0F), Eigen::bfloat16(-1.0F), Eigen::bfloat16(-1.0F)};
    RandpermAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_BFLOAT16;

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_BFLOAT16, outShape, output}}, attr),
              KERNEL_STATUS_OK);

    const std::vector<float> expected = ExpectedPermutation<float>(6, 7);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output[i], static_cast<Eigen::bfloat16>(expected[i]))
            << "output[" << i << "] mismatches the reference permutation";
    }
}

TEST_F(StatelessRandpermUtTest, PARALLEL_PATH)
{
    const int64_t n = 8192;
    int64_t nBuf = n;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 3;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {n};
    std::vector<int64_t> output(n, -1);

    // When the output element count exceeds kParallelDataNums, copying uses the ParallelFor sharding path.
    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output.data()}}, {}),
              KERNEL_STATUS_OK);

    const std::vector<int64_t> expected = ExpectedPermutation<int64_t>(n, 3);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference permutation";
    }
}

TEST_F(StatelessRandpermUtTest, N_EXCEEDS_DTYPE_RANGE)
{
    int64_t nBuf = 200;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {200};
    std::vector<int8_t> output(200, -7);
    RandpermAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_INT8;

    // When n exceeds the int8 value range, the canndev source skips the whole computation and leaves the output
    // unchanged.
    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT8, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_EQ(output[i], -7) << "output[" << i << "] should stay untouched";
    }
}

TEST_F(StatelessRandpermUtTest, NEGATIVE_N)
{
    int64_t nBuf = -1;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    int64_t output[4] = {0};

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, NEGATIVE_LAYOUT)
{
    int64_t nBuf = 4;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    int64_t output[4] = {0};
    RandpermAttr attr;
    attr.hasLayout = true;
    attr.layout = -1;

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, DTYPE_NOT_SUPPORT)
{
    int64_t nBuf = 4;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    bool output[4] = {false};
    RandpermAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_BOOL;

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_BOOL, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, SEED_DTYPE_NOT_SUPPORT)
{
    int64_t nBuf = 4;
    int32_t seedBuf = 0;
    int64_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    int64_t output[4] = {0};

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT32, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, OFFSET_DTYPE_NOT_SUPPORT)
{
    int64_t nBuf = 4;
    int64_t seedBuf = 0;
    int32_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    int64_t output[4] = {0};

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT32, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, INPUT_MISSING)
{
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    int64_t nBuf = 4;
    int64_t output[4] = {0};

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf}}, {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, N_INPUT_MISSING)
{
    const std::vector<int64_t> outShape = {4};
    int64_t output[4] = {0};

    EXPECT_EQ(RunRandpermKernel({}, {{"y", DT_INT64, outShape, output}}, {}), KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessRandpermUtTest, REMAINING_DTYPES)
{
    ExpectDtypePermutation<double>(DT_DOUBLE, 6, 42);
    ExpectDtypePermutation<int32_t>(DT_INT32, 6, 42);
    ExpectDtypePermutation<int16_t>(DT_INT16, 6, 42);
    ExpectDtypePermutation<uint8_t>(DT_UINT8, 6, 42);
}

TEST_F(StatelessRandpermUtTest, RANDOM_SEED_FALLBACK)
{
    int64_t nBuf = 8;
    int64_t seedBuf = -1;
    int64_t offsetBuf = 0;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {8};
    int64_t output[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

    // When seed == -1 and offset == 0, the kernel uses its local New64() to generate a random seed,
    // so only verify that the output is a permutation of [0, n).
    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_OK);
    std::vector<int64_t> sorted(output, output + 8);
    std::sort(sorted.begin(), sorted.end());
    for (size_t i = 0; i < sorted.size(); ++i) {
        EXPECT_EQ(sorted[i], static_cast<int64_t>(i)) << "output is not a permutation of [0, n)";
    }
}

TEST_F(StatelessRandpermUtTest, LAYOUT_NON_NEGATIVE)
{
    int64_t nBuf = 4;
    int64_t seedBuf = 0;
    int64_t offsetBuf = 1;
    const std::vector<int64_t> scalarShape = {1};
    const std::vector<int64_t> outShape = {4};
    int64_t output[4] = {-1, -1, -1, -1};
    RandpermAttr attr;
    attr.hasLayout = true;
    attr.layout = 1;

    EXPECT_EQ(RunRandpermKernel({{"n", DT_INT64, scalarShape, &nBuf},
                                 {"seed", DT_INT64, scalarShape, &seedBuf},
                                 {"offset", DT_INT64, scalarShape, &offsetBuf}},
                                {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    const std::vector<int64_t> expected = ExpectedPermutation<int64_t>(4, 1);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference permutation";
    }
}
} // namespace aicpu
