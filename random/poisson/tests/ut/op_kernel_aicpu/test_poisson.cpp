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

#include <cstdlib>
#include <string>
#include <vector>

#include "Eigen/Core"

namespace aicpu {
namespace {
class PoissonUtTest : public testing::Test {};

uint32_t RunPoissonKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                          const std::vector<NodeDefBuilder::InputOutputNode>& outputs, bool hasSeed, int64_t seed)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "Poisson", "Poisson");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    if (hasSeed) {
        builder.Attr("seed", seed);
    }
    std::string nodeDefStr;
    nodeDef->SerializeToString(nodeDefStr);
    CpuKernelContext ctx(HOST);
    EXPECT_EQ(ctx.Init(nodeDef.get()), KERNEL_STATUS_OK);
    return CpuKernelRegister::Instance().RunCpuKernel(ctx);
}

// Recompute the Knuth Poisson sampling of the canndev source kernel:
// multiply uniform random values element-wise until the product is below exp(-rate).
template <typename T>
std::vector<T> ExpectedPoisson(const T* x, size_t num, int64_t seed)
{
    srand(static_cast<uint64_t>(seed));
    std::vector<T> expected(num);
    for (size_t j = 0; j < num; ++j) {
        T k = static_cast<T>(0);
        T p = static_cast<T>(1.0);
        T r = x[j];
        T l = exp(-r);
        while (p >= l) {
            T u = static_cast<T>(rand()) / static_cast<T>(RAND_MAX);
            p *= u;
            k += static_cast<T>(1);
        }
        expected[j] = static_cast<T>(k - static_cast<T>(1));
    }
    return expected;
}

template <typename T>
void ExpectPoissonOutput(const T* output, const std::vector<T>& expected)
{
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_GE(static_cast<double>(output[i]), 0.0) << "output[" << i << "] is negative";
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference sampling result";
    }
}
} // namespace

TEST_F(PoissonUtTest, FLOAT_WITH_SEED)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {-1.0F, -1.0F, -1.0F, -1.0F};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, 10),
              KERNEL_STATUS_OK);
    ExpectPoissonOutput<float>(output, ExpectedPoisson<float>(input, 4, 10));
}

TEST_F(PoissonUtTest, FLOAT16_WITH_SEED)
{
    const std::vector<int64_t> shape = {2, 2};
    Eigen::half input[4] = {Eigen::half(2.0F), Eigen::half(2.0F), Eigen::half(2.0F), Eigen::half(2.0F)};
    Eigen::half output[4] = {Eigen::half(-1.0F), Eigen::half(-1.0F), Eigen::half(-1.0F), Eigen::half(-1.0F)};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT16, shape, input}}, {{"y", DT_FLOAT16, shape, output}}, true, 10),
              KERNEL_STATUS_OK);
    ExpectPoissonOutput<Eigen::half>(output, ExpectedPoisson<Eigen::half>(input, 4, 10));
}

TEST_F(PoissonUtTest, FLOAT_WITHOUT_SEED)
{
    const std::vector<int64_t> shape = {8};
    float input[8] = {1.0F, 2.0F, 3.0F, 4.0F, 0.5F, 1.5F, 2.5F, 3.5F};
    float output[8] = {-1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F};

    // When the seed attribute is absent the kernel uses the default seed 0.
    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, false, 0),
              KERNEL_STATUS_OK);
    ExpectPoissonOutput<float>(output, ExpectedPoisson<float>(input, 8, 0));
}

TEST_F(PoissonUtTest, ZERO_RATE)
{
    const std::vector<int64_t> shape = {4};
    float input[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    float output[4] = {-1.0F, -1.0F, -1.0F, -1.0F};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, 7),
              KERNEL_STATUS_OK);
    ExpectPoissonOutput<float>(output, ExpectedPoisson<float>(input, 4, 7));
}

TEST_F(PoissonUtTest, DATA_TYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> shape = {2, 2};
    bool input[4] = {true};
    bool output[4] = {false};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_BOOL, shape, input}}, {{"y", DT_BOOL, shape, output}}, true, 10),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(PoissonUtTest, INPUT_OUTPUT_SIZE_MISMATCH)
{
    const std::vector<int64_t> inputShape = {2, 2};
    const std::vector<int64_t> outputShape = {2, 3};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[6] = {0.0F};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, inputShape, input}}, {{"y", DT_FLOAT, outputShape, output}}, true, 10),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(PoissonUtTest, INPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {2, 2};
    float output[4] = {0.0F};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, nullptr}}, {{"y", DT_FLOAT, shape, output}}, true, 10),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(PoissonUtTest, INPUT_MISSING)
{
    const std::vector<int64_t> shape = {2, 2};
    float output[4] = {0.0F};

    EXPECT_EQ(RunPoissonKernel({}, {{"y", DT_FLOAT, shape, output}}, true, 10), KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(PoissonUtTest, OUTPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};
    float extra[4] = {0.0F};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, input}},
                               {{"y", DT_FLOAT, shape, output}, {"y1", DT_FLOAT, shape, extra}}, true, 10),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(PoissonUtTest, OUTPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};

    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, nullptr}}, true, 10),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(PoissonUtTest, NEGATIVE_RATE_CURRENT_BEHAVIOR)
{
    const std::vector<int64_t> shape = {3};
    float input[3] = {-3.0F, -1.0F, -0.5F};
    float output[3] = {7.0F, 7.0F, 7.0F};

    // The source implementation does not validate rate >= 0: when exp(-rate) > 1 the while loop is skipped
    // and the output is sampleCount - 1 = -1.
    EXPECT_EQ(RunPoissonKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, 10),
              KERNEL_STATUS_OK);
    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(output[i], -1.0F) << "output[" << i << "]";
    }
}
} // namespace aicpu
