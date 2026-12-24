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

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "Eigen/Core"

namespace aicpu {
namespace {
class GeometricUtTest : public testing::Test {};

uint32_t RunGeometricKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                            const std::vector<NodeDefBuilder::InputOutputNode>& outputs, bool hasP, float p,
                            bool hasSeed = false, int64_t seed = 0)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "Geometric", "Geometric");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    if (hasP) {
        builder.Attr("p", p);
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

// The kernel always calls srand(seed), and seed defaults to 0,
// so the sample sequence is deterministic and can be recomputed element by element.
template <typename T>
std::vector<T> ExpectedGeometric(size_t num, float p, int64_t seed = 0)
{
    const double logOneMinusP = std::log1p(-static_cast<double>(p));
    srand(static_cast<uint32_t>(seed));
    std::vector<T> expected(num);
    for (size_t j = 0; j < num; ++j) {
        const double pV = static_cast<double>(rand()) / static_cast<double>(RAND_MAX);
        const long rnd = static_cast<int>(std::log(1 - pV) / logOneMinusP) + 1;
        expected[j] = static_cast<T>(rnd);
    }
    return expected;
}

template <typename T>
void ExpectGeometricOutput(const T* output, const std::vector<T>& expected)
{
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_GE(static_cast<double>(output[i]), 1.0) << "output[" << i << "] must be at least 1";
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference sampling result";
    }
}
} // namespace

TEST_F(GeometricUtTest, FLOAT_SUCCESS)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};

    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, 0.2F),
              KERNEL_STATUS_OK);
    ExpectGeometricOutput<float>(output, ExpectedGeometric<float>(4, 0.2F));
}

TEST_F(GeometricUtTest, FLOAT16_SUCCESS)
{
    const std::vector<int64_t> shape = {2, 2};
    Eigen::half input[4] = {Eigen::half(2.0F), Eigen::half(2.0F), Eigen::half(2.0F), Eigen::half(2.0F)};
    Eigen::half output[4] = {Eigen::half(0.0F)};

    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT16, shape, input}}, {{"y", DT_FLOAT16, shape, output}}, true, 0.5F),
              KERNEL_STATUS_OK);
    ExpectGeometricOutput<Eigen::half>(output, ExpectedGeometric<Eigen::half>(4, 0.5F));
}

TEST_F(GeometricUtTest, LARGE_SHAPE_SUCCESS)
{
    const std::vector<int64_t> shape = {3, 4, 5};
    std::vector<float> input(60, 1.0F);
    std::vector<float> output(60, 0.0F);

    EXPECT_EQ(
        RunGeometricKernel({{"x", DT_FLOAT, shape, input.data()}}, {{"y", DT_FLOAT, shape, output.data()}}, true, 0.8F),
        KERNEL_STATUS_OK);
    ExpectGeometricOutput<float>(output.data(), ExpectedGeometric<float>(60, 0.8F));
}

TEST_F(GeometricUtTest, ATTR_P_MISSING)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};

    // NormalCheck validates attrNames, so a missing p attribute returns PARAM_INVALID.
    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, false, 0.2F),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(GeometricUtTest, ATTR_P_OUT_OF_RANGE)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};
    for (float p : {1.2F, 1.0F, 0.0F, -0.2F}) {
        EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, p),
                  KERNEL_STATUS_PARAM_INVALID)
            << "p = " << p;
    }
}

TEST_F(GeometricUtTest, DATA_TYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> shape = {2, 3};
    bool input[6] = {true};
    bool output[6] = {false};

    EXPECT_EQ(RunGeometricKernel({{"x", DT_BOOL, shape, input}}, {{"y", DT_BOOL, shape, output}}, true, 0.2F),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(GeometricUtTest, INPUT_OUTPUT_SIZE_MISMATCH)
{
    const std::vector<int64_t> inputShape = {3, 3, 3};
    const std::vector<int64_t> outputShape = {3, 4, 2};
    int32_t input[27] = {1};
    int32_t output[24] = {1};

    EXPECT_EQ(
        RunGeometricKernel({{"x", DT_FLOAT, inputShape, input}}, {{"y", DT_FLOAT, outputShape, output}}, true, 0.2F),
        KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(GeometricUtTest, INPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {2, 11};
    float output[22] = {0.0F};

    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, nullptr}}, {{"y", DT_FLOAT, shape, output}}, true, 0.2F),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(GeometricUtTest, INPUT_MISSING)
{
    const std::vector<int64_t> shape = {2, 2};
    float output[4] = {0.0F};

    EXPECT_EQ(RunGeometricKernel({}, {{"y", DT_FLOAT, shape, output}}, true, 0.2F), KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(GeometricUtTest, OUTPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};
    float extra[4] = {0.0F};

    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, input}},
                                 {{"y", DT_FLOAT, shape, output}, {"y1", DT_FLOAT, shape, extra}}, true, 0.2F),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(GeometricUtTest, ATTR_SEED_USED)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};

    // The kernel reads the seed attribute and initializes the random sequence with it when present.
    EXPECT_EQ(
        RunGeometricKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, 0.3F, true, 7),
        KERNEL_STATUS_OK);
    ExpectGeometricOutput<float>(output, ExpectedGeometric<float>(4, 0.3F, 7));
}

TEST_F(GeometricUtTest, SMALL_P_ALLOWED)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};

    // For a very small p, 1 - p rounds to 1 in float; the kernel uses log1p in double precision,
    // so a valid input must not be rejected.
    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, true, 1.0e-8F),
              KERNEL_STATUS_OK);
    ExpectGeometricOutput<float>(output, ExpectedGeometric<float>(4, 1.0e-8F));
}

TEST_F(GeometricUtTest, OUTPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};

    EXPECT_EQ(RunGeometricKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, nullptr}}, true, 0.2F),
              KERNEL_STATUS_PARAM_INVALID);
}
} // namespace aicpu
