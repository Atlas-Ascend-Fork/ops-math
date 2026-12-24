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
#include <cstring>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "unsupported/Eigen/CXX11/Tensor"

namespace aicpu {
namespace {
class ExponentialUtTest : public testing::Test {};

struct ExponentialAttr {
    bool hasLambda = false;
    float lambda = 1.0F;
    bool hasSeed = false;
    int64_t seed = 0;
};

uint32_t RunExponentialKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                              const std::vector<NodeDefBuilder::InputOutputNode>& outputs, const ExponentialAttr& attr)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "Exponential", "Exponential");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    if (attr.hasLambda) {
        builder.Attr("lambda", attr.lambda);
    }
    if (attr.hasSeed) {
        builder.Attr("seed", attr.seed);
    }
    std::string nodeDefStr;
    nodeDef->SerializeToString(nodeDefStr);
    CpuKernelContext ctx(HOST);
    EXPECT_EQ(ctx.Init(nodeDef.get()), KERNEL_STATUS_OK);
    return CpuKernelRegister::Instance().RunCpuKernel(ctx);
}

// Recompute the inverse-transform sampling formula of the canndev source kernel:
// y = -ln(1 - u) / lambda, where u is uniform for the given seed.
// Note that Eigen's UniformRandomGenerator uses a random seed when seed is 0,
// so only a non-zero seed gives deterministic expected values.
template <typename T>
std::vector<T> ExpectedExponential(size_t num, float lambda, uint64_t seed)
{
    Eigen::Tensor<T, 1> ones(num);
    ones.setConstant(static_cast<T>(1.0));
    Eigen::Tensor<T, 1> lambdas(num);
    lambdas.setConstant(static_cast<T>(lambda));
    Eigen::Tensor<T, 1> uniform(num);
    uniform = uniform.random(Eigen::internal::UniformRandomGenerator<T>(seed));
    Eigen::Tensor<T, 1> expected = -(ones - uniform).log() / lambdas;
    return std::vector<T>(expected.data(), expected.data() + num);
}

template <typename T>
void ExpectExponentialOutput(const T* output, size_t num, const std::vector<T>& expected)
{
    for (size_t i = 0; i < num; ++i) {
        const double value = static_cast<double>(output[i]);
        // Inverse-transform exponential sampling yields values in [0, +inf).
        EXPECT_TRUE(std::isfinite(value)) << "output[" << i << "] is not finite";
        EXPECT_GE(value, 0.0) << "output[" << i << "] is negative";
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference sampling result";
    }
}

template <typename T>
void ExpectExponentialRange(const T* output, size_t num, double upperBound)
{
    for (size_t i = 0; i < num; ++i) {
        const double value = static_cast<double>(output[i]);
        EXPECT_TRUE(std::isfinite(value)) << "output[" << i << "] is not finite";
        EXPECT_GE(value, 0.0) << "output[" << i << "] is negative";
        EXPECT_LE(value, upperBound) << "output[" << i << "] exceeds the sampling range";
    }
}
} // namespace

TEST_F(ExponentialUtTest, FLOAT_WITH_SEED)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {-1.0F, -1.0F, -1.0F, -1.0F};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 5.0F;
    attr.hasSeed = true;
    attr.seed = 10;

    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectExponentialOutput<float>(output, 4, ExpectedExponential<float>(4, 5.0F, 10));
}

TEST_F(ExponentialUtTest, FLOAT16_WITH_SEED)
{
    const std::vector<int64_t> shape = {2, 2};
    Eigen::half input[4] = {Eigen::half(2.0F), Eigen::half(2.0F), Eigen::half(2.0F), Eigen::half(2.0F)};
    Eigen::half output[4] = {Eigen::half(-1.0F), Eigen::half(-1.0F), Eigen::half(-1.0F), Eigen::half(-1.0F)};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 3.0F;
    attr.hasSeed = true;
    attr.seed = 10;

    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT16, shape, input}}, {{"y", DT_FLOAT16, shape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectExponentialOutput<Eigen::half>(output, 4, ExpectedExponential<Eigen::half>(4, 3.0F, 10));
}

TEST_F(ExponentialUtTest, DOUBLE_WITHOUT_SEED)
{
    const std::vector<int64_t> shape = {2, 2};
    double input[4] = {2.0, 2.0, 2.0, 2.0};
    double output[4] = {-1.0, -1.0, -1.0, -1.0};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 2.0F;

    // When the seed attribute is absent the kernel uses the default seed 0, so Eigen uses a random seed
    // and only the value range can be checked.
    EXPECT_EQ(RunExponentialKernel({{"x", DT_DOUBLE, shape, input}}, {{"y", DT_DOUBLE, shape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectExponentialRange<double>(output, 4, 64.0);
}

TEST_F(ExponentialUtTest, ATTRS_DEFAULTED)
{
    const std::vector<int64_t> shape = {8};
    float input[8] = {0.0F};
    float output[8] = {-1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F, -1.0F};

    // When both lambda and seed attributes are absent the kernel uses the defaults 1.0 / 0.
    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, output}}, {}),
              KERNEL_STATUS_OK);
    ExpectExponentialRange<float>(output, 8, 64.0F);
}

TEST_F(ExponentialUtTest, SAME_SEED_IS_REPRODUCIBLE)
{
    const std::vector<int64_t> shape = {6};
    float input[6] = {1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F};
    float first[6] = {0.0F};
    float second[6] = {0.0F};
    float otherSeed[6] = {0.0F};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 4.0F;
    attr.hasSeed = true;
    attr.seed = 1234;

    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, first}}, attr),
              KERNEL_STATUS_OK);
    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, second}}, attr),
              KERNEL_STATUS_OK);
    EXPECT_EQ(0, std::memcmp(first, second, sizeof(first)));

    attr.seed = 4321;
    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, otherSeed}}, attr),
              KERNEL_STATUS_OK);
    EXPECT_NE(0, std::memcmp(first, otherSeed, sizeof(first)));
}

TEST_F(ExponentialUtTest, INPUT_OUTPUT_DTYPE_MISMATCH)
{
    const std::vector<int64_t> shape = {2, 2};
    double input[4] = {2.0, 2.0, 2.0, 2.0};
    float output[4] = {0.0F};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 1.0F;

    EXPECT_EQ(RunExponentialKernel({{"x", DT_DOUBLE, shape, input}}, {{"y", DT_FLOAT, shape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ExponentialUtTest, DATA_TYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> shape = {2, 2};
    int16_t input[4] = {2, 2, 2, 2};
    int16_t output[4] = {0};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 1.0F;

    EXPECT_EQ(RunExponentialKernel({{"x", DT_INT16, shape, input}}, {{"y", DT_INT16, shape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ExponentialUtTest, LAMBDA_INVALID)
{
    const std::vector<int64_t> shape = {2, 2};
    double input[4] = {2.0, 2.0, 2.0, 2.0};
    double output[4] = {0.0};
    for (float lambda : {-1.1F, 0.0F}) {
        ExponentialAttr attr;
        attr.hasLambda = true;
        attr.lambda = lambda;
        EXPECT_EQ(RunExponentialKernel({{"x", DT_DOUBLE, shape, input}}, {{"y", DT_DOUBLE, shape, output}}, attr),
                  KERNEL_STATUS_PARAM_INVALID)
            << "lambda = " << lambda;
    }
}

TEST_F(ExponentialUtTest, INPUT_MISSING)
{
    const std::vector<int64_t> shape = {2, 2};
    float output[4] = {0.0F};

    EXPECT_EQ(RunExponentialKernel({}, {{"y", DT_FLOAT, shape, output}}, {}), KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ExponentialUtTest, INPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {2, 2};
    float output[4] = {0.0F};

    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, nullptr}}, {{"y", DT_FLOAT, shape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ExponentialUtTest, OUTPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    float output[4] = {0.0F};
    float extra[4] = {0.0F};

    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}},
                                   {{"y", DT_FLOAT, shape, output}, {"y1", DT_FLOAT, shape, extra}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(ExponentialUtTest, OUTPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {2, 2};
    float input[4] = {2.0F, 2.0F, 2.0F, 2.0F};
    ExponentialAttr attr;
    attr.hasLambda = true;
    attr.lambda = 1.0F;

    EXPECT_EQ(RunExponentialKernel({{"x", DT_FLOAT, shape, input}}, {{"y", DT_FLOAT, shape, nullptr}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}
} // namespace aicpu
