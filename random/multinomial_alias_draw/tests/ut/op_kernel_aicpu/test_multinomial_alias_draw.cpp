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

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace aicpu {
namespace {
class MultinomialAliasDrawUtTest : public testing::Test {};

const int32_t kRemainder = 10000;
const double kRandomDivisor = 10000.0;

struct DrawAttr {
    bool hasNumSamples = false;
    int64_t numSamples = 0;
    bool hasSeed = false;
    int64_t seed = 0;
};

uint32_t RunDrawKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                       const std::vector<NodeDefBuilder::InputOutputNode>& outputs, const DrawAttr& attr)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "MultinomialAliasDraw", "MultinomialAliasDraw");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    if (attr.hasNumSamples) {
        builder.Attr("num_samples", attr.numSamples);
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

// Recompute the alias-table sampling of the canndev source kernel:
// t = rand() % N, r = (rand() % 10000) / 10000, and pick t if r < q[t], otherwise j[t].
template <typename T>
std::vector<int64_t> ExpectedDraw(const T* q, const int64_t* j, int64_t dataNum, int numSamples, int64_t seed)
{
    srand(static_cast<uint64_t>(seed));
    std::vector<int64_t> expected(numSamples);
    for (int i = 0; i < numSamples; ++i) {
        const int t = static_cast<int>(rand() % dataNum);
        const double r = (rand() % kRemainder) / kRandomDivisor;
        expected[i] = (r < *(q + t)) ? t : *(j + t);
    }
    return expected;
}
} // namespace

TEST_F(MultinomialAliasDrawUtTest, FLOAT_SUCCESS)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {8};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t j[4] = {1, 0, 3, 2};
    int64_t output[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 8;
    attr.hasSeed = true;
    attr.seed = 10;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, j}}, {{"y", DT_INT64, outShape, output}},
                            attr),
              KERNEL_STATUS_OK);
    const std::vector<int64_t> expected = ExpectedDraw<float>(q, j, 4, 8, 10);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_GE(output[i], 0);
        EXPECT_LT(output[i], 4);
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference sampling result";
    }
}

TEST_F(MultinomialAliasDrawUtTest, DOUBLE_SUCCESS)
{
    const std::vector<int64_t> shape = {3};
    const std::vector<int64_t> outShape = {6};
    double q[3] = {0.0, 1.0, 0.5};
    int64_t j[3] = {2, 0, 1};
    int64_t output[6] = {-1, -1, -1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 6;

    // When the seed attribute is absent the kernel uses the default seed 0.
    EXPECT_EQ(RunDrawKernel({{"q", DT_DOUBLE, shape, q}, {"j", DT_INT64, shape, j}},
                            {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    const std::vector<int64_t> expected = ExpectedDraw<double>(q, j, 3, 6, 0);
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(output[i], expected[i]) << "output[" << i << "] mismatches the reference sampling result";
    }
}

TEST_F(MultinomialAliasDrawUtTest, EMPTY_Q_RETURNS_INVALID)
{
    const std::vector<int64_t> shape = {0};
    const std::vector<int64_t> outShape = {4};
    float q[1] = {0.0F};
    int64_t j[1] = {0};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, j}}, {{"y", DT_INT64, outShape, output}},
                            attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, Q_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    int16_t q[4] = {1, 1, 1, 1};
    int64_t j[4] = {1, 0, 3, 2};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_INT16, shape, q}, {"j", DT_INT64, shape, j}}, {{"y", DT_INT64, outShape, output}},
                            attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, J_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int32_t j[4] = {1, 0, 3, 2};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT32, shape, j}}, {{"y", DT_INT64, outShape, output}},
                            attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, NUM_SAMPLES_INVALID)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t j[4] = {1, 0, 3, 2};
    int64_t output[4] = {-1, -1, -1, -1};

    // When the attribute is absent the kernel uses the default value -1.
    DrawAttr missingAttr;
    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, j}}, {{"y", DT_INT64, outShape, output}},
                            missingAttr),
              KERNEL_STATUS_PARAM_INVALID);

    for (int64_t numSamples : {int64_t{0}, int64_t{-3}}) {
        DrawAttr attr;
        attr.hasNumSamples = true;
        attr.numSamples = numSamples;
        EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, j}},
                                {{"y", DT_INT64, outShape, output}}, attr),
                  KERNEL_STATUS_PARAM_INVALID)
            << "num_samples = " << numSamples;
    }
}

TEST_F(MultinomialAliasDrawUtTest, INPUT_NOT_1D)
{
    const std::vector<int64_t> qShape = {2, 2};
    const std::vector<int64_t> jShape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t j[4] = {1, 0, 3, 2};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, qShape, q}, {"j", DT_INT64, jShape, j}},
                            {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, jShape, q}, {"j", DT_INT64, qShape, j}},
                            {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, Q_J_NUM_MISMATCH)
{
    const std::vector<int64_t> qShape = {4};
    const std::vector<int64_t> jShape = {3};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t j[3] = {1, 0, 3};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, qShape, q}, {"j", DT_INT64, jShape, j}},
                            {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, INPUT_MISSING)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}}, {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(RunDrawKernel({}, {{"y", DT_INT64, outShape, output}}, attr), KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, INPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t j[4] = {1, 0, 3, 2};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, nullptr}, {"j", DT_INT64, shape, j}},
                            {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, OUTPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t j[4] = {1, 0, 3, 2};
    int64_t output[4] = {-1, -1, -1, -1};
    int64_t extra[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, j}},
                            {{"y", DT_INT64, outShape, output}, {"y1", DT_INT64, outShape, extra}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, J_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t output[4] = {-1, -1, -1, -1};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, nullptr}},
                            {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasDrawUtTest, OUTPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {4};
    const std::vector<int64_t> outShape = {4};
    float q[4] = {0.9F, 0.1F, 0.5F, 0.25F};
    int64_t j[4] = {1, 0, 3, 2};
    DrawAttr attr;
    attr.hasNumSamples = true;
    attr.numSamples = 4;

    EXPECT_EQ(RunDrawKernel({{"q", DT_FLOAT, shape, q}, {"j", DT_INT64, shape, j}},
                            {{"y", DT_INT64, outShape, nullptr}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}
} // namespace aicpu
