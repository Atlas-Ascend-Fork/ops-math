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
#include <cstring>
#include <string>
#include <vector>

#include "Eigen/Core"

namespace aicpu {
namespace {
class StatelessBernoulliUtTest : public testing::Test {};

// PhiloxRandomDist uses group_count / max_core_num as the ParallelFor shard size, which can be 0
// on machines with many cores, causing the entire sampling step to be skipped (same as the canndev source).
// The output size is enlarged to 4096 here so the sampling path is still covered on multi-core machines.
constexpr int64_t kElementNum = 4096;
const std::vector<int64_t> kScalarShape = {1};

struct BernoulliAttr {
    bool hasDtype = false;
    DataType dtype = DT_FLOAT;
};

uint32_t RunBernoulliKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                            const std::vector<NodeDefBuilder::InputOutputNode>& outputs, const BernoulliAttr& attr)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "StatelessBernoulli", "StatelessBernoulli");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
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

// Bernoulli sampling outputs are always 0 or 1 (for bool, integer, and floating-point types alike).
template <typename T>
void ExpectBernoulliValues(const T* output, size_t num)
{
    for (size_t i = 0; i < num; ++i) {
        const double value = static_cast<double>(output[i]);
        EXPECT_TRUE(value == 0.0 || value == 1.0) << "output[" << i << "] = " << value << " is not a bernoulli value";
    }
}

std::vector<float> MakeProbs(int64_t num)
{
    std::vector<float> probs(num);
    for (int64_t i = 0; i < num; ++i) {
        probs[i] = static_cast<float>(i % 10) / 10.0F;
    }
    return probs;
}

template <typename OutputT>
void ExpectOutputDtypeSupported(DataType outputDtype, int64_t seedValue, int64_t offsetValue)
{
    const std::vector<int64_t> probShape = {1};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    float prob[1] = {0.5F};
    int64_t seed[1] = {seedValue};
    int64_t offset[1] = {offsetValue};
    std::vector<OutputT> output(kElementNum, static_cast<OutputT>(0));
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = outputDtype;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", outputDtype, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK)
        << "output dtype = " << static_cast<int>(outputDtype);
    ExpectBernoulliValues<OutputT>(output.data(), output.size());
}
} // namespace

TEST_F(StatelessBernoulliUtTest, FLOAT_PROB_TENSOR_INPUT)
{
    const std::vector<int64_t> probShape = {kElementNum};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    std::vector<float> prob = MakeProbs(kElementNum);
    int64_t seed[1] = {1};
    int64_t offset[1] = {1};
    std::vector<float> output(kElementNum, -1.0F);
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob.data()},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_FLOAT, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    ExpectBernoulliValues<float>(output.data(), output.size());
}

TEST_F(StatelessBernoulliUtTest, FLOAT_PROB_SCALAR_INPUT)
{
    const std::vector<int64_t> probShape = {1};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    float prob[1] = {0.5F};
    int64_t seed[1] = {2};
    int64_t offset[1] = {2};
    std::vector<float> output(kElementNum, -1.0F);

    // With a single-element prob the kernel uses BernoulliScalarDistribution,
    // and the dtype attribute defaults to DT_FLOAT.
    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_FLOAT, outShape, output.data()}}, {}),
              KERNEL_STATUS_OK);
    ExpectBernoulliValues<float>(output.data(), output.size());
}

TEST_F(StatelessBernoulliUtTest, DOUBLE_PROB_INT32_OUTPUT)
{
    const std::vector<int64_t> probShape = {kElementNum};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    std::vector<double> prob(kElementNum);
    for (int64_t i = 0; i < kElementNum; ++i) {
        prob[i] = static_cast<double>(i % 10) / 10.0;
    }
    int64_t seed[1] = {3};
    int64_t offset[1] = {3};
    std::vector<int32_t> output(kElementNum, -1);
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_INT32;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_DOUBLE, probShape, prob.data()},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_INT32, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    ExpectBernoulliValues<int32_t>(output.data(), output.size());
}

TEST_F(StatelessBernoulliUtTest, FLOAT16_PROB_BOOL_OUTPUT)
{
    const std::vector<int64_t> probShape = {kElementNum};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    std::vector<Eigen::half> prob(kElementNum);
    for (int64_t i = 0; i < kElementNum; ++i) {
        prob[i] = Eigen::half(static_cast<float>(i % 10) / 10.0F);
    }
    int64_t seed[1] = {4};
    int64_t offset[1] = {4};
    std::vector<char> output(kElementNum, 0);
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_BOOL;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT16, probShape, prob.data()},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_BOOL, outShape, reinterpret_cast<bool*>(output.data())}}, attr),
              KERNEL_STATUS_OK);
    for (size_t i = 0; i < output.size(); ++i) {
        EXPECT_TRUE(output[i] == 0 || output[i] == 1) << "output[" << i << "] is not a bernoulli value";
    }
}

TEST_F(StatelessBernoulliUtTest, BFLOAT16_PROB_FLOAT16_OUTPUT)
{
    const std::vector<int64_t> probShape = {kElementNum};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    std::vector<Eigen::bfloat16> prob(kElementNum);
    for (int64_t i = 0; i < kElementNum; ++i) {
        prob[i] = Eigen::bfloat16(static_cast<float>(i % 10) / 10.0F);
    }
    int64_t seed[1] = {5};
    int64_t offset[1] = {5};
    std::vector<Eigen::half> output(kElementNum, Eigen::half(-1.0F));
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT16;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_BFLOAT16, probShape, prob.data()},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_FLOAT16, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    ExpectBernoulliValues<Eigen::half>(output.data(), output.size());
}

TEST_F(StatelessBernoulliUtTest, SAME_SEED_IS_REPRODUCIBLE)
{
    const std::vector<int64_t> probShape = {kElementNum};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    std::vector<float> prob = MakeProbs(kElementNum);
    int64_t seed[1] = {123};
    int64_t offset[1] = {456};
    std::vector<float> first(kElementNum, 0.0F);
    std::vector<float> second(kElementNum, 0.0F);
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    const std::vector<NodeDefBuilder::InputOutputNode> inputs = {{"shape", DT_INT64, kScalarShape, shapeData},
                                                                 {"prob", DT_FLOAT, probShape, prob.data()},
                                                                 {"seed", DT_INT64, kScalarShape, seed},
                                                                 {"offset", DT_INT64, kScalarShape, offset}};
    EXPECT_EQ(RunBernoulliKernel(inputs, {{"y", DT_FLOAT, outShape, first.data()}}, attr), KERNEL_STATUS_OK);
    EXPECT_EQ(RunBernoulliKernel(inputs, {{"y", DT_FLOAT, outShape, second.data()}}, attr), KERNEL_STATUS_OK);
    EXPECT_EQ(0, std::memcmp(first.data(), second.data(), first.size() * sizeof(float)));
}

TEST_F(StatelessBernoulliUtTest, PROB_OUT_OF_RANGE)
{
    const std::vector<int64_t> probShape = {kElementNum};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    int64_t seed[1] = {6};
    int64_t offset[1] = {6};
    std::vector<float> output(kElementNum, 0.0F);
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    for (float badProb : {1.5F, -0.5F}) {
        std::vector<float> prob = MakeProbs(kElementNum);
        prob[0] = badProb;
        EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                      {"prob", DT_FLOAT, probShape, prob.data()},
                                      {"seed", DT_INT64, kScalarShape, seed},
                                      {"offset", DT_INT64, kScalarShape, offset}},
                                     {{"y", DT_FLOAT, outShape, output.data()}}, attr),
                  KERNEL_STATUS_PARAM_INVALID)
            << "prob = " << badProb;
    }
}

TEST_F(StatelessBernoulliUtTest, PROB_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> probShape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    int32_t prob[4] = {0, 1, 0, 1};
    int64_t seed[1] = {7};
    int64_t offset[1] = {7};
    float output[4] = {0.0F};
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_INT32, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_FLOAT, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, OUTPUT_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> probShape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    float prob[4] = {0.5F, 0.5F, 0.5F, 0.5F};
    int64_t seed[1] = {8};
    int64_t offset[1] = {8};
    float output[8] = {0.0F};
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_COMPLEX64;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_COMPLEX64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, SEED_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> probShape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    float prob[4] = {0.5F, 0.5F, 0.5F, 0.5F};
    int32_t seed[1] = {9};
    int64_t offset[1] = {9};
    float output[4] = {0.0F};
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT32, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_FLOAT, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, OFFSET_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> probShape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    float prob[4] = {0.5F, 0.5F, 0.5F, 0.5F};
    int64_t seed[1] = {10};
    int32_t offset[1] = {10};
    float output[4] = {0.0F};
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT32, kScalarShape, offset}},
                                 {{"y", DT_FLOAT, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, PROB_INPUT_MISSING)
{
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    float output[4] = {0.0F};

    EXPECT_EQ(
        RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData}}, {{"y", DT_FLOAT, outShape, output}}, {}),
        KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, OUTPUT_MISSING)
{
    const std::vector<int64_t> probShape = {4};
    int64_t shapeData[1] = {4};
    float prob[4] = {0.5F, 0.5F, 0.5F, 0.5F};
    int64_t seed[1] = {11};
    int64_t offset[1] = {11};

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, SEED_INPUT_MISSING)
{
    const std::vector<int64_t> probShape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    float prob[4] = {0.5F, 0.5F, 0.5F, 0.5F};
    float output[4] = {0.0F};

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData}, {"prob", DT_FLOAT, probShape, prob}},
                                 {{"y", DT_FLOAT, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, OFFSET_INPUT_MISSING)
{
    const std::vector<int64_t> probShape = {4};
    const std::vector<int64_t> outShape = {4};
    int64_t shapeData[1] = {4};
    float prob[4] = {0.5F, 0.5F, 0.5F, 0.5F};
    int64_t seed[1] = {12};
    float output[4] = {0.0F};

    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed}},
                                 {{"y", DT_FLOAT, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(StatelessBernoulliUtTest, RANDOM_SEED_FALLBACK)
{
    const std::vector<int64_t> probShape = {1};
    const std::vector<int64_t> outShape = {kElementNum};
    int64_t shapeData[1] = {kElementNum};
    float prob[1] = {0.5F};
    int64_t seed[1] = {-1};
    int64_t offset[1] = {0};
    std::vector<float> output(kElementNum, -1.0F);
    BernoulliAttr attr;
    attr.hasDtype = true;
    attr.dtype = DT_FLOAT;

    // When seed == -1 and offset == 0, the kernel uses random::New64() to generate the random seed and offset.
    EXPECT_EQ(RunBernoulliKernel({{"shape", DT_INT64, kScalarShape, shapeData},
                                  {"prob", DT_FLOAT, probShape, prob},
                                  {"seed", DT_INT64, kScalarShape, seed},
                                  {"offset", DT_INT64, kScalarShape, offset}},
                                 {{"y", DT_FLOAT, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    ExpectBernoulliValues<float>(output.data(), output.size());
}

TEST_F(StatelessBernoulliUtTest, REMAINING_OUTPUT_DTYPES)
{
    ExpectOutputDtypeSupported<int8_t>(DT_INT8, 20, 20);
    ExpectOutputDtypeSupported<uint8_t>(DT_UINT8, 21, 21);
    ExpectOutputDtypeSupported<int16_t>(DT_INT16, 22, 22);
    ExpectOutputDtypeSupported<uint16_t>(DT_UINT16, 23, 23);
    ExpectOutputDtypeSupported<uint32_t>(DT_UINT32, 24, 24);
    ExpectOutputDtypeSupported<int64_t>(DT_INT64, 25, 25);
    ExpectOutputDtypeSupported<uint64_t>(DT_UINT64, 26, 26);
    ExpectOutputDtypeSupported<double>(DT_DOUBLE, 27, 27);
    ExpectOutputDtypeSupported<Eigen::bfloat16>(DT_BFLOAT16, 28, 28);
}
} // namespace aicpu
