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
class MultinomialWithReplacementUtTest : public testing::Test {};

struct MultinomialAttr {
    bool hasNumsamples = false;
    int64_t numsamples = 0;
    bool hasReplacement = false;
    bool replacement = false;
};

uint32_t RunMultinomialKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                              const std::vector<NodeDefBuilder::InputOutputNode>& outputs, const MultinomialAttr& attr)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "MultinomialWithReplacement", "MultinomialWithReplacement");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    if (attr.hasNumsamples) {
        builder.Attr("numsamples", attr.numsamples);
    }
    if (attr.hasReplacement) {
        builder.Attr("replacement", attr.replacement);
    }
    std::string nodeDefStr;
    nodeDef->SerializeToString(nodeDefStr);
    CpuKernelContext ctx(HOST);
    EXPECT_EQ(ctx.Init(nodeDef.get()), KERNEL_STATUS_OK);
    return CpuKernelRegister::Instance().RunCpuKernel(ctx);
}

// Sampled results must be class indices in [0, numClasses).
void ExpectClassIndex(const int64_t* output, size_t num, int64_t numClasses)
{
    for (size_t i = 0; i < num; ++i) {
        EXPECT_GE(output[i], 0) << "output[" << i << "] is negative";
        EXPECT_LT(output[i], numClasses) << "output[" << i << "] exceeds the number of classes";
    }
}

const std::vector<int64_t> kScalarShape = {1};
} // namespace

TEST_F(MultinomialWithReplacementUtTest, FLOAT_1D_WITH_REPLACEMENT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {1};
    int64_t offset[1] = {1};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output, 2, 4);
}

TEST_F(MultinomialWithReplacementUtTest, FLOAT_2D_WITH_REPLACEMENT)
{
    const std::vector<int64_t> xShape = {2, 4};
    const std::vector<int64_t> outShape = {2, 2};
    float x[8] = {0.1F, 0.2F, 0.3F, 0.4F, 0.4F, 0.3F, 0.2F, 0.1F};
    int64_t seed[1] = {2};
    int64_t offset[1] = {2};
    int64_t output[4] = {-1, -1, -1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output, 4, 4);
}

TEST_F(MultinomialWithReplacementUtTest, FLOAT_2D_WITHOUT_REPLACEMENT)
{
    const std::vector<int64_t> xShape = {2, 4};
    const std::vector<int64_t> outShape = {2, 2};
    float x[8] = {0.1F, 0.2F, 0.3F, 0.4F, 0.4F, 0.3F, 0.2F, 0.1F};
    int64_t seed[1] = {3};
    int64_t offset[1] = {3};
    int64_t output[4] = {-1, -1, -1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = false;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output, 4, 4);
    // Without replacement, class indices within the same row must not repeat.
    EXPECT_NE(output[0], output[1]);
    EXPECT_NE(output[2], output[3]);
}

TEST_F(MultinomialWithReplacementUtTest, DOUBLE_AND_FLOAT16_AND_BFLOAT16)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    int64_t seed[1] = {4};
    int64_t offset[1] = {4};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    double xDouble[4] = {0.1, 0.2, 0.3, 0.4};
    int64_t outDouble[2] = {-1, -1};
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_DOUBLE, xShape, xDouble},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, outDouble}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(outDouble, 2, 4);

    Eigen::half xHalf[4] = {Eigen::half(0.1F), Eigen::half(0.2F), Eigen::half(0.3F), Eigen::half(0.4F)};
    int64_t outHalf[2] = {-1, -1};
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT16, xShape, xHalf},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, outHalf}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(outHalf, 2, 4);

    Eigen::bfloat16 xBf16[4] = {Eigen::bfloat16(0.1F), Eigen::bfloat16(0.2F), Eigen::bfloat16(0.3F),
                                Eigen::bfloat16(0.4F)};
    int64_t outBf16[2] = {-1, -1};
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_BFLOAT16, xShape, xBf16},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, outBf16}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(outBf16, 2, 4);
}

TEST_F(MultinomialWithReplacementUtTest, PARALLEL_PATH)
{
    const int64_t batch = 128;
    const int64_t numClasses = 4;
    const std::vector<int64_t> xShape = {batch, numClasses};
    const std::vector<int64_t> outShape = {batch, 2};
    std::vector<float> x(batch * numClasses);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i % numClasses) + 1) * 0.25F;
    }
    int64_t seed[1] = {5};
    int64_t offset[1] = {5};
    std::vector<int64_t> output(batch * 2, -1);
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    // When batchSize reaches kParallelDataNum, computation uses the ParallelFor sharding path.
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x.data()},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output.data(), output.size(), numClasses);
}

TEST_F(MultinomialWithReplacementUtTest, SAME_SEED_IS_REPRODUCIBLE)
{
    const std::vector<int64_t> xShape = {2, 4};
    const std::vector<int64_t> outShape = {2, 2};
    float x[8] = {0.1F, 0.2F, 0.3F, 0.4F, 0.4F, 0.3F, 0.2F, 0.1F};
    int64_t seed[1] = {6};
    int64_t offset[1] = {6};
    int64_t first[4] = {-1, -1, -1, -1};
    int64_t second[4] = {-1, -1, -1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    const std::vector<NodeDefBuilder::InputOutputNode> inputs = {
        {"x", DT_FLOAT, xShape, x}, {"seed", DT_INT64, kScalarShape, seed}, {"offset", DT_INT64, kScalarShape, offset}};
    EXPECT_EQ(RunMultinomialKernel(inputs, {{"y", DT_INT64, outShape, first}}, attr), KERNEL_STATUS_OK);
    EXPECT_EQ(RunMultinomialKernel(inputs, {{"y", DT_INT64, outShape, second}}, attr), KERNEL_STATUS_OK);
    EXPECT_EQ(std::memcmp(first, second, sizeof(first)), 0);
}

TEST_F(MultinomialWithReplacementUtTest, NEGATIVE_WEIGHT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, -0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {7};
    int64_t offset[1] = {7};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, ZERO_SUM_WEIGHT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.0F, 0.0F, 0.0F, 0.0F};
    int64_t seed[1] = {8};
    int64_t offset[1] = {8};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, NUMSAMPLES_INVALID)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {9};
    int64_t offset[1] = {9};
    int64_t output[2] = {-1, -1};

    // A missing numsamples attribute is rejected with PARAM_INVALID by NormalCheck's attrNames validation.
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, {}),
              KERNEL_STATUS_PARAM_INVALID);

    MultinomialAttr negativeAttr;
    negativeAttr.hasNumsamples = true;
    negativeAttr.numsamples = -1;
    negativeAttr.hasReplacement = true;
    negativeAttr.replacement = true;
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, negativeAttr),
              KERNEL_STATUS_PARAM_INVALID);

    // Without replacement, numsamples must not exceed numClasses.
    MultinomialAttr overAttr;
    overAttr.hasNumsamples = true;
    overAttr.numsamples = 5;
    overAttr.hasReplacement = true;
    overAttr.replacement = false;
    int64_t overOutput[5] = {-1, -1, -1, -1, -1};
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, {5}, overOutput}}, overAttr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, DATA_TYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    int32_t x[4] = {1, 2, 3, 4};
    int64_t seed[1] = {10};
    int64_t offset[1] = {10};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_INT32, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, SEED_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int32_t seed[1] = {11};
    int64_t offset[1] = {11};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT32, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, OFFSET_DTYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {12};
    int32_t offset[1] = {12};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT32, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, INPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {13};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x}, {"seed", DT_INT64, kScalarShape, seed}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, OUTPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {14};
    int64_t offset[1] = {14};
    int64_t output[2] = {-1, -1};
    int64_t extra[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}, {"y1", DT_INT64, outShape, extra}}, attr),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialWithReplacementUtTest, REPLACEMENT_ATTR_DEFAULT_FALSE)
{
    const std::vector<int64_t> xShape = {2, 4};
    const std::vector<int64_t> outShape = {2, 2};
    float x[8] = {0.1F, 0.2F, 0.3F, 0.4F, 0.4F, 0.3F, 0.2F, 0.1F};
    int64_t seed[1] = {21};
    int64_t offset[1] = {21};
    int64_t output[4] = {-1, -1, -1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;

    // When the replacement attribute is not set, the proto default false selects the without-replacement branch.
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output, 4, 4);
    EXPECT_NE(output[0], output[1]);
    EXPECT_NE(output[2], output[3]);
}

TEST_F(MultinomialWithReplacementUtTest, RANDOM_SEED_FALLBACK)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {2};
    float x[4] = {0.1F, 0.2F, 0.3F, 0.4F};
    int64_t seed[1] = {-1};
    int64_t offset[1] = {0};
    int64_t output[2] = {-1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    // When seed == -1 and offset == 0, the kernel uses random::New64() to generate the random seed and offset.
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output, 2, 4);
}

TEST_F(MultinomialWithReplacementUtTest, ZERO_WEIGHT_WITHOUT_REPLACEMENT)
{
    const std::vector<int64_t> xShape = {4};
    const std::vector<int64_t> outShape = {3};
    float x[4] = {0.0F, 0.2F, 0.0F, 0.8F};
    int64_t seed[1] = {22};
    int64_t offset[1] = {22};
    int64_t output[3] = {-1, -1, -1};
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 3;
    attr.hasReplacement = true;
    attr.replacement = false;

    // When weights contain 0 and numsamples exceeds the number of non-zero classes,
    // extra samples are filled from zeroIndices.
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output, 3, 4);
    EXPECT_NE(output[0], output[1]);
    EXPECT_NE(output[0], output[2]);
    EXPECT_NE(output[1], output[2]);
}

TEST_F(MultinomialWithReplacementUtTest, PARALLEL_PATH_LARGE_BATCH)
{
    const int64_t batch = 256;
    const int64_t numClasses = 4;
    const std::vector<int64_t> xShape = {batch, numClasses};
    const std::vector<int64_t> outShape = {batch, 2};
    std::vector<float> x(batch * numClasses);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i % numClasses) + 1) * 0.25F;
    }
    int64_t seed[1] = {23};
    int64_t offset[1] = {23};
    std::vector<int64_t> output(batch * 2, -1);
    MultinomialAttr attr;
    attr.hasNumsamples = true;
    attr.numsamples = 2;
    attr.hasReplacement = true;
    attr.replacement = true;

    // When batchSize exceeds kParallelDataNumMid, the maximum core count is no longer capped at 4.
    EXPECT_EQ(RunMultinomialKernel({{"x", DT_FLOAT, xShape, x.data()},
                                    {"seed", DT_INT64, kScalarShape, seed},
                                    {"offset", DT_INT64, kScalarShape, offset}},
                                   {{"y", DT_INT64, outShape, output.data()}}, attr),
              KERNEL_STATUS_OK);
    ExpectClassIndex(output.data(), output.size(), numClasses);
}
} // namespace aicpu
