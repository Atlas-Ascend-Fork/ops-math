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
#include <string>
#include <vector>

namespace aicpu {
namespace {
class MultinomialAliasSetupUtTest : public testing::Test {};

uint32_t RunSetupKernel(const std::vector<NodeDefBuilder::InputOutputNode>& inputs,
                        const std::vector<NodeDefBuilder::InputOutputNode>& outputs)
{
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "MultinomialAliasSetup", "MultinomialAliasSetup");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    for (const auto& output : outputs) {
        builder.Output(output);
    }
    std::string nodeDefStr;
    nodeDef->SerializeToString(nodeDefStr);
    CpuKernelContext ctx(HOST);
    EXPECT_EQ(ctx.Init(nodeDef.get()), KERNEL_STATUS_OK);
    return CpuKernelRegister::Instance().RunCpuKernel(ctx);
}
} // namespace

// probs = [0.125, 0.25, 0.375, 0.25], areaRatio = [0.5, 1.0, 1.5, 1.0].
// Only index 2 enters large; 0/1/3 are paired with 2 in order, the remaining large index 2 gets accept = 1,
// and maxValue = 1 does not trigger normalization.
TEST_F(MultinomialAliasSetupUtTest, FLOAT_NO_NORMALIZE)
{
    const std::vector<int64_t> shape = {4};
    float probs[4] = {0.125F, 0.25F, 0.375F, 0.25F};
    int64_t outJ[4] = {-9, -9, -9, -9};
    float outQ[4] = {-9.0F, -9.0F, -9.0F, -9.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_OK);

    const int64_t expectJ[4] = {2, 2, -1, 2};
    const float expectQ[4] = {0.5F, 1.0F, 1.0F, 1.0F};
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(outJ[i], expectJ[i]) << "j[" << i << "]";
        EXPECT_FLOAT_EQ(outQ[i], expectQ[i]) << "q[" << i << "]";
    }
}

// probs = [0.125, 0.125, 0.25, 1.5], areaRatio = [0.5, 0.5, 1.0, 6.0].
// The areaRatio of the remaining large index 3 converges to 5.0; maxValue = 5 > 1,
// so entries with accept < 1 are divided by maxValue for normalization.
TEST_F(MultinomialAliasSetupUtTest, DOUBLE_WITH_NORMALIZE)
{
    const std::vector<int64_t> shape = {4};
    double probs[4] = {0.125, 0.125, 0.25, 1.5};
    int64_t outJ[4] = {-9, -9, -9, -9};
    double outQ[4] = {-9.0, -9.0, -9.0, -9.0};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_DOUBLE, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_DOUBLE, shape, outQ}}),
              KERNEL_STATUS_OK);

    const int64_t expectJ[4] = {3, 3, 3, -1};
    const double expectQ[4] = {0.1, 0.1, 1.0, 1.0};
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_EQ(outJ[i], expectJ[i]) << "j[" << i << "]";
        EXPECT_DOUBLE_EQ(outQ[i], expectQ[i]) << "q[" << i << "]";
    }
}

// When all elements enter large, small is empty and the main while loop does not run,
// so alias keeps its initial value -1.
TEST_F(MultinomialAliasSetupUtTest, ALL_LARGE)
{
    const std::vector<int64_t> shape = {3};
    float probs[3] = {0.5F, 0.5F, 0.5F};
    int64_t outJ[3] = {-9, -9, -9};
    float outQ[3] = {-9.0F, -9.0F, -9.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_OK);

    for (size_t i = 0; i < 3; ++i) {
        EXPECT_EQ(outJ[i], -1) << "j[" << i << "]";
        EXPECT_FLOAT_EQ(outQ[i], 1.0F) << "q[" << i << "]";
    }
}

TEST_F(MultinomialAliasSetupUtTest, INPUT_NOT_1D)
{
    const std::vector<int64_t> shape = {2, 2};
    float probs[4] = {0.25F, 0.25F, 0.25F, 0.25F};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasSetupUtTest, DATA_TYPE_NOT_SUPPORT)
{
    const std::vector<int64_t> shape = {4};
    int16_t probs[4] = {1, 1, 1, 1};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_INT16, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasSetupUtTest, NEGATIVE_PROBS)
{
    const std::vector<int64_t> shape = {4};
    float probs[4] = {0.25F, -0.25F, 0.25F, 0.25F};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_PARAM_INVALID);

    double doubleProbs[4] = {0.25, 0.25, -0.25, 0.25};
    double doubleOutQ[4] = {0.0};
    EXPECT_EQ(RunSetupKernel({{"probs", DT_DOUBLE, shape, doubleProbs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_DOUBLE, shape, doubleOutQ}}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasSetupUtTest, INPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {4};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, nullptr}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasSetupUtTest, INPUT_MISSING)
{
    const std::vector<int64_t> shape = {4};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({}, {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST_F(MultinomialAliasSetupUtTest, OUTPUT_NUM_MISMATCH)
{
    const std::vector<int64_t> shape = {4};
    float probs[4] = {0.25F, 0.25F, 0.25F, 0.25F};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}}, {{"j", DT_INT64, shape, outJ}}),
              KERNEL_STATUS_PARAM_INVALID);
}

// probs = [0.1, 0.1] and areaRatio = [0.2, 0.2] all enter small, so large is empty,
// the main while loop does not run, all remaining small entries get accept = 1,
// and maxValue stays -1 without normalization.
TEST_F(MultinomialAliasSetupUtTest, ALL_SMALL)
{
    const std::vector<int64_t> shape = {2};
    float probs[2] = {0.1F, 0.1F};
    int64_t outJ[2] = {-9, -9};
    float outQ[2] = {-9.0F, -9.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_OK);

    for (size_t i = 0; i < 2; ++i) {
        EXPECT_EQ(outJ[i], -1) << "j[" << i << "]";
        EXPECT_FLOAT_EQ(outQ[i], 1.0F) << "q[" << i << "]";
    }
}

TEST_F(MultinomialAliasSetupUtTest, OUTPUT_DATA_NULLPTR)
{
    const std::vector<int64_t> shape = {4};
    float probs[4] = {0.25F, 0.25F, 0.25F, 0.25F};
    int64_t outJ[4] = {0};
    float outQ[4] = {0.0F};

    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, nullptr}, {"q", DT_FLOAT, shape, outQ}}),
              KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(RunSetupKernel({{"probs", DT_FLOAT, shape, probs}},
                             {{"j", DT_INT64, shape, outJ}, {"q", DT_FLOAT, shape, nullptr}}),
              KERNEL_STATUS_PARAM_INVALID);
}
} // namespace aicpu
