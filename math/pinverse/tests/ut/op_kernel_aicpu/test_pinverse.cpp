/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <limits>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;

namespace {
template <typename T>
void Check(DataType type)
{
    T x[] = {2, 0, 0, 0, 4, 0};
    T y[6] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Pinverse", "Pinverse");
    builder.Input({"x", type, {2, 3}, x}).Output({"y", type, {3, 2}, y}).Attr("rcond", 1e-6F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const double expected[] = {0.5, 0, 0, 0.25, 0, 0};
    for (int i = 0; i < 6; ++i) {
        EXPECT_NEAR(y[i], expected[i], 1e-6);
    }
}

TEST(PinverseAicpu, SingularValueCutoff)
{
    double x[] = {2, 0, 0, 0.01};
    double y[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Pinverse", "Pinverse");
    builder.Input({"x", DT_DOUBLE, {2, 2}, x}).Output({"y", DT_DOUBLE, {2, 2}, y}).Attr("rcond", 0.1F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_DOUBLE_EQ(y[0], 0.5);
    EXPECT_DOUBLE_EQ(y[3], 0);
}

TEST(PinverseAicpu, RejectVector)
{
    float x[2] = {1, 2};
    float y[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Pinverse", "Pinverse");
    builder.Input({"x", DT_FLOAT, {2}, x}).Output({"y", DT_FLOAT, {2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(PinverseAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(PinverseAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(PinverseAicpu, UnsupportedInput)
{
    int32_t x = 1;
    int32_t y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Pinverse", "Pinverse");
    builder.Input({"x", DT_INT32, {1, 1}, &x}).Output({"y", DT_INT32, {1, 1}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
void CheckCutoff(float threshold, uint32_t expectedStatus)
{
    float input = 2.0F;
    float output = 1.0F;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Pinverse", "Pinverse");
    builder.Input({"x", DT_FLOAT, {1, 1}, &input}).Output({"y", DT_FLOAT, {1, 1}, &output}).Attr("rcond", threshold);
    RUN_KERNEL(node, HOST, expectedStatus);
    if (expectedStatus == KERNEL_STATUS_OK) {
        EXPECT_FLOAT_EQ(output, 0.0F);
    }
}
TEST(PinverseAicpu, InvalidCutoff)
{
    CheckCutoff(-1.0F, KERNEL_STATUS_PARAM_INVALID);
    CheckCutoff(std::numeric_limits<float>::quiet_NaN(), KERNEL_STATUS_PARAM_INVALID);
}
TEST(PinverseAicpu, InfiniteCutoff) { CheckCutoff(std::numeric_limits<float>::infinity(), KERNEL_STATUS_OK); }

} // namespace
