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
#include <array>
#include <limits>
#include <vector>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;

namespace {
template <typename T, typename Out>
void Check(DataType type, DataType outType)
{
    T x[] = {T(-1), T(0), T(1), T(2), T(3), T(4), T(5)};
    Out y[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", type, {7}, x}).Output({"y", outType, {2}, y}).Attr("bins", 2).Attr("min", 0.F).Attr("max", 4.F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(y[0], Out(2));
    EXPECT_EQ(y[1], Out(3));
}

TEST(HistogramAicpu, Float) { Check<float, float>(DT_FLOAT, DT_FLOAT); }

TEST(HistogramAicpu, Half) { Check<Eigen::half, float>(DT_FLOAT16, DT_FLOAT); }

TEST(HistogramAicpu, Int) { Check<int32_t, int32_t>(DT_INT32, DT_INT32); }

TEST(HistogramAicpu, ConstantAutoRange)
{
    float x[] = {2, 2, 2};
    float out[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_FLOAT, {3}, x}).Output({"y", DT_FLOAT, {3}, out}).Attr("bins", 3);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(out[0], 0);
    EXPECT_EQ(out[1], 3);
    EXPECT_EQ(out[2], 0);
}

void CheckAutoRange(std::array<float, 3> values, const std::array<float, 3>& expected)
{
    std::array<float, 3> out{};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_FLOAT, {3}, values.data()}).Output({"y", DT_FLOAT, {3}, out.data()}).Attr("bins", 3);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(out, expected);
}

TEST(HistogramAicpu, NanPositionDoesNotChangeRange)
{
    const auto nanValue = std::numeric_limits<float>::quiet_NaN();
    CheckAutoRange({nanValue, 1, 3}, {1, 0, 1});
    CheckAutoRange({1, nanValue, 3}, {1, 0, 1});
    CheckAutoRange({1, 3, nanValue}, {1, 0, 1});
    CheckAutoRange({nanValue, nanValue, nanValue}, {0, 0, 0});
}

TEST(HistogramAicpu, ConstantFloatLimits)
{
    const auto maxValue = std::numeric_limits<float>::max();
    for (float value : {maxValue, -maxValue, 1e20F, -1e20F}) {
        CheckAutoRange({value, value, value}, {0, 3, 0});
    }
    CheckAutoRange({-0.0F, 0.0F, -0.0F}, {0, 3, 0});
}

TEST(HistogramAicpu, InfiniteAutoRange)
{
    float x[] = {1, std::numeric_limits<float>::infinity()};
    float out[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_FLOAT, {2}, x}).Output({"y", DT_FLOAT, {2}, out}).Attr("bins", 2);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

void CheckInputRank(const std::vector<int64_t>& shape, uint32_t expected)
{
    float x = 1;
    float y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_FLOAT, shape, &x}).Output({"y", DT_FLOAT, {1}, &y}).Attr("bins", 1);
    RUN_KERNEL(node, HOST, expected);
    EXPECT_EQ(y, expected == KERNEL_STATUS_OK ? 1.0F : 0.0F);
}

TEST(HistogramAicpu, Scalar) { CheckInputRank({}, KERNEL_STATUS_OK); }

TEST(HistogramAicpu, MaximumRank) { CheckInputRank({1, 1, 1, 1, 1, 1, 1, 1}, KERNEL_STATUS_OK); }

TEST(HistogramAicpu, RankExceedsLimit) { CheckInputRank({1, 1, 1, 1, 1, 1, 1, 1, 1}, KERNEL_STATUS_PARAM_INVALID); }

TEST(HistogramAicpu, BadBins)
{
    float x = 1;
    float y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_FLOAT, {1}, &x}).Output({"y", DT_FLOAT, {1}, &y}).Attr("bins", 2);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(HistogramAicpu, UnsupportedInput)
{
    double x = 1;
    double y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_DOUBLE, {1}, &x}).Output({"y", DT_DOUBLE, {1}, &y}).Attr("bins", 1);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(HistogramAicpu, InvalidRange)
{
    float x = 1;
    float y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Histogram", "Histogram");
    builder.Input({"x", DT_FLOAT, {1}, &x})
        .Output({"y", DT_FLOAT, {1}, &y})
        .Attr("bins", 1)
        .Attr("min", 2.0F)
        .Attr("max", 1.0F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
