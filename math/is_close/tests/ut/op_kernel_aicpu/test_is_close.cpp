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
#include <complex>
#include <limits>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;

namespace {
template <typename T>
void Check(DataType dtype)
{
    T x[] = {T(1), T(0)};
    T y[] = {T(0), T(1)};
    bool out[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "IsClose", "IsClose");
    builder.Input({"input_x", dtype, {2, 1}, x}).Input({"input_y", dtype, {2}, y}).Output({"y", DT_BOOL, {2, 2}, out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FALSE(out[0]);
    EXPECT_TRUE(out[1]);
    EXPECT_TRUE(out[2]);
    EXPECT_FALSE(out[3]);
}

TEST(IsCloseAicpu, ToleranceNanInfinity)
{
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();
    double x[] = {1.01, nan, inf, inf};
    double y[] = {1, nan, inf, -inf};
    bool result[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "IsClose", "IsClose");
    builder.Input({"input_x", DT_DOUBLE, {4}, x})
        .Input({"input_y", DT_DOUBLE, {4}, y})
        .Output({"y", DT_BOOL, {4}, result})
        .Attr("equal_nan", true)
        .Attr("atol", 0.02F)
        .Attr("rtol", 0.0F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_TRUE(result[0]);
    EXPECT_TRUE(result[1]);
    EXPECT_TRUE(result[2]);
    EXPECT_FALSE(result[3]);
}

TEST(IsCloseAicpu, MismatchedTypes)
{
    float x = 1;
    double y = 1;
    bool result = false;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "IsClose", "IsClose");
    builder.Input({"input_x", DT_FLOAT, {1}, &x})
        .Input({"input_y", DT_DOUBLE, {1}, &y})
        .Output({"y", DT_BOOL, {1}, &result});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(IsCloseAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(IsCloseAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(IsCloseAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(IsCloseAicpu, INT16) { Check<int16_t>(DT_INT16); }

TEST(IsCloseAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(IsCloseAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(IsCloseAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(IsCloseAicpu, UINT16) { Check<uint16_t>(DT_UINT16); }

TEST(IsCloseAicpu, UINT32) { Check<uint32_t>(DT_UINT32); }

TEST(IsCloseAicpu, UINT64) { Check<uint64_t>(DT_UINT64); }

TEST(IsCloseAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(IsCloseAicpu, BOOL) { Check<bool>(DT_BOOL); }

TEST(IsCloseAicpu, BF16) { Check<Eigen::bfloat16>(DT_BFLOAT16); }

TEST(IsCloseAicpu, UnsupportedInput)
{
    std::complex<float> x{};
    bool y = false;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "IsClose", "IsClose");
    builder.Input({"x1", DT_COMPLEX64, {1}, &x}).Input({"x2", DT_COMPLEX64, {1}, &x}).Output({"y", DT_BOOL, {1}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
template <typename T>
void CheckLargeIntegers(DataType type, T high, T low, float atol, bool expected)
{
    bool result = !expected;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "IsClose", "IsClose");
    builder.Input({"input_x", type, {1}, &high})
        .Input({"input_y", type, {1}, &low})
        .Output({"y", DT_BOOL, {1}, &result})
        .Attr("rtol", 0.0F)
        .Attr("atol", atol);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(result, expected);
}

TEST(IsCloseAicpu, LargeIntegerDistance)
{
    CheckLargeIntegers<int32_t>(DT_INT32, 16777217, 16777216, 0.0F, false);
    const auto high = std::numeric_limits<int64_t>::max();
    CheckLargeIntegers<int64_t>(DT_INT64, high, high - 1, 0.0F, false);
    CheckLargeIntegers<int64_t>(DT_INT64, high - 1, high, 1.0F, true);
    CheckLargeIntegers<int64_t>(DT_INT64, high, std::numeric_limits<int64_t>::min(), 1.0F, false);
    const auto maxUnsigned = std::numeric_limits<uint64_t>::max();
    CheckLargeIntegers<uint64_t>(DT_UINT64, maxUnsigned, maxUnsigned - 1, 0.0F, false);
}

} // namespace
