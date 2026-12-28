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
template <typename T, typename Out>
void Check(DataType type, DataType outType)
{
    T x[] = {T(1), T(2), T(3), T(4), T(5), T(6)};
    Out y{};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", type, {2, 3}, x}).Output({"y", outType, {}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(y, static_cast<Out>(T(1)) + static_cast<Out>(T(5)));
}

template <typename T>
void CheckIntegerDiagonal(DataType type, T first, T second, T expected)
{
    T x[] = {first, 0, 0, second};
    T y{};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", type, {2, 2}, x}).Output({"y", type, {}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(y, expected);
}

TEST(TraceAicpu, Int64Boundary)
{
    const auto minValue = std::numeric_limits<int64_t>::min();
    const auto maxValue = std::numeric_limits<int64_t>::max();
    CheckIntegerDiagonal<int64_t>(DT_INT64, maxValue, 1, minValue);
    CheckIntegerDiagonal<int64_t>(DT_INT64, minValue, -1, maxValue);
    CheckIntegerDiagonal<int64_t>(DT_INT64, minValue, minValue, 0);
    CheckIntegerDiagonal<int64_t>(DT_INT64, maxValue, minValue, -1);
}

TEST(TraceAicpu, Uint64Boundary)
{
    const auto maxValue = std::numeric_limits<uint64_t>::max();
    CheckIntegerDiagonal<uint64_t>(DT_UINT64, maxValue, 1, 0);
    CheckIntegerDiagonal<uint64_t>(DT_UINT64, maxValue, maxValue, maxValue - 1);
}

TEST(TraceAicpu, HalfRoundsOnlyAfterAccumulation)
{
    const Eigen::half value(40000.0F);
    Eigen::half x[9] = {};
    x[0] = value;
    x[4] = value;
    x[8] = -value;
    Eigen::half result{};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", DT_FLOAT16, {3, 3}, x}).Output({"y", DT_FLOAT16, {}, &result});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(result, value);
}

TEST(TraceAicpu, ComplexDiagonal)
{
    std::complex<double> x[] = {{1, 2}, {2, 1}, {1, 4}, {3, -5}};
    std::complex<double> out{};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", DT_COMPLEX128, {2, 2}, x}).Output({"y", DT_COMPLEX128, {}, &out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(out, std::complex<double>(4, -3));
}

TEST(TraceAicpu, BadRank)
{
    float x[2] = {};
    float y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", DT_FLOAT, {2}, x}).Output({"y", DT_FLOAT, {}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(TraceAicpu, COMPLEX128) { Check<std::complex<double>, std::complex<double>>(DT_COMPLEX128, DT_COMPLEX128); }

TEST(TraceAicpu, COMPLEX64) { Check<std::complex<float>, std::complex<float>>(DT_COMPLEX64, DT_COMPLEX64); }

TEST(TraceAicpu, DOUBLE) { Check<double, double>(DT_DOUBLE, DT_DOUBLE); }

TEST(TraceAicpu, FLOAT) { Check<float, float>(DT_FLOAT, DT_FLOAT); }

TEST(TraceAicpu, FLOAT16) { Check<Eigen::half, Eigen::half>(DT_FLOAT16, DT_FLOAT16); }

TEST(TraceAicpu, INT8) { Check<int8_t, int64_t>(DT_INT8, DT_INT64); }

TEST(TraceAicpu, UINT8) { Check<uint8_t, int64_t>(DT_UINT8, DT_INT64); }

TEST(TraceAicpu, INT16) { Check<int16_t, int64_t>(DT_INT16, DT_INT64); }

TEST(TraceAicpu, UINT16) { Check<uint16_t, int64_t>(DT_UINT16, DT_INT64); }

TEST(TraceAicpu, INT32) { Check<int32_t, int64_t>(DT_INT32, DT_INT64); }

TEST(TraceAicpu, UINT32) { Check<uint32_t, int64_t>(DT_UINT32, DT_INT64); }

TEST(TraceAicpu, INT64) { Check<int64_t, int64_t>(DT_INT64, DT_INT64); }

TEST(TraceAicpu, UINT64) { Check<uint64_t, uint64_t>(DT_UINT64, DT_UINT64); }

TEST(TraceAicpu, BOOL) { Check<bool, int64_t>(DT_BOOL, DT_INT64); }

TEST(TraceAicpu, WrongOutputType)
{
    int32_t x = 1;
    int32_t y = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", DT_INT32, {1, 1}, &x}).Output({"y", DT_INT32, {}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(TraceAicpu, UnsupportedInput)
{
    Eigen::bfloat16 x{};
    Eigen::bfloat16 y{};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Trace", "Trace");
    builder.Input({"x", DT_BFLOAT16, {1, 1}, &x}).Output({"y", DT_BFLOAT16, {}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
