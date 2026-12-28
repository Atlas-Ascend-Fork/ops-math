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
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;

namespace {
template <typename T>
void Check(DataType type)
{
    T x[] = {T(0), T(1), T(2)};
    T y[6] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Combinations", "Combinations");
    builder.Input({"x", type, {3}, x}).Output({"y", type, {3, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const int expected[] = {0, 1, 0, 2, 1, 2};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(y[i], T(expected[i]));
    }
}

TEST(CombinationsAicpu, WithReplacement)
{
    int32_t x[] = {3, 7};
    int32_t y[6] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Combinations", "Combinations");
    builder.Input({"x", DT_INT32, {2}, x})
        .Output({"y", DT_INT32, {3, 2}, y})
        .Attr("with_replacement", true)
        .Attr("r", 2);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const int expected[] = {3, 3, 3, 7, 7, 7};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(y[i], expected[i]);
    }
}

TEST(CombinationsAicpu, TooSmallOutput)
{
    float x[] = {1, 2, 3};
    float y[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Combinations", "Combinations");
    builder.Input({"x", DT_FLOAT, {3}, x}).Output({"y", DT_FLOAT, {1, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CombinationsAicpu, TooLargeOutput)
{
    float x[] = {1, 2, 3};
    float y[8] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Combinations", "Combinations");
    builder.Input({"x", DT_FLOAT, {3}, x}).Output({"y", DT_FLOAT, {4, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CombinationsAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(CombinationsAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(CombinationsAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(CombinationsAicpu, INT16) { Check<int16_t>(DT_INT16); }

TEST(CombinationsAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(CombinationsAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(CombinationsAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(CombinationsAicpu, UINT16) { Check<uint16_t>(DT_UINT16); }

TEST(CombinationsAicpu, UINT32) { Check<uint32_t>(DT_UINT32); }

TEST(CombinationsAicpu, UINT64) { Check<uint64_t>(DT_UINT64); }

TEST(CombinationsAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(CombinationsAicpu, COMPLEX128) { Check<std::complex<double>>(DT_COMPLEX128); }

TEST(CombinationsAicpu, COMPLEX64) { Check<std::complex<float>>(DT_COMPLEX64); }

TEST(CombinationsAicpu, BOOL) { Check<bool>(DT_BOOL); }

TEST(CombinationsAicpu, UnsupportedInput)
{
    Eigen::bfloat16 x[2] = {};
    Eigen::bfloat16 y[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Combinations", "Combinations");
    builder.Input({"x", DT_BFLOAT16, {2}, x}).Output({"y", DT_BFLOAT16, {1, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CombinationsAicpu, TooManySelections)
{
    double x[2] = {};
    double y[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Combinations", "Combinations");
    builder.Input({"x", DT_DOUBLE, {2}, x}).Output({"y", DT_DOUBLE, {1, 3}, y}).Attr("r", 3);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
