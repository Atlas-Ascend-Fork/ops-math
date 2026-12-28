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
    T x[] = {T(2), T(1), T(2), T(3), T(1), T(2)};
    T y[6] = {};
    int64_t indices[6] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", type, {3, 2}, x})
        .Output({"y", type, {3, 2}, y})
        .Output({"indices", DT_INT64, {3, 2}, indices})
        .Attr("axis", -2);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const int values[] = {2, 1, 2, 1, 1, 1};
    const int positions[] = {0, 0, 1, 0, 2, 0};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(y[i], T(values[i]));
        EXPECT_EQ(indices[i], positions[i]);
    }
}

TEST(CumminAicpu, NanAndTies)
{
    float x[] = {1, 1, std::numeric_limits<float>::quiet_NaN(), 4};
    float y[4] = {};
    int32_t indices[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", DT_FLOAT, {4}, x})
        .Output({"y", DT_FLOAT, {4}, y})
        .Output({"indices", DT_INT32, {4}, indices})
        .Attr("axis", 0);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(indices[1], 1);
    EXPECT_EQ(indices[3], 2);
    EXPECT_TRUE(std::isnan(y[3]));
}

TEST(CumminAicpu, RejectsOversizedInt32AxisBeforeWriting)
{
    constexpr int64_t depth = static_cast<int64_t>(INT32_MAX) + 1;
    // Only shape metadata is needed. The invalid axis length must be rejected before the scan.
    float x = 1;
    float y = 0;
    int32_t index = -1;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", DT_FLOAT, {1, depth}, &x})
        .Output({"y", DT_FLOAT, {1, depth}, &y})
        .Output({"indices", DT_INT32, {1, depth}, &index})
        .Attr("axis", -1);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(y, 0);
    EXPECT_EQ(index, -1);
}

TEST(CumminAicpu, InvalidAxis)
{
    float x[] = {1};
    float y[1] = {};
    int32_t indices[1] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", DT_FLOAT, {1}, x})
        .Output({"y", DT_FLOAT, {1}, y})
        .Output({"indices", DT_INT32, {1}, indices})
        .Attr("axis", 1);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CumminAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(CumminAicpu, BFLOAT16) { Check<Eigen::bfloat16>(DT_BFLOAT16); }

TEST(CumminAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(CumminAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(CumminAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(CumminAicpu, INT16) { Check<int16_t>(DT_INT16); }

TEST(CumminAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(CumminAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(CumminAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(CumminAicpu, UINT16) { Check<uint16_t>(DT_UINT16); }

TEST(CumminAicpu, UINT32) { Check<uint32_t>(DT_UINT32); }

TEST(CumminAicpu, UINT64) { Check<uint64_t>(DT_UINT64); }

TEST(CumminAicpu, UnsupportedInput)
{
    bool x = true;
    bool y = false;
    int32_t index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", DT_BOOL, {1}, &x})
        .Output({"y", DT_BOOL, {1}, &y})
        .Output({"indices", DT_INT32, {1}, &index})
        .Attr("axis", 0);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CumminAicpu, MissingAxis)
{
    float x = 1;
    float y = 0;
    int32_t index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", DT_FLOAT, {1}, &x}).Output({"y", DT_FLOAT, {1}, &y}).Output({"indices", DT_INT32, {1}, &index});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CumminAicpu, InvalidIndexType)
{
    float x = 1;
    float y = 0;
    float index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummin", "Cummin");
    builder.Input({"x", DT_FLOAT, {1}, &x})
        .Output({"y", DT_FLOAT, {1}, &y})
        .Output({"indices", DT_FLOAT, {1}, &index})
        .Attr("axis", 0);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
