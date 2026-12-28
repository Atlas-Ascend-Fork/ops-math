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
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", type, {3, 2}, x})
        .Output({"y", type, {3, 2}, y})
        .Output({"indices", DT_INT64, {3, 2}, indices})
        .Attr("dim", -2);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const int values[] = {2, 1, 2, 3, 2, 3};
    const int positions[] = {0, 0, 1, 1, 1, 1};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(y[i], T(values[i]));
        EXPECT_EQ(indices[i], positions[i]);
    }
}

TEST(CummaxAicpu, NanAndTies)
{
    float x[] = {1, 1, std::numeric_limits<float>::quiet_NaN(), 4};
    float y[4] = {};
    int32_t indices[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", DT_FLOAT, {4}, x})
        .Output({"y", DT_FLOAT, {4}, y})
        .Output({"indices", DT_INT32, {4}, indices})
        .Attr("dim", 0);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(indices[1], 1);
    EXPECT_EQ(indices[3], 2);
    EXPECT_TRUE(std::isnan(y[3]));
}

TEST(CummaxAicpu, RejectsOversizedInt32AxisBeforeWriting)
{
    constexpr int64_t depth = static_cast<int64_t>(INT32_MAX) + 1;
    // Only shape metadata is needed. The invalid axis length must be rejected before the scan.
    float x = 1;
    float y = 0;
    int32_t index = -1;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", DT_FLOAT, {1, depth}, &x})
        .Output({"y", DT_FLOAT, {1, depth}, &y})
        .Output({"indices", DT_INT32, {1, depth}, &index})
        .Attr("dim", -1);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(y, 0);
    EXPECT_EQ(index, -1);
}

TEST(CummaxAicpu, InvalidAxis)
{
    float x[] = {1};
    float y[1] = {};
    int32_t indices[1] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", DT_FLOAT, {1}, x})
        .Output({"y", DT_FLOAT, {1}, y})
        .Output({"indices", DT_INT32, {1}, indices})
        .Attr("dim", 1);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CummaxAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(CummaxAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(CummaxAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(CummaxAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(CummaxAicpu, INT16) { Check<int16_t>(DT_INT16); }

TEST(CummaxAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(CummaxAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(CummaxAicpu, UINT16) { Check<uint16_t>(DT_UINT16); }

TEST(CummaxAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(CummaxAicpu, UINT32) { Check<uint32_t>(DT_UINT32); }

TEST(CummaxAicpu, UINT64) { Check<uint64_t>(DT_UINT64); }

TEST(CummaxAicpu, BF16) { Check<Eigen::bfloat16>(DT_BFLOAT16); }

TEST(CummaxAicpu, UnsupportedInput)
{
    bool x = true;
    bool y = false;
    int32_t index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", DT_BOOL, {1}, &x})
        .Output({"y", DT_BOOL, {1}, &y})
        .Output({"indices", DT_INT32, {1}, &index})
        .Attr("dim", 0);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CummaxAicpu, MissingAxis)
{
    float x = 1;
    float y = 0;
    int32_t index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", DT_FLOAT, {1}, &x}).Output({"y", DT_FLOAT, {1}, &y}).Output({"indices", DT_INT32, {1}, &index});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(CummaxAicpu, InvalidIndexType)
{
    float x = 1;
    float y = 0;
    float index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Cummax", "Cummax");
    builder.Input({"x", DT_FLOAT, {1}, &x})
        .Output({"y", DT_FLOAT, {1}, &y})
        .Output({"indices", DT_FLOAT, {1}, &index})
        .Attr("dim", 0);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
