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
    T x[] = {T(2), T(3), T(1), T(3), T(2), T(1)};
    T y[6] = {};
    int32_t indices[6] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Sort", "Sort");
    builder.Input({"x", type, {3, 2}, x})
        .Output({"y1", type, {3, 2}, y})
        .Output({"y2", DT_INT32, {3, 2}, indices})
        .Attr("axis", -2)
        .Attr("descending", true)
        .Attr("stable", true);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const int values[] = {2, 3, 2, 3, 1, 1};
    const int positions[] = {0, 0, 2, 1, 1, 2};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(y[i], T(values[i]));
        EXPECT_EQ(indices[i], positions[i]);
    }
}

TEST(SortAicpu, NanLast)
{
    float x[] = {std::numeric_limits<float>::quiet_NaN(), 3, 1};
    float y[3] = {};
    int32_t indices[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Sort", "Sort");
    builder.Input({"x", DT_FLOAT, {3}, x}).Output({"y1", DT_FLOAT, {3}, y}).Output({"y2", DT_INT32, {3}, indices});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(y[0], 1);
    EXPECT_EQ(y[1], 3);
    EXPECT_TRUE(std::isnan(y[2]));
    EXPECT_EQ(indices[2], 0);
}

TEST(SortAicpu, BadAxis)
{
    float x = 0;
    float y = 0;
    int32_t idx = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Sort", "Sort");
    builder.Input({"x", DT_FLOAT, {1}, &x})
        .Output({"y1", DT_FLOAT, {1}, &y})
        .Output({"y2", DT_INT32, {1}, &idx})
        .Attr("axis", 1);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(SortAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(SortAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(SortAicpu, INT16) { Check<int16_t>(DT_INT16); }

TEST(SortAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(SortAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(SortAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(SortAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(SortAicpu, UnsupportedInput)
{
    double x = 1;
    double y = 0;
    int32_t index = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Sort", "Sort");
    builder.Input({"x", DT_DOUBLE, {1}, &x}).Output({"y1", DT_DOUBLE, {1}, &y}).Output({"y2", DT_INT32, {1}, &index});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(SortAicpu, Descending)
{
    int32_t x[] = {1, 3, 2};
    int32_t y[3] = {};
    int32_t indices[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Sort", "Sort");
    builder.Input({"x", DT_INT32, {3}, x})
        .Output({"y1", DT_INT32, {3}, y})
        .Output({"y2", DT_INT32, {3}, indices})
        .Attr("descending", true);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 3; ++i) {
        ASSERT_EQ(y[i], 3 - i);
        ASSERT_GE(indices[i], 0);
        ASSERT_LT(indices[i], 3);
        EXPECT_EQ(x[indices[i]], y[i]);
    }
}
} // namespace
