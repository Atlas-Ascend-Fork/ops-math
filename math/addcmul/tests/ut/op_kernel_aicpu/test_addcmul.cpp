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
#include <vector>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;

namespace {
template <typename T>
void Check(DataType type)
{
    T base[] = {T(1), T(2)};
    T x1[] = {T(8), T(4)};
    T x2[] = {T(2), T(4)};
    T value = T(2);
    T output[8] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", type, {2, 1, 1}, base})
        .Input({"x1", type, {1, 2, 1}, x1})
        .Input({"x2", type, {2}, x2})
        .Input({"value", type, {}, &value})
        .Output({"y", type, {2, 2, 2}, output});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const int expected[] = {33, 65, 17, 33, 34, 66, 18, 34};
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(output[i], T(expected[i]));
    }
}

TEST(AddcmulAicpu, SameShape)
{
    double base[] = {1, 2};
    double x1[] = {8, 4};
    double x2[] = {2, 4};
    double value = 2;
    double output[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", DT_DOUBLE, {2}, base})
        .Input({"x1", DT_DOUBLE, {2}, x1})
        .Input({"x2", DT_DOUBLE, {2}, x2})
        .Input({"value", DT_DOUBLE, {1}, &value})
        .Output({"y", DT_DOUBLE, {2}, output});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(output[0], 33);
    EXPECT_EQ(output[1], 34);
}

TEST(AddcmulAicpu, InvalidBroadcast)
{
    float x[3] = {1, 2, 3};
    float value = 1;
    float output[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", DT_FLOAT, {3}, x})
        .Input({"x1", DT_FLOAT, {2}, x})
        .Input({"x2", DT_FLOAT, {3}, x})
        .Input({"value", DT_FLOAT, {}, &value})
        .Output({"y", DT_FLOAT, {3}, output});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(AddcmulAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(AddcmulAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(AddcmulAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(AddcmulAicpu, BFLOAT16) { Check<Eigen::bfloat16>(DT_BFLOAT16); }

TEST(AddcmulAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(AddcmulAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(AddcmulAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(AddcmulAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(AddcmulAicpu, UnsupportedInput)
{
    bool x = true;
    bool y = false;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", DT_BOOL, {1}, &x})
        .Input({"x1", DT_BOOL, {1}, &x})
        .Input({"x2", DT_BOOL, {1}, &x})
        .Input({"value", DT_BOOL, {}, &x})
        .Output({"y", DT_BOOL, {1}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(AddcmulAicpu, ParallelSameShape)
{
    constexpr int64_t length = 8192;
    std::vector<float> x(length, 2.0F);
    std::vector<float> y(length);
    float value = 3.0F;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", DT_FLOAT, {length}, x.data()})
        .Input({"x1", DT_FLOAT, {length}, x.data()})
        .Input({"x2", DT_FLOAT, {length}, x.data()})
        .Input({"value", DT_FLOAT, {}, &value})
        .Output({"y", DT_FLOAT, {length}, y.data()});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (float v : y) {
        ASSERT_EQ(v, 14.0F);
    }
}

TEST(AddcmulAicpu, Int32Scale)
{
    float x = 2;
    float y = 0;
    int32_t scale = 3;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", DT_FLOAT, {1}, &x})
        .Input({"x1", DT_FLOAT, {1}, &x})
        .Input({"x2", DT_FLOAT, {1}, &x})
        .Input({"value", DT_INT32, {}, &scale})
        .Output({"y", DT_FLOAT, {1}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
TEST(AddcmulAicpu, SignedOverflowWraps)
{
    int64_t base[] = {1, std::numeric_limits<int64_t>::max()};
    int64_t x1[] = {std::numeric_limits<int64_t>::max(), 1};
    int64_t x2 = 2;
    int64_t scale = 1;
    int64_t output[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Addcmul", "Addcmul");
    builder.Input({"input_data", DT_INT64, {2}, base})
        .Input({"x1", DT_INT64, {2}, x1})
        .Input({"x2", DT_INT64, {1}, &x2})
        .Input({"value", DT_INT64, {}, &scale})
        .Output({"y", DT_INT64, {2}, output});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(output[0], -1);
    EXPECT_EQ(output[1], std::numeric_limits<int64_t>::min() + 1);
}

} // namespace
