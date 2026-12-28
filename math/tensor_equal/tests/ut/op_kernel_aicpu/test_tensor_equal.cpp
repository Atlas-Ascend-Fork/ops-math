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
#include <vector>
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
    T y[] = {T(1), T(0)};
    bool out = false;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "TensorEqual", "TensorEqual");
    builder.Input({"input_x", dtype, {2}, x})
        .Input({"input_y", dtype, {2}, y})
        .Output({"output_z", DT_BOOL, {1}, &out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_TRUE(out);
}

TEST(TensorEqualAicpu, DifferentShapes)
{
    float x[] = {1, 2};
    bool out = true;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "TensorEqual", "TensorEqual");
    builder.Input({"input_x", DT_FLOAT, {2}, x})
        .Input({"input_y", DT_FLOAT, {1, 2}, x})
        .Output({"output_z", DT_BOOL, {1}, &out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FALSE(out);
}

TEST(TensorEqualAicpu, DifferentValues)
{
    std::vector<double> x(8192, 1);
    std::vector<double> y(8192, 1);
    y.back() = 0;
    bool out = true;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "TensorEqual", "TensorEqual");
    builder.Input({"input_x", DT_DOUBLE, {8192}, x.data()})
        .Input({"input_y", DT_DOUBLE, {8192}, y.data()})
        .Output({"output_z", DT_BOOL, {1}, &out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_FALSE(out);
}

TEST(TensorEqualAicpu, InvalidType)
{
    float x = 1;
    int y = 1;
    bool out = false;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "TensorEqual", "TensorEqual");
    builder.Input({"input_x", DT_FLOAT, {1}, &x})
        .Input({"input_y", DT_INT32, {1}, &y})
        .Output({"output_z", DT_BOOL, {1}, &out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(TensorEqualAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(TensorEqualAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(TensorEqualAicpu, DOUBLE) { Check<double>(DT_DOUBLE); }

TEST(TensorEqualAicpu, INT64) { Check<int64_t>(DT_INT64); }

TEST(TensorEqualAicpu, INT32) { Check<int32_t>(DT_INT32); }

TEST(TensorEqualAicpu, INT16) { Check<int16_t>(DT_INT16); }

TEST(TensorEqualAicpu, INT8) { Check<int8_t>(DT_INT8); }

TEST(TensorEqualAicpu, UINT8) { Check<uint8_t>(DT_UINT8); }

TEST(TensorEqualAicpu, UINT16) { Check<uint16_t>(DT_UINT16); }

TEST(TensorEqualAicpu, UINT32) { Check<uint32_t>(DT_UINT32); }

TEST(TensorEqualAicpu, UINT64) { Check<uint64_t>(DT_UINT64); }

TEST(TensorEqualAicpu, BOOL) { Check<bool>(DT_BOOL); }

TEST(TensorEqualAicpu, UnsupportedInput)
{
    std::complex<float> x{};
    bool y = false;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "TensorEqual", "TensorEqual");
    builder.Input({"input_x", DT_COMPLEX64, {1}, &x})
        .Input({"input_y", DT_COMPLEX64, {1}, &x})
        .Output({"output_z", DT_BOOL, {1}, &y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
