/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from canndev fills_utest.cpp (Apache License 2.0).
// Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>
#include "gtest/gtest.h"
#include "Eigen/Core"
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
using namespace aicpu;

template <typename T, typename Out = T>
void CheckFills(DataType type, const std::vector<int64_t>& shape, float value, Out expected,
                uint32_t status = KERNEL_STATUS_OK, bool withValue = true, DataType outType = DT_UNDEFINED)
{
    size_t count = 1;
    for (auto dim : shape) {
        count *= dim;
    }
    auto input = std::make_unique<T[]>(count);
    auto output = std::make_unique<Out[]>(count);
    std::fill_n(output.get(), count, static_cast<Out>(expected == Out(0)));
    auto nodeDef = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(nodeDef.get(), "Fills", "Fills");
    builder.Input({"x", type, shape, input.get()})
        .Output({"y", outType == DT_UNDEFINED ? type : outType, shape, output.get()});
    if (withValue) {
        builder.Attr("value", value);
    }
    RUN_KERNEL(nodeDef, HOST, status);
    if (status == KERNEL_STATUS_OK) {
        for (size_t i = 0; i < count; ++i) {
            if (std::isnan(static_cast<double>(expected))) {
                ASSERT_TRUE(std::isnan(static_cast<double>(output[i]))) << "index " << i;
            } else {
                ASSERT_EQ(output[i], expected) << "index " << i;
            }
        }
    }
}

TEST(FillsTest, OutputCapacity)
{
    std::vector<int16_t> input(4);
    std::vector<int16_t> output(4, -1);
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Fills", "Fills");
    builder.Input({"x", DT_INT16, {2, 2}, input.data()}).Output({"y", DT_INT16, {4}, output.data()}).Attr("value", 3.F);
    CpuKernelContext ctx(HOST);
    ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
    auto* y = ctx.Output(0);
    ASSERT_NE(y, nullptr);
    const auto bytes = output.size() * sizeof(int16_t);
    y->SetDataSize(bytes - 1);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(output, std::vector<int16_t>(4, -1));
    y->SetDataSize(bytes);
    EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_OK);
    EXPECT_EQ(output, std::vector<int16_t>(4, 3));
}

TEST(FillsTest, EmptyOutput) { CheckFills<int16_t>(DT_INT16, {2, 0}, 3.F, int16_t{3}); }

TEST(FillsTest, Float16) { CheckFills<Eigen::half>(DT_FLOAT16, {1, 2, 3}, 100.F, Eigen::half(100)); }
TEST(FillsTest, Float32) { CheckFills<float>(DT_FLOAT, {4, 8, 16}, 10000.F, 10000.F); }
TEST(FillsTest, Int8) { CheckFills<int8_t>(DT_INT8, {4, 4, 1024}, 100.F, int8_t{100}); }
TEST(FillsTest, Int16) { CheckFills<int16_t>(DT_INT16, {4, 4, 1024}, 100.F, int16_t{100}); }
TEST(FillsTest, Int32) { CheckFills<int32_t>(DT_INT32, {8, 8, 1024}, 100000.F, 100000); }
TEST(FillsTest, Int64) { CheckFills<int64_t>(DT_INT64, {8, 8, 1024}, 100000.F, int64_t{100000}); }
TEST(FillsTest, Int64LargeValue) { CheckFills<int64_t>(DT_INT64, {8, 8, 1024}, 1000000.F, int64_t{1000000}); }
TEST(FillsTest, Bool) { CheckFills<bool>(DT_BOOL, {5, 32, 9}, 1.F, true); }
TEST(FillsTest, Uint8) { CheckFills<uint8_t>(DT_UINT8, {3, 29, 17}, 100.F, uint8_t{100}); }
TEST(FillsTest, Uint8Negative) { CheckFills<uint8_t>(DT_UINT8, {3, 29, 17}, -256.F, uint8_t{0}); }
TEST(FillsTest, Double) { CheckFills<double>(DT_DOUBLE, {4, 8, 16}, 10000.F, 10000.0); }
TEST(FillsTest, MismatchedType)
{
    CheckFills<int16_t, int32_t>(DT_INT16, {8, 8, 1024}, 1000.F, 0, KERNEL_STATUS_PARAM_INVALID, true, DT_INT32);
}
TEST(FillsTest, Overflow)
{
    CheckFills<int16_t>(DT_INT16, {4, 4, 1024}, 100000.F, int16_t{0}, KERNEL_STATUS_PARAM_INVALID);
}
TEST(FillsTest, MissingValue) { CheckFills<float>(DT_FLOAT, {3, 4}, 0.F, 0.F, KERNEL_STATUS_PARAM_INVALID, false); }
TEST(FillsTest, Uint8WrapAndTruncate)
{
    CheckFills<uint8_t>(DT_UINT8, {3, 4}, -1.5F, uint8_t{255});
    CheckFills<uint8_t>(DT_UINT8, {3, 4}, -257.F, uint8_t{0}, KERNEL_STATUS_PARAM_INVALID);
}
TEST(FillsTest, Int16Limits)
{
    CheckFills<int16_t>(DT_INT16, {8191}, -32768.F, int16_t{-32768});
    CheckFills<int16_t>(DT_INT16, {8192}, 32767.F, int16_t{32767});
    CheckFills<int16_t>(DT_INT16, {8193}, -1.75F, int16_t{-1});
    CheckFills<int16_t>(DT_INT16, {1}, -32769.F, int16_t{0}, KERNEL_STATUS_PARAM_INVALID);
    CheckFills<int16_t>(DT_INT16, {1}, 32768.F, int16_t{0}, KERNEL_STATUS_PARAM_INVALID);
}
TEST(FillsTest, BoolConversion)
{
    CheckFills<bool>(DT_BOOL, {1}, 0.F, false);
    CheckFills<bool>(DT_BOOL, {7}, 0.5F, true);
    CheckFills<bool>(DT_BOOL, {2}, -1.F, false, KERNEL_STATUS_PARAM_INVALID);
    CheckFills<bool>(DT_BOOL, {2}, 2.F, false, KERNEL_STATUS_PARAM_INVALID);
}
TEST(FillsTest, DoubleFromFloat) { CheckFills<double>(DT_DOUBLE, {32769}, -123.75F, -123.75); }
TEST(FillsTest, NanForSignedIntegers)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CheckFills<int8_t>(DT_INT8, {1}, nan, int8_t{0});
    CheckFills<int16_t>(DT_INT16, {1}, nan, int16_t{0});
    CheckFills<int32_t>(DT_INT32, {1}, nan, int32_t{0});
    CheckFills<int64_t>(DT_INT64, {1}, nan, int64_t{0});
}
TEST(FillsTest, NanForUint8)
{
    CheckFills<uint8_t>(DT_UINT8, {1}, std::numeric_limits<float>::quiet_NaN(), uint8_t{0});
}
TEST(FillsTest, PreserveNanForFloatAndBool)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    CheckFills<float>(DT_FLOAT, {2}, nan, nan);
    CheckFills<double>(DT_DOUBLE, {2}, nan, static_cast<double>(nan));
    CheckFills<Eigen::half>(DT_FLOAT16, {2}, nan, Eigen::half(nan));
    CheckFills<bool>(DT_BOOL, {2}, nan, true);
}
TEST(FillsTest, ParallelThresholds)
{
    for (int64_t n : {8191, 8192, 8193, 32767, 32768, 32769}) {
        CheckFills<float>(DT_FLOAT, {n}, 1.5F, 1.5F);
    }
}

TEST(FillsTest, Int64Bounds)
{
    constexpr float limit = 0x1p63F;
    CheckFills<int64_t>(DT_INT64, {2}, -limit, std::numeric_limits<int64_t>::min());
    CheckFills<int64_t>(DT_INT64, {2}, limit, std::numeric_limits<int64_t>::max());
    CheckFills<int64_t>(DT_INT64, {2}, std::nextafter(limit, INFINITY), int64_t{0}, KERNEL_STATUS_PARAM_INVALID);
    CheckFills<int64_t>(DT_INT64, {2}, std::nextafter(-limit, -INFINITY), int64_t{0}, KERNEL_STATUS_PARAM_INVALID);
}

TEST(FillsTest, UnsupportedType)
{
    CheckFills<uint16_t>(DT_UINT16, {2}, 1.F, uint16_t{0}, KERNEL_STATUS_PARAM_INVALID);
}

TEST(FillsTest, MissingInput)
{
    int32_t out = 0;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Fills", "Fills");
    builder.Output({"y", DT_INT32, {1}, &out}).Attr("value", 1.F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
