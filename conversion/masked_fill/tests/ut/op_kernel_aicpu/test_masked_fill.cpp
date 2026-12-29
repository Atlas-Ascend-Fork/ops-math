/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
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
using Shape = std::vector<int64_t>;

int64_t Count(const Shape& shape)
{
    int64_t count = 1;
    for (auto dim : shape) {
        count *= dim;
    }
    return count;
}

template <typename T>
void CheckMaskedFill(DataType type, const Shape& xShape, const Shape& maskShape, const Shape& yShape, T value,
                     uint32_t status = KERNEL_STATUS_OK, DataType maskType = DT_BOOL, int64_t values = 1)
{
    const auto xCount = Count(xShape);
    const auto maskCount = Count(maskShape);
    const auto yCount = Count(yShape);
    std::vector<T> x(xCount);
    auto mask = std::make_unique<bool[]>(maskCount);
    std::vector<T> fill(values, value);
    if (values > 1) {
        fill.back() = T(9);
    }
    std::vector<T> y(yCount, T(0));
    for (int64_t i = 0; i < xCount; ++i) {
        x[i] = T(i % 31 + 1);
    }
    for (int64_t i = 0; i < maskCount; ++i) {
        mask[i] = i % 2 == 0;
    }
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "MaskedFill", "MaskedFill");
    builder.Input({"x", type, xShape, x.data()})
        .Input({"mask", maskType, maskShape, mask.get()})
        .Input({"value", type, {values}, fill.data()})
        .Output({"y", type, yShape, y.data()});
    RUN_KERNEL(node, HOST, status);
    if (status == KERNEL_STATUS_OK) {
        // Cases below broadcast the last dimension of x or repeat a row of mask.
        const auto xRepeat = !xShape.empty() && xShape.back() == 1 && !maskShape.empty() ? maskShape.back() : 1;
        for (int64_t i = 0; i < yCount; ++i) {
            ASSERT_EQ(y[i], mask[i % maskCount] ? value : x[xCount == 1 ? 0 : i / xRepeat]) << "index " << i;
        }
    }
}

TEST(MaskedFillTest, SameShape)
{
    CheckMaskedFill(DT_FLOAT16, {2, 3}, {2, 3}, {2, 3}, Eigen::half(-1.5F));
    CheckMaskedFill(DT_FLOAT, {2, 3}, {2, 3}, {2, 3}, -1.25F);
    CheckMaskedFill(DT_INT8, {4}, {4}, {4}, int8_t(-128));
    CheckMaskedFill(DT_INT32, {4}, {4}, {4}, int32_t(-99));
}
TEST(MaskedFillTest, Int64Max) { CheckMaskedFill(DT_INT64, {4}, {4}, {4}, std::numeric_limits<int64_t>::max()); }
TEST(MaskedFillTest, SingleElement)
{
    CheckMaskedFill(DT_INT64, {1}, {4}, {4}, int64_t(-7));
    CheckMaskedFill(DT_INT64, {4}, {1}, {4}, int64_t(-7));
}
TEST(MaskedFillTest, BroadcastBoth) { CheckMaskedFill(DT_INT32, {3, 1}, {1, 4}, {3, 4}, int32_t(-7)); }
TEST(MaskedFillTest, ParallelSameShape)
{
    for (int64_t count : {7167, 7168, 35841}) {
        CheckMaskedFill(DT_INT64, {count}, {count}, {count}, int64_t(-1));
    }
}
TEST(MaskedFillTest, ParallelBroadcast)
{
    for (int64_t count : {3071, 3072, 16897}) {
        CheckMaskedFill(DT_INT64, {count, 2}, {2}, {count, 2}, int64_t(-1));
    }
}
TEST(MaskedFillTest, BroadcastSingletonDimensions)
{
    CheckMaskedFill(DT_INT64, {1, 1, 1, 1, 1, 1}, {1, 1}, {1, 1, 1, 1, 1, 1}, int64_t(-7));
    CheckMaskedFill(DT_INT64, {1, 1, 7}, {1}, {1, 1, 7}, int64_t(-7));
}
TEST(MaskedFillTest, BroadcastAdjacentDimensions) { CheckMaskedFill(DT_INT64, {2, 3, 4}, {4}, {2, 3, 4}, int64_t(-7)); }
TEST(MaskedFillTest, ReshapedBroadcastOutput)
{
    CheckMaskedFill(DT_INT64, {2, 3, 4}, {4}, {6, 4}, int64_t(-7));
    CheckMaskedFill(DT_INT64, {2, 3, 4}, {4}, {3, 2, 4}, int64_t(-7));
}
TEST(MaskedFillTest, OutputElementLimit)
{
    CheckMaskedFill(DT_INT32, {3}, {3}, {4}, 1, KERNEL_STATUS_PARAM_INVALID);
    CheckMaskedFill(DT_INT32, {1}, {3}, {4}, 1, KERNEL_STATUS_PARAM_INVALID);
    CheckMaskedFill(DT_INT32, {3}, {1}, {4}, 1, KERNEL_STATUS_PARAM_INVALID);
    CheckMaskedFill(DT_INT32, {2, 1}, {1, 3}, {7}, 1, KERNEL_STATUS_PARAM_INVALID);
    CheckMaskedFill(DT_INT32, {4}, {4}, {2}, -1);
    CheckMaskedFill(DT_INT32, {1}, {4}, {2}, -1);
    CheckMaskedFill(DT_INT32, {4}, {1}, {2}, -1);
    CheckMaskedFill(DT_INT32, {2, 1}, {1, 4}, {6}, -1);
}
TEST(MaskedFillTest, InvalidBroadcast)
{
    CheckMaskedFill(DT_INT32, {3}, {2}, {3}, 1, KERNEL_STATUS_PARAM_INVALID);
    CheckMaskedFill(DT_INT32, {3}, {2}, {3}, 1, KERNEL_STATUS_PARAM_INVALID, DT_BOOL, 0);
}
TEST(MaskedFillTest, EmptyValue)
{
    CheckMaskedFill(DT_INT32, {2}, {2}, {2}, 1, KERNEL_STATUS_PARAM_INVALID, DT_BOOL, 0);
    CheckMaskedFill(DT_INT32, {2, 1}, {1, 3}, {2, 3}, 1, KERNEL_STATUS_PARAM_INVALID, DT_BOOL, 0);
}
TEST(MaskedFillTest, InvalidInputs)
{
    CheckMaskedFill(DT_INT16, {2}, {2}, {2}, int16_t(1), KERNEL_STATUS_PARAM_INVALID);
    CheckMaskedFill(DT_INT32, {2}, {2}, {2}, 1, KERNEL_STATUS_PARAM_INVALID, DT_INT8);
}

TEST(MaskedFillTest, FirstValue) { CheckMaskedFill(DT_INT32, {2}, {2}, {2}, 1, KERNEL_STATUS_OK, DT_BOOL, 2); }
template <typename T, typename V>
void CheckConversion(DataType type, DataType valueType, V value, T expected, uint32_t status = KERNEL_STATUS_OK,
                     DataType outType = DT_UNDEFINED, bool selected = true)
{
    T x = T(7);
    T y = T(0);
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "MaskedFill", "MaskedFill");
    builder.Input({"x", type, {}, &x})
        .Input({"mask", DT_BOOL, {}, &selected})
        .Input({"value", valueType, {}, &value})
        .Output({"y", outType == DT_UNDEFINED ? type : outType, {}, &y});
    RUN_KERNEL(node, HOST, status);
    if (status == KERNEL_STATUS_OK) {
        ASSERT_EQ(y, expected);
    }
}

TEST(MaskedFillTest, ConvertScalar)
{
    CheckConversion(DT_INT32, DT_FLOAT, 3.5F, int32_t(3));
    CheckConversion(DT_INT32, DT_INT32, 2, 2, KERNEL_STATUS_OK, DT_FLOAT);
    CheckConversion(DT_INT8, DT_INT32, int32_t(100), int8_t(100));
    CheckConversion(DT_FLOAT, DT_INT64, int64_t(-7), -7.F);
    CheckConversion(DT_FLOAT, DT_FLOAT16, Eigen::half(1.5F), 1.5F);
    CheckConversion(DT_INT64, DT_INT8, int8_t(-5), int64_t(-5));
}

TEST(MaskedFillTest, ConversionErrors)
{
    CheckConversion(DT_FLOAT, DT_FLOAT, std::numeric_limits<float>::infinity(), 0.F, KERNEL_STATUS_PARAM_INVALID);
    CheckConversion(DT_INT8, DT_FLOAT, 300.F, int8_t(0), KERNEL_STATUS_PARAM_INVALID);
    CheckConversion(DT_INT32, DT_INT16, int16_t(2), 0, KERNEL_STATUS_PARAM_INVALID);
    CheckConversion(DT_INT32, DT_INT32, 2, 0, KERNEL_STATUS_PARAM_INVALID, DT_INT8);
}

TEST(MaskedFillTest, AicpuConversion)
{
    CheckConversion(DT_INT64, DT_INT64, int64_t(9007199254740993LL), int64_t(9007199254740992LL));
    constexpr float int64UpperBound = 0x1p63F;
    CheckConversion(DT_INT64, DT_FLOAT, int64UpperBound, std::numeric_limits<int64_t>::max());
    CheckConversion(DT_INT32, DT_FLOAT, std::numeric_limits<float>::quiet_NaN(), 0);
}

TEST(MaskedFillTest, ScalarAndFalseMask)
{
    CheckConversion(DT_INT64, DT_INT64, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::min());
    CheckConversion(DT_INT32, DT_INT32, 2, 7, KERNEL_STATUS_OK, DT_UNDEFINED, false);
}

TEST(MaskedFillTest, MissingOutput)
{
    int32_t x = 1;
    bool mask = true;
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "MaskedFill", "MaskedFill");
    builder.Input({"x", DT_INT32, {1}, &x}).Input({"mask", DT_BOOL, {1}, &mask}).Input({"value", DT_INT32, {}, &x});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(MaskedFillTest, EmptyInput)
{
    int32_t x = 1;
    int32_t y = 42;
    bool mask = true;
    for (auto type : {DT_INT32, DT_FLOAT}) {
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder builder(node.get(), "MaskedFill", "MaskedFill");
        builder.Input({"x", DT_INT32, {0}, &x})
            .Input({"mask", DT_BOOL, {0}, &mask})
            .Input({"value", DT_INT32, {}, &x})
            .Output({"y", type, {0}, &y});
        RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
        ASSERT_EQ(y, 42);
    }
}
} // namespace
