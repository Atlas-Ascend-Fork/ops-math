/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <type_traits>
#include <memory>
#include <vector>
#include <limits>
#include "gtest/gtest.h"
#include "Eigen/Core"
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
using namespace aicpu;
using Shape = std::vector<int64_t>;

template <typename T>
void Check(DataType type, const Shape& dims, float value, int wrap = -1, uint32_t status = KERNEL_STATUS_OK,
           bool hasValue = true, DataType outType = DT_UNDEFINED)
{
    int64_t count = 1;
    for (auto d : dims) {
        count *= d;
    }
    auto x = std::make_unique<T[]>(count + 1);
    auto y = std::make_unique<T[]>(count + 1);
    for (int64_t i = 0; i < count; ++i) {
        x[i] = T(i % 7 + 1);
    }
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "FillDiagonal", "FillDiagonal");
    builder.Input({"x", type, dims, x.get()}).Output({"y", outType == DT_UNDEFINED ? type : outType, dims, y.get()});
    if (hasValue) {
        builder.Attr("fill_value", value);
    }
    if (wrap >= 0) {
        builder.Attr("wrap", wrap != 0);
    }
    RUN_KERNEL(node, HOST, status);
    if (status != KERNEL_STATUS_OK) {
        return;
    }
    for (int64_t i = 0; i < count; ++i) {
        int64_t index = i;
        const auto col = index % dims.back();
        bool diagonal = true;
        for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
            diagonal = diagonal && index % *it == col;
            index /= *it;
        }
        if (wrap == 1 && dims.size() == 2) {
            diagonal = (i / dims[1]) % (dims[1] + 1) == col;
        }
        if constexpr (std::is_floating_point_v<T>) {
            if (diagonal && std::isnan(value)) {
                ASSERT_TRUE(std::isnan(y[i]));
                continue;
            }
        }
        ASSERT_EQ(y[i], diagonal ? static_cast<T>(value) : x[i]) << i;
    }
}

TEST(FillDiagonalTest, Matrix)
{
    Check<float>(DT_FLOAT, {3, 3}, -2.5F);
    Check<float>(DT_FLOAT, {7, 2}, 9.F, 0);
    Check<float>(DT_FLOAT, {7, 2}, 9.F, 1);
    Check<double>(DT_DOUBLE, {2, 7}, -2.5F, 1);
    Check<int64_t>(DT_INT64, {1, 7}, -3.F, 1);
    Check<int32_t>(DT_INT32, {7, 1}, -3.F, 1);
}
TEST(FillDiagonalTest, Types)
{
    Check<Eigen::half>(DT_FLOAT16, {2, 2}, -1.F);
    Check<Eigen::bfloat16>(DT_BFLOAT16, {2, 2}, -1.F);
    Check<int8_t>(DT_INT8, {3, 3}, -7.5F);
    Check<int16_t>(DT_INT16, {3, 3}, -32768.F);
    Check<uint8_t>(DT_UINT8, {3, 3}, 255.F);
    Check<bool>(DT_BOOL, {2, 2}, 0.F);
}
TEST(FillDiagonalTest, HigherRank)
{
    Check<float>(DT_FLOAT, {3, 3, 3}, 11.F, 1);
    Check<int32_t>(DT_INT32, {2, 2, 2, 2}, -1.F);
    Check<float>(DT_FLOAT, {1, 1, 1}, 9.F);
    Check<float>(DT_FLOAT, {0, 3}, 9.F);
}
TEST(FillDiagonalTest, CopyThreshold)
{
    Check<float>(DT_FLOAT, {1024, 512}, 10.F);
    Check<float>(DT_FLOAT, {1025, 513}, 10.F, 1);
}
TEST(FillDiagonalTest, InvalidArguments)
{
    Check<float>(DT_FLOAT, {2}, 0.F, 0, KERNEL_STATUS_PARAM_INVALID);
    Check<float>(DT_FLOAT, {2, 3, 2}, 0.F, 0, KERNEL_STATUS_PARAM_INVALID);
    Check<float>(DT_FLOAT, {2, 2}, 0.F, 0, KERNEL_STATUS_PARAM_INVALID, false);
    Check<float>(DT_FLOAT, {2, 2}, 0.F, 0, KERNEL_STATUS_PARAM_INVALID, true, DT_INT32);
    Check<uint16_t>(DT_UINT16, {2, 2}, 0.F, 0, KERNEL_STATUS_PARAM_INVALID);
}

template <typename T>
void CheckInteger(DataType type, float value, T expected)
{
    std::vector<T> data{1, 2, 3, 4};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "FillDiagonal", "FillDiagonal");
    builder.Input({"x", type, {2, 2}, data.data()}).Output({"y", type, {2, 2}, data.data()});
    builder.Attr("fill_value", value);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(data, (std::vector<T>{expected, 2, 3, expected}));
}

TEST(FillDiagonalTest, IntegerLimits)
{
    CheckInteger<int32_t>(DT_INT32, static_cast<float>(INT32_MAX), INT32_MAX);
    CheckInteger<int64_t>(DT_INT64, static_cast<float>(INT64_MAX), INT64_MAX);
    CheckInteger<int32_t>(DT_INT32, std::nextafter(0x1p31F, 0.F), 2147483520);
    CheckInteger<int64_t>(DT_INT64, std::nextafter(0x1p63F, 0.F), 9223371487098961920LL);
    CheckInteger<int32_t>(DT_INT32, -0x1p31F, INT32_MIN);
    CheckInteger<int64_t>(DT_INT64, -0x1p63F, INT64_MIN);
    CheckInteger<int32_t>(DT_INT32, std::nextafter(-0x1p31F, -INFINITY), INT32_MIN);
    CheckInteger<int64_t>(DT_INT64, std::nextafter(-0x1p63F, -INFINITY), INT64_MIN);
}

TEST(FillDiagonalTest, NarrowIntegers)
{
    CheckInteger<uint8_t>(DT_UINT8, -1.F, 0);
    CheckInteger<uint8_t>(DT_UINT8, 0.F, 0);
    CheckInteger<uint8_t>(DT_UINT8, 255.5F, 255);
    CheckInteger<uint8_t>(DT_UINT8, 256.F, 0);
    CheckInteger<uint8_t>(DT_UINT8, 0x1p31F, 0);
    CheckInteger<int8_t>(DT_INT8, -128.F, -128);
    CheckInteger<int8_t>(DT_INT8, 127.F, 127);
    CheckInteger<int8_t>(DT_INT8, 128.F, -128);
    CheckInteger<int16_t>(DT_INT16, -32769.F, 32767);
    CheckInteger<int16_t>(DT_INT16, 32768.F, -32768);
}

TEST(FillDiagonalTest, SpecialValues)
{
    for (float value : {NAN, INFINITY, -INFINITY}) {
        Check<float>(DT_FLOAT, {2, 2}, value);
        Check<double>(DT_DOUBLE, {2, 2}, value);
    }
    CheckInteger<int32_t>(DT_INT32, NAN, 0);
    CheckInteger<int32_t>(DT_INT32, INFINITY, INT32_MAX);
    CheckInteger<int32_t>(DT_INT32, -INFINITY, INT32_MIN);
    CheckInteger<int64_t>(DT_INT64, NAN, 0);
    CheckInteger<int64_t>(DT_INT64, INFINITY, INT64_MAX);
    CheckInteger<int64_t>(DT_INT64, -INFINITY, INT64_MIN);
    CheckInteger<uint8_t>(DT_UINT8, NAN, 0);
    CheckInteger<uint8_t>(DT_UINT8, INFINITY, 255);
    CheckInteger<uint8_t>(DT_UINT8, -INFINITY, 0);
    Check<bool>(DT_BOOL, {2, 2}, -1.F);
}

TEST(FillDiagonalTest, WrapBoundaryAndEmpty)
{
    Check<float>(DT_FLOAT, {4, 3}, 8.F, 1);
    Check<float>(DT_FLOAT, {5, 3}, 8.F, 1);
    Check<float>(DT_FLOAT, {0, 0}, 8.F);
    Check<float>(DT_FLOAT, {3, 0}, 8.F, 1);
    Check<float>(DT_FLOAT, {0, 0, 0}, 8.F);
    Check<uint16_t>(DT_UINT16, {0, 2}, 0.F, 0, KERNEL_STATUS_PARAM_INVALID);
}

TEST(FillDiagonalTest, InPlace)
{
    std::vector<float> data{1, 2, 3, 4};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "FillDiagonal", "FillDiagonal");
    builder.Input({"x", DT_FLOAT, {2, 2}, data.data()}).Output({"y", DT_FLOAT, {2, 2}, data.data()});
    builder.Attr("fill_value", 9.F);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(data, (std::vector<float>{9, 2, 3, 9}));
}

TEST(FillDiagonalTest, InvalidOutputOrCapacity)
{
    auto check = [](const Shape& outputShape, size_t inputBytes, size_t outputBytes) {
        float input[4]{};
        float output[4]{};
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder builder(node.get(), "FillDiagonal", "FillDiagonal");
        builder.Input({"x", DT_FLOAT, {2, 2}, input}).Output({"y", DT_FLOAT, outputShape, output});
        builder.Attr("fill_value", 1.F);
        node->MutableInputs(0)->SetDataSize(inputBytes);
        node->MutableOutputs(0)->SetDataSize(outputBytes);
        RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    };
    constexpr size_t bytes = 4 * sizeof(float);
    check({1, 4}, bytes, bytes);
    check({2, 2}, bytes - 1, bytes);
    check({2, 2}, bytes, bytes - 1);
}
} // namespace
