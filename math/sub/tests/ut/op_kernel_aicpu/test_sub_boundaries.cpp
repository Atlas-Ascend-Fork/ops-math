/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
using namespace aicpu;
using Shape = std::vector<int64_t>;
using TensorArg = NodeDefBuilder::InputOutputNode;

uint32_t RunSub(std::initializer_list<TensorArg> inputs, const TensorArg& output)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "Sub", "Sub");
    for (const auto& input : inputs) {
        builder.Input(input);
    }
    builder.Output(output);
    CpuKernelContext ctx(HOST);
    const auto status = ctx.Init(node.get());
    EXPECT_EQ(status, KERNEL_STATUS_OK);
    return status == KERNEL_STATUS_OK ? CpuKernelRegister::Instance().RunCpuKernel(ctx) : status;
}

template <typename T>
void CheckSignedExtremes(DataType dtype)
{
    constexpr T low = std::numeric_limits<T>::min();
    constexpr T high = std::numeric_limits<T>::max();
    // One complete 128-bit packet plus a tail. Exercise both overflow directions in each position.
    constexpr int64_t length = 16 / sizeof(T) + 1;
    for (T rhs : {T{-1}, T{1}}) {
        std::array<T, length> lhs;
        const T input = rhs < 0 ? high : low;
        const T expected = rhs < 0 ? low : high;
        lhs.fill(input);
        ASSERT_EQ(RunSub({{"x1", dtype, {length}, lhs.data(), FORMAT_ND}, {"x2", dtype, {}, &rhs, FORMAT_ND}},
                         {"y", dtype, {length}, lhs.data(), FORMAT_ND}),
                  KERNEL_STATUS_OK);
        for (T value : lhs) {
            EXPECT_EQ(value, expected);
        }
    }
}

TEST(SUB_BOUNDARY, Int32OverflowInPacketAndTail) { CheckSignedExtremes<int32_t>(DT_INT32); }

TEST(SUB_BOUNDARY, Int64OverflowInPacketAndTail) { CheckSignedExtremes<int64_t>(DT_INT64); }

TEST(SUB_BOUNDARY, Uint16UnderflowInPlace)
{
    constexpr uint16_t high = std::numeric_limits<uint16_t>::max();
    std::array<uint16_t, 9> lhs{0, 0, high, 1, 2, high, 1, 0, 0};
    std::array<uint16_t, 9> rhs{1, high, 0, 2, 1, high, 1, 0, 1};
    const std::array<uint16_t, 9> expected{high, 1, high, high, 1, 0, 0, 0, high};
    const Shape shape{static_cast<int64_t>(lhs.size())};
    ASSERT_EQ(RunSub({{"x1", DT_UINT16, shape, lhs.data(), FORMAT_ND}, {"x2", DT_UINT16, shape, rhs.data(), FORMAT_ND}},
                     {"y", DT_UINT16, shape, lhs.data(), FORMAT_ND}),
              KERNEL_STATUS_OK);
    EXPECT_EQ(lhs, expected);
}

TEST(SUB_BOUNDARY, HalfSpecialValuesInPacketsAndTail)
{
    constexpr uint16_t negZero = 0x8000;
    constexpr uint16_t inf = 0x7c00;
    constexpr uint16_t negInf = 0xfc00;
    constexpr uint16_t signalingNaN = 0x7c21;
    constexpr uint16_t minSubnormal = 1;
    constexpr uint16_t minNormal = 0x0400;
    constexpr uint16_t maxSubnormal = 0x03ff;
    constexpr uint16_t one = 0x3c00;
    constexpr uint16_t maxFinite = 0x7bff;
    constexpr uint16_t negMaxFinite = 0xfbff;
    constexpr uint16_t quietNaN = 0x7e00;
    std::array<uint16_t, 9> lhs{negZero, minNormal, inf, signalingNaN, maxFinite, minSubnormal, negInf, one, inf};
    std::array<uint16_t, 9> rhs{0, maxSubnormal, inf, one, negMaxFinite, 0, one, one, inf};
    std::array<uint16_t, 9> out{};
    const Shape shape{static_cast<int64_t>(out.size())};
    ASSERT_EQ(
        RunSub({{"x1", DT_FLOAT16, shape, lhs.data(), FORMAT_ND}, {"x2", DT_FLOAT16, shape, rhs.data(), FORMAT_ND}},
               {"y", DT_FLOAT16, shape, out.data(), FORMAT_ND}),
        KERNEL_STATUS_OK);
    const std::array<uint16_t, 9> expected{negZero,      minSubnormal, quietNaN, quietNaN, inf,
                                           minSubnormal, negInf,       0,        quietNaN};
    for (size_t i = 0; i < out.size(); ++i) {
        SCOPED_TRACE(i);
        if (expected[i] == quietNaN) {
            EXPECT_EQ(out[i] & quietNaN, quietNaN);
        } else {
            EXPECT_EQ(out[i], expected[i]);
        }
    }
}

TEST(SUB_BOUNDARY, HalfRoundsToNearestEvenInPacketAndTail)
{
    constexpr uint16_t one = 0x3c00;
    constexpr uint16_t next = 0x3c01;
    constexpr uint16_t nextEven = 0x3c02;
    // At 1.0 a half ULP is 2^-11. Subtract its negative and the values immediately on either side.
    constexpr uint16_t negativeHalfUlp = 0x9000;
    std::array<uint16_t, 5> lhs{one, next, one, one, next};
    std::array<uint16_t, 5> rhs{negativeHalfUlp, negativeHalfUlp, negativeHalfUlp - 1, negativeHalfUlp + 1,
                                negativeHalfUlp};
    const std::array<uint16_t, 5> expected{one, nextEven, one, next, nextEven};
    const Shape shape{static_cast<int64_t>(lhs.size())};
    ASSERT_EQ(
        RunSub({{"x1", DT_FLOAT16, shape, lhs.data(), FORMAT_ND}, {"x2", DT_FLOAT16, shape, rhs.data(), FORMAT_ND}},
               {"y", DT_FLOAT16, shape, lhs.data(), FORMAT_ND}),
        KERNEL_STATUS_OK);
    EXPECT_EQ(lhs, expected);
}

TEST(SUB_BOUNDARY, FloatSpecialValuesInPacketsAndTail)
{
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float tiny = std::numeric_limits<float>::denorm_min();
    std::array<float, 9> lhs{-0.0F, 0.0F, inf, -inf, nan, tiny, 1.0F, 0.0F, inf};
    std::array<float, 9> rhs{0.0F, -0.0F, 1.0F, 1.0F, 0.0F, 0.0F, -inf, nan, inf};
    std::array<float, 9> out{};
    const Shape shape{static_cast<int64_t>(out.size())};
    ASSERT_EQ(RunSub({{"x1", DT_FLOAT, shape, lhs.data(), FORMAT_ND}, {"x2", DT_FLOAT, shape, rhs.data(), FORMAT_ND}},
                     {"y", DT_FLOAT, shape, out.data(), FORMAT_ND}),
              KERNEL_STATUS_OK);
    const std::array<float, 9> expected{-0.0F, 0.0F, inf, -inf, nan, tiny, inf, nan, nan};
    for (size_t i = 0; i < out.size(); ++i) {
        SCOPED_TRACE(i);
        if (std::isnan(expected[i])) {
            EXPECT_TRUE(std::isnan(out[i]));
        } else {
            EXPECT_EQ(out[i], expected[i]);
            EXPECT_EQ(std::signbit(out[i]), std::signbit(expected[i]));
        }
    }
}

template <typename T>
void CheckComplexSpecialValuesInPlace(DataType dtype)
{
    using Complex = std::complex<T>;
    const T inf = std::numeric_limits<T>::infinity();
    const T nan = std::numeric_limits<T>::quiet_NaN();
    std::array<Complex, 5> lhs{{{-T{0}, -T{0}}, {-T{0}, -T{0}}, {3, 4}, {3, 4}, {3, 4}}};
    std::array<Complex, 5> rhs{{{0, -1}, {0, 1}, {1, inf}, {inf, 1}, {nan, 0}}};
    const Shape shape{static_cast<int64_t>(lhs.size())};
    ASSERT_EQ(RunSub({{"x1", dtype, shape, lhs.data(), FORMAT_ND}, {"x2", dtype, shape, rhs.data(), FORMAT_ND}},
                     {"y", dtype, shape, lhs.data(), FORMAT_ND}),
              KERNEL_STATUS_OK);
    EXPECT_EQ(lhs[0], Complex(0, 1));
    EXPECT_FALSE(std::signbit(lhs[0].real()));
    EXPECT_EQ(lhs[1], Complex(0, -1));
    EXPECT_TRUE(std::signbit(lhs[1].real()));
    EXPECT_TRUE(std::isnan(lhs[2].real()));
    EXPECT_EQ(lhs[2].imag(), -inf);
    EXPECT_EQ(lhs[3].real(), -inf);
    EXPECT_TRUE(std::isnan(lhs[3].imag()));
    EXPECT_TRUE(std::isnan(lhs[4].real()));
    EXPECT_TRUE(std::isnan(lhs[4].imag()));
}

TEST(SUB_BOUNDARY, Complex64SpecialValuesInPlace) { CheckComplexSpecialValuesInPlace<float>(DT_COMPLEX64); }

TEST(SUB_BOUNDARY, Complex128SpecialValuesInPlace) { CheckComplexSpecialValuesInPlace<double>(DT_COMPLEX128); }

TEST(SUB_BOUNDARY, Complex64BroadcastWithNonfiniteScalar)
{
    using Complex = std::complex<float>;
    const float inf = std::numeric_limits<float>::infinity();
    Complex scalar{1, inf};
    std::array<Complex, 3> values{{{1, 2}, {2, 3}, {3, -inf}}};
    std::array<Complex, 3> out{};
    const Shape shape{static_cast<int64_t>(values.size())};
    ASSERT_EQ(
        RunSub({{"x1", DT_COMPLEX64, {}, &scalar, FORMAT_ND}, {"x2", DT_COMPLEX64, shape, values.data(), FORMAT_ND}},
               {"y", DT_COMPLEX64, shape, out.data(), FORMAT_ND}),
        KERNEL_STATUS_OK);
    EXPECT_EQ(out[0], Complex(0, inf));
    EXPECT_EQ(out[1], Complex(-1, inf));
    EXPECT_TRUE(std::isnan(out[2].real()));
    EXPECT_EQ(out[2].imag(), inf);
    ASSERT_EQ(
        RunSub({{"x1", DT_COMPLEX64, shape, values.data(), FORMAT_ND}, {"x2", DT_COMPLEX64, {}, &scalar, FORMAT_ND}},
               {"y", DT_COMPLEX64, shape, out.data(), FORMAT_ND}),
        KERNEL_STATUS_OK);
    for (const auto& value : out) {
        EXPECT_TRUE(std::isnan(value.real()));
        EXPECT_EQ(value.imag(), -inf);
    }
}

TEST(SUB_BOUNDARY, EmptyBroadcastAcceptsNullData)
{
    int32_t rhs = 1;
    EXPECT_EQ(RunSub({{"x1", DT_INT32, {0, 3}, nullptr, FORMAT_ND}, {"x2", DT_INT32, {}, &rhs, FORMAT_ND}},
                     {"y", DT_INT32, {0, 3}, nullptr, FORMAT_ND}),
              KERNEL_STATUS_OK);
}

TEST(SUB_BOUNDARY, EmptyBroadcastSkipsOverflowingProducts)
{
    // Three such dimensions have product 2^63. A zero extent makes the tensor empty.
    constexpr int64_t extent = int64_t{1} << 21;
    for (const Shape& shape : {Shape{0, extent, extent, extent}, Shape{extent, extent, extent, 0}}) {
        // Build an empty descriptor before assigning the large shape so the test helper
        // does not multiply its dimensions before encountering the trailing zero.
        auto node = CpuKernelUtils::CreateNodeDef();
        NodeDefBuilder(node.get(), "Sub", "Sub")
            .Input({"x1", DT_UINT8, {0}, nullptr, FORMAT_ND})
            .Input({"x2", DT_UINT8, {0}, nullptr, FORMAT_ND})
            .Output({"y", DT_UINT8, {0}, nullptr, FORMAT_ND});
        node->MutableInputs(0)->GetTensorShape()->SetDimSizes(shape);
        node->MutableInputs(1)->GetTensorShape()->SetDimSizes(shape);
        node->MutableOutputs(0)->GetTensorShape()->SetDimSizes(shape);
        CpuKernelContext ctx(HOST);
        ASSERT_EQ(ctx.Init(node.get()), KERNEL_STATUS_OK);
        EXPECT_EQ(CpuKernelRegister::Instance().RunCpuKernel(ctx), KERNEL_STATUS_OK);
    }
    uint8_t value = 0;
    const Shape empty{0, extent, extent, extent};
    const TensorArg lhs{"x1", DT_UINT8, empty, nullptr, FORMAT_ND};
    EXPECT_EQ(
        RunSub({lhs, {"x2", DT_UINT8, {2, 1, 1, 1}, &value, FORMAT_ND}}, {"y", DT_UINT8, empty, nullptr, FORMAT_ND}),
        KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(RunSub({lhs, {"x2", DT_UINT8, {}, &value, FORMAT_ND}}, {"y", DT_UINT8, {1}, &value, FORMAT_ND}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST(SUB_BOUNDARY, NineAxesFoldToEightForAlternatingBroadcast)
{
    // The first two axes both index lhs and fold together. The remaining axes alternate.
    constexpr size_t rightSize = 16;
    constexpr size_t leftSize = 2 * rightSize;
    std::array<int32_t, leftSize> lhs{};
    std::array<int32_t, rightSize> rhs{};
    for (size_t i = 0; i < lhs.size(); ++i) {
        lhs[i] = static_cast<int32_t>(i * rightSize);
    }
    for (size_t i = 0; i < rhs.size(); ++i) {
        rhs[i] = static_cast<int32_t>(i);
    }
    std::array<int32_t, leftSize * rightSize> out{};
    ASSERT_EQ(RunSub({{"x1", DT_INT32, {2, 2, 1, 2, 1, 2, 1, 2, 1}, lhs.data(), FORMAT_ND},
                      {"x2", DT_INT32, {1, 1, 2, 1, 2, 1, 2, 1, 2}, rhs.data(), FORMAT_ND}},
                     {"y", DT_INT32, Shape(9, 2), out.data(), FORMAT_ND}),
              KERNEL_STATUS_OK);
    // Decode the leading lhs bit and the four interleaved pairs of lhs/rhs bits.
    for (size_t i = 0; i < out.size(); ++i) {
        size_t leftIndex = i / (rightSize * rightSize);
        size_t rightIndex = 0;
        for (int axisPair = 3; axisPair >= 0; --axisPair) {
            rightIndex = 2 * rightIndex + ((i >> (2 * axisPair)) & 1U);
            leftIndex = 2 * leftIndex + ((i >> (2 * axisPair + 1)) & 1U);
        }
        EXPECT_EQ(out[i], lhs[leftIndex] - rhs[rightIndex]) << i;
    }
}

TEST(SUB_BOUNDARY, RejectsNineUnfoldableAxes)
{
    std::array<int8_t, 32> lhs{};
    std::array<int8_t, 16> rhs{};
    std::array<int8_t, 512> out{};
    EXPECT_EQ(RunSub({{"x1", DT_INT8, {2, 1, 2, 1, 2, 1, 2, 1, 2}, lhs.data(), FORMAT_ND},
                      {"x2", DT_INT8, {1, 2, 1, 2, 1, 2, 1, 2, 1}, rhs.data(), FORMAT_ND}},
                     {"y", DT_INT8, Shape(9, 2), out.data(), FORMAT_ND}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST(SUB_BOUNDARY, RejectsOverflowingBroadcastElementCount)
{
    // Both input counts fit in int64_t; their broadcast would contain 2^64 elements.
    constexpr int64_t extent = int64_t{1} << 32;
    uint8_t value = 0;
    EXPECT_EQ(
        RunSub({{"x1", DT_UINT8, {extent, 1}, &value, FORMAT_ND}, {"x2", DT_UINT8, {1, extent}, &value, FORMAT_ND}},
               {"y", DT_UINT8, {0}, nullptr, FORMAT_ND}),
        KERNEL_STATUS_PARAM_INVALID);
}

TEST(SUB_BOUNDARY, RejectsNegativeInputDimension)
{
    int32_t value = 0;
    EXPECT_EQ(RunSub({{"x1", DT_INT32, {-1}, &value, FORMAT_ND}, {"x2", DT_INT32, {}, &value, FORMAT_ND}},
                     {"y", DT_INT32, {0}, nullptr, FORMAT_ND}),
              KERNEL_STATUS_PARAM_INVALID);
}

TEST(SUB_BOUNDARY, RejectsInvalidOutput)
{
    std::array<int32_t, 2> lhs{3, 4};
    std::array<int32_t, 2> rhs{1, 2};
    std::array<int32_t, 2> out{-1, -1};
    const auto original = out;
    const std::initializer_list<TensorArg> inputs{{"x1", DT_INT32, {2}, lhs.data(), FORMAT_ND},
                                                  {"x2", DT_INT32, {2}, rhs.data(), FORMAT_ND}};
    EXPECT_EQ(RunSub(inputs, {"y", DT_INT32, {1}, out.data(), FORMAT_ND}), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(out, original);
    EXPECT_EQ(RunSub(inputs, {"y", DT_INT32, {2}, nullptr, FORMAT_ND}), KERNEL_STATUS_PARAM_INVALID);
    // Keep full backing storage so an incorrect write is observable even for a narrower output type.
    for (const auto outputType : {DT_UINT8, DT_FLOAT}) {
        SCOPED_TRACE(outputType);
        out = original;
        EXPECT_EQ(RunSub(inputs, {"y", outputType, {2}, out.data(), FORMAT_ND}), KERNEL_STATUS_PARAM_INVALID);
        EXPECT_EQ(out, original);
    }
}

TEST(SUB_BOUNDARY, RejectsMissingInputMismatchedTypesAndUnsupportedType)
{
    int32_t x = 1;
    float y = 1;
    bool flag = false;
    const TensorArg lhs{"x1", DT_INT32, {}, &x, FORMAT_ND};
    const TensorArg out{"y", DT_INT32, {}, &x, FORMAT_ND};
    EXPECT_EQ(RunSub({lhs}, out), KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(RunSub({lhs, {"x2", DT_FLOAT, {}, &y, FORMAT_ND}}, out), KERNEL_STATUS_INNER_ERROR);
    EXPECT_EQ(RunSub({{"x1", DT_BOOL, {}, &flag, FORMAT_ND}, {"x2", DT_BOOL, {}, &flag, FORMAT_ND}},
                     {"y", DT_BOOL, {}, &flag, FORMAT_ND}),
              KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
