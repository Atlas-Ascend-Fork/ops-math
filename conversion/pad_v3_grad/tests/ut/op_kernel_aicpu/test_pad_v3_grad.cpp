/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <limits>
#include <string>
#include "gtest/gtest.h"
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
using namespace aicpu;
constexpr auto INVALID = KERNEL_STATUS_PARAM_INVALID;
template <typename T, typename I = int64_t>
void Check(DataType dtype, const std::vector<int64_t>& shape, std::vector<T> input, std::vector<I> pads,
           const std::string& mode, const std::vector<T>& expected, uint32_t status = KERNEL_STATUS_OK,
           bool contiguous = true, DataType padType = DT_INT64, DataType outputType = DT_UNDEFINED,
           std::vector<int64_t> outShape = {}, const char* layoutAttr = "paddings_contiguous")
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "PadV3Grad", "PadV3Grad");
    if (outShape.empty()) {
        outShape = shape;
        outShape.back() = static_cast<int64_t>(expected.size());
    }
    std::vector<T> out(expected.size() + 1, T(-1));
    builder.Input({"x", dtype, shape, input.data()})
        .Input({"paddings", padType, {static_cast<int64_t>(pads.size())}, pads.data()});

    builder.Output({"y", outputType == DT_UNDEFINED ? dtype : outputType, outShape, out.data()})
        .Attr("mode", mode)
        .Attr(layoutAttr, contiguous);
    RUN_KERNEL(node, HOST, status);
    EXPECT_EQ(out.back(), T(-1));
    if (status == KERNEL_STATUS_OK) {
        out.pop_back();
        EXPECT_EQ(out, expected);
    } else {
        EXPECT_EQ(out, std::vector<T>(out.size(), T(-1)));
    }
}
TEST(PadV3GradTest, NullPaddingsData)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "PadV3Grad", "PadV3Grad");
    float input[] = {1, 2, 3};
    float output = -1;
    builder.Input({"x", DT_FLOAT, {1, 1, 3}, input})
        .Input({"paddings", DT_INT64, {1}, nullptr})
        .Output({"y", DT_FLOAT, {1, 1, 1}, &output})
        .Attr("mode", std::string("edge"));
    RUN_KERNEL(node, HOST, INVALID);
    EXPECT_EQ(output, -1);
}
TEST(PadV3GradTest, Reflect1D)
{
    Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, {0, 0, 0, 0, 1, 1}, "reflect", {2, 9, 4});
}
TEST(PadV3GradTest, Edge2D)
{
    Check<double, int32_t>(DT_DOUBLE, {1, 1, 1, 5}, {1, 2, 3, 4, 5}, {0, 0, 0, 0, 0, 0, 1, 1}, "edge", {3, 3, 9},
                           KERNEL_STATUS_OK, true, DT_INT32);
}
TEST(PadV3GradTest, Edge3D)
{
    Check<int32_t>(DT_INT32, {1, 1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1}, "edge", {3, 7});
}
TEST(PadV3GradTest, ScalarPadding) { Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, {1}, "edge", {3, 3, 9}); }
TEST(PadV3GradTest, BadMode)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 1, 1}, "bad", {0, 0, 0}, INVALID);
}
TEST(PadV3GradTest, BadLength) { Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0}, "edge", {0, 0, 0}, INVALID); }
TEST(PadV3GradTest, Overflow)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, std::numeric_limits<int64_t>::max(), 1}, "edge",
                 {0, 0, 0}, INVALID);
}
TEST(PadV3GradTest, MinimumLeadingPadding)
{
    for (int64_t rank : {3, 4, 5}) {
        std::vector<int64_t> shape(rank, 1);
        std::vector<int64_t> pads(rank * 2, 0);
        // The first spatial axis is width, height or depth respectively.
        pads[4] = std::numeric_limits<int64_t>::min();
        pads[5] = std::numeric_limits<int64_t>::max();
        Check<float>(DT_FLOAT, shape, {3}, pads, "edge", {0, 0}, INVALID);
    }
}
TEST(PadV3GradTest, OppositePads)
{
    constexpr int64_t limit = std::numeric_limits<int64_t>::max();
    Check<float>(DT_FLOAT, {1, 1, 1}, {3}, {0, 0, 0, 0, -limit, limit}, "edge", {3});
}
TEST(PadV3GradTest, BadReflect)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 3, 0}, "reflect", {0, 0, 0}, INVALID);
}
TEST(PadV3GradTest, ReflectIndexOutOfBounds)
{
    Check<float>(DT_FLOAT, {1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, 0, 2, 0}, "reflect", {0, 0}, INVALID);
}
TEST(PadV3GradTest, BadPadType)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {0, 0, 0}, INVALID, true, DT_FLOAT);
}
TEST(PadV3GradTest, TypeMismatch)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {0, 0, 0}, INVALID, true, DT_INT64,
                 DT_INT32);
}
TEST(PadV3GradTest, SplitPadding)
{
    // The middle pair reduces the channel dimension to zero, regardless of output capacity.
    const std::vector<int64_t> pads = {0, 0, 1, 0, 0, 1};
    Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, pads, "edge", {0, 0, 0}, INVALID, false);
    Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, pads, "edge", {0, 0, 0, 0}, INVALID, false);
    Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, {0, 0, 0, 0, 0, 1}, "edge", {1, 2, 3, 9}, KERNEL_STATUS_OK,
                 false);
}

TEST(PadV3GradTest, AclnnSplitPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, {0, 0, 0, 0, 1, 1}, "edge", {3, 3, 9}, KERNEL_STATUS_OK, false,
                 DT_INT64, DT_UNDEFINED, {}, "paddingsContiguous");
}

TEST(PadV3GradTest, SplitLayoutAndCrop)
{
    for (int64_t rank : {3, 4, 5}) {
        std::vector<int64_t> shape(rank, 1);
        std::vector<int64_t> pads(rank * 2, 0);
        shape.back() = 7;
        const int64_t left = 2 * rank - 2;
        const int64_t right = rank == 3 ? 5 : (rank == 4 ? 4 : 7);
        pads[left] = 1;
        pads[right] = 2;
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4, 5, 6, 7}, pads, "edge", {3, 3, 4, 18}, KERNEL_STATUS_OK, false);
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4, 5, 6, 7}, pads, "reflect", {2, 11, 10, 5}, KERNEL_STATUS_OK, false);
        shape.back() = 4;
        pads[left] = -1;
        pads[right] = 1;
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4}, pads, "edge", {0, 1, 2, 7}, KERNEL_STATUS_OK, false);
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4}, pads, "reflect", {0, 1, 6, 3}, KERNEL_STATUS_OK, false);
    }
}
TEST(PadV3GradTest, NonSpatialPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 1, 1, 5}, {1, 2, 3, 4, 5}, {1, 0, 0, 0, 0, 0, 0, 0, 1, 1}, "edge", {3, 3, 9});
}
TEST(PadV3GradTest, LegacySplitPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 5}, {1, 2, 3, 4, 5}, {0, 0, 0, 0, 1, 1}, "edge", {3, 3, 9}, KERNEL_STATUS_OK, false);
}
TEST(PadV3GradTest, EdgeCropBeyondOutput)
{
    Check<int64_t>(DT_INT64, {1, 1, 2}, {1, 2}, {0, 0, 0, 0, -2, 3}, "edge", {3});
}
TEST(PadV3GradTest, EmptyBatchFromPadding)
{
    Check<int64_t>(DT_INT64, {1, 1, 1, 1, 5}, {1, 2, 3, 4, 5}, {1, 0, 0, 0, 0, 0, 0, 0, 1, 1}, "edge", {}, INVALID,
                   true, DT_INT64, DT_UNDEFINED, {0, 1, 1, 1, 3});
}
TEST(PadV3GradTest, EmptyInputBatch)
{
    Check<float>(DT_FLOAT, {0, 1, 1, 5}, {}, {0, 0, 0, 0, 0, 0, 1, 1}, "edge", {}, KERNEL_STATUS_OK, true, DT_INT64,
                 DT_UNDEFINED, {0, 1, 1, 3});
}
TEST(PadV3GradTest, ChannelPadding4D)
{
    // The last three dimensions of a 4D input include the channel axis.
    Check<float>(DT_FLOAT, {1, 1, 1, 2}, {1, 2}, {0, 0, -1, 0, 0, 0, 0, 0}, "edge", {1, 2, 0, 0}, KERNEL_STATUS_OK,
                 true, DT_INT64, DT_UNDEFINED, {1, 2, 1, 2});
    Check<float>(DT_FLOAT, {1, 2, 1, 2}, {1, 2, 3, 4}, {0, 0, 1, 0, 0, 0, 0, 0}, "edge", {0, 0, 0, 0}, INVALID, true,
                 DT_INT64, DT_UNDEFINED, {1, 2, 1, 2});
}
TEST(PadV3GradTest, SmallOutput)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {0, 0}, INVALID);
}
TEST(PadV3GradTest, SplitSpatialAxesInt32)
{
    Check<double, int32_t>(DT_DOUBLE, {1, 1, 7}, {1, 2, 3, 4, 5, 6, 7}, {0, 0, 1, 0, 0, 2}, "reflect", {0, 0, 0, 0, 0},
                           INVALID, false, DT_INT32);
    Check<double, int32_t>(DT_DOUBLE, {1, 1, 7}, {1, 2, 3, 4, 5, 6, 7}, {0, 0, 0, 0, 0, 2}, "reflect",
                           {1, 2, 10, 10, 5}, KERNEL_STATUS_OK, false, DT_INT32);
    // After reordering, the height padding exceeds the input height.
    for (int64_t rank : {4, 5}) {
        std::vector<int64_t> shape(rank, 1);
        std::vector<int32_t> pads(rank * 2, 0);
        shape.back() = 7;
        pads[rank - 1] = 1;
        pads.back() = 2;
        Check<double, int32_t>(DT_DOUBLE, shape, {1, 2, 3, 4, 5, 6, 7}, pads, "edge", {0, 0, 0, 0}, INVALID, false,
                               DT_INT32);
    }
}
// Older GE constant inference pairs consecutive entries even for split pads.
// Reject unsafe mappings before writing any part of the output.
TEST(PadV3GradTest, SplitCropRejectsInvalidPairedShape4D)
{
    const std::vector<int32_t> pads = {0, 0, 0, -1, 0, 0, 0, 1};
    for (const auto* mode : {"edge", "reflect"}) {
        Check<double, int32_t>(DT_DOUBLE, {1, 1, 1, 4}, {1, 2, 3, 4}, pads, mode, std::vector<double>(6), INVALID,
                               false, DT_INT32, DT_UNDEFINED, {1, 2, 1, 3});
    }
}
TEST(PadV3GradTest, SplitCropRejectsInvalidPairedShape5D)
{
    Check<double>(DT_DOUBLE, {1, 1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, 0, -1, 0, 0, 0, 0, 1}, "reflect",
                  std::vector<double>(6), INVALID, false, DT_INT64, DT_UNDEFINED, {1, 1, 2, 1, 3});
}
TEST(PadV3GradTest, SplitCropBatchLayout)
{
    const std::vector<int64_t> pads = {0, 0, 0, -1, 0, 0, 0, 1};
    const std::vector<double> input = {1, 2, 3, 4, 5, 6, 7, 8};
    Check<double>(DT_DOUBLE, {2, 1, 1, 4}, input, pads, "edge", std::vector<double>(12), INVALID, false, DT_INT64,
                  DT_UNDEFINED, {2, 2, 1, 3});
    Check<double>(DT_DOUBLE, {2, 1, 1, 4}, input, pads, "edge", std::vector<double>(8), INVALID, false, DT_INT64,
                  DT_UNDEFINED, {2, 1, 1, 4});
}
TEST(PadV3GradTest, PairedShapePreservesValidLegacyMapping)
{
    Check<double>(DT_DOUBLE, {1, 1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, 0, -1, 0, 0, 0, 0, 1}, "edge",
                  {1, 2, 3, 4, -1, -1}, KERNEL_STATUS_OK, false, DT_INT64, DT_UNDEFINED, {1, 1, 2, 1, 3});
}
TEST(PadV3GradTest, SplitCropRejectsUnrelatedShape)
{
    Check<double>(DT_DOUBLE, {1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, -1, 0, 0, 0, 1}, "edge", {0, 0, 0}, INVALID, false,
                  DT_INT64, DT_UNDEFINED, {1, 1, 1, 3});
}
TEST(PadV3GradTest, SplitPaddingOutputCapacity)
{
    const std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0, 1, 1};
    const std::vector<double> input = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    Check<double>(DT_DOUBLE, {1, 1, 3, 3}, input, pads, "edge", std::vector<double>(3), INVALID, false, DT_INT64,
                  DT_UNDEFINED, {1, 1, 3, 1});
    Check<double>(DT_DOUBLE, {1, 1, 3, 3}, input, pads, "edge", {12, 9, 15, 9}, KERNEL_STATUS_OK, false, DT_INT64,
                  DT_UNDEFINED, {1, 1, 2, 2});
}
TEST(PadV3GradTest, SplitCropRetainsReflectGuard)
{
    Check<double>(DT_DOUBLE, {1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, -4, 0, 0, 0, 4}, "reflect", {0, 0, 0, 0}, INVALID,
                  false, DT_INT64, DT_UNDEFINED, {1, 1, 1, 4});
}
TEST(PadV3GradTest, SplitHeightAndWidth)
{
    Check<float>(DT_FLOAT, {1, 1, 3, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9}, {0, 0, 0, 0, 1, 0, 0, 1}, "edge", {5, 16, 7, 17},
                 KERNEL_STATUS_OK, false, DT_INT64, DT_UNDEFINED, {1, 1, 2, 2});
}
TEST(PadV3GradTest, SignedWrap)
{
    constexpr auto hi = std::numeric_limits<int32_t>::max();
    constexpr auto lo = std::numeric_limits<int32_t>::min();
    Check<int32_t>(DT_INT32, {1, 1, 4}, {hi, 1, lo, -1}, {0, 0, 0, 0, 1, 1}, "edge", {lo, hi});
    constexpr auto high = std::numeric_limits<int64_t>::max();
    constexpr auto low = std::numeric_limits<int64_t>::min();
    Check<int64_t>(DT_INT64, {1, 1, 1, 4}, {high, 1, low, -1}, {0, 0, 0, 0, 0, 0, 1, 1}, "edge", {low, high});
    Check<int64_t>(DT_INT64, {1, 1, 1, 1, 4}, {high, 1, low, -1}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1}, "edge", {low, high});
}
} // namespace
