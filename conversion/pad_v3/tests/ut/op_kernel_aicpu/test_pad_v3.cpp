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
           std::vector<int64_t> outShape = {}, bool withConstant = true, const char* layoutAttr = "paddings_contiguous",
           int64_t valueCount = 1)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "PadV3", "PadV3");
    if (outShape.empty()) {
        outShape = shape;
        outShape.back() = static_cast<int64_t>(expected.size());
    }
    std::vector<T> out(expected.size() + 1, T(-1));
    builder.Input({"x", dtype, shape, input.data()})
        .Input({"paddings", padType, {static_cast<int64_t>(pads.size())}, pads.data()});
    T values[] = {T(7), T(9)};
    if (mode == "constant" && withConstant) {
        builder.Input({"constant_values", dtype, {valueCount}, values});
    }
    builder.Output({"y", outputType == DT_UNDEFINED ? dtype : outputType, outShape, out.data()})
        .Attr("mode", mode)
        .Attr(layoutAttr, contiguous);
    RUN_KERNEL(node, HOST, status);
    EXPECT_EQ(out.back(), T(-1));
    if (status == KERNEL_STATUS_OK) {
        out.pop_back();
        EXPECT_EQ(out, expected);
    }
}
TEST(PadV3Test, MissingPaddings)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "PadV3", "PadV3");
    float input = 1;
    float output = -1;
    builder.Input({"x", DT_FLOAT, {1}, &input}).Output({"y", DT_FLOAT, {1}, &output});
    RUN_KERNEL(node, HOST, INVALID);
    EXPECT_EQ(output, -1);
}
TEST(PadV3Test, MissingOutput)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "PadV3", "PadV3");
    float input = 1;
    int64_t pads[] = {0, 0};
    builder.Input({"x", DT_FLOAT, {1}, &input}).Input({"paddings", DT_INT64, {2}, pads});
    RUN_KERNEL(node, HOST, INVALID);
}
TEST(PadV3Test, Reflect1D)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 1, 1}, "reflect", {2, 1, 2, 3, 2});
}
TEST(PadV3Test, Edge2D)
{
    Check<double, int32_t>(DT_DOUBLE, {1, 1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0, 1, 1}, "edge", {1, 1, 2, 3, 3},
                           KERNEL_STATUS_OK, true, DT_INT32);
}
TEST(PadV3Test, Edge3D)
{
    Check<int32_t>(DT_INT32, {1, 1, 1, 1, 2}, {2, 3}, {0, 0, 0, 0, 0, 0, 0, 0, 1, 1}, "edge", {2, 2, 3, 3});
}
TEST(PadV3Test, Constant) { Check<float>(DT_FLOAT, {1, 2}, {1, 2}, {0, 0, 1, 1}, "constant", {7, 1, 2, 7}); }
TEST(PadV3Test, EmptyConstantInput)
{
    // Supply backing storage for the zero-length tensor.
    Check<float>(DT_FLOAT, {0}, {99}, {1, 1}, "constant", {7, 7});
    Check<float>(DT_FLOAT, {2, 0}, {99}, {0, 0, 1, 1}, "constant", {7, 7, 7, 7}, KERNEL_STATUS_OK, true, DT_INT64,
                 DT_UNDEFINED, {2, 2});
}
TEST(PadV3Test, EmptyEdgeInput)
{
    Check<float>(DT_FLOAT, {1, 1, 0}, {99}, {0, 0, 0, 0, 1, 1}, "edge", {0, 0}, INVALID);
}
TEST(PadV3Test, ConstantSameWidth)
{
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "PadV3", "PadV3");
    float input[] = {1, 2};
    int64_t pads[] = {1, 1};
    int32_t value = 0;
    std::vector<float> output(4, -1);
    builder.Input({"x", DT_FLOAT, {2}, input})
        .Input({"paddings", DT_INT64, {2}, pads})
        .Input({"constant_values", DT_INT32, {1}, &value})
        .Output({"y", DT_FLOAT, {4}, output.data()})
        .Attr("mode", std::string("constant"))
        .Attr("paddings_contiguous", true);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(output, (std::vector<float>{0, 1, 2, 0}));
}
TEST(PadV3Test, DefaultConstant)
{
    Check<float>(DT_FLOAT, {2}, {1, 2}, {1, 1}, "constant", {0, 1, 2, 0}, KERNEL_STATUS_OK, true, DT_INT64,
                 DT_UNDEFINED, {}, false);
}
TEST(PadV3Test, FullyCropped) { Check<float>(DT_FLOAT, {1, 2}, {1, 2}, {0, 0, -2, 2}, "constant", {7, 7}); }
TEST(PadV3Test, NonContiguousPads)
{
    Check<float>(DT_FLOAT, {1, 2}, {1, 2}, {0, 1, 0, 1}, "constant", {7, 1, 2, 7}, KERNEL_STATUS_OK, false);
}
TEST(PadV3Test, BadMode)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 1, 1}, "bad", {0, 0, 0}, INVALID);
}
TEST(PadV3Test, BadLength) { Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0}, "edge", {0, 0, 0}, INVALID); }
TEST(PadV3Test, SpatialRank)
{
    for (const auto* mode : {"edge", "reflect"}) {
        Check<float>(DT_FLOAT, {1, 1}, {1}, {0, 0, 0, 0}, mode, {1}, INVALID);
        Check<float>(DT_FLOAT, {1, 1, 1, 1, 1, 1}, {1}, std::vector<int64_t>(12, 0), mode, {1}, INVALID);
    }
    Check<float>(DT_FLOAT, {1, 1}, {1}, {0, 0, 0, 0}, "constant", {1});
    Check<float>(DT_FLOAT, {1, 1, 1, 1, 1, 1}, {1}, std::vector<int64_t>(12, 0), "constant", {1});
}
TEST(PadV3Test, Overflow)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, std::numeric_limits<int64_t>::max(), 1}, "edge",
                 {0, 0, 0}, INVALID);
}
TEST(PadV3Test, BadReflect)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 3, 0}, "reflect", {0, 0, 0}, INVALID);
}
TEST(PadV3Test, BadPadType)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {0, 0, 0}, INVALID, true, DT_FLOAT);
}
TEST(PadV3Test, TypeMismatch)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {0, 0, 0}, INVALID, true, DT_INT64,
                 DT_INT32);
}
TEST(PadV3Test, SplitPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 1, 0, 0, 1}, "edge", {1, 2, 3}, KERNEL_STATUS_OK, false);
}

TEST(PadV3Test, AclnnSplitPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 1, 0, 0, 1}, "edge", {1, 2, 3}, KERNEL_STATUS_OK, false,
                 DT_INT64, DT_UNDEFINED, {}, true, "paddingsContiguous");
}

TEST(PadV3Test, SplitLayoutAndCrop)
{
    for (int64_t rank : {3, 4, 5}) {
        std::vector<int64_t> shape(rank, 1);
        std::vector<int64_t> pads(rank * 2, 0);
        shape.back() = 4;
        pads[0] = 1;
        pads[1] = 2;
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4}, pads, "edge", {1, 1, 2, 3, 4, 4, 4}, KERNEL_STATUS_OK, false);
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4}, pads, "reflect", {2, 1, 2, 3, 4, 3, 2}, KERNEL_STATUS_OK, false);
        shape.back() = 4;
        pads[0] = -1;
        pads[1] = 1;
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4}, pads, "edge", {2, 3, 4, 4}, KERNEL_STATUS_OK, false);
        Check<float>(DT_FLOAT, shape, {1, 2, 3, 4}, pads, "reflect", {2, 3, 4, 3}, KERNEL_STATUS_OK, false);
    }
}
TEST(PadV3Test, NonSpatialPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 1, 0, 0}, "reflect", {1, 2, 3});
    Check<float>(DT_FLOAT, {1, 1, 1, 1, 3}, {1, 2, 3}, {1, 0, 0, 0, 0, 0, 0, 0, 1, 1}, "edge", {1, 1, 2, 3, 3});
}
TEST(PadV3Test, SplitPaddingIgnoresOutputHint)
{
    // Changing the output capacity must not select a different padding layout.
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 1, 0, 0, 1}, "edge", {1, 2, 3, -1, -1}, KERNEL_STATUS_OK,
                 false);
}
TEST(PadV3Test, PreserveUnusedOutput)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {1, 2, 3, -1, -1});
}
TEST(PadV3Test, LegacySplitPadding)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {1, 1, 0, 0, 0, 0}, "edge", {1, 1, 2, 3, 3}, KERNEL_STATUS_OK, false);
}
TEST(PadV3Test, ConstantFirstElement)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 1, 1}, "constant", {7, 1, 2, 3, 7}, KERNEL_STATUS_OK,
                 true, DT_INT64, DT_UNDEFINED, {}, true, "paddings_contiguous", 2);
}
TEST(PadV3Test, SmallOutput)
{
    Check<float>(DT_FLOAT, {1, 1, 3}, {1, 2, 3}, {0, 0, 0, 0, 0, 0}, "edge", {0, 0}, INVALID);
}
TEST(PadV3Test, SplitSpatialAxesInt32)
{
    // The original kernel reverses the pairs after interleaving the spatial pads.
    Check<double, int32_t>(DT_DOUBLE, {1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, 1, 0, 0, 0, 2}, "edge",
                           {1, 2, 3, 4, 1, 2, 3, 4}, KERNEL_STATUS_OK, false, DT_INT32, DT_UNDEFINED, {1, 1, 2, 4});
    Check<double, int32_t>(DT_DOUBLE, {1, 1, 1, 1, 4}, {1, 2, 3, 4}, {0, 0, 0, 0, 1, 0, 0, 0, 0, 2}, "reflect",
                           {1, 2, 3, 4}, KERNEL_STATUS_OK, false, DT_INT32);
}
TEST(PadV3Test, SplitHeightAndWidth)
{
    Check<float>(DT_FLOAT, {1, 1, 2, 2}, {1, 2, 3, 4}, {0, 1, 1, 0, 0, 0, 0, 0}, "edge", {1, 2, 2, 1, 2, 2, 3, 4, 4},
                 KERNEL_STATUS_OK, false, DT_INT64, DT_UNDEFINED, {1, 1, 3, 3});
}
} // namespace
