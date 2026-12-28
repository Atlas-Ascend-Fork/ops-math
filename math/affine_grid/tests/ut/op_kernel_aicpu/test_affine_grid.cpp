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
#include <vector>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "../../../op_kernel_aicpu/affine_grid_aicpu.h"

using namespace aicpu;
using std::string;

namespace {
template <typename T>
void Check(DataType dtype, const std::vector<int64_t>& shape = {1, 1, 2, 2})
{
    T theta[] = {T(1), T(0), T(0), T(0), T(1), T(0)};
    T y[4] = {};
    int32_t size[] = {1, 1, 1, 2};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "AffineGrid", "AffineGrid");
    builder.Input({"theta", dtype, {1, 2, 3}, theta})
        .Input({"output_size", DT_INT32, {4}, size})
        .Output({"y", dtype, shape, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    EXPECT_EQ(y[0], T(-0.5F));
    EXPECT_EQ(y[1], T(0));
    EXPECT_EQ(y[2], T(0.5F));
    EXPECT_EQ(y[3], T(0));
}

void CheckVolume(const std::vector<int64_t>& shape)
{
    float theta[] = {1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3};
    float y[6] = {};
    int32_t size[] = {1, 1, 2, 1, 1};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "AffineGrid", "AffineGrid");
    builder.Input({"theta", DT_FLOAT, {1, 3, 4}, theta})
        .Input({"output_size", DT_INT32, {5}, size})
        .Output({"y", DT_FLOAT, shape, y})
        .Attr("align_corners", true);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    const float expected[] = {1, 2, 2, 1, 2, 4};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(y[i], expected[i]);
    }
}

TEST(AffineGridAicpu, VolumeAlignCorners) { CheckVolume({1, 2, 1, 1, 3}); }

TEST(AffineGridAicpu, FlattenedAclnnGrid) { Check<float>(DT_FLOAT, {1, 2, 2}); }

TEST(AffineGridAicpu, FlattenedAclnnVolume) { CheckVolume({1, 2, 3}); }

TEST(AffineGridAicpu, MismatchedFlattenedGrid)
{
    float theta[6] = {};
    float y[4] = {};
    int32_t size[] = {1, 1, 2, 2};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "AffineGrid", "AffineGrid");
    builder.Input({"theta", DT_FLOAT, {1, 2, 3}, theta})
        .Input({"output_size", DT_INT32, {4}, size})
        .Output({"y", DT_FLOAT, {1, 2, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    const auto error = affine_grid::ValidateInputs(ctx);
    EXPECT_NE(error.find("4 points per batch"), string::npos);
    EXPECT_NE(error.find("got 2"), string::npos);
}

TEST(AffineGridAicpu, BadBatch)
{
    float theta[6] = {};
    float y[4] = {};
    int32_t size[] = {2, 1, 1, 2};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "AffineGrid", "AffineGrid");
    builder.Input({"theta", DT_FLOAT, {1, 2, 3}, theta})
        .Input({"output_size", DT_INT32, {4}, size})
        .Output({"y", DT_FLOAT, {1, 1, 2, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    const auto error = affine_grid::ValidateInputs(ctx);
    EXPECT_NE(error.find("theta shape [2, 2, 3]"), string::npos);
    EXPECT_NE(error.find("got [1, 2, 3]"), string::npos);
}

TEST(AffineGridAicpu, InvalidSizeRank)
{
    float theta[6] = {};
    float y[4] = {};
    int32_t size[] = {1, 1, 1, 2};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "AffineGrid", "AffineGrid");
    builder.Input({"theta", DT_FLOAT, {1, 2, 3}, theta})
        .Input({"output_size", DT_INT32, {2, 2}, size})
        .Output({"y", DT_FLOAT, {1, 1, 2, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
    const auto error = affine_grid::ValidateInputs(ctx);
    EXPECT_NE(error.find("output_size"), string::npos);
    EXPECT_NE(error.find("rank-1 INT32"), string::npos);
    EXPECT_NE(error.find("rank=2, elements=4"), string::npos);
}

TEST(AffineGridAicpu, FLOAT) { Check<float>(DT_FLOAT); }

TEST(AffineGridAicpu, FLOAT16) { Check<Eigen::half>(DT_FLOAT16); }

TEST(AffineGridAicpu, BF16) { Check<Eigen::bfloat16>(DT_BFLOAT16); }

TEST(AffineGridAicpu, UnsupportedInput)
{
    double theta[6] = {};
    double y[2] = {};
    int32_t size[] = {1, 1, 1, 1};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "AffineGrid", "AffineGrid");
    builder.Input({"theta", DT_DOUBLE, {1, 2, 3}, theta})
        .Input({"output_size", DT_INT32, {4}, size})
        .Output({"y", DT_DOUBLE, {1, 1, 1, 2}, y});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
