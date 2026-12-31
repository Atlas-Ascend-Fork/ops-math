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
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_host/arch35/reduce_any_fast_plan.h"

namespace {
bool InitPlan(NsReduceAny::FastPlan& plan, const std::vector<int64_t>& shape, const std::vector<int64_t>& strides,
              const std::vector<int64_t>& axes, uint32_t bytes, uint32_t cores)
{
    return plan.Init(
        shape.size(), axes, axes.size(), [&](int64_t i) { return shape[i]; }, [&](int64_t i) { return strides[i]; },
        bytes, cores);
}

TEST(ReduceAnyFastTiling, CollapsesAdjacentAxesInEitherOrder)
{
    NsReduceAny::FastPlan plan;
    ASSERT_TRUE(InitPlan(plan, {2, 3, 5, 129}, {1935, 645, 129, 1}, {-2, 1}, 2, 4));
    EXPECT_EQ(plan.outer, 2U);
    EXPECT_EQ(plan.reduced, 15U);
    EXPECT_EQ(plan.inner, 129U);
    EXPECT_EQ(plan.tile, 128U);
    EXPECT_EQ(plan.blocks, 4U);
}

TEST(ReduceAnyFastTiling, GroupsPackedBoolRowsWithinCoreBudget)
{
    NsReduceAny::FastPlan plan;
    ASSERT_TRUE(InitPlan(plan, {1025, 17}, {17, 1}, {-1}, 1, 8));
    EXPECT_EQ(plan.tile, 160U);
    EXPECT_EQ(plan.blocks, 7U);
}

TEST(ReduceAnyFastTiling, SelectsOneWordOnlyForSingleOutputWithinFourBytes)
{
    for (uint32_t bytes : {1U, 2U, 4U}) {
        for (int64_t length : {1, 2, 3, 4, 5}) {
            NsReduceAny::FastPlan plan;
            ASSERT_TRUE(InitPlan(plan, {length}, {1}, {0}, bytes, 1));
            EXPECT_EQ(plan.IsWord(bytes), length * bytes <= 4);
        }
        NsReduceAny::FastPlan multiple;
        ASSERT_TRUE(InitPlan(multiple, {2, 1}, {1, 1}, {1}, bytes, 1));
        EXPECT_FALSE(multiple.IsWord(bytes));
    }
}

TEST(ReduceAnyFastTiling, WordMaskIgnoresOnlyFloatingPointSigns)
{
    constexpr uint32_t fp32NegativeZero = 0x80000000U;
    constexpr uint32_t bf16NegativeZeros = 0x80008000U;
    EXPECT_EQ(fp32NegativeZero & NsReduceAny::MAGNITUDE_MASK<4>, 0U);
    EXPECT_EQ(bf16NegativeZeros & NsReduceAny::MAGNITUDE_MASK<2>, 0U);
    EXPECT_NE((fp32NegativeZero | 1U) & NsReduceAny::MAGNITUDE_MASK<4>, 0U);
    EXPECT_NE((bf16NegativeZeros | 0x10000U) & NsReduceAny::MAGNITUDE_MASK<2>, 0U);
    EXPECT_EQ(0x80808080U & NsReduceAny::MAGNITUDE_MASK<1>, 0x80808080U);
}

TEST(ReduceAnyFastTiling, NormalizesOnlyEmptyAxes)
{
    std::vector<int64_t> axes;
    NsReduceAny::NormalizeAxes(axes, 0);
    EXPECT_TRUE(axes.empty());
    NsReduceAny::NormalizeAxes(axes, 3);
    EXPECT_EQ(axes, (std::vector<int64_t>{0, 1, 2}));
    NsReduceAny::FastPlan plan;
    ASSERT_TRUE(InitPlan(plan, {2, 3, 4}, {12, 4, 1}, axes, 4, 1));
    EXPECT_EQ(plan.reduced, 24U);
    axes = {-1};
    NsReduceAny::NormalizeAxes(axes, 3);
    EXPECT_EQ(axes, (std::vector<int64_t>{-1}));
}

TEST(ReduceAnyFastTiling, EnforcesRowByteLimit)
{
    for (uint32_t bytes : {1U, 2U, 4U}) {
        const int64_t width = 65536 / bytes;
        NsReduceAny::FastPlan full;
        ASSERT_TRUE(InitPlan(full, {width}, {1}, {0}, bytes, 1));
        EXPECT_EQ(full.tile, 1U);
        EXPECT_EQ(full.blocks, 1U);
        NsReduceAny::FastPlan oversized;
        EXPECT_FALSE(InitPlan(oversized, {width + 1}, {1}, {0}, bytes, 1));
    }
}

TEST(ReduceAnyFastTiling, DeduplicatesRepeatedAndNegativeAxes)
{
    NsReduceAny::FastPlan plan;
    ASSERT_TRUE(InitPlan(plan, {2, 3, 4}, {12, 4, 1}, {1, -2, 1}, 4, 8));
    EXPECT_EQ(plan.outer, 2U);
    EXPECT_EQ(plan.reduced, 3U);
    EXPECT_EQ(plan.inner, 4U);
}

TEST(ReduceAnyFastTiling, RejectsInvalidOrSeparatedAxesAndStridedViews)
{
    const std::vector<int64_t> shape = {2, 3, 4};
    const std::vector<int64_t> strides = {12, 4, 1};
    for (const auto& axes : std::vector<std::vector<int64_t>>{{}, {-4}, {3}, {INT64_MIN}, {0, 2}}) {
        NsReduceAny::FastPlan plan;
        EXPECT_FALSE(InitPlan(plan, shape, strides, axes, 4, 8));
    }
    NsReduceAny::FastPlan transposed;
    EXPECT_FALSE(InitPlan(transposed, shape, {12, 1, 3}, {1}, 4, 8));
}

TEST(ReduceAnyFastTiling, FallsBackWhenInnerTilesExceedResources)
{
    NsReduceAny::FastPlan tooFewCores;
    EXPECT_FALSE(InitPlan(tooFewCores, {2, 3, 65}, {195, 65, 1}, {1}, 4, 3));
    NsReduceAny::FastPlan tooManyRows;
    EXPECT_FALSE(InitPlan(tooManyRows, {257, 64}, {64, 1}, {0}, 4, 1));
    NsReduceAny::FastPlan overflow;
    EXPECT_FALSE(InitPlan(overflow, {65536, 32768}, {32768, 1}, {1}, 1, 64));
}
} // namespace
