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
#include "tiling_case_executor.h"
#include "../../../op_kernel/logical_or_tiling_data.h"

namespace {
bool RunLogicalOrTiling(std::initializer_list<int64_t> x1, std::initializer_list<int64_t> x2,
                        std::initializer_list<int64_t> out, TilingInfo& info)
{
    struct LogicalOrCompileInfo {
    } compileInfo;
    gert::TilingContextPara para("LogicalOr",
                                 {{{x1, x1}, ge::DT_BOOL, ge::FORMAT_ND}, {{x2, x2}, ge::DT_BOOL, ge::FORMAT_ND}},
                                 {{{out, out}, ge::DT_BOOL, ge::FORMAT_ND}}, &compileInfo);
    return ExecuteTiling(para, info);
}

TEST(LogicalOrTiling, broadcast_rows_and_columns)
{
    TilingInfo info;
    ASSERT_TRUE(RunLogicalOrTiling({2, 1}, {1, 3}, {2, 3}, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(LogicalOrTilingData));
    const auto* data = reinterpret_cast<const LogicalOrTilingData*>(info.tilingData.get());
    EXPECT_EQ(info.tilingKey, 1);
    EXPECT_EQ(data->totalLength, 6U);
    ASSERT_EQ(data->rank, 2U);
    EXPECT_EQ(data->shape[0], 3U);
    EXPECT_EQ(data->x1Stride[0], 0U);
    EXPECT_EQ(data->x1Stride[1], 1U);
    EXPECT_EQ(data->x2Stride[0], 1U);
    EXPECT_EQ(data->x2Stride[1], 0U);
}

TEST(LogicalOrTiling, scalar_and_vector)
{
    TilingInfo info;
    ASSERT_TRUE(RunLogicalOrTiling({37}, {}, {37}, info));
    ASSERT_EQ(info.tilingDataSize, sizeof(LogicalOrTilingData));
    const auto* data = reinterpret_cast<const LogicalOrTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->totalLength, 37U);
    EXPECT_EQ(data->x1Stride[0], 1U);
    EXPECT_EQ(data->x2Stride[0], 0U);
}

TEST(LogicalOrTiling, contiguous_and_empty)
{
    TilingInfo info;
    ASSERT_TRUE(RunLogicalOrTiling({3, 4}, {3, 4}, {3, 4}, info));
    EXPECT_EQ(info.tilingKey, 0);
    TilingInfo empty;
    ASSERT_TRUE(RunLogicalOrTiling({0, 1}, {3}, {0, 3}, empty));
    ASSERT_EQ(empty.tilingDataSize, sizeof(LogicalOrTilingData));
    EXPECT_EQ(reinterpret_cast<const LogicalOrTilingData*>(empty.tilingData.get())->totalLength, 0U);
}

TEST(LogicalOrTiling, reject_incorrect_output_shape)
{
    TilingInfo info;
    EXPECT_FALSE(RunLogicalOrTiling({2, 1}, {1, 3}, {2, 1}, info));
    EXPECT_FALSE(RunLogicalOrTiling({2}, {3}, {3}, info));
    EXPECT_FALSE(RunLogicalOrTiling({2}, {1, 2}, {2}, info));
}
} // namespace
