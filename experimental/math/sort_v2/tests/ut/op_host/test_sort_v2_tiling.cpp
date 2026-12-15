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
#include "../../../op_host/sort_v2_partition.h"

namespace {
void CheckPartition(uint32_t axis, uint32_t expectedSlices, uint32_t expectedCores)
{
    SortV2TilingData tiling{};
    tiling.dimH = 33;
    tiling.dimW = 7;
    tiling.axis = axis;
    optiling::PartitionSortV2Slices(tiling, 8);
    ASSERT_EQ(tiling.startBlockIdx, expectedCores);
    EXPECT_EQ(tiling.smallCoreNum + tiling.bigCoreNum, expectedCores);
    EXPECT_EQ(tiling.bigCoreNum, expectedSlices % expectedCores);
    uint32_t nextSlice = 0;
    for (uint32_t core = 0; core < expectedCores; ++core) {
        const bool big = core < tiling.bigCoreNum;
        const uint32_t start = big ? core * tiling.bigCoreDataNum :
                                     tiling.bigCoreNum * tiling.bigCoreDataNum +
                                         (core - tiling.bigCoreNum) * tiling.smallCoreDataNum;
        const uint32_t count = big ? tiling.bigCoreDataNum : tiling.smallCoreDataNum;
        EXPECT_EQ(start, nextSlice);
        EXPECT_EQ(count, expectedSlices / expectedCores + (core < expectedSlices % expectedCores));
        nextSlice += count;
    }
    EXPECT_EQ(nextSlice, expectedSlices);
}

TEST(SortV2Tiling, ColumnSlicesFewerThanCores) { CheckPartition(0, 7, 7); }

TEST(SortV2Tiling, RowSlicesWithRemainder) { CheckPartition(1, 33, 8); }
} // namespace
