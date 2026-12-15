/**
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORT_V2_PARTITION_H
#define SORT_V2_PARTITION_H

#include <algorithm>
#include <cstdint>
#include "../op_kernel/sort_v2_tiling_data.h"

namespace optiling {
// Each core processes whole slices along the sort axis. The caller validates coreNum > 0.
inline void PartitionSortV2Slices(SortV2TilingData& tiling, uint32_t coreNum)
{
    const uint32_t sliceCount = std::max(1U, (tiling.axis == 0) ? tiling.dimW : tiling.dimH);
    const uint32_t workCoreNum = std::min(coreNum, sliceCount);
    const uint32_t bigCoreNum = sliceCount % workCoreNum;
    const uint32_t smallCoreNum = workCoreNum - bigCoreNum;
    const uint32_t smallCoreDataNum = sliceCount / workCoreNum;
    const uint32_t bigCoreDataNum = smallCoreDataNum + (bigCoreNum != 0);
    tiling.smallCoreDataNum = smallCoreDataNum;
    tiling.bigCoreDataNum = bigCoreDataNum;
    tiling.smallCoreNum = smallCoreNum;
    tiling.bigCoreNum = bigCoreNum;
    tiling.startBlockIdx = workCoreNum;
}
} // namespace optiling
#endif
