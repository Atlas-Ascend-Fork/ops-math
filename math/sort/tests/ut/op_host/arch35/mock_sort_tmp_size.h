/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_MATH_TESTS_UT_MOCK_SORT_TMP_SIZE_H
#define OPS_MATH_TESTS_UT_MOCK_SORT_TMP_SIZE_H

#include "tiling/tiling_api.h"

namespace AscendC {
inline void MockSortTmpSize(const ge::Shape&, ge::DataType, ge::DataType, bool, const SortConfig&, uint32_t& maxValue,
                            uint32_t& minValue)
{
    // 64 KiB exceeds the one-core scratch budget at 192 KiB UB but fits at 384 KiB for 8192 int64 keys.
    maxValue = 64U * 1024U;
    minValue = maxValue;
}
} // namespace AscendC

#define GetSortMaxMinTmpSize MockSortTmpSize
#endif
