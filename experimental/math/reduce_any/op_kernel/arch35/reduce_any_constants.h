/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REDUCE_ANY_CONSTANTS_H
#define REDUCE_ANY_CONSTANTS_H

#include <cstdint>

namespace NsReduceAny {
// The host planner and the fixed-width kernel must agree on the UB layout and tile sizes.
constexpr uint32_t INPUT_BYTES = 64U * 1024U;
constexpr uint32_t ALIGN_BYTES = 32;
constexpr uint32_t ROW_GROUP = 32;
constexpr uint32_t PACKED_WIDTH_LIMIT = 256;
constexpr uint32_t SHORT_ROW_BYTES = 16;
constexpr uint32_t MAX_ALIGNED_BYTES = 2048;
constexpr uint32_t MEDIUM_ROW_BYTES = 512;
constexpr uint32_t SHORT_TILE_ROWS = 256;
constexpr uint32_t MEDIUM_TILE_ROWS = 64;
constexpr uint32_t WIDE_TILE_ROWS = 32;

// One word holds four boolean bytes, two BF16 values or one FP32 value.
template <uint32_t Bytes>
static constexpr uint32_t MAGNITUDE_MASK = Bytes == 1 ? 0xffffffffU : (Bytes == 2 ? 0x7fff7fffU : 0x7fffffffU);
} // namespace NsReduceAny

#endif
