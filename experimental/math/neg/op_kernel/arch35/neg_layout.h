/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NEG_LAYOUT_ARCH35_H_
#define NEG_LAYOUT_ARCH35_H_

#include <cstdint>

namespace NsNeg {
constexpr uint32_t NEG_TILE_BYTES = 32768;
constexpr uint32_t NEG_VECTOR_BYTES = 256;
constexpr uint32_t NEG_UB_ALIGN_BYTES = 32;
constexpr uint32_t NEG_BUFFER_COUNT = 2;
constexpr uint32_t NEG_PAIR_STRIDE = 2;
constexpr uint32_t NEG_MAX_DIM = 8;
constexpr uint32_t NEG_ROW_RANK = 2;
constexpr uint32_t NEG_TRANSPOSE_RANK = 3;

inline bool IsValidRowWidth(int64_t width, int64_t bytes)
{
    return bytes > 0 && width > 0 && width <= NEG_TILE_BYTES / bytes && width * bytes % NEG_UB_ALIGN_BYTES == 0;
}

inline bool FitsStorage(int64_t storage, int64_t storageOffset, int64_t offset, int64_t span)
{
    if (storageOffset < 0 || offset < 0 || offset > INT64_MAX - storageOffset) {
        return false;
    }
    const int64_t base = storageOffset + offset;
    return base >= 0 && base < storage && span > 0 && span <= storage - base;
}
} // namespace NsNeg

#endif // NEG_LAYOUT_ARCH35_H_
