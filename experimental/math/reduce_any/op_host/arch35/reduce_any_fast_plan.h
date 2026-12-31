/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REDUCE_ANY_FAST_PLAN_H
#define REDUCE_ANY_FAST_PLAN_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "../../op_kernel/arch35/reduce_any_constants.h"

namespace NsReduceAny {
// An empty list means reduce every dimension, including on the generic path.
template <typename Axes>
inline void NormalizeAxes(Axes& axes, std::size_t rank)
{
    if (axes.empty()) {
        axes.resize(rank);
        for (std::size_t i = 0; i < rank; ++i) {
            axes[i] = i;
        }
    }
}

// Share eligibility with aclnnAny so unsupported shapes retain the original cast.
struct FastPlan {
    static constexpr uint32_t MAX_TILE_ROWS = 128;
    static constexpr uint32_t TARGET_TILE_BYTES = 16U * 1024U;
    static constexpr uint32_t MAX_INNER_TILE_BYTES = 256;
    static constexpr uint32_t MAX_INNER_TILE_ELEMENTS = 128;
    static constexpr uint32_t MAX_RANK = 8;
    uint32_t outer = 1;
    uint32_t reduced = 1;
    uint32_t inner = 1;
    uint32_t tile = 1;
    uint32_t blocks = 1;

    bool IsWord(uint32_t bytes) const { return outer == 1 && inner == 1 && reduced * bytes <= sizeof(uint32_t); }

    template <typename Axes, typename Extent, typename Stride>
    bool Init(int64_t rank, const Axes& axes, std::size_t count, Extent extent, Stride stride, uint32_t bytes,
              uint32_t cores)
    {
        if (rank < 1 || rank > MAX_RANK || count == 0 || cores == 0 || bytes == 0) {
            return false;
        }
        bool reduce[MAX_RANK] = {};
        for (std::size_t j = 0; j < count; ++j) {
            int64_t axis = axes[j];
            if (axis < -rank || axis >= rank) {
                return false;
            }
            axis = axis < 0 ? axis + rank : axis;
            reduce[axis] = true;
        }
        int64_t contiguous = 1;
        bool inReduction = false;
        bool inOuter = false;
        for (int64_t i = rank - 1; i >= 0; --i) {
            int64_t size = extent(i);
            if (size <= 0 || size > INT32_MAX / contiguous || (size > 1 && stride(i) != contiguous)) {
                return false;
            }
            contiguous *= size;
            if (reduce[i]) {
                if (inOuter) {
                    return false;
                }
                inReduction = true;
                reduced *= size;
            } else if (inReduction) {
                inOuter = true;
                outer *= size;
            } else {
                inner *= size;
            }
        }
        if (inner == 1) {
            if (reduced > INPUT_BYTES / bytes) {
                return false;
            }
            uint32_t width = reduced * bytes;
            uint32_t pitch = (width + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
            // Group complete output blocks. Limit padded copies to 32 rows
            // per core to amortize launch cost without serializing short DMAs.
            uint32_t group = std::min(ROW_GROUP, INPUT_BYTES / pitch);
            bool packed = bytes == 1 && width <= PACKED_WIDTH_LIMIT;
            uint32_t target = width == pitch || packed ? std::min(MAX_TILE_ROWS, TARGET_TILE_BYTES / pitch) : group;
            target = std::max(target, (outer - 1) / cores + 1);
            tile = ((target - 1) / group + 1) * group;
            blocks = (outer - 1) / tile + 1;
            return tile <= INPUT_BYTES / pitch;
        }
        tile = std::min(MAX_INNER_TILE_BYTES / bytes, MAX_INNER_TILE_ELEMENTS);
        blocks = outer * ((inner - 1) / tile + 1);
        return blocks <= cores && reduced <= INPUT_BYTES / (tile * bytes);
    }
};
} // namespace NsReduceAny
#endif
