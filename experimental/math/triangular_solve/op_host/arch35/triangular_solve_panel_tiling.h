/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRIANGULAR_SOLVE_PANEL_TILING_H
#define TRIANGULAR_SOLVE_PANEL_TILING_H

#include <cstdint>

namespace optiling {
struct TriangularSolveCompileInfo {};

// The two-vector kernel shares a coefficient across both updates. Use it
// when there is a partner for each vector and enough independent work.
// For short queues avoid a nearly empty final wave of paired jobs.
inline bool UseDoublePanel(bool singlePanel, int64_t batches, int64_t panels, int64_t cores)
{
    constexpr int64_t minWaves = 7;
    constexpr int64_t pairSize = 2;
    if (panels % pairSize != 0 || batches <= cores / panels) {
        return false;
    }
    const int64_t waves = 1 + (batches * panels - 1) / cores;
    return singlePanel || waves % pairSize == 0 || waves >= minWaves;
}
} // namespace optiling
#endif
