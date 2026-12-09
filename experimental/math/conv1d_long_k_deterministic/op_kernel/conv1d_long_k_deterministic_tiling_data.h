/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Tiling data structure for Conv1dLongKDeterministic (tap-split Cube GEMM).
 *
 *   acc[T, C_out] = sum_tap xWindow @ w[tap]     (fp32 accumulator output)
 *
 * Shared byte-identical between host tiling and device kernel.
 */

#ifndef CONV1D_LONGK_DETERMINISTIC_TILING_DATA_H
#define CONV1D_LONGK_DETERMINISTIC_TILING_DATA_H

#include <cstdint>

#include "kernel_tiling/kernel_tiling.h"

struct Conv1dLongKDeterministicTilingData {
    AscendC::tiling::TCubeTiling cubeTiling;

    int32_t tokens;      // T
    int32_t inChannels;  // C_in  (== GEMM K per tap)
    int32_t outChannels; // C_out (== GEMM N)
    int32_t taps;        // k
    int32_t pad;         // symmetric zero padding
    int32_t blockDim;    // number of AIC cores used
    int32_t mTotalCnt;   // number of M (row) tiles
    int32_t nTotalCnt;   // number of N (channel) tiles
    int32_t mBaseTail;   // rows in the last M tile
    int32_t nBaseTail;   // cols in the last N tile
};

#endif // CONV1D_LONGK_DETERMINISTIC_TILING_DATA_H
