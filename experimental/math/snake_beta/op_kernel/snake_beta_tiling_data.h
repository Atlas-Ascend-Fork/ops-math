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
 * Tiling data structure for SnakeBeta.
 *
 *   y[b, c, t] = x[b, c, t] + inv_beta[c] * sin(alpha[c] * x[b, c, t])^2
 *
 * The [B, C, T] input is contiguous with flat index b*C*T + c*T + t, so each
 * (b, c) channel is a contiguous run of T == rowLen elements and the
 * per-channel scalar indexes as c = row % C. We view the tensor as
 * totalRows = B*C rows of rowLen elements, split rows across AI cores.
 *
 * Shared byte-identical between host tiling and device kernel. Must NOT include
 * any AscendC device header.
 */

#ifndef SNAKE_BETA_TILING_DATA_H
#define SNAKE_BETA_TILING_DATA_H

#include <cstdint>

struct SnakeBetaTilingData {
    int32_t channels;    // C (per-channel alpha/inv_beta length)
    int32_t rowLen;      // T (elements per channel)
    int32_t totalRows;   // B*C (channel rows split across cores)
    int32_t blockDim;    // number of AIV cores
    int32_t tileElems;   // max elements per UB tile (fp32, 16-aligned)
    int32_t rowLenAlign; // small T: rowLen rounded up to 16 (32B per row); large T: 16 (unused)
    // 1: single-buffer whole-row copy path (one tile per core); 0: double-buffered pipelined path.
    // Decided on the host from the core/chunk counts so the kernel does not have to re-derive it.
    int32_t smallTPath;
    // Sin sharedTmpBuffer bytes for one tile, as returned by AscendC::GetSinMaxMinTmpSize.
    // Sin silently computes wrong results when the buffer is smaller than that maximum, so the
    // host sizes it and the kernel must use exactly this value for its scratch buffer.
    uint32_t tmpBufferSize;
    int64_t totalNum; // B*C*T flattened element count (may exceed INT32_MAX)
};

static_assert(sizeof(SnakeBetaTilingData) == 40,
              "SnakeBetaTilingData size changed: host/device tiling contract broken");

#endif // SNAKE_BETA_TILING_DATA_H
