/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRIANGULAR_SOLVE_TILING_DATA_H
#define TRIANGULAR_SOLVE_TILING_DATA_H

#include <cstdint>

namespace NsTriangularSolve {
constexpr int32_t MAX_BATCH_DIMS = 6;

struct TriangularSolveTilingData {
    int64_t batches;
    int64_t order;
    int64_t width;
    int64_t tasks;
    uint64_t l2Size;
    int64_t batchDims[MAX_BATCH_DIMS];
    int32_t flags;
};

// Dense jobs do not need the broadcast axes or cache budget.
struct TriangularSolveDenseData {
    int64_t tasks;
    int32_t order;
    int32_t width;
    int32_t flags;
};
} // namespace NsTriangularSolve
#endif
