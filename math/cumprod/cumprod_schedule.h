/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_MATH_CUMPROD_SCHEDULE_H_
#define OPS_MATH_CUMPROD_SCHEDULE_H_
#include <algorithm>
#include <cstdint>
namespace CumprodSchedule {
// Shared by tiling and ACLNN: low-precision output needs a sequential FP32
// implementation when this schedule would otherwise reassociate products.
inline bool UseSegments(int64_t outer, int64_t red, int64_t inner, int64_t cores)
{
    if (inner != 1 || red < 1024 || cores <= 0 || outer <= 0) {
        return false;
    }
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(64, (outer + cores - 1) / cores));
    const int64_t jobs = (outer + rows - 1) / rows;
    const int64_t segmentedRounds = (outer + cores - 1) / cores;
    const int64_t serialRounds = (jobs + cores - 1) / cores;
    const int64_t perLine = 2 * ((red + 63) / 64) * 8 + 2048;
    return 2 * segmentedRounds * perLine < serialRounds * red * 8;
}
} // namespace CumprodSchedule
#endif
