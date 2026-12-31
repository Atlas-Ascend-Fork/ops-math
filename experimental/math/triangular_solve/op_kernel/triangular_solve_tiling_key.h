/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRIANGULAR_SOLVE_TILING_KEY_H
#define TRIANGULAR_SOLVE_TILING_KEY_H

#include <cstdint>
#include "ascendc/host_api/tiling/template_argument.h"

namespace NsTriangularSolve {
constexpr int KEY_RESIDENT = 1;
constexpr int KEY_STREAM = 2;
constexpr int KEY_PANEL = 3;
constexpr int KEY_DENSE = 4;
constexpr int KEY_SINGLE_WAVE = 5;
constexpr int KEY_GENERAL_PANEL = 6;
constexpr int KEY_PAIR16 = 7;
constexpr int KEY_SQUARE32 = 8;
constexpr int KEY_HALF_PANEL = 9;
constexpr int KEY_SQUARE64 = 10;
constexpr int KEY_DOUBLE_PANEL = 11;
constexpr int KEY_SQUARE128 = 12;
constexpr int KEY_LOWER_PAIR = 13;
constexpr int KEY_UNIT_PAIR = 14;
constexpr int KEY_UNIT_SQUARE32 = 15;
constexpr int KEY_LOWER_HALF = 16;
constexpr int KEY_UPPER_HALF = 17;
constexpr int KEY_LOWER_FULL_WAVE = 18;
constexpr int KEY_UNIT_SQUARE64 = 19;
constexpr int32_t VECTOR_LANES = 64;
constexpr int32_t PANEL_WIDTH = 128;
constexpr int32_t FLAG_UPPER = 1 << 0;
constexpr int32_t FLAG_TRANSPOSE = 1 << 1;
constexpr int32_t FLAG_UNITRIANGULAR = 1 << 2;
constexpr int32_t FLAG_COPY = 1 << 3;
constexpr int32_t FLAG_SHARED_A = 1 << 4;
constexpr int32_t FLAG_SHARED_B = 1 << 5;
constexpr int32_t EXPAND_A = 6;
constexpr int32_t EXPAND_B = 12;
constexpr int32_t FLAG_PAIRED = 1 << 18;

constexpr int32_t PAIR_ORDER = 16;
constexpr int32_t HALF_ORDER = 32;
constexpr int32_t FULL_ORDER = 64;
constexpr int32_t MAX_DENSE_ORDER = 128;
constexpr int32_t MAX_PANEL_ORDER = 512;
constexpr int32_t PAIR_SIZE = 2;
} // namespace NsTriangularSolve

ASCENDC_TPL_ARGS_DECL(TriangularSolve, ASCENDC_TPL_UINT_DECL(Mode, 8, ASCENDC_TPL_UI_RANGE, 1, 1, 19));
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(Mode, ASCENDC_TPL_UI_RANGE, 1, 1, 19)));

#endif
