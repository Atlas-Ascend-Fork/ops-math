/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file transpose_tiling_gather_constants.h
 * \brief gather Host 侧语义常量（相位/维度/轴序/循环层/槽位/代价权重/搜索上限）
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_CONSTANTS_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_CONSTANTS_H

#include <cstdint>

namespace optiling {
namespace TransposeGather {

// 尾块相位：bit0 = 输入尾块，bit1 = 输出尾块；低两位直接作为 phase 下标。
static constexpr int64_t GATHER_PHASE_MAIN = 0;
static constexpr int64_t GATHER_PHASE_IN_TAIL = 1;
static constexpr int64_t GATHER_PHASE_OUT_TAIL = 2;
static constexpr int64_t GATHER_PHASE_BOTH_TAIL = 3;
static constexpr int64_t GATHER_PHASE_COUNT = 4;
static constexpr int64_t GATHER_PHASE_BIT_IN_TAIL = 1;
static constexpr int64_t GATHER_PHASE_BIT_OUT_TAIL = 2;

// 维度数量与轴下标序列（切轴/循环层/UB 轴展开）。
static constexpr int64_t GATHER_DIM_COUNT_1 = 1;
static constexpr int64_t GATHER_DIM_COUNT_2 = 2;
static constexpr int64_t GATHER_DIM_COUNT_3 = 3;
static constexpr int64_t GATHER_AXIS_INDEX_0 = 0;
static constexpr int64_t GATHER_AXIS_INDEX_1 = 1;
static constexpr int64_t GATHER_AXIS_INDEX_2 = 2;
static constexpr int64_t GATHER_AXIS_INDEX_3 = 3;

// 数据类型字节宽度（1/2/4/8B）与 4bit 编码偏移。
static constexpr int64_t GATHER_ELEM_BYTES_1 = 1;
static constexpr int64_t GATHER_ELEM_BYTES_2 = 2;
static constexpr int64_t GATHER_ELEM_BYTES_4 = 4;
static constexpr int64_t GATHER_ELEM_BYTES_8 = 8;
static constexpr int64_t GATHER_B4_BIT_OFFSET = 4;

// Copy 循环层数 / 索引维数 / UB 轴上限 / rowPad 轴数上限。
static constexpr int64_t GATHER_MAX_COPY_LOOP_LEVELS = 3;
static constexpr int64_t GATHER_MAX_GATHER_INDEX_DIMS = 4;
static constexpr int64_t GATHER_MAX_ROW_PAD_AXIS_COUNT = 4;

// 非法/未设置哨兵。
static constexpr int64_t GATHER_INVALID_CUT_POS = -1;
static constexpr int64_t GATHER_INVALID_AXIS = -1;
static constexpr int64_t GATHER_UNSET_UB_PERM = 0xF;

// UB 槽位与对齐。
static constexpr int64_t GATHER_UB_SUBBANK_PERIOD = 64;
static constexpr int64_t GATHER_UB_SUBBANK_STRIDE_BYTES = 8;
static constexpr int64_t GATHER_UB_SUBBANK_STRIDE_ARCH92_BYTES = 16;
static constexpr int64_t GATHER_DATA_SLOT_COUNT = 4;
static constexpr int64_t GATHER_INDEX_SLOT_ALIGN_BYTES = 256;
static constexpr int64_t GATHER_INDEX_RESERVE_GROUP_COUNT = 8;
static constexpr uint64_t GATHER_INDEX_RESERVE_ALIGN_BYTES = 256;

// 索引/Cast 宽度规则（host 侧 DiscreteAccessInfo 与 kernel traits 同口径）。
static constexpr uint32_t GATHER_INDEX_MIN_BYTES = 2;
static constexpr uint32_t GATHER_INDEX_MAX_BYTES = 4;
static constexpr uint32_t GATHER_CAST_MIN_BYTES = 2;
static constexpr uint32_t GATHER_REG_ELEM_BYTES_2 = 8;
static constexpr uint32_t GATHER_REG_COUNT_2 = 2;

// 输入维度下限与派生比例。
static constexpr int64_t GATHER_MIN_INPUT_DIM = 2;
static constexpr int64_t GATHER_OUT_LINE_CACHE_MULT = 2;
static constexpr int64_t GATHER_HALF_BANK_DIVISOR = 2;
static constexpr int64_t GATHER_PARITY_MODULUS = 2;

// gather 小 shape 工作量阈值（字节）。
static constexpr int64_t GATHER_MIN_GATHER_WORK_BYTES = 1000000;

// 启发式默认值。
static constexpr int64_t GATHER_DEFAULT_BANK_REPLAY_LIMIT = 4;
static constexpr int64_t GATHER_DEFAULT_BYTE1_CAP_DIVISOR = 6;
static constexpr int64_t GATHER_DEFAULT_ROW_PAD_MAX_STEPS = 16;
static constexpr int64_t GATHER_DEFAULT_ROW_PAD_MAX_RATIO = 4;
static constexpr int64_t GATHER_DEFAULT_MAX_SHRINK_STEPS = 12;
static constexpr double GATHER_DEFAULT_MIN_CORE_UTIL_RATIO = 0.5;
static constexpr double GATHER_DEFAULT_WAVE_TARGET_BLOCKS_PER_CORE = 4.0;
static constexpr double GATHER_DEFAULT_WAVE_SHORTFALL_WEIGHT = 0.4;
static constexpr double GATHER_DEFAULT_WAVE_MIN_BURST_CORE = 200.0;
static constexpr int64_t GATHER_DEFAULT_WAVE_MIN_TILE_BYTES = 8192;

// 确定性排序代价权重与量化参数。
static constexpr double GATHER_LANE_UTIL_TOLERANCE = 0.12;
static constexpr int64_t GATHER_TILE_BYTES_TOLERANCE_SCALE = 10;
static constexpr double GATHER_RANK_IN_SEG_WEIGHT = 0.4;
static constexpr double GATHER_RANK_OUT_SEG_WEIGHT = 0.576;
static constexpr double GATHER_RANK_BLOCK_WEIGHT = 7.0;
static constexpr double GATHER_RANK_TAIL_WEIGHT = 60.0;
static constexpr double GATHER_RANK_PHASE_WEIGHT = 3.0;
static constexpr double GATHER_RANK_SEG_BALANCE_WEIGHT = 0.2;
static constexpr int64_t GATHER_RANK_TILE_SOFT_CAP_DIVISOR = 5;
static constexpr double GATHER_RANK_TILE_SOFT_CAP_WEIGHT = 140.0;
static constexpr double GATHER_RANK_BANK_REPLAY_WEIGHT = 280.0;
static constexpr int64_t GATHER_RANK_BANK_REPLAY_MIN_IDEAL_HITS = 2;
static constexpr int64_t GATHER_RANK_BANK_REPLAY_THRESHOLD_MULT = 3;
static constexpr double GATHER_RANK_UNDER_UTIL_WEIGHT = 2.0;
static constexpr double GATHER_RANK_UNDER_UTIL_BASE = 0.9;
static constexpr double GATHER_RANK_IN_SHORT_BURST_PENALTY = 0.5;
static constexpr double GATHER_RANK_SCORE_SCALE = 1000.0;
static constexpr double GATHER_RANK_TILE_OVER_CAP_DIVISOR = 1000.0;
static constexpr double GATHER_LEGACY_RANK_TAIL_WEIGHT = 30.0;

// 候选回退护栏：相对 legacy 基线的段数/块数膨胀门禁与极端 tile 收敛。
static constexpr double GATHER_GUARD_OUTSEG_RATIO = 1.30;
static constexpr double GATHER_GUARD_OUTSEG_TILE_RATIO = 0.65;
static constexpr int64_t GATHER_GUARD_OUTSEG_MIN_BLOCKS = 700;
static constexpr double GATHER_GUARD_BLOCK_INFLATE_RATIO = 1.08;
static constexpr double GATHER_GUARD_BLOCK_INSEG_RATIO = 0.85;
static constexpr double GATHER_GUARD_BLOCK_TILE_RATIO = 0.65;
static constexpr double GATHER_GUARD_BLOCK_SMALL_TILE_RATIO = 0.77;
static constexpr double GATHER_GUARD_BLOCK_SMALL_BLOCK_RATIO = 1.45;
static constexpr int64_t GATHER_GUARD_BLOCK_MIN_SEGMENTS = 5;
static constexpr double GATHER_GUARD_BLOCK_HARD_RATIO = 1.8;
static constexpr int64_t GATHER_GUARD_BLOCK_HARD_EXTRA_BLOCKS = 128;
static constexpr double GATHER_GUARD_BLOCK_FLOOR_RATIO = 0.97;
static constexpr double GATHER_GUARD_TILE_MAX_OVER_MIN_RATIO = 1.5;
static constexpr int64_t GATHER_GUARD_TILE_MIN_FILTER_CORE_MULT = 2;
static constexpr int64_t GATHER_GUARD_SMALL_BLOCK_CORE_MULT = 8;
static constexpr double GATHER_GUARD_BLOCK_SMALL_WORKLOAD_RATIO = 1.15;
// 稳定锚点修正：当 legacy 最佳候选仅做无收益 tile 收缩或尾块恶化时，以 pre-grid legacy 作为基线。
static constexpr double GATHER_GUARD_NO_GAIN_TILE_RATIO = 0.98;
static constexpr double GATHER_GUARD_NO_GAIN_BLOCK_RATIO = 0.95;
static constexpr double GATHER_GUARD_NO_GAIN_BLOCK_GROW_RATIO = 1.05;
static constexpr double GATHER_GUARD_NO_GAIN_RUN_RATIO = 0.90;
static constexpr double GATHER_GUARD_NO_GAIN_RUN_GROW_RATIO = 1.10;
static constexpr double GATHER_GUARD_NO_GAIN_SEG_RATIO = 0.90;
static constexpr double GATHER_GUARD_NO_GAIN_SEG_GROW_RATIO = 1.10;
static constexpr double GATHER_GUARD_TAIL_TOLERANCE = 0.02;
// 相位塌缩护栏：相位减少伴随 tile 收缩与块膨胀时，仅接受同时缩短访存段的候选。
static constexpr double GATHER_GUARD_PHASE_TILE_RATIO = 0.70;
static constexpr double GATHER_GUARD_PHASE_BLOCK_RATIO = 1.25;
static constexpr double GATHER_GUARD_PHASE_OUTSEG_RATIO = 1.20;
static constexpr double GATHER_GUARD_PHASE_INSEG_RATIO = 0.90;

// 16bit 索引最大覆盖元素数与 DataCopy 单次 blockCount 上限（uint16 blockCount）。
static constexpr int64_t GATHER_MAX_16BIT_INDEX = 65535;
static constexpr int64_t GATHER_MAX_16BIT_INDEX_ELEMS = 1UL << 16;
static constexpr int64_t GATHER_MAX_DATA_TENSOR_ELEMS_IDX_B2 = GATHER_MAX_16BIT_INDEX_ELEMS;
static constexpr int64_t GATHER_MAX_DATACOPY_BLOCK_COUNT = 65535;

// 搜索/收缩算法上限与采样参数。
static constexpr int64_t GATHER_BANK_SAMPLE_MAX_BURSTS = 8;
static constexpr int64_t GATHER_CORE_COUNT_GATE_MULTIPLIER = 2;
static constexpr uint64_t GATHER_ALT_BUDGET_DIVISOR = 8;
static constexpr int64_t GATHER_SHRINK_DATA_MAX_ITERS = 64;
static constexpr int64_t GATHER_SHRINK_GATE_MAX_ITERS = 4096;
static constexpr int64_t GATHER_GROW_DATA_MAX_ITERS = 64;
static constexpr int64_t GATHER_GROW_DIRECTION_ATTEMPTS = 2;
static constexpr int64_t GATHER_GROW_SCAN_BLOCK_MULT = 2;
static constexpr int64_t GATHER_GROW_SCAN_EXTRA_STEPS = 16;
static constexpr int64_t GATHER_REFINED_PAIR_LIMIT = 24;
static constexpr int64_t GATHER_DIVISOR_LEVEL_COUNT = 3;
static constexpr int64_t GATHER_DIVISOR_SCAN_STEPS_SHORT = 128;
static constexpr int64_t GATHER_REFINED_SQRT_MULT = 2;
static constexpr int64_t GATHER_WAVE_PAIR_LIMIT = 64;
static constexpr int64_t GATHER_GRID_PAIR_LIMIT = 260;
static constexpr int64_t GATHER_GRID_DIVISOR_SCAN_LIMIT = 1024;
static constexpr int64_t GATHER_FIXED_POINT_MAX_ITERS = 8;
static constexpr int64_t GATHER_BUDGET_SHRINK_NUMERATOR = 3;
static constexpr int64_t GATHER_BUDGET_SHRINK_DENOMINATOR = 4;

// 候选图搜索阶梯参数。
static constexpr int64_t GATHER_MAX_CORE_AXIS_CANDIDATES[] = {6, 5, 4, 3};
static constexpr uint64_t GATHER_DERIVE_BUDGET_DIVISORS[] = {1ULL, 2ULL, 4ULL, 8ULL};
static constexpr int64_t GATHER_SHRINK_NEAR_DELTAS[] = {1, 2, 3};
static constexpr int64_t GATHER_SHRINK_RATIO_NUMS[] = {7, 3, 1, 1, 1, 1, 1};
static constexpr int64_t GATHER_SHRINK_RATIO_DENS[] = {8, 4, 2, 3, 4, 6, 8};
static constexpr int64_t GATHER_SHRINK_COMBO_NUMS[] = {1, 3, 1, 1};
static constexpr int64_t GATHER_SHRINK_COMBO_DENS[] = {2, 4, 3, 4};
static constexpr int64_t GATHER_WAVE_RATIO_NUMS[] = {3, 2, 1, 1, 1};
static constexpr int64_t GATHER_WAVE_RATIO_DENS[] = {4, 3, 2, 3, 4};
static constexpr int64_t GATHER_WAVE_BLOCK_MULTIPLIERS[] = {1, 2, 4, 6, 8};
static constexpr double GATHER_CORE_BALANCE_SCALES[] = {0.75, 0.5, 0.33, 0.25};
static constexpr int64_t GATHER_OUT_GROWTH_MAX = 12;
static constexpr int64_t GATHER_OUT_GROWTH_MULTIPLIER = 2;
static constexpr int64_t GATHER_OUT_GROWTH_HALF_DIVISOR = 2;
static constexpr int64_t GATHER_OUT_SNAP_DIVISORS[] = {2, 3, 4};
static constexpr int64_t GATHER_DIVISOR_ENUM_LEVELS = 3;
static constexpr int64_t GATHER_OUT_DIVISOR_SCAN_STEPS = 256;
static constexpr int64_t GATHER_BINARY_SEARCH_MID_DIVISOR = 2;

// grid 候选锚点集合：围绕预算平方根、基线因子、目标切分数、约数及核心数倍率采样。
static constexpr int64_t GATHER_GRID_NEAR_BUDGET_MULT = 2;
static constexpr int64_t GATHER_GRID_ROOT_RATIO_NUMS[] = {3, 4, 2, 3, 1};
static constexpr int64_t GATHER_GRID_ROOT_RATIO_DENS[] = {4, 3, 3, 2, 2};
static constexpr int64_t GATHER_GRID_SMALL_CUTS[] = {2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32};
static constexpr int64_t GATHER_GRID_CORE_MULTS[] = {1, 2, 3, 4, 6, 8, 12, 16, 18, 24, 32};
static constexpr int64_t GATHER_GRID_BIG_CUTS[] = {40, 48, 56, 64, 96, 128, 192, 256, 384, 512};

// 排序分数饱和上限。
static constexpr double GATHER_SCORE_LIMIT = 9.0e18;

// 失败阶段码（按流程顺序递增，供日志/UT 定位）。
static constexpr uint8_t GATHER_STAGE_NONE = 0;
static constexpr uint8_t GATHER_STAGE_VIEW_LEVEL = 1;
static constexpr uint8_t GATHER_STAGE_MTE_GATE = 2;
static constexpr uint8_t GATHER_STAGE_INPUT_UB = 3;
static constexpr uint8_t GATHER_STAGE_OUTPUT_UB = 4;
static constexpr uint8_t GATHER_STAGE_BANK_CONFLICT = 5;
static constexpr uint8_t GATHER_STAGE_INDEX_BUF = 7;

} // namespace TransposeGather
} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_CONSTANTS_H
