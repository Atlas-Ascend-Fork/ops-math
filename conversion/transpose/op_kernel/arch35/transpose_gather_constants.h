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
 * \file transpose_gather_constants.h
 * \brief gather Kernel 侧语义常量（相位/维度/轴序/循环层/缓冲槽位/LoopMode 阈值）
 */

#ifndef KERNEL_TRANSPOSE_GATHER_CONSTANTS_H_
#define KERNEL_TRANSPOSE_GATHER_CONSTANTS_H_

#include <cstdint>

namespace Transpose {
namespace NsTransposeGather {

// UB 内最大轴数（与 TilingData TP_GATHER_UB_MAX_DIM_NUM 一致）。
static constexpr int8_t GATHER_MAX_UB_AXIS_NUM = 6;

// 元素字节宽度。
static constexpr uint32_t GATHER_ELEM_BYTES_1 = 1;

// 维度数量与轴下标序列（copy 轴展开 / UB 轴布局 / 输出切轴位置）。
static constexpr int8_t GATHER_DIM_COUNT_1 = 1;
static constexpr int8_t GATHER_DIM_COUNT_2 = 2;
static constexpr int8_t GATHER_DIM_COUNT_3 = 3;
static constexpr int8_t GATHER_AXIS_INDEX_0 = 0;
static constexpr int8_t GATHER_AXIS_INDEX_1 = 1;
static constexpr int8_t GATHER_AXIS_INDEX_2 = 2;

// 尾块相位：bit0 = inTail，bit1 = outTail；phase 下标 = 这两个 bit 的组合。
static constexpr int8_t GATHER_PHASE_MAIN = 0;
static constexpr int8_t GATHER_PHASE_IN_TAIL = 1;
static constexpr int8_t GATHER_PHASE_OUT_TAIL = 2;
static constexpr int8_t GATHER_PHASE_BOTH_TAIL = 3;
static constexpr int8_t GATHER_PHASE_COUNT = 4;
static constexpr uint8_t GATHER_PHASE_BIT_IN_TAIL = 1;
static constexpr uint8_t GATHER_PHASE_BIT_OUT_TAIL = 2;

// GetIndexDimParams 的“从末轴往前数”偏移（1=末轴，2=倒数第二轴…）。
static constexpr int8_t GATHER_INDEX_DIM_OFFSET_1 = 1;
static constexpr int8_t GATHER_INDEX_DIM_OFFSET_2 = 2;
static constexpr int8_t GATHER_INDEX_DIM_OFFSET_3 = 3;
static constexpr int8_t GATHER_INDEX_DIM_OFFSET_4 = 4;

// GatherDataVF 模板循环层：0=单 burst，1=axis0，2=axis1+axis0，3=axis2+axis1+axis0。
static constexpr int32_t GATHER_LOOP_LEVEL_0 = 0;
static constexpr int32_t GATHER_LOOP_LEVEL_1 = 1;
static constexpr int32_t GATHER_LOOP_LEVEL_2 = 2;
static constexpr int32_t GATHER_LOOP_LEVEL_3 = 3;

// UB 缓冲槽位：xIn/xOut 各 2 槽（奇偶 parity），索引区紧随 4 个数据槽之后。
static constexpr uint32_t GATHER_BUFFER_COUNT = 2;
static constexpr uint32_t GATHER_OUTPUT_BUFFER_BASE = 2;
static constexpr uint32_t GATHER_INDEX_BUFFER_BASE = 4;
static constexpr uint32_t GATHER_OUTPUT_MUTEX_BASE = 2;

// Invalid cut 哨兵统一为 -1；LoopMode 仅当 loop1Size/loop2Size 大于 1 时启用（字面量 1）。
static constexpr int8_t GATHER_INVALID_CUT_POS = -1;

} // namespace NsTransposeGather
} // namespace Transpose

#endif // KERNEL_TRANSPOSE_GATHER_CONSTANTS_H_
