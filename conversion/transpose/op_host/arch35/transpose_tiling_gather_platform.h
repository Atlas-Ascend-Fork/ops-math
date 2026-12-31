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
 * \file transpose_tiling_gather_platform.h
 * \brief gather 平台参数、算法/启发式常量
 *
 * 平台参数由主类在 Init 阶段统一获取并通过 TransposePlatformInfo 传给策略；
 * 无法从平台接口获取的 UB subbank 拓扑使用具名常量。算法/启发式常量独立为 GatherHeuristics。
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_PLATFORM_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_PLATFORM_H

#include <algorithm>
#include <cstdint>
#include <limits>

#include "util/math_util.h"
#include "transpose_tiling_gather_constants.h"

namespace optiling {
namespace TransposeGather {

/// 最小工作量阈值与索引槽对齐常量见 transpose_tiling_gather_constants.h。
/// GATHER_MIN_GATHER_WORK_BYTES：低于该总字节量时 gather 的小/中 shape 固定开销高于 SIMT，交回下游小 shape 策略；
/// IsSupport() 直接引用该常量，不再作为 GatherHeuristics 字段下发。
/// GATHER_INDEX_SLOT_ALIGN_BYTES：每 phase 槽独立按 256B 对齐（覆盖 128B VREG 场景），
/// 避免多相位连续生成时首 VREG 错位，并使各相位槽写入互不重叠。

/**
 * @brief gather 平台参数（仅包含策略实际使用的平台值）
 *
 * 平台值由 TransposePlatformInfo 注入，UB subbank 拓扑使用常量默认值；
 * 策略侧直接信任平台注入值，不再重复校验平台字段合法性。
 */
struct GatherPlatformParams {
    int64_t vectorRegBytes = 0; ///< 向量寄存器宽度（字节；TransposePlatformInfo::vRegSize）
    int64_t ubSubbankPeriod = GATHER_UB_SUBBANK_PERIOD;            ///< UB subbank 周期（槽位数；平台常量）
    int64_t ubSubbankStrideBytes = GATHER_UB_SUBBANK_STRIDE_BYTES; ///< subbank stride（字节；平台常量/架构决定）
    int64_t coreNum = 0;                                           ///< AIV 核数（TransposePlatformInfo::coreNum）
    int64_t ubSize = 0;        ///< 每核 UB 字节数（TransposePlatformInfo::ubSize）
    int64_t cacheLineSize = 0; ///< cache line 字节数（TransposePlatformInfo::cacheLineSize）
    int64_t ubBlockSize = 0;   ///< UB/MTE block 字节数（TransposePlatformInfo::ubBlockSize）

    /// 计算 UB subbank 完整周期字节数（槽位数 × 槽跨步），乘法溢出时返回 int64 最大值。
    int64_t BankPeriod() const
    {
        const int64_t subbankPeriod = std::max<int64_t>(1, ubSubbankPeriod);
        const int64_t subbankStride = std::max<int64_t>(1, ubSubbankStrideBytes);
        int64_t period = 0;
        if (__builtin_mul_overflow(subbankPeriod, subbankStride, &period)) {
            return std::numeric_limits<int64_t>::max();
        }
        return period;
    }
    /// 返回索引元素字节数：由数据元素字节数钳制到 [2, 4]B（16bit/32bit 索引）。
    int64_t IndexBytes(int64_t eleLen) const
    {
        return std::clamp<int64_t>(eleLen, GATHER_INDEX_MIN_BYTES, GATHER_INDEX_MAX_BYTES);
    }
    /// 返回单个数据向量寄存器可容纳的元素数（含 8B 双寄存器翻倍与最小 2B Cast 宽度规则）。
    int64_t VregDataElems(int64_t eleLen) const
    {
        const int64_t castBytes = std::max<int64_t>(eleLen, GATHER_CAST_MIN_BYTES);
        const int64_t regNum = (eleLen == GATHER_REG_ELEM_BYTES_2) ? GATHER_REG_COUNT_2 : 1;
        const int64_t base = std::max<int64_t>(1, Ops::Base::FloorDiv(vectorRegBytes, castBytes));
        int64_t elems = 0;
        if (__builtin_mul_overflow(base, regNum, &elems)) {
            return std::numeric_limits<int64_t>::max();
        }
        return std::max<int64_t>(1, elems);
    }
    /// 返回单个索引向量寄存器可容纳的元素数（VREG 字节数 / 索引字节数）。
    int64_t VregIndexElems(int64_t idxBytes) const
    {
        return std::max<int64_t>(1, Ops::Base::FloorDiv(vectorRegBytes, std::max<int64_t>(1, idxBytes)));
    }
    /// 返回输出写回行对齐字节数：取 2×cache line 与 ubBlock 的较大值，乘法溢出时饱和。
    int64_t OutWriteLineBytes() const
    {
        const int64_t cacheLine = std::max<int64_t>(1, cacheLineSize);
        int64_t clampedCacheBytes = 0;
        if (__builtin_mul_overflow(GATHER_OUT_LINE_CACHE_MULT, cacheLine, &clampedCacheBytes)) {
            clampedCacheBytes = std::numeric_limits<int64_t>::max();
        }
        return std::max<int64_t>(clampedCacheBytes, std::max<int64_t>(1, ubBlockSize));
    }
    /// 返回输出写回行对齐对应的元素数（行字节数向上整除元素字节数，至少为 1）。
    int64_t OutLineElems(int64_t eleLen) const
    {
        const int64_t line = OutWriteLineBytes();
        const int64_t safeEleLen = std::max<int64_t>(1, eleLen);
        if (line <= 0) {
            return 1;
        }
        const int64_t elems = Ops::Base::CeilDiv(line, safeEleLen);
        return std::max<int64_t>(1, elems);
    }
};

/**
 * @brief gather 算法/启发式常量默认值（非平台输入；保留业务语义命名）
 */
struct GatherHeuristics {
    int64_t bankReplayLimit = GATHER_DEFAULT_BANK_REPLAY_LIMIT;   ///< bank 硬门禁 replay 上限
    int64_t byte1CapDivisor = GATHER_DEFAULT_BYTE1_CAP_DIVISOR;   ///< 1B cap 预算除数
    int64_t rowPadMaxSteps = GATHER_DEFAULT_ROW_PAD_MAX_STEPS;    ///< rowPad 搜索步数上限
    int64_t rowPadMaxRatio = GATHER_DEFAULT_ROW_PAD_MAX_RATIO;    ///< rowPad 膨胀比例上限
    int64_t maxShrinkSteps = GATHER_DEFAULT_MAX_SHRINK_STEPS;     ///< bank factor 缩小阶梯上限
    double minCoreUtilRatio = GATHER_DEFAULT_MIN_CORE_UTIL_RATIO; ///< 最低用核比例（主候选门禁）
    double waveTargetBlocksPerCore = GATHER_DEFAULT_WAVE_TARGET_BLOCKS_PER_CORE; ///< 每核目标块数（波次/并行度均衡）
    double waveShortfallWeight = GATHER_DEFAULT_WAVE_SHORTFALL_WEIGHT; ///< 每核块数不足惩罚权重
    double waveMinBurstCore = GATHER_DEFAULT_WAVE_MIN_BURST_CORE; ///< 启用波次惩罚的最小每核 VF burst 工作量
    int64_t waveMinTileBytes = GATHER_DEFAULT_WAVE_MIN_TILE_BYTES; ///< 波次候选最小 tile 字节（避免过切分）
};

} // namespace TransposeGather
} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_PLATFORM_H
