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
 * \file transpose_tiling_gather_helpers.h
 * \brief gather Host 内部纯函数/小工具：阶段常量、UB/索引/bank 数学、候选对收集与排序器
 *
 * 仅包含无状态纯函数与具名小结构，供策略实现拆分为清晰职责；不持有策略状态。
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_HELPERS_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_HELPERS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <set>
#include <utility>
#include <vector>

#include "util/math_util.h"
#include "transpose_tiling_strategy_gather.h"

namespace optiling {
namespace TransposeGather {

// 常量统一定义在 transpose_tiling_gather_constants.h / transpose_tiling_strategy_gather.h。

inline uint32_t ClampFactorToUint32(int64_t factor)
{
    return static_cast<uint32_t>(std::clamp<int64_t>(factor, 1, static_cast<int64_t>(UINT32_MAX)));
}

/// 将轴长收敛到 [1, UINT32_MAX] 作为切分因子上界。
inline uint32_t ClampAxisSizeToFactorBound(uint64_t axisSize)
{
    return static_cast<uint32_t>(std::min<uint64_t>(std::max<uint64_t>(1, axisSize), UINT32_MAX));
}

/// 将浮点代价缩放结果四舍五入为 int64，并对 NaN/无穷/越界做饱和处理，避免排序分溢出。
inline int64_t SaturatingRoundScore(double scaledScore)
{
    if (std::isnan(scaledScore)) {
        return 0;
    }
    if (scaledScore >= GATHER_SCORE_LIMIT) {
        return std::numeric_limits<int64_t>::max();
    }
    if (scaledScore <= -GATHER_SCORE_LIMIT) {
        return std::numeric_limits<int64_t>::min();
    }
    if (!std::isfinite(scaledScore)) {
        return scaledScore > 0 ? std::numeric_limits<int64_t>::max() : std::numeric_limits<int64_t>::min();
    }
    return static_cast<int64_t>(std::llround(scaledScore));
}

/// 判断有符号整数是否可直接无损放入 uint32 范围 [0, UINT32_MAX]。
inline bool FitsUint32(int64_t value) { return value >= 0 && value <= static_cast<int64_t>(UINT32_MAX); }

/// 判断有符号整数是否为非零正整数且不超过 UINT32_MAX。
inline bool FitsPositiveUint32(int64_t value) { return value >= 1 && value <= static_cast<int64_t>(UINT32_MAX); }

/// 计算输入 shape 在 [beginAxis, endAxis) 连续轴区间上的元素乘积（用于 GM 行跨步）。
inline int64_t CalcShapeSize(const std::array<int64_t, Transpose::TP_MAX_AXIS_NUM>& shape, int64_t beginAxis,
                             int64_t endAxis)
{
    int64_t shapeSize = 1;
    for (int64_t axisIndex = beginAxis; axisIndex < endAxis; ++axisIndex) {
        shapeSize *= shape[axisIndex];
    }
    return shapeSize;
}

/// 计算输出视图中每个 UB 轴位置对应的输入 UB 线性偏移与输出坐标跨步：
///   - inOff[outputPos]：输入轴相邻元素在输入 UB 的偏移（考虑 rowPad 与切分轴前的对齐）；
///   - outStride[outputPos]：输出视图中该位置之后所有轴长度的乘积，用于从输出线性序号还原各轴坐标。
inline void CalcPhaseOffsets(const int64_t* inAx, const int64_t* outAx, const int8_t* ubPerm, int8_t ubCnt,
                             int8_t inUbInCutPos, int64_t rowPad, int64_t elemPerBlock, int64_t* inOff,
                             int64_t* outStride)
{
    const int8_t lastAxisPos = static_cast<int8_t>(ubCnt - 1);
    for (int8_t outputPos = 0; outputPos < ubCnt; ++outputPos) {
        const int8_t inputAxisPos = ubPerm[outputPos];
        int64_t axisOffset = 1;
        if (inputAxisPos + 1 >= inUbInCutPos) {
            for (int8_t innerPos = static_cast<int8_t>(inputAxisPos + 1); innerPos < ubCnt; ++innerPos) {
                axisOffset *= inAx[innerPos] + ((innerPos == lastAxisPos) ? rowPad : 0);
            }
        } else {
            for (int8_t innerPos = static_cast<int8_t>(inUbInCutPos - 1); innerPos < ubCnt; ++innerPos) {
                axisOffset *= inAx[innerPos] + ((innerPos == lastAxisPos) ? rowPad : 0);
            }
            axisOffset = Ops::Base::CeilAlign(axisOffset, elemPerBlock);
            for (int8_t middlePos = static_cast<int8_t>(inputAxisPos + 1); middlePos < inUbInCutPos - 1; ++middlePos) {
                axisOffset *= inAx[middlePos];
            }
        }
        inOff[outputPos] = axisOffset;
    }
    outStride[ubCnt] = 1;
    for (int8_t outputPos = static_cast<int8_t>(ubCnt - 1); outputPos >= 0; --outputPos) {
        outStride[outputPos] = outStride[outputPos + 1] * outAx[outputPos];
    }
}

/// 计算输出因子对齐步长：使输出 run 与该步长最小公倍数关系下 VREG lane 利用率最优（vl / gcd）。
inline int64_t CalcOutStep(int64_t vlData, int64_t outBaseRun)
{
    return std::max<int64_t>(1, vlData / std::gcd(vlData, std::max<int64_t>(1, outBaseRun)));
}

/// 判断指定尾块相位是否可达：主块恒可达，其余相位按输入/输出尾块存在性组合。
inline bool IsTailPhaseReachable(int64_t phaseId, bool hasInTail, bool hasOutTail);

/// 校验最终 TilingData 的 UB 槽预算：大小为正、按 ubBlock 对齐、4 数据槽 + 索引区不超过 UB，
/// 且输出行距按 elemPerBlock 对齐。
inline bool ValidateTilingUbBudget(int64_t dataTensorSize, int64_t indexTensorSize, int64_t outRowPitchElems,
                                   const GatherPlatformParams& params, int64_t eleLen)
{
    const int64_t ubBlock = std::max<int64_t>(1, params.ubBlockSize);
    if (!FitsPositiveUint32(dataTensorSize) || !FitsPositiveUint32(indexTensorSize)) {
        return false;
    }
    if (dataTensorSize % ubBlock != 0 || indexTensorSize % ubBlock != 0) {
        return false;
    }
    // 4 个数据槽 + 索引区必须整体落在平台 UB 内；data/index 已限 uint32，总字节不会溢出 int64。
    if (GATHER_DATA_SLOT_COUNT * dataTensorSize + indexTensorSize > params.ubSize) {
        return false;
    }
    if (!FitsPositiveUint32(outRowPitchElems)) {
        return false;
    }
    const int64_t elemPerBlock = std::max<int64_t>(1, ubBlock / std::max<int64_t>(1, eleLen));
    if (outRowPitchElems % elemPerBlock != 0) {
        return false;
    }
    return true;
}

/// 校验各相位索引槽元素偏移非负且可被 kernel int32 正常寻址。
inline bool ValidateTilingIndexOffsets(const CandidateMetrics& metrics)
{
    for (int64_t phaseId = 0; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        // kernel 侧以 int32_t 保存相位索引槽元素偏移。
        if (!FitsUint32(metrics.indexPhaseOffsetElems[phaseId]) ||
            metrics.indexPhaseOffsetElems[phaseId] > std::numeric_limits<int32_t>::max()) {
            return false;
        }
    }
    return true;
}

/// kernel uint16 门禁（布局评估阶段与最终 TilingData 校验共用同一实现）：
/// DataCopyPad blockCount、输出展开轴长度以及每相位数据/索引 burst 循环数均须 ≤ 65535。
inline bool ValidateUint16CopyFields(const UbSplitInfo& ub, const CandidateMetrics& metrics,
                                     const GatherPlatformParams& params, int64_t eleLen)
{
    if (ub.ubAxesCnt <= 0) {
        return true;
    }
    // UB 轴布局/切轴位置/loop 级数/轴 extent/UB 字节量已由 CheckViewLevelAndContiguousRuns 与
    // CheckLayoutResourceGates 门禁保证，此处不再重复校验与重算。
    // 保留最终 TilingData 的 kernel uint16 门禁：DataCopyPad blockCount 与输出展开轴长度必须 ≤ 65535。
    const int64_t maxUint16 = GATHER_MAX_DATACOPY_BLOCK_COUNT;
    const int8_t lastUbAxisPos = static_cast<int8_t>(ub.ubAxesCnt - 1);
    int64_t inBlockCount = 1;
    if (ub.inRowPadElems > 0 && ub.ubAxesCnt >= GATHER_DIM_COUNT_2) {
        inBlockCount = ub.inUbAxes[lastUbAxisPos - 1];
    } else if (ub.inUbInCutPos > GATHER_AXIS_INDEX_0) {
        inBlockCount = ub.inUbAxes[ub.inUbInCutPos - 1];
    }
    const int64_t outBlockCount = (ub.outUbOutCutPos > GATHER_AXIS_INDEX_0) ? ub.outUbAxes[ub.outUbOutCutPos - 1] : 1;
    if (inBlockCount <= 0 || inBlockCount > maxUint16 || outBlockCount <= 0 || outBlockCount > maxUint16) {
        return false;
    }
    const int8_t outAxisLimit = std::min<int8_t>(ub.outUbOutCutPos, static_cast<int8_t>(GATHER_MAX_COPY_LOOP_LEVELS));
    for (int8_t outPos = 0; outPos < outAxisLimit; ++outPos) {
        if (ub.outUbAxes[outPos] <= 0 || ub.outUbAxes[outPos] > maxUint16) {
            return false;
        }
    }
    // 单相位输出元素数门禁：保证 kernel 数据/索引 burst 循环数可安全写入 uint16 VF 参数。
    const int64_t safeEleLen = std::max<int64_t>(1, eleLen);
    const int64_t vlData = std::max<int64_t>(1, params.VregDataElems(safeEleLen));
    const int64_t vlIdx = std::max<int64_t>(1, params.VregIndexElems(params.IndexBytes(safeEleLen)));
    int64_t maxDataRun = 0;
    int64_t maxIdxRun = 0;
    const bool dataRunOverflow = __builtin_mul_overflow(vlData, maxUint16, &maxDataRun);
    const bool idxRunOverflow = __builtin_mul_overflow(vlIdx, maxUint16, &maxIdxRun);
    const int64_t inTailFactor = metrics.hasInTail ? metrics.inTailFactor : 0;
    const int64_t outTailFactor = metrics.hasOutTail ? metrics.outTailFactor : 0;
    const int8_t ubAxisCount = ub.ubAxesCnt;
    for (int64_t phaseId = GATHER_PHASE_MAIN; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        if (!IsTailPhaseReachable(phaseId, metrics.hasInTail, metrics.hasOutTail)) {
            continue;
        }
        int64_t phaseOutRun = 1;
        for (int8_t pos = ub.outUbOutCutPos; pos < ubAxisCount; ++pos) {
            int64_t extent = ub.outUbAxes[pos];
            if ((phaseId & GATHER_PHASE_BIT_IN_TAIL) != 0 && pos == ub.outUbInCutPos) {
                extent = inTailFactor;
            }
            if ((phaseId & GATHER_PHASE_BIT_OUT_TAIL) != 0 && pos == ub.outUbOutCutPos) {
                extent = outTailFactor;
            }
            if (extent <= 0 || __builtin_mul_overflow(phaseOutRun, extent, &phaseOutRun)) {
                return false;
            }
        }
        if ((!dataRunOverflow && phaseOutRun > maxDataRun) || (!idxRunOverflow && phaseOutRun > maxIdxRun)) {
            return false;
        }
    }
    return true;
}

/// 校验 block 切分字段合法性：轴数/核数/因子范围、尾块因子小于用核数、各 block 轴尺寸与偏移为正。
inline bool ValidateTilingBlockSplit(const BlockSplitInfo& blk, const GatherPlatformParams& params)
{
    if (blk.blkAxesCnt < 0 || blk.blkAxesCnt > GATHER_MAX_TRANS_AXIS_NUM || blk.usedCoreCnt == 0 ||
        blk.blkFactor <= 0 || blk.blkTailFactor < 0 ||
        (params.coreNum > 0 && blk.usedCoreCnt > static_cast<uint32_t>(params.coreNum)) ||
        blk.blkTailFactor >= static_cast<int64_t>(blk.usedCoreCnt)) {
        return false;
    }
    for (int8_t pos = 0; pos < blk.blkAxesCnt; ++pos) {
        if (blk.blkAxes[pos] <= 0 || blk.blkAxesInAOffset[pos] <= 0 || blk.blkAxesOutAOffset[pos] <= 0) {
            return false;
        }
    }
    return true;
}

/// 最终 TilingData 写回前的汇总门禁：UB 预算 + 索引偏移 + uint16 kernel 字段 + block 切分。
inline bool ValidateTilingDataFields(int64_t dataTensorSize, int64_t indexTensorSize, int64_t outRowPitchElems,
                                     const UbSplitInfo& ub, const BlockSplitInfo& blk, const CandidateMetrics& metrics,
                                     const GatherPlatformParams& params, int64_t eleLen)
{
    return ValidateTilingUbBudget(dataTensorSize, indexTensorSize, outRowPitchElems, params, eleLen) &&
           ValidateTilingIndexOffsets(metrics) && ValidateUint16CopyFields(ub, metrics, params, eleLen) &&
           ValidateTilingBlockSplit(blk, params);
}

/// 对每核块数不足或负载不均的候选施加波次惩罚：每核块数低于目标且 VF burst 足够大时放大代价分。
inline double ApplyWavePenalty(double score, const CandidateMetrics& metrics, double avgBlocksPerCore,
                               int64_t maxBlocksPerCore, const GatherHeuristics& heuristics)
{
    const double waveTarget = heuristics.waveTargetBlocksPerCore;
    if (waveTarget > 0.0 && metrics.vfBurstAvgCore >= heuristics.waveMinBurstCore && avgBlocksPerCore < waveTarget) {
        const double maxBlocksCore = static_cast<double>(std::max<int64_t>(1, maxBlocksPerCore));
        const double waveShortfall = std::max(0.0, (waveTarget - maxBlocksCore) / waveTarget);
        const double waveImbalance = std::max(0.0, (maxBlocksCore - avgBlocksPerCore) / maxBlocksCore);
        score += heuristics.waveShortfallWeight * score * (waveShortfall + waveImbalance);
    }
    return score;
}

/// 将落在 [lowBound, highBound] 内的候选值去重加入网格锚点集。
inline void AddGridAnchorValue(int64_t value, int64_t lowBound, int64_t highBound, std::vector<uint32_t>& values)
{
    if (value < lowBound || value > highBound) {
        return;
    }
    const uint32_t unsignedValue = static_cast<uint32_t>(value);
    if (std::find(values.begin(), values.end(), unsignedValue) == values.end()) {
        values.push_back(unsignedValue);
    }
}

/// 将 value 及其 ±1 邻域作为网格锚点加入集合（自动按边界裁剪）。
inline void AddGridAnchorValueAround(int64_t value, int64_t lowBound, int64_t highBound, std::vector<uint32_t>& values)
{
    AddGridAnchorValue(value, lowBound, highBound, values);
    AddGridAnchorValue(value - 1, lowBound, highBound, values);
    AddGridAnchorValue(value + 1, lowBound, highBound, values);
}

/// 生成网格基础锚点：基线因子、平方根估计及其比例缩放值（含邻域）。
inline void FillGridBaseAnchors(int64_t maxFactor, int64_t baseFactor, int64_t root, std::vector<uint32_t>& values)
{
    AddGridAnchorValueAround(baseFactor, 1, maxFactor, values);
    AddGridAnchorValueAround(root, 1, maxFactor, values);
    const size_t ratioCount = sizeof(GATHER_GRID_ROOT_RATIO_NUMS) / sizeof(GATHER_GRID_ROOT_RATIO_NUMS[0]);
    for (size_t ratioIndex = 0; ratioIndex < ratioCount; ++ratioIndex) {
        AddGridAnchorValueAround(
            root * GATHER_GRID_ROOT_RATIO_NUMS[ratioIndex] / GATHER_GRID_ROOT_RATIO_DENS[ratioIndex], 1, maxFactor,
            values);
    }
}

/// 由目标切分数集合反推切分因子锚点，并同步记录到 cutAnchors。
inline void FillGridCutAnchors(const int64_t* cutCounts, size_t cutCount, int64_t axisSize, int64_t maxFactor,
                               std::vector<uint32_t>& values, std::vector<uint32_t>& cutAnchors)
{
    for (size_t cutIndex = 0; cutIndex < cutCount; ++cutIndex) {
        const int64_t factor = Ops::Base::CeilDiv(static_cast<uint64_t>(axisSize),
                                                  static_cast<uint64_t>(cutCounts[cutIndex]));
        if (factor >= 1 && factor <= maxFactor) {
            AddGridAnchorValueAround(factor, 1, maxFactor, values);
            AddGridAnchorValue(factor, 1, maxFactor, cutAnchors);
        }
    }
}

/// 按核数 × 倍率的目标切分数反推输入/输出因子锚点。
inline void FillGridCoreMultAnchors(int64_t axisSize, int64_t maxFactor, int64_t coreNum, std::vector<uint32_t>& values)
{
    for (int64_t coreMult : GATHER_GRID_CORE_MULTS) {
        const int64_t targetCuts = std::max<int64_t>(1, coreNum * coreMult);
        const int64_t factor = Ops::Base::CeilDiv(static_cast<uint64_t>(axisSize), static_cast<uint64_t>(targetCuts));
        if (factor >= 1 && factor <= maxFactor) {
            AddGridAnchorValueAround(factor, 1, maxFactor, values);
        }
    }
}

/// 扫描轴长的约数（含配对约数）并加入网格锚点与约数集合，扫描步数受上限保护。
inline void FillGridDivisorAnchors(int64_t axisSize, int64_t maxFactor, std::vector<uint32_t>& values,
                                   std::vector<uint32_t>& divisors)
{
    std::vector<uint32_t> divisorTmp;
    const int64_t scanLimit = std::min<int64_t>(GATHER_GRID_DIVISOR_SCAN_LIMIT,
                                                static_cast<int64_t>(std::sqrt(static_cast<double>(axisSize))) + 1);
    for (int64_t quotient = 1; quotient <= scanLimit; ++quotient) {
        if (axisSize % quotient != 0) {
            continue;
        }
        const int64_t pairedDivisor = axisSize / quotient;
        if (quotient <= maxFactor) {
            AddGridAnchorValue(quotient, 1, maxFactor, divisorTmp);
        }
        if (pairedDivisor <= maxFactor) {
            AddGridAnchorValue(pairedDivisor, 1, maxFactor, divisorTmp);
        }
    }
    for (uint32_t divisor : divisorTmp) {
        AddGridAnchorValueAround(divisor, 1, maxFactor, values);
        AddGridAnchorValue(divisor, 1, maxFactor, divisors);
    }
}

/// 汇总生成某一切分轴的全部网格锚点（基础/切分数/核倍率/约数/最大因子/1）及约数与切分数集合。
inline void FillGridAxisAnchors(int64_t axisSize, int64_t maxFactor, int64_t baseFactor, int64_t root, int64_t coreNum,
                                std::vector<uint32_t>& values, std::vector<uint32_t>& divisors,
                                std::vector<uint32_t>& cutAnchors)
{
    FillGridBaseAnchors(maxFactor, baseFactor, root, values);
    FillGridCutAnchors(GATHER_GRID_SMALL_CUTS, sizeof(GATHER_GRID_SMALL_CUTS) / sizeof(GATHER_GRID_SMALL_CUTS[0]),
                       axisSize, maxFactor, values, cutAnchors);
    FillGridCoreMultAnchors(axisSize, maxFactor, coreNum, values);
    FillGridDivisorAnchors(axisSize, maxFactor, values, divisors);
    FillGridCutAnchors(GATHER_GRID_BIG_CUTS, sizeof(GATHER_GRID_BIG_CUTS) / sizeof(GATHER_GRID_BIG_CUTS[0]), axisSize,
                       maxFactor, values, cutAnchors);
    AddGridAnchorValueAround(maxFactor, 1, maxFactor, values);
    AddGridAnchorValue(1, 1, maxFactor, values);
}

struct GridPairCand {
    int64_t inFactor;
    int64_t outFactor;
    int64_t prod;
};

class GridPairCollector {
public:
    GridPairCollector(const AxisSet& axisSet, int64_t maxIn, int64_t maxOut, int64_t budgetProd, int64_t align,
                      int64_t stepOut, std::vector<std::pair<uint32_t, uint32_t>>& pairs)
        : axisSet_(axisSet),
          maxIn_(maxIn),
          maxOut_(maxOut),
          budgetProd_(budgetProd),
          align_(align),
          stepOut_(stepOut),
          pairs_(pairs)
    {}

    /// 收集网格候选对：先由集合交叉生成近预算候选，再由单侧锚点反推另一侧预算上限候选。
    void Collect(const std::vector<uint32_t>& inVals, const std::vector<uint32_t>& outVals,
                 const std::vector<uint32_t>& inDivs, const std::vector<uint32_t>& outDivs,
                 const std::vector<uint32_t>& inCuts, const std::vector<uint32_t>& outCuts)
    {
        CollectExtraPairs(inDivs, outDivs, inCuts, outCuts);
        CollectInTargetPairs(inVals);
        CollectOutTargetPairs(outVals);
    }

private:
    /// 校验同轴/范围/预算/去重后加入候选对列表，达到数量上限返回 false。
    bool AddPair(int64_t inFactor, int64_t outFactor)
    {
        if (pairCount_ >= GATHER_GRID_PAIR_LIMIT) {
            return false;
        }
        inFactor = std::clamp<int64_t>(inFactor, 1, maxIn_);
        outFactor = std::clamp<int64_t>(outFactor, 1, maxOut_);
        if (axisSet_.sameCutAxis && inFactor != outFactor) {
            return false;
        }
        if (inFactor < 1 || outFactor < 1 || inFactor > static_cast<int64_t>(UINT32_MAX) ||
            outFactor > static_cast<int64_t>(UINT32_MAX)) {
            return false;
        }
        int64_t product = 0;
        if (__builtin_mul_overflow(inFactor, outFactor, &product) || product > budgetProd_) {
            return false;
        }
        auto pair = std::make_pair(static_cast<uint32_t>(inFactor), static_cast<uint32_t>(outFactor));
        if (!tried_.insert(pair).second) {
            return false;
        }
        pairs_.push_back(pair);
        ++pairCount_;
        return true;
    }

    /// 以 (inFactor, outFactor) 为起点派生预算填充/对齐变体候选对。
    void TryGridPair(int64_t inFactor, int64_t outFactor)
    {
        if (!AddPair(inFactor, outFactor)) {
            return;
        }
        const int64_t clampedIn = std::clamp<int64_t>(inFactor, 1, maxIn_);
        const int64_t clampedOut = std::clamp<int64_t>(outFactor, 1, maxOut_);
        AddPair(budgetProd_ / std::max<int64_t>(1, clampedOut), clampedOut);
        const int64_t outTarget = budgetProd_ / std::max<int64_t>(1, clampedIn);
        AddPair(clampedIn, AlignedFloor(outTarget));
        AddPair(clampedIn, outTarget);
    }

    /// 将数值向下对齐到候选对对齐粒度 align_（至少为 1）。
    int64_t AlignedFloor(int64_t value) const { return std::max<int64_t>(1, Ops::Base::FloorAlign(value, align_)); }

    // 判断 left*right 不超过 budgetProd_ 且落在近邻预算区间内，product 仅在无溢出时写回。
    bool IsNearBudgetProduct(int64_t left, int64_t right, int64_t& product) const
    {
        if (left < 0 || right < 0 || budgetProd_ < 0) {
            return false;
        }
        int64_t result = 0;
        if (__builtin_mul_overflow(left, right, &result) || result > budgetProd_) {
            return false;
        }
        product = result;
        return product > (budgetProd_ - 1) / GATHER_GRID_NEAR_BUDGET_MULT;
    }

    /// 对两个锚点集合做笛卡尔积，保留乘积落在近预算区间的候选对。
    void CollectCrossPairs(const std::vector<uint32_t>& left, const std::vector<uint32_t>& right,
                           std::vector<GridPairCand>& extra) const
    {
        for (uint32_t leftValue : left) {
            for (uint32_t rightValue : right) {
                int64_t product = 0;
                if (IsNearBudgetProduct(static_cast<int64_t>(leftValue), static_cast<int64_t>(rightValue), product)) {
                    extra.push_back({static_cast<int64_t>(leftValue), static_cast<int64_t>(rightValue), product});
                }
            }
        }
    }

    /// 基于约数/切分数集合生成额外的近预算候选对（同轴取两侧相同因子），按乘积降序处理后展开。
    void CollectExtraPairs(const std::vector<uint32_t>& inDivs, const std::vector<uint32_t>& outDivs,
                           const std::vector<uint32_t>& inCuts, const std::vector<uint32_t>& outCuts)
    {
        std::vector<GridPairCand> extra;
        if (axisSet_.sameCutAxis) {
            for (uint32_t divisor : inDivs) {
                int64_t product = 0;
                if (IsNearBudgetProduct(static_cast<int64_t>(divisor), static_cast<int64_t>(divisor), product)) {
                    extra.push_back({static_cast<int64_t>(divisor), static_cast<int64_t>(divisor), product});
                }
            }
        } else {
            CollectCrossPairs(inDivs, outCuts, extra);
            CollectCrossPairs(inCuts, outDivs, extra);
            CollectCrossPairs(inCuts, outCuts, extra);
        }
        std::sort(extra.begin(), extra.end(), [](const GridPairCand& lhs, const GridPairCand& rhs) {
            if (lhs.prod != rhs.prod) {
                return lhs.prod > rhs.prod;
            }
            return lhs.inFactor < rhs.inFactor;
        });
        for (const auto& candidate : extra) {
            TryGridPair(candidate.inFactor, candidate.outFactor);
        }
    }

    /// 对每个输入锚点按预算反推输出目标，并生成对齐/非对齐/步长对齐的候选对。
    void CollectInTargetPairs(const std::vector<uint32_t>& inVals)
    {
        for (uint32_t inFactor : inVals) {
            if (pairCount_ >= GATHER_GRID_PAIR_LIMIT) {
                break;
            }
            const int64_t outTarget = budgetProd_ / std::max<int64_t>(1, inFactor);
            TryGridPair(inFactor, AlignedFloor(outTarget));
            TryGridPair(inFactor, Ops::Base::CeilAlign(outTarget, align_));
            TryGridPair(inFactor, outTarget);
            if (stepOut_ > 0) {
                TryGridPair(inFactor, Ops::Base::FloorAlign(outTarget, stepOut_));
            }
        }
    }

    /// 对每个输出锚点按预算反推输入目标，并生成对齐/非对齐候选对。
    void CollectOutTargetPairs(const std::vector<uint32_t>& outVals)
    {
        for (uint32_t outFactor : outVals) {
            if (pairCount_ >= GATHER_GRID_PAIR_LIMIT) {
                break;
            }
            const int64_t inTarget = budgetProd_ / std::max<int64_t>(1, outFactor);
            TryGridPair(AlignedFloor(inTarget), outFactor);
            TryGridPair(Ops::Base::CeilAlign(inTarget, align_), outFactor);
            TryGridPair(inTarget, outFactor);
        }
    }

    const AxisSet& axisSet_;
    int64_t maxIn_;
    int64_t maxOut_;
    int64_t budgetProd_;
    int64_t align_;
    int64_t stepOut_;
    std::vector<std::pair<uint32_t, uint32_t>>& pairs_;
    std::set<std::pair<uint32_t, uint32_t>> tried_{};
    int64_t pairCount_ = 0;
};

/// 稳定锚点回退判定：legacy 最佳候选相对 pre-grid 锚点仅做无收益 tile 收缩或尾块恶化时，
/// 建议回退到 pre-grid 基线。
inline bool ShouldRollbackToPreGrid(const CandidateMetrics& baseline, const CandidateMetrics& preGridBest)
{
    const bool sameLayout = preGridBest.inFactor == baseline.inFactor && preGridBest.outFactor == baseline.outFactor &&
                            preGridBest.totalBlocks == baseline.totalBlocks &&
                            preGridBest.tileBytes == baseline.tileBytes &&
                            preGridBest.phaseCount == baseline.phaseCount && preGridBest.outRun == baseline.outRun;
    const bool tileShrunk = static_cast<double>(baseline.tileBytes) <
                            GATHER_GUARD_NO_GAIN_TILE_RATIO * static_cast<double>(preGridBest.tileBytes);
    const bool blocksSame = static_cast<double>(baseline.totalBlocks) >=
                                GATHER_GUARD_NO_GAIN_BLOCK_RATIO * static_cast<double>(preGridBest.totalBlocks) &&
                            static_cast<double>(baseline.totalBlocks) <=
                                GATHER_GUARD_NO_GAIN_BLOCK_GROW_RATIO * static_cast<double>(preGridBest.totalBlocks);
    const bool runSame = static_cast<double>(baseline.outRun) >=
                             GATHER_GUARD_NO_GAIN_RUN_RATIO *
                                 static_cast<double>(std::max<int64_t>(1, preGridBest.outRun)) &&
                         static_cast<double>(baseline.outRun) <=
                             GATHER_GUARD_NO_GAIN_RUN_GROW_RATIO *
                                 static_cast<double>(std::max<int64_t>(1, preGridBest.outRun));
    const bool outSegSame = baseline.outSegAvg >=
                                GATHER_GUARD_NO_GAIN_SEG_RATIO * std::max(1.0, preGridBest.outSegAvg) &&
                            baseline.outSegAvg <=
                                GATHER_GUARD_NO_GAIN_SEG_GROW_RATIO * std::max(1.0, preGridBest.outSegAvg);
    const bool inSegSame = baseline.inSegAvg >= GATHER_GUARD_NO_GAIN_SEG_RATIO * std::max(1.0, preGridBest.inSegAvg) &&
                           baseline.inSegAvg <=
                               GATHER_GUARD_NO_GAIN_SEG_GROW_RATIO * std::max(1.0, preGridBest.inSegAvg);
    const bool noGainShrink = tileShrunk && blocksSame && runSame && outSegSame && inSegSame &&
                              baseline.phaseCount >= preGridBest.phaseCount;
    const bool anchorTailOk = preGridBest.tailBlockFrac <= baseline.tailBlockFrac + GATHER_GUARD_TAIL_TOLERANCE;
    const bool anchorTailWorse = baseline.tailBlockFrac > preGridBest.tailBlockFrac + GATHER_GUARD_TAIL_TOLERANCE;
    const bool phaseNotIncreased = baseline.phaseCount <= preGridBest.phaseCount;
    return !sameLayout && anchorTailOk && phaseNotIncreased && (noGainShrink || anchorTailWorse);
}

/// 基础护栏：相位不增、尾块不恶化、outRun 与 tile 不增大、块数不低于基线下限。
inline bool PassesBaseGuard(const CandidateMetrics& candidate, const CandidateMetrics& baseline)
{
    const bool phasesOk = candidate.phaseCount <= baseline.phaseCount;
    const bool tailOk = candidate.tailBlockFrac <= baseline.tailBlockFrac + GATHER_GUARD_TAIL_TOLERANCE;
    const bool outRunOk = candidate.outRun <= baseline.outRun;
    const bool tileOk = candidate.tileBytes <= baseline.tileBytes;
    const bool blocksOk = static_cast<double>(candidate.totalBlocks) >=
                          GATHER_GUARD_BLOCK_FLOOR_RATIO * static_cast<double>(baseline.totalBlocks);
    return phasesOk && tailOk && outRunOk && tileOk && blocksOk;
}

/// 输出段数膨胀护栏：大块数基线下属下候选 outSeg 显著变大且 tile 未缩小时拦截。
inline bool PassesOutSegGuard(const CandidateMetrics& candidate, const CandidateMetrics& baseline)
{
    if (baseline.totalBlocks >= GATHER_GUARD_OUTSEG_MIN_BLOCKS) {
        const bool bigOutSeg = static_cast<double>(candidate.outSegAvg) >
                               GATHER_GUARD_OUTSEG_RATIO * std::max(1.0, baseline.outSegAvg);
        const bool notSmallTile = static_cast<double>(candidate.tileBytes) >
                                  GATHER_GUARD_OUTSEG_TILE_RATIO * static_cast<double>(baseline.tileBytes);
        if (bigOutSeg && notSmallTile) {
            return false;
        }
    }
    return true;
}

/// 块数膨胀护栏：块数与 inSeg 同时增大且 tile 未缩小（非退化场景）时拦截，
/// 小规模或小 tile/小 block 场景按豁免条件放行。
inline bool PassesBlockInflationGuard(const CandidateMetrics& candidate, const CandidateMetrics& baseline,
                                      int64_t coreNumGuard)
{
    const bool bigBlocks = static_cast<double>(candidate.totalBlocks) >
                           GATHER_GUARD_BLOCK_INFLATE_RATIO * static_cast<double>(baseline.totalBlocks);
    const bool highInSeg = static_cast<double>(candidate.inSegAvg) >
                           GATHER_GUARD_BLOCK_INSEG_RATIO * std::max(1.0, baseline.inSegAvg);
    const bool notReducedTile = static_cast<double>(candidate.tileBytes) >
                                GATHER_GUARD_BLOCK_TILE_RATIO * static_cast<double>(baseline.tileBytes);
    const bool nonDegenerate = candidate.inSegAvg > GATHER_GUARD_BLOCK_MIN_SEGMENTS ||
                               candidate.outSegAvg > GATHER_GUARD_BLOCK_MIN_SEGMENTS;
    const bool smallTile = static_cast<double>(candidate.tileBytes) <=
                           GATHER_GUARD_BLOCK_SMALL_TILE_RATIO * static_cast<double>(baseline.tileBytes);
    const bool smallBlocks = static_cast<double>(candidate.totalBlocks) <=
                             GATHER_GUARD_BLOCK_SMALL_BLOCK_RATIO * static_cast<double>(baseline.totalBlocks);
    const bool phaseNotDecreased = candidate.phaseCount >= baseline.phaseCount;
    const bool smallWorkload = baseline.totalBlocks < GATHER_GUARD_SMALL_BLOCK_CORE_MULT * coreNumGuard;
    const bool smallWorkloadOk = smallWorkload &&
                                 (phaseNotDecreased || static_cast<double>(candidate.totalBlocks) <=
                                                           GATHER_GUARD_BLOCK_SMALL_WORKLOAD_RATIO *
                                                               static_cast<double>(baseline.totalBlocks));
    const bool exempt = (smallTile && smallBlocks && phaseNotDecreased) || smallWorkloadOk;
    return !(bigBlocks && highInSeg && notReducedTile && nonDegenerate && !exempt);
}

/// 块数硬上限护栏：候选总块数不得超过基线块数的硬比例或额外绝对值上限。
inline bool PassesHardBlockGuard(const CandidateMetrics& candidate, const CandidateMetrics& baseline)
{
    // 块数硬上限：小规模布局最多放宽 128 块，避免极端碎片化候选。
    const double maxAllowedBlocks = std::max(
        GATHER_GUARD_BLOCK_HARD_RATIO * static_cast<double>(baseline.totalBlocks),
        static_cast<double>(baseline.totalBlocks + GATHER_GUARD_BLOCK_HARD_EXTRA_BLOCKS));
    return static_cast<double>(candidate.totalBlocks) <= maxAllowedBlocks;
}

/// 判定无收益 tile 收缩：块数/输出 run/输入输出段数基本不变且相位不降，仅 tile 变小时视为退化。
inline bool IsNoGainTileShrink(const CandidateMetrics& candidate, const CandidateMetrics& baseline)
{
    // 无收益 tile 收缩：块数/outRun/输入输出段数均无实质变化时，单纯缩小 tile 不带来收益。
    return static_cast<double>(candidate.tileBytes) <
               GATHER_GUARD_NO_GAIN_TILE_RATIO * static_cast<double>(baseline.tileBytes) &&
           static_cast<double>(candidate.totalBlocks) >=
               GATHER_GUARD_NO_GAIN_BLOCK_RATIO * static_cast<double>(baseline.totalBlocks) &&
           static_cast<double>(candidate.totalBlocks) <=
               GATHER_GUARD_NO_GAIN_BLOCK_GROW_RATIO * static_cast<double>(baseline.totalBlocks) &&
           static_cast<double>(candidate.outRun) >=
               GATHER_GUARD_NO_GAIN_RUN_RATIO * static_cast<double>(std::max<int64_t>(1, baseline.outRun)) &&
           static_cast<double>(candidate.outRun) <=
               GATHER_GUARD_NO_GAIN_RUN_GROW_RATIO * static_cast<double>(std::max<int64_t>(1, baseline.outRun)) &&
           candidate.outSegAvg >= GATHER_GUARD_NO_GAIN_SEG_RATIO * std::max(1.0, baseline.outSegAvg) &&
           candidate.outSegAvg <= GATHER_GUARD_NO_GAIN_SEG_GROW_RATIO * std::max(1.0, baseline.outSegAvg) &&
           candidate.inSegAvg >= GATHER_GUARD_NO_GAIN_SEG_RATIO * std::max(1.0, baseline.inSegAvg) &&
           candidate.inSegAvg <= GATHER_GUARD_NO_GAIN_SEG_GROW_RATIO * std::max(1.0, baseline.inSegAvg) &&
           candidate.phaseCount >= baseline.phaseCount;
}

/// 相位塌缩护栏：相位减少但伴随 tile 缩小、块数膨胀且访存段未缩短时拦截。
inline bool PassesPhaseCollapseGuard(const CandidateMetrics& candidate, const CandidateMetrics& baseline)
{
    // 相位塌缩但未真正缩短访存段：避免通过少相位/小 tile/多块拆碎工作造成调度退化。
    const bool phaseCollapseShop = candidate.outSegAvg >
                                   GATHER_GUARD_PHASE_OUTSEG_RATIO * std::max(1.0, baseline.outSegAvg);
    const bool phaseCollapseNoReduce = candidate.inSegAvg >=
                                       GATHER_GUARD_PHASE_INSEG_RATIO * std::max(1.0, baseline.inSegAvg);
    return !(candidate.phaseCount < baseline.phaseCount &&
             static_cast<double>(candidate.tileBytes) <=
                 GATHER_GUARD_PHASE_TILE_RATIO * static_cast<double>(baseline.tileBytes) &&
             static_cast<double>(candidate.totalBlocks) >=
                 GATHER_GUARD_PHASE_BLOCK_RATIO * static_cast<double>(baseline.totalBlocks) &&
             (phaseCollapseShop || phaseCollapseNoReduce));
}

/// 少量块数布局下过滤 tile 极差过大的候选，收敛候选 tile 选择抖动（至少保留最小 tile 档）。
inline void ApplyMinTileSpreadFilter(const CandidateMetrics& baseline, int64_t coreNumGuard,
                                     std::vector<CandidateMetrics>& guarded)
{
    // 仅对极少块数布局收敛候选 tile 极差，避免 2 倍以上 tile 选择抖动。
    if (baseline.totalBlocks > GATHER_GUARD_TILE_MIN_FILTER_CORE_MULT * coreNumGuard) {
        return;
    }
    double minTile = 0.0;
    for (const auto& candidate : guarded) {
        if (candidate.tileBytes > 0 && (minTile == 0.0 || static_cast<double>(candidate.tileBytes) < minTile)) {
            minTile = static_cast<double>(candidate.tileBytes);
        }
    }
    std::vector<CandidateMetrics> minTileGuarded;
    minTileGuarded.reserve(guarded.size());
    for (const auto& candidate : guarded) {
        if (static_cast<double>(candidate.tileBytes) <= GATHER_GUARD_TILE_MAX_OVER_MIN_RATIO * minTile) {
            minTileGuarded.push_back(candidate);
        }
    }
    if (!minTileGuarded.empty()) {
        guarded.swap(minTileGuarded);
    }
}

// 计算输入最内轴补齐到元素块边界所需的行尾 pad 元素数，并在对齐余量上叠加
// step 个整块，使行距避开特定 bank 步长。
inline int64_t CalcAlignedRowPad(int64_t rowCols, int64_t elemPerBlock, int64_t padBlockStep)
{
    const int64_t residual = Ops::Base::CeilAlign(rowCols, elemPerBlock) - rowCols;
    return residual + padBlockStep * elemPerBlock;
}

/// 判断指定轴是否为核间（block）轴（含空指针与范围保护）。
inline bool IsBlkAxis(int8_t axis, const bool* isBlkAxis)
{
    return isBlkAxis != nullptr && axis >= 0 && axis < GATHER_MAX_TRANS_AXIS_NUM && isBlkAxis[axis];
}

/// 输入 UB 轴 extent（尾轴含 rowPad；rowPad 仅作用于 UB 最后一维）
inline int64_t InExtentAt(const UbSplitInfo& ubLayout, int8_t axisIndex, int8_t lastAxisIndex)
{
    return static_cast<int64_t>(ubLayout.inUbAxes[axisIndex]) +
           ((axisIndex == lastAxisIndex) ? ubLayout.inRowPadElems : 0);
}

/// 给定尾块相位（bit0=inTail, bit1=outTail）所需索引元素终点：load 覆盖与生成覆盖取大
inline int64_t CalcIndexPhaseEnd(const UbSplitInfo& ub, int64_t vlData, int64_t vlIdx, int64_t phaseId,
                                 int64_t inTailFactor, int64_t outTailFactor)
{
    int64_t phaseOutAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    const int8_t ubAxisCount = ub.ubAxesCnt;
    for (int8_t axisIndex = 0; axisIndex < ubAxisCount; ++axisIndex) {
        phaseOutAxes[axisIndex] = ub.outUbAxes[axisIndex];
    }
    if ((phaseId & GATHER_PHASE_BIT_IN_TAIL) != 0) {
        phaseOutAxes[ub.outUbInCutPos] = inTailFactor;
    }
    if ((phaseId & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
        phaseOutAxes[ub.outUbOutCutPos] = outTailFactor;
    }
    int64_t phaseOutElems = 1;
    for (int8_t axisIndex = static_cast<int8_t>(ub.outUbOutCutPos); axisIndex < ubAxisCount; ++axisIndex) {
        phaseOutElems *= phaseOutAxes[axisIndex];
    }
    if (phaseOutElems <= 0) {
        phaseOutElems = 1;
    }
    // 索引槽需同时覆盖“按数据 VREG 分 burst 加载的终点”和“按索引 VREG 向上取整生成的终点”。
    const int64_t vfBurstCount = Ops::Base::CeilDiv(phaseOutElems, vlData);
    const int64_t loadEnd = (vfBurstCount - 1) * vlData + vlIdx;
    const int64_t genEnd = Ops::Base::CeilDiv(phaseOutElems, vlIdx) * vlIdx;
    return std::max(loadEnd, genEnd);
}

/// 尾块相位可达性（phase 0 主块恒可达；尾块相位按 hasInTail/hasOutTail 组合）
inline bool IsTailPhaseReachable(int64_t phaseId, bool hasInTail, bool hasOutTail)
{
    if (phaseId == GATHER_PHASE_IN_TAIL) {
        return hasInTail;
    }
    if (phaseId == GATHER_PHASE_OUT_TAIL) {
        return hasOutTail;
    }
    if (phaseId == GATHER_PHASE_BOTH_TAIL) {
        return hasInTail && hasOutTail;
    }
    return true;
}

/// 将尾块相位对应的输入/输出 cut 轴 extent 替换为尾块因子
inline void ApplyTailPhaseAxes(const UbSplitInfo& ubLayout, int64_t phaseId, int64_t inTailFactor,
                               int64_t outTailFactor, int64_t* inPhaseAxes, int64_t* outPhaseAxes)
{
    if ((phaseId & GATHER_PHASE_BIT_IN_TAIL) != 0) {
        inPhaseAxes[ubLayout.inUbInCutPos] = inTailFactor;
        outPhaseAxes[ubLayout.outUbInCutPos] = inTailFactor;
    }
    if ((phaseId & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
        inPhaseAxes[ubLayout.inUbOutCutPos] = outTailFactor;
        outPhaseAxes[ubLayout.outUbOutCutPos] = outTailFactor;
    }
}

/// 按轴集合与切分因子填充 UB 内输入/输出各轴 extent（切轴用因子，其余轴用完整 shape）。
/// AxisSet 由 BuildAxisSet 构造，轴号与 outOrdered 均来自合法 reducedPerm，无需重复校验；
/// UB 预算保证单 tile 元素数受 ubSize 限制，各轴 extent 远小于 int32 上界，可直接窄化为 int32。
inline void InitUbSplitAxes(const AxisSet& axisSet, uint32_t inCutFactor, uint32_t outCutFactor,
                            const std::array<int64_t, Transpose::TP_MAX_AXIS_NUM>& inShape, UbSplitInfo& ubLayout)
{
    const int8_t ubAxisCount = axisSet.ubAxesCnt;
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        const int8_t inputAxis = axisSet.axisAtPos[ubAxisPos];
        int64_t inExtent = 1;
        if (inputAxis == axisSet.curInAxis) {
            inExtent = static_cast<int64_t>(inCutFactor);
        } else if (inputAxis == axisSet.curOutAxis) {
            inExtent = static_cast<int64_t>(axisSet.sameCutAxis ? inCutFactor : outCutFactor);
        } else {
            inExtent = inShape[inputAxis];
        }
        ubLayout.inUbAxes[ubAxisPos] = static_cast<int32_t>(inExtent);
        const int8_t outputAxis = axisSet.outOrdered[ubAxisPos];
        int64_t outExtent = 1;
        if (outputAxis == axisSet.curInAxis) {
            outExtent = static_cast<int64_t>(inCutFactor);
        } else if (outputAxis == axisSet.curOutAxis) {
            outExtent = static_cast<int64_t>(axisSet.sameCutAxis ? inCutFactor : outCutFactor);
        } else {
            outExtent = inShape[outputAxis];
        }
        ubLayout.outUbAxes[ubAxisPos] = static_cast<int32_t>(outExtent);
    }
}

/// 由轴位置映射回填 UB 输入/输出切轴位置与 ubPerm；找不到输出切轴位置返回 false
inline bool FillUbCutPositions(const AxisSet& axisSet, const int8_t* axisPosInUb, UbSplitInfo& ubLayout)
{
    const int8_t ubAxisCount = axisSet.ubAxesCnt;
    ubLayout.inUbInCutPos = axisPosInUb[axisSet.curInAxis];
    ubLayout.inUbOutCutPos = axisPosInUb[axisSet.curOutAxis];
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        ubLayout.ubPerm[ubAxisPos] = axisPosInUb[axisSet.outOrdered[ubAxisPos]];
    }
    ubLayout.outUbInCutPos = GATHER_INVALID_CUT_POS;
    ubLayout.outUbOutCutPos = GATHER_INVALID_CUT_POS;
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        if (axisSet.outOrdered[ubAxisPos] == axisSet.curInAxis) {
            ubLayout.outUbInCutPos = ubAxisPos;
        }
        if (axisSet.outOrdered[ubAxisPos] == axisSet.curOutAxis) {
            ubLayout.outUbOutCutPos = ubAxisPos;
        }
    }
    return ubLayout.outUbInCutPos >= 0 && ubLayout.outUbOutCutPos >= 0;
}

/// 单相位成本累加器（4 相位按块占比加权）
struct PhaseCostAccum {
    double vfAvg = 0.0;
    double inSegAvg = 0.0;
    double outSegAvg = 0.0;
    int64_t mainInRunBytes = 0;
    int64_t mainInRows = 0;
};

/// 累加一个相位（主块/尾块组合）的 VF burst、输入/输出段数估算
inline void AccumulatePhaseCost(const UbSplitInfo& ubLayout, int phaseId, int64_t elemBytes, int64_t vlData,
                                int64_t ubBlockBytes, int64_t inTailFactor, int64_t outTailFactor, double phaseFrac,
                                PhaseCostAccum& costAccum)
{
    const int8_t ubAxisCount = ubLayout.ubAxesCnt;
    int64_t inPhaseAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    int64_t outPhaseAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    for (int8_t axisPos = 0; axisPos < ubAxisCount; ++axisPos) {
        inPhaseAxes[axisPos] = std::max<int64_t>(1, ubLayout.inUbAxes[axisPos]);
        outPhaseAxes[axisPos] = std::max<int64_t>(1, ubLayout.outUbAxes[axisPos]);
    }
    if ((phaseId & GATHER_PHASE_BIT_IN_TAIL) != 0) {
        inPhaseAxes[ubLayout.inUbInCutPos] = std::max<int64_t>(1, inTailFactor);
        outPhaseAxes[ubLayout.outUbInCutPos] = std::max<int64_t>(1, inTailFactor);
    }
    if ((phaseId & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
        inPhaseAxes[ubLayout.inUbOutCutPos] = std::max<int64_t>(1, outTailFactor);
        outPhaseAxes[ubLayout.outUbOutCutPos] = std::max<int64_t>(1, outTailFactor);
    }
    int64_t phaseOutRows = 1;
    int64_t phaseOutRun = 1;
    for (int8_t axisPos = 0; axisPos < ubLayout.outUbOutCutPos; ++axisPos) {
        phaseOutRows *= outPhaseAxes[axisPos];
    }
    for (int8_t axisPos = ubLayout.outUbOutCutPos; axisPos < ubAxisCount; ++axisPos) {
        phaseOutRun *= outPhaseAxes[axisPos];
    }
    int64_t phaseInRows = 1;
    int64_t phaseInRun = 1;
    if (ubLayout.inRowPadElems > 0 && ubAxisCount >= GATHER_DIM_COUNT_2) {
        for (int8_t axisPos = 0; axisPos < static_cast<int8_t>(ubAxisCount - 1); ++axisPos) {
            phaseInRows *= inPhaseAxes[axisPos];
        }
        phaseInRun = inPhaseAxes[ubAxisCount - 1];
    } else {
        for (int8_t axisPos = 0; axisPos < ubLayout.inUbInCutPos; ++axisPos) {
            phaseInRows *= inPhaseAxes[axisPos];
        }
        for (int8_t axisPos = ubLayout.inUbInCutPos; axisPos < ubAxisCount; ++axisPos) {
            phaseInRun *= inPhaseAxes[axisPos];
        }
    }
    // rowPad 仅补齐输入最内轴：实际 run 长度需计入 inRowPadElems（与 InExtentAt/paddedRowBytes 一致）。
    const int64_t inRowPad = (ubAxisCount > 0) ? ubLayout.inRowPadElems : 0;
    const int64_t phaseInRunBytes = (phaseInRun + inRowPad) * elemBytes;
    const double shortBurstPenalty = 1.0 +
                                     GATHER_RANK_IN_SHORT_BURST_PENALTY *
                                         static_cast<double>(std::max<int64_t>(0, ubBlockBytes - phaseInRunBytes)) /
                                         static_cast<double>(ubBlockBytes);
    int64_t phaseVfBursts = phaseOutRows * Ops::Base::CeilDiv(phaseOutRun, vlData);
    const int64_t phaseOutSegments = (ubLayout.outUbOutCutPos == GATHER_AXIS_INDEX_0) ? 1 : phaseOutRows;
    if (phaseId == GATHER_PHASE_MAIN) {
        costAccum.mainInRunBytes = phaseInRunBytes;
        costAccum.mainInRows = phaseInRows;
    }
    costAccum.vfAvg += phaseFrac * static_cast<double>(phaseVfBursts);
    costAccum.inSegAvg += phaseFrac * static_cast<double>(phaseInRows) * shortBurstPenalty;
    costAccum.outSegAvg += phaseFrac * static_cast<double>(phaseOutSegments);
}

/// 构造 bank 冲突缩小阶梯：先尝试近邻递减（f-1/f-2/f-3），再按比例 7/8、3/4、1/2、1/3、1/4、1/6、1/8、1
/// 收缩；去重后按降序取前 maxSteps 个（优先大因子，保持 tile 尽量大）
inline std::vector<uint32_t> BuildShrinkLadder(uint32_t factor, int64_t maxSteps)
{
    std::vector<uint32_t> shrinkFactors;
    if (factor <= 1) {
        return shrinkFactors;
    }
    std::vector<int64_t> candidates;
    for (int64_t delta : GATHER_SHRINK_NEAR_DELTAS) {
        candidates.push_back(static_cast<int64_t>(factor) - delta);
    }
    const size_t ratioCount = sizeof(GATHER_SHRINK_RATIO_NUMS) / sizeof(GATHER_SHRINK_RATIO_NUMS[0]);
    for (size_t ratioIndex = 0; ratioIndex < ratioCount; ++ratioIndex) {
        candidates.push_back(static_cast<int64_t>(factor) * GATHER_SHRINK_RATIO_NUMS[ratioIndex] /
                             GATHER_SHRINK_RATIO_DENS[ratioIndex]);
    }
    candidates.push_back(1);
    for (int64_t candidateFactor : candidates) {
        if (candidateFactor >= 1 && candidateFactor < static_cast<int64_t>(factor) &&
            std::find(shrinkFactors.begin(), shrinkFactors.end(), static_cast<uint32_t>(candidateFactor)) ==
                shrinkFactors.end()) {
            shrinkFactors.push_back(static_cast<uint32_t>(candidateFactor));
        }
    }
    std::sort(shrinkFactors.begin(), shrinkFactors.end(), std::greater<uint32_t>());
    if (static_cast<int64_t>(shrinkFactors.size()) > maxSteps) {
        shrinkFactors.resize(static_cast<size_t>(maxSteps));
    }
    return shrinkFactors;
}

// 在 [1, min(maxDivisor, value)] 范围内寻找 value 的最大约数：
// 先从上限向下扫描 scanSpan 步，再枚举较小商数反推约数，兼顾精度与常数开销。
inline int64_t FindDivisorLE(int64_t value, int64_t maxDivisor, int64_t scanSpan)
{
    maxDivisor = std::min(maxDivisor, value);
    if (maxDivisor < 1) {
        return 0;
    }
    const int64_t lower = std::max<int64_t>(1, maxDivisor - scanSpan);
    for (int64_t divisor = maxDivisor; divisor >= lower; --divisor) {
        if (value % divisor == 0) {
            return divisor;
        }
    }
    int64_t bestDivisor = 1;
    const int64_t maxQuotient = std::min<int64_t>(maxDivisor,
                                                  static_cast<int64_t>(std::sqrt(static_cast<double>(value))) + 1);
    for (int64_t quotient = 1; quotient <= maxQuotient && quotient <= scanSpan; ++quotient) {
        if (value % quotient != 0) {
            continue;
        }
        const int64_t divisor = value / quotient;
        if (divisor <= maxDivisor && divisor > bestDivisor) {
            bestDivisor = divisor;
        }
        if (quotient <= maxDivisor && quotient > bestDivisor) {
            bestDivisor = quotient;
        }
    }
    return bestDivisor;
}

/// 将输出目标（截断到 maxOut 内）去重加入目标列表（非正数忽略）。
inline void AddUniqueTarget(int64_t targetValue, int64_t maxOut, std::vector<int64_t>& targets)
{
    targetValue = std::min<int64_t>(targetValue, maxOut);
    if (targetValue < 1) {
        return;
    }
    if (std::find(targets.begin(), targets.end(), targetValue) == targets.end()) {
        targets.push_back(targetValue);
    }
}

/// 将字节预算（截断到 uint32 内、非零）去重加入预算列表。
inline void AddUniqueBudget(uint64_t budgetBytes, std::vector<uint32_t>& budgets)
{
    if (budgetBytes == 0 || budgetBytes > UINT32_MAX) {
        return;
    }
    const uint32_t budgetValue = static_cast<uint32_t>(
        std::min<uint64_t>(budgetBytes, static_cast<uint64_t>(UINT32_MAX)));
    if (std::find(budgets.begin(), budgets.end(), budgetValue) == budgets.end()) {
        budgets.push_back(budgetValue);
    }
}

/// 将起始预算去重加入列表；cap 模式下先按 capLimit 截断，非正值忽略。
inline void AddUniqueStartBudget(int64_t startValue, bool capMode, int64_t capLimit, std::vector<int64_t>& startBudgets)
{
    if (startValue <= 0) {
        return;
    }
    if (capMode) {
        startValue = std::min(startValue, capLimit);
    }
    if (startValue > 0 && std::find(startBudgets.begin(), startBudgets.end(), startValue) == startBudgets.end()) {
        startBudgets.push_back(startValue);
    }
}

/// 校验因子范围/同轴约束/去重/候选数上限后，将 (inFactor, outFactor) 加入候选对列表。
inline void AddCandidatePair(uint32_t inCutFactor, uint32_t outCutFactor, uint32_t maxInFactor, uint32_t maxOutFactor,
                             bool sameCutAxis, int maxCount, std::vector<std::pair<uint32_t, uint32_t>>& candidatePairs,
                             std::set<std::pair<uint32_t, uint32_t>>& triedPairs, int& candidateCount)
{
    if (inCutFactor < 1 || outCutFactor < 1 || inCutFactor > maxInFactor || outCutFactor > maxOutFactor ||
        candidateCount >= maxCount) {
        return;
    }
    if (sameCutAxis && inCutFactor != outCutFactor) {
        return;
    }
    if (!triedPairs.insert({inCutFactor, outCutFactor}).second) {
        return;
    }
    ++candidateCount;
    candidatePairs.push_back({inCutFactor, outCutFactor});
}

/// 返回该元素字节数需要尝试的 cap 模式：1B 数据需额外尝试字节 cap 模式以限制 tile 大小，其余仅默认模式。
inline std::vector<bool> BuildCapModes(int64_t elemBytes)
{
    if (elemBytes == GATHER_ELEM_BYTES_1) {
        return {false, true};
    }
    return {false};
}

struct OverallCandidateLess {
    /// 候选整体排序比较器：优先 primary（非 fallbackCore），同级按确定性排序器比较。
    bool operator()(const CandidateMetrics& lhs, const CandidateMetrics& rhs) const
    {
        if (lhs.fallbackCore != rhs.fallbackCore) {
            return !lhs.fallbackCore;
        }
        DeterministicRanker ranker;
        return ranker.Better(lhs, rhs);
    }
};

/// 精修候选的 out 因子目标集：预算上限、VL 步长倍数/缩放、以及 maxOut 的近似约数
inline std::vector<int64_t> BuildRefinedOutTargets(int64_t maxOut, int64_t maxFeasibleOut, int64_t stepOut)
{
    std::vector<int64_t> outTargets;
    AddUniqueTarget(maxFeasibleOut, maxOut, outTargets);
    AddUniqueTarget(maxOut, maxOut, outTargets);
    if (stepOut <= maxFeasibleOut) {
        int64_t currentTarget = stepOut;
        for (int growStep = 0; growStep < GATHER_OUT_GROWTH_MAX && currentTarget <= maxFeasibleOut; ++growStep) {
            AddUniqueTarget(currentTarget, maxOut, outTargets);
            if (currentTarget > Ops::Base::FloorDiv(maxFeasibleOut, GATHER_OUT_GROWTH_HALF_DIVISOR)) {
                break;
            }
            currentTarget *= GATHER_OUT_GROWTH_MULTIPLIER;
        }
        const int64_t snappedTarget = Ops::Base::FloorAlign(maxFeasibleOut, stepOut);
        if (snappedTarget >= stepOut) {
            AddUniqueTarget(snappedTarget, maxOut, outTargets);
        }
        for (int64_t snapDivisor : GATHER_OUT_SNAP_DIVISORS) {
            const int64_t snappedValue = Ops::Base::FloorAlign(Ops::Base::FloorDiv(maxFeasibleOut, snapDivisor),
                                                               stepOut);
            if (snappedValue >= stepOut) {
                AddUniqueTarget(snappedValue, maxOut, outTargets);
            }
        }
    }
    int64_t divisorUpperBound = maxFeasibleOut;
    for (int enumLevel = 0; enumLevel < GATHER_DIVISOR_ENUM_LEVELS; ++enumLevel) {
        const int64_t divisor = FindDivisorLE(maxOut, divisorUpperBound, GATHER_OUT_DIVISOR_SCAN_STEPS);
        if (divisor < 1) {
            break;
        }
        AddUniqueTarget(divisor, maxOut, outTargets);
        if (divisor <= 1) {
            break;
        }
        divisorUpperBound = divisor - 1;
    }
    return outTargets;
}

struct GreedyResultLess {
    /// 贪心结果排序比较器：按确定性排序器比较其候选指标。
    bool operator()(const GreedyResult& lhs, const GreedyResult& rhs) const
    {
        DeterministicRanker ranker;
        return ranker.Better(lhs.metrics, rhs.metrics);
    }
};

} // namespace TransposeGather
} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_GATHER_HELPERS_H
