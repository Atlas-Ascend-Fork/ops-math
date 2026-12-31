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
 * \file transpose_tiling_strategy_gather.cpp
 * \brief gather 模板策略实现：确定性最大主块 + bank 冲突缩小因子
 */

#include "transpose_tiling_strategy_gather.h"
#include "transpose_tiling_gather_helpers.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <utility>
#include "transpose_tiling_dual_side_tiling.h"
#include "util/math_util.h"
#include "log/log.h"

namespace optiling {
using namespace TransposeGather;

GatherPlatformParams TransposeGatherStrategy::ResolveEffectivePlatformParams() const
{
    GatherPlatformParams resolved;
    resolved.vectorRegBytes = vRegBytes_;
    resolved.ubSubbankPeriod = GATHER_UB_SUBBANK_PERIOD;
    const bool isStride16Arch = (npuArch_ == Ops::Base::DAV_9201 || npuArch_ == Ops::Base::DAV_9202);
    resolved.ubSubbankStrideBytes = isStride16Arch ? GATHER_UB_SUBBANK_STRIDE_ARCH92_BYTES :
                                                     GATHER_UB_SUBBANK_STRIDE_BYTES;
    resolved.coreNum = coreNum_;
    resolved.ubSize = ubSize_;
    resolved.cacheLineSize = cacheLineSize_;
    resolved.ubBlockSize = ubBlockSize_;
    return resolved;
}

void TransposeGatherStrategy::InitPlatformParams() { platformParams_ = ResolveEffectivePlatformParams(); }

bool TransposeGatherStrategy::IsSupport() const
{
    const int64_t eleLen = shapeInfo_.eleLenInBytes;
    const bool is4bit = (eleLen == ge::kDataTypeSizeBitOffset + GATHER_B4_BIT_OFFSET);
    if (isRelatedTranspose_ || !shapeInfo_.isLastAxisTranspose || is4bit) {
        return false;
    }
    if (eleLen != GATHER_ELEM_BYTES_1 && eleLen != GATHER_ELEM_BYTES_2 && eleLen != GATHER_ELEM_BYTES_4 &&
        eleLen != GATHER_ELEM_BYTES_8) {
        return false;
    }
    if (shapeInfo_.dim < GATHER_MIN_INPUT_DIM || shapeInfo_.dim > Transpose::TP_MAX_AXIS_NUM) {
        return false;
    }
    // 小工作量 fallback（纯判断）：SIMT 可用平台下，总工作量字节数小于阈值时 gather 固定开销不划算，
    // 交给下游小 shape 策略接管；仅保留平台条件（非 SIMT 平台无下游小 shape 策略），不按维度/dtype 特化。
    // totalVolumeActual 与 eleLen 已由前置 shape 校验保证为正，workBytes 必为正。
    if (isSupportSimt_) {
        return shapeInfo_.totalVolumeActual * eleLen >= GATHER_MIN_GATHER_WORK_BYTES;
    }
    return true;
}

bool DeterministicRanker::Better(const CandidateMetrics& lhs, const CandidateMetrics& rhs) const
{
    if (lhs.rankScore != rhs.rankScore) {
        return lhs.rankScore < rhs.rankScore;
    }
    // laneUtil 量化容差：避免极小的 burst 余量差异压过 tile/outRun/blocks 等主导指标
    if (std::fabs(lhs.laneUtil - rhs.laneUtil) > GATHER_LANE_UTIL_TOLERANCE) {
        return lhs.laneUtil > rhs.laneUtil;
    }
    if (lhs.outBurstScore != rhs.outBurstScore) {
        return lhs.outBurstScore > rhs.outBurstScore;
    }
    if (lhs.tileBytes != rhs.tileBytes) {
        // tile 字节数 10% 以内视为同一档，由 blocks/bankHits 等继续决胜，避免略大 tile 但块数暴涨
        const uint64_t maxTile = std::max(lhs.tileBytes, rhs.tileBytes);
        const uint64_t diff = (lhs.tileBytes > rhs.tileBytes) ? (lhs.tileBytes - rhs.tileBytes) :
                                                                (rhs.tileBytes - lhs.tileBytes);
        if (diff * GATHER_TILE_BYTES_TOLERANCE_SCALE > maxTile) {
            return lhs.tileBytes > rhs.tileBytes;
        }
    }
    if (lhs.totalBlocks != rhs.totalBlocks) {
        return lhs.totalBlocks < rhs.totalBlocks;
    }
    if (lhs.bankMaxHits != rhs.bankMaxHits) {
        return lhs.bankMaxHits < rhs.bankMaxHits;
    }
    if (lhs.phaseCount != rhs.phaseCount) {
        return lhs.phaseCount < rhs.phaseCount;
    }
    if (lhs.indexBytes != rhs.indexBytes) {
        return lhs.indexBytes < rhs.indexBytes;
    }
    if (lhs.cap != rhs.cap) {
        return lhs.cap > rhs.cap;
    }
    if (lhs.inFactor != rhs.inFactor) {
        return lhs.inFactor < rhs.inFactor;
    }
    return lhs.outFactor < rhs.outFactor;
}

// 在给定 UB 派生预算与最大 UB 轴数下调用双切分求解，得到本候选的切分轴/因子
// 与 UB 内轴集合；同时回填轴位置映射、block 轴标记与末轴信息供后续布局评估复用。
bool TransposeGatherStrategy::BuildAxisSet(uint32_t deriveBudget, size_t maxUbAxisCnt, AxisSet& axisSet) const
{
    const int8_t axisCount = static_cast<int8_t>(shapeInfo_.dim);
    const int64_t eleLen = shapeInfo_.eleLenInBytes;
    const int64_t elemPerBlock = std::max<int64_t>(1, static_cast<int64_t>(platformParams_.ubBlockSize) / eleLen);
    uint64_t axisSizes[GATHER_MAX_TRANS_AXIS_NUM] = {0};
    size_t outPermArr[GATHER_MAX_TRANS_AXIS_NUM] = {0};
    for (int8_t axisIndex = 0; axisIndex < axisCount; ++axisIndex) {
        axisSizes[axisIndex] = static_cast<uint64_t>(shapeInfo_.reducedInShape[axisIndex]);
        outPermArr[axisIndex] = static_cast<size_t>(shapeInfo_.reducedPerm[axisIndex]);
    }
    DualSideTiling dual(static_cast<uint32_t>(elemPerBlock), axisSizes, outPermArr, static_cast<size_t>(axisCount),
                        TransposeGather::DST_INVALID_ALIGN_AXIS, static_cast<int16_t>(axisCount - 1), maxUbAxisCnt);
    dual.DoTiling(deriveBudget);
    const int8_t curInAxis = static_cast<int8_t>(dual.inAxis_);
    const int8_t curOutAxis = static_cast<int8_t>(dual.outAxis_);
    axisSet = AxisSet{};
    axisSet.axisCount = axisCount;
    axisSet.eleLen = eleLen;
    axisSet.elemPerBlock = elemPerBlock;
    axisSet.curInAxis = curInAxis;
    axisSet.curOutAxis = curOutAxis;
    axisSet.sameCutAxis = (curInAxis == curOutAxis);
    axisSet.cap = static_cast<int64_t>(maxUbAxisCnt);
    // reducedPerm[输出位置] = 输入轴号；由此反推每个输入轴在输出视图中的位置。
    for (int8_t outputPos = 0; outputPos < axisCount; ++outputPos) {
        axisSet.outPosOfAxis[shapeInfo_.reducedPerm[outputPos]] = outputPos;
    }
    const auto& kernelAxes = dual.KernelAxes();
    for (int8_t axisIndex = 0; axisIndex < axisCount; ++axisIndex) {
        axisSet.blkFlags[axisIndex] = kernelAxes.find(static_cast<size_t>(axisIndex)) != kernelAxes.end();
    }
    // 输入视图按输入轴号升序收集非 block 轴，输出视图按输出位置顺序收集。
    for (int8_t inputAxis = 0; inputAxis < axisCount; ++inputAxis) {
        if (!axisSet.blkFlags[inputAxis]) {
            axisSet.axisAtPos.push_back(inputAxis);
        }
    }
    for (int8_t outputPos = 0; outputPos < axisCount; ++outputPos) {
        const int8_t inputAxis = static_cast<int8_t>(shapeInfo_.reducedPerm[outputPos]);
        if (!axisSet.blkFlags[inputAxis]) {
            axisSet.outOrdered.push_back(inputAxis);
        }
    }
    axisSet.ubAxesCnt = static_cast<int8_t>(axisSet.axisAtPos.size());
    if (axisSet.ubAxesCnt <= 0 || axisSet.ubAxesCnt > GATHER_MAX_UB_AXIS_NUM ||
        axisSet.ubAxesCnt != static_cast<int8_t>(axisSet.outOrdered.size())) {
        return false;
    }
    axisSet.baseIn = std::max<uint32_t>(1, dual.inFactor_);
    axisSet.baseOut = axisSet.sameCutAxis ? axisSet.baseIn : std::max<uint32_t>(1, dual.outFactor_);
    axisSet.inAxisSize = static_cast<uint64_t>(shapeInfo_.reducedInShape[curInAxis]);
    axisSet.outAxisSize = static_cast<uint64_t>(shapeInfo_.reducedInShape[curOutAxis]);
    return true;
}

// 估算指定相位下一个 gather burst 在 UB 各 subbank 槽位上的最大命中次数：
// 把输出线性元素序号按输出轴尺寸还原坐标，映射到输入 UB 元素偏移，再按
// (字节偏移 / subbank stride) % subbank period 统计同槽位冲突；burst 很多时按上限采样，
// 超过 hitsCap 可提前返回（仅用于门禁/排序，不改变生成布局）。
uint32_t TransposeGatherStrategy::CalcPhaseBankMaxHits(const int64_t* inAx, const int64_t* outAx, const int8_t* ubPerm,
                                                       int8_t ubCnt, int8_t inUbInCutPos, int8_t outCutAxisStart,
                                                       int64_t rowPad, int64_t eleLen, int64_t elemPerBlock,
                                                       uint32_t hitsCap, bool allowSample) const
{
    const int64_t vregDataElems = std::max<int64_t>(1, platformParams_.VregDataElems(eleLen));
    const int64_t subbankPeriod = platformParams_.ubSubbankPeriod;
    const int64_t subbankStrideBytes = platformParams_.ubSubbankStrideBytes;
    int64_t inputAxisOffsets[GATHER_MAX_UB_AXIS_NUM] = {};
    int64_t outputStrides[GATHER_MAX_UB_AXIS_NUM + 1] = {};
    CalcPhaseOffsets(inAx, outAx, ubPerm, ubCnt, inUbInCutPos, rowPad, elemPerBlock, inputAxisOffsets, outputStrides);
    const int64_t outRunElems = outputStrides[outCutAxisStart];
    uint32_t maxHits = 0;
    std::vector<uint32_t> slotHits(static_cast<size_t>(subbankPeriod), 0U);
    const int64_t totalBurstCount = std::max<int64_t>(1, Ops::Base::CeilDiv(outRunElems, vregDataElems));
    const bool sampleBursts = allowSample && (hitsCap > 0) && (totalBurstCount > GATHER_BANK_SAMPLE_MAX_BURSTS);
    const int64_t evalBurstCount = sampleBursts ? GATHER_BANK_SAMPLE_MAX_BURSTS : totalBurstCount;
    for (int64_t sampleIndex = 0; sampleIndex < evalBurstCount; ++sampleIndex) {
        int64_t burstIndex = sampleIndex;
        if (sampleBursts) {
            burstIndex = (sampleIndex * (totalBurstCount - 1)) / (GATHER_BANK_SAMPLE_MAX_BURSTS - 1);
        }
        const int64_t burstStartElem = burstIndex * vregDataElems;
        std::fill(slotHits.begin(), slotHits.end(), 0U);
        const int64_t burstLaneCount = std::min<int64_t>(vregDataElems, outRunElems - burstStartElem);
        uint32_t burstMaxHits = 0;
        for (int64_t outElemIndex = burstStartElem; outElemIndex < burstStartElem + burstLaneCount; ++outElemIndex) {
            int64_t linearIndex = 0;
            for (int8_t outputAxisPos = outCutAxisStart; outputAxisPos < ubCnt; ++outputAxisPos) {
                const int64_t axisCoord = (outElemIndex / outputStrides[outputAxisPos + 1]) % outAx[outputAxisPos];
                linearIndex += axisCoord * inputAxisOffsets[outputAxisPos];
            }
            const uint64_t byteOffset = static_cast<uint64_t>(linearIndex) * static_cast<uint64_t>(eleLen);
            const size_t bankSlot = static_cast<size_t>((byteOffset / static_cast<uint64_t>(subbankStrideBytes)) %
                                                        static_cast<uint64_t>(subbankPeriod));
            const uint32_t slotHitCount = ++slotHits[bankSlot];
            if (slotHitCount > burstMaxHits) {
                burstMaxHits = slotHitCount;
                if (hitsCap > 0 && burstMaxHits >= hitsCap) {
                    maxHits = std::max(maxHits, burstMaxHits);
                    return maxHits;
                }
            }
        }
        maxHits = std::max(maxHits, burstMaxHits);
    }
    return maxHits;
}

int64_t TransposeGatherStrategy::CalcBudgetAwareRowPitch(int64_t outRun, int64_t outRows, int8_t outCutPos,
                                                         int64_t eleLen, int64_t elemPerBlock, int64_t dataBudget) const
{
    const int64_t safeElemPerBlock = std::max<int64_t>(1, elemPerBlock);
    const int64_t compactAlign = Ops::Base::CeilAlign(std::max<int64_t>(1, outRun), safeElemPerBlock);
    if (outCutPos <= 0) {
        return compactAlign;
    }
    // BankPeriod 内部已按 max(1, ...) 保正，outRun/outRows/eleLen 由 UB 布局与平台 dtype 保证为正。
    const int64_t bankPeriod = platformParams_.BankPeriod();
    const int64_t rowOddAlignBytes = std::max<int64_t>(eleLen,
                                                       Ops::Base::FloorDiv(bankPeriod, GATHER_HALF_BANK_DIVISOR));
    // outRun 来自 UB 轴布局且 eleLen ≤ 8，outRun * eleLen 受 UB 预算约束，不会溢出 int64。
    if ((compactAlign * eleLen) % bankPeriod != 0) {
        return compactAlign;
    }
    if (outRun * eleLen < rowOddAlignBytes) {
        return compactAlign;
    }
    const int64_t elemsPerUnit = std::max<int64_t>(1, Ops::Base::FloorDiv(rowOddAlignBytes, eleLen));
    int64_t units = Ops::Base::CeilDiv(compactAlign, elemsPerUnit);
    if (units % GATHER_PARITY_MODULUS == 0) {
        ++units;
    }
    // units * elemsPerUnit 仅在 compactAlign 基础上增加不超过 2 个对齐单元，远小于 int64 上界。
    int64_t oddAlign = units * elemsPerUnit;
    // 行距字节需保持 UB block 对齐（oddAlign * eleLen % ubBlock == 0），
    // 对齐后再以新的 oddAlign 重新评估 pad 膨胀与预算约束。
    if (oddAlign % safeElemPerBlock != 0) {
        oddAlign = Ops::Base::CeilAlign(oddAlign, safeElemPerBlock);
    }
    const int64_t padElems = oddAlign - outRun;
    const int64_t maxRatio = heuristics_.rowPadMaxRatio;
    const bool tooMuchPad = (maxRatio > 0) ? (padElems > Ops::Base::FloorDiv(outRun, maxRatio)) : false;
    // outRows * outRun * eleLen 受 UB 预算约束，oddAlign 仅增加少量对齐单元，乘积不会溢出 int64。
    const bool overBudget = outRows * oddAlign * eleLen > dataBudget;
    if (oddAlign > compactAlign && oddAlign % safeElemPerBlock == 0 && !tooMuchPad && !overBudget) {
        return oddAlign;
    }
    return compactAlign;
}

bool TransposeGatherStrategy::IsRowPadEligible(const UbSplitInfo& ubLayout, const AxisSet& axisSet,
                                               const std::vector<int8_t>& axisAtPos) const
{
    const int8_t ubAxisCount = ubLayout.ubAxesCnt;
    const int8_t axisCount = axisSet.axisCount;
    if (ubAxisCount < GATHER_DIM_COUNT_2 || ubAxisCount > GATHER_MAX_ROW_PAD_AXIS_COUNT) {
        return false;
    }
    const int8_t lastAxisPos = static_cast<int8_t>(ubAxisCount - 1);
    const int8_t lastInputAxis = static_cast<int8_t>(axisCount - 1);
    if (axisAtPos[lastAxisPos] != lastInputAxis ||
        ubLayout.inUbAxes[lastAxisPos] != static_cast<int32_t>(shapeInfo_.reducedInShape[axisCount - 1])) {
        return false;
    }
    if (axisSet.curInAxis == lastInputAxis || axisSet.curOutAxis == lastInputAxis) {
        return false;
    }
    const int8_t outputTailAxis = static_cast<int8_t>(shapeInfo_.reducedPerm[axisCount - 1]);
    int8_t outputTailAxisPos = -1;
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        if (axisAtPos[ubAxisPos] == outputTailAxis) {
            outputTailAxisPos = ubAxisPos;
            break;
        }
    }
    return outputTailAxisPos >= 0 && outputTailAxisPos < lastAxisPos;
}

void TransposeGatherStrategy::ApplyRowPadStrides(const AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                                                 UbSplitInfo& ubLayout, int64_t pad) const
{
    ubLayout.inRowPadElems = static_cast<int32_t>(std::max<int64_t>(0, pad));
    ubLayout.inPadOuterSrcStride0 = 0;
    ubLayout.inPadOuterSrcStride1 = 0;
    ubLayout.inRowPadRowSrcStride = 0;
    if (pad <= 0) {
        return;
    }
    const int8_t lastAxisPos = static_cast<int8_t>(ubLayout.ubAxesCnt - 1);
    const int8_t axisCount = axisSet.axisCount;
    ubLayout.inRowPadRowSrcStride = CalcShapeSize(shapeInfo_.reducedInShape,
                                                  static_cast<int64_t>(axisAtPos[lastAxisPos - 1]) + 1, axisCount);
    if (lastAxisPos >= GATHER_DIM_COUNT_2) {
        ubLayout.inPadOuterSrcStride0 = CalcShapeSize(
            shapeInfo_.reducedInShape, static_cast<int64_t>(axisAtPos[lastAxisPos - GATHER_AXIS_INDEX_2]) + 1,
            axisCount);
    }
    if (lastAxisPos >= GATHER_DIM_COUNT_3) {
        ubLayout.inPadOuterSrcStride1 = CalcShapeSize(
            shapeInfo_.reducedInShape, static_cast<int64_t>(axisAtPos[lastAxisPos - GATHER_AXIS_INDEX_3]) + 1,
            axisCount);
    }
}

bool TransposeGatherStrategy::CheckViewLevelAndContiguousRuns(const AxisSet& axisSet,
                                                              const std::vector<int8_t>& axisAtPos,
                                                              const UbSplitInfo& ubLayout, uint8_t& failStage) const
{
    const int8_t ubAxisCount = ubLayout.ubAxesCnt;
    const int8_t shapeDim = axisSet.axisCount;
    // 切轴位置必须已正确回填（避免以 GATHER_INVALID_CUT_POS(-1) 作为循环边界或数组下标）。
    if (ubAxisCount <= 0 || ubAxisCount > GATHER_MAX_UB_AXIS_NUM || ubLayout.inUbInCutPos < 0 ||
        ubLayout.inUbOutCutPos < 0 || ubLayout.outUbInCutPos < 0 || ubLayout.outUbOutCutPos < 0 ||
        ubLayout.inUbInCutPos >= ubAxisCount || ubLayout.inUbOutCutPos >= ubAxisCount ||
        ubLayout.outUbInCutPos >= ubAxisCount || ubLayout.outUbOutCutPos >= ubAxisCount ||
        static_cast<int8_t>(axisAtPos.size()) < ubAxisCount || ubLayout.inRowPadElems < 0) {
        failStage = GATHER_STAGE_VIEW_LEVEL;
        return false;
    }
    // UB 轴 extent 由 InitUbSplitAxes 按合法 shape/切分因子填充（均为正），且 UB 预算保证
    // tile 元素数远小于 int32 上界，此处不再重复校验 extent 上界及行尾 pad 相加溢出。
    // 输出/输入切轴位置关系不在此硬拒：Kernel 的搬入/搬出参数按实际 cut position 生成，
    // 只要循环层数/索引维数/连续段满足即可表达（借轴后 outUbInCutPos>outUbOutCutPos 也可合法）。
    if (ubLayout.inUbInCutPos > GATHER_MAX_COPY_LOOP_LEVELS || ubLayout.outUbOutCutPos > GATHER_MAX_COPY_LOOP_LEVELS ||
        ubAxisCount - ubLayout.outUbOutCutPos > GATHER_MAX_GATHER_INDEX_DIMS) {
        failStage = GATHER_STAGE_VIEW_LEVEL;
        return false;
    }
    // 校验输入侧 UB 内切分轴之后的连续轴在 GM 中保持紧凑（步长等于已覆盖的内轴元素数）。
    int64_t inExpectedStride = 1;
    for (int8_t ubAxisPos = static_cast<int8_t>(ubAxisCount - 1); ubAxisPos >= ubLayout.inUbInCutPos; --ubAxisPos) {
        const int64_t gmStride = CalcShapeSize(shapeInfo_.reducedInShape, axisAtPos[ubAxisPos] + 1, shapeDim);
        if (gmStride != inExpectedStride) {
            failStage = GATHER_STAGE_VIEW_LEVEL;
            return false;
        }
        inExpectedStride *= ubLayout.inUbAxes[ubAxisPos];
    }
    // 输出侧同理：从输出尾轴向切分轴方向校验 GM 行跨步与已覆盖输出轴长度一致。
    int64_t outExpectedStride = 1;
    for (int8_t ubAxisPos = static_cast<int8_t>(ubAxisCount - 1); ubAxisPos >= ubLayout.outUbOutCutPos; --ubAxisPos) {
        const int8_t outAxis = axisSet.outPosOfAxis[axisSet.outOrdered[ubAxisPos]];
        const int64_t gmStride = CalcShapeSize(shapeInfo_.reducedOutShape, outAxis + 1, shapeDim);
        if (gmStride != outExpectedStride) {
            failStage = GATHER_STAGE_VIEW_LEVEL;
            return false;
        }
        outExpectedStride *= ubLayout.outUbAxes[ubAxisPos];
    }
    return true;
}

int64_t TransposeGatherStrategy::CalcInUbBytesExact(const AxisSet& axisSet, const UbSplitInfo& ubLayout) const
{
    const int8_t ubAxisCount = ubLayout.ubAxesCnt;
    const int64_t elemBytes = axisSet.eleLen;
    const int8_t lastAxisPos = static_cast<int8_t>(ubAxisCount - 1);
    if (ubLayout.inRowPadElems > 0) {
        int64_t inElems = 1;
        for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
            inElems *= InExtentAt(ubLayout, ubAxisPos, lastAxisPos);
        }
        return inElems * elemBytes;
    }
    if (ubLayout.inUbInCutPos >= GATHER_DIM_COUNT_2) {
        // 切分轴之前的外层轴各自整轴搬运，切分轴及之后的内轴按 UB block 对齐后一次连续搬入。
        int64_t outerProd = 1;
        for (int8_t ubAxisPos = 0; ubAxisPos < ubLayout.inUbInCutPos - 1; ++ubAxisPos) {
            outerProd *= ubLayout.inUbAxes[ubAxisPos];
        }
        int64_t innerRun = 1;
        for (int8_t ubAxisPos = static_cast<int8_t>(ubLayout.inUbInCutPos - 1); ubAxisPos < ubAxisCount; ++ubAxisPos) {
            innerRun *= ubLayout.inUbAxes[ubAxisPos];
        }
        const int64_t innerBytes = Ops::Base::CeilAlign(innerRun * elemBytes,
                                                        static_cast<int64_t>(platformParams_.ubBlockSize));
        return outerProd * innerBytes;
    }
    int64_t inElems = 1;
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        inElems *= ubLayout.inUbAxes[ubAxisPos];
    }
    return inElems * elemBytes;
}

int64_t TransposeGatherStrategy::CalcIndexNeed(const UbSplitInfo& ubLayout, int64_t eleLen, int64_t indexBytes,
                                               bool hasInTail, bool hasOutTail, int64_t inTailFactor,
                                               int64_t outTailFactor, int64_t* phaseOffsetElems,
                                               int64_t& phaseCount) const
{
    const int64_t vlData = platformParams_.VregDataElems(eleLen);
    const int64_t vlIdx = platformParams_.VregIndexElems(indexBytes);
    // 统一预生成所有可达相位索引：每相位按实际终点生成独立槽，槽大小与绝对起始地址均按
    // GATHER_INDEX_SLOT_ALIGN_BYTES 对齐；不可达相位槽偏移置 0。
    for (int64_t phaseOffsetIndex = 0; phaseOffsetIndex < GATHER_PHASE_COUNT; ++phaseOffsetIndex) {
        phaseOffsetElems[phaseOffsetIndex] = 0;
    }
    int64_t totalBytes = 0;
    int64_t nextOffsetBytes = 0;
    phaseCount = 0;
    for (int64_t phaseId = GATHER_PHASE_MAIN; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        if (!IsTailPhaseReachable(phaseId, hasInTail, hasOutTail) && phaseId != GATHER_PHASE_MAIN) {
            continue;
        }
        const int64_t entries = CalcIndexPhaseEnd(ubLayout, vlData, vlIdx, phaseId, inTailFactor, outTailFactor);
        const int64_t slotBytes = Ops::Base::CeilAlign(entries * indexBytes, GATHER_INDEX_SLOT_ALIGN_BYTES);
        phaseOffsetElems[phaseId] = Ops::Base::FloorDiv(nextOffsetBytes, indexBytes);
        nextOffsetBytes += slotBytes;
        totalBytes += slotBytes;
        ++phaseCount;
    }
    return totalBytes;
}

int64_t TransposeGatherStrategy::CalcBankMaxHits(const UbSplitInfo& ubLayout, int64_t eleLen, int64_t elemPerBlock,
                                                 bool hasInTail, bool hasOutTail, int64_t inTailFactor,
                                                 int64_t outTailFactor, int64_t rowPad, uint32_t hitsCap,
                                                 bool allowSample) const
{
    const int8_t ubAxisCount = ubLayout.ubAxesCnt;
    int64_t baseInAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    int64_t baseOutAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        baseInAxes[ubAxisPos] = ubLayout.inUbAxes[ubAxisPos];
        baseOutAxes[ubAxisPos] = ubLayout.outUbAxes[ubAxisPos];
    }
    int64_t maxHits = CalcPhaseBankMaxHits(baseInAxes, baseOutAxes, ubLayout.ubPerm, ubAxisCount, ubLayout.inUbInCutPos,
                                           ubLayout.outUbOutCutPos, rowPad, eleLen, elemPerBlock, hitsCap, allowSample);
    if (hitsCap > 0 && maxHits >= static_cast<int64_t>(hitsCap)) {
        return maxHits;
    }
    // 尾块相位（inTail/outTail/双尾）逐个检查，任一相位超 cap 即可提前返回
    for (int64_t phaseId = GATHER_PHASE_IN_TAIL; phaseId <= GATHER_PHASE_BOTH_TAIL; ++phaseId) {
        if (!IsTailPhaseReachable(phaseId, hasInTail, hasOutTail)) {
            continue;
        }
        if (hitsCap > 0 && maxHits >= static_cast<int64_t>(hitsCap)) {
            break;
        }
        int64_t inPhaseAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
        int64_t outPhaseAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
        std::copy(baseInAxes, baseInAxes + GATHER_MAX_UB_AXIS_NUM, inPhaseAxes);
        std::copy(baseOutAxes, baseOutAxes + GATHER_MAX_UB_AXIS_NUM, outPhaseAxes);
        ApplyTailPhaseAxes(ubLayout, phaseId, inTailFactor, outTailFactor, inPhaseAxes, outPhaseAxes);
        const int64_t phaseHits = CalcPhaseBankMaxHits(inPhaseAxes, outPhaseAxes, ubLayout.ubPerm, ubAxisCount,
                                                       ubLayout.inUbInCutPos, ubLayout.outUbOutCutPos, rowPad, eleLen,
                                                       elemPerBlock, hitsCap, allowSample);
        maxHits = std::max(maxHits, phaseHits);
    }
    return maxHits;
}

void TransposeGatherStrategy::CalcUbStride(const AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                                           UbSplitInfo& ubLayout) const
{
    const int8_t axisCount = axisSet.axisCount;
    int64_t* inStrideSlots[GATHER_MAX_COPY_LOOP_LEVELS] = {&ubLayout.axis0InSrcStride, &ubLayout.axis1InSrcStride,
                                                           &ubLayout.axis2InSrcStride};
    for (int8_t loopLevel = 0; loopLevel < GATHER_MAX_COPY_LOOP_LEVELS; ++loopLevel) {
        const int8_t ubAxisPos = static_cast<int8_t>(ubLayout.inUbInCutPos - 1 - loopLevel);
        *inStrideSlots[loopLevel] = (ubAxisPos >= 0) ?
                                        CalcShapeSize(shapeInfo_.reducedInShape, axisAtPos[ubAxisPos] + 1, axisCount) :
                                        0;
    }
    int64_t* outStrideSlots[GATHER_MAX_COPY_LOOP_LEVELS] = {&ubLayout.axis0OutDstStride, &ubLayout.axis1OutDstStride,
                                                            &ubLayout.axis2OutDstStride};
    for (int8_t loopLevel = 0; loopLevel < GATHER_MAX_COPY_LOOP_LEVELS; ++loopLevel) {
        const int8_t outUbAxisPos = static_cast<int8_t>(ubLayout.outUbOutCutPos - 1 - loopLevel);
        *outStrideSlots[loopLevel] = (outUbAxisPos >= 0) ?
                                         CalcShapeSize(shapeInfo_.reducedOutShape,
                                                       axisSet.outPosOfAxis[axisSet.outOrdered[outUbAxisPos]] + 1,
                                                       axisCount) :
                                         0;
    }
}

bool TransposeGatherStrategy::CheckLayoutCopyParamGates(const AxisSet& axisSet, const UbSplitInfo& ubLayout,
                                                        int64_t eleLen, int64_t pitch, int64_t effectiveBudget,
                                                        uint8_t& failStage) const
{
    // UB 侧 copy 参数对齐门禁：4 个数据槽 + 索引槽基址（由 effectiveBudget 推算）、输出行距与
    // rowPad 行宽都须按 UB block 对齐，保证 kernel LocalTensor 基址、UB 侧 src/dstStride 可整除 block。
    // GM 起始偏移与 GM 跨步不要求 32B 对齐（DataCopyPad 支持非对齐 GM 偏移），此处只做非负与溢出检查。
    const int64_t ubBlockBytes = std::max<int64_t>(1, platformParams_.ubBlockSize);
    if (effectiveBudget <= 0 || effectiveBudget % ubBlockBytes != 0) {
        failStage = GATHER_STAGE_MTE_GATE;
        return false;
    }
    const int64_t elemPerBlock = std::max<int64_t>(1, axisSet.elemPerBlock);
    if (pitch <= 0 || pitch % elemPerBlock != 0) {
        failStage = GATHER_STAGE_MTE_GATE;
        return false;
    }
    if (ubLayout.inRowPadElems > 0) {
        if (ubLayout.ubAxesCnt < GATHER_DIM_COUNT_2 || ubLayout.inRowPadRowSrcStride < 0) {
            failStage = GATHER_STAGE_MTE_GATE;
            return false;
        }
        const int64_t rowCols = ubLayout.inUbAxes[ubLayout.ubAxesCnt - 1];
        int64_t rowSrcBytes = 0;
        if (rowCols <= 0 || ubLayout.inRowPadRowSrcStride < rowCols ||
            __builtin_mul_overflow(ubLayout.inRowPadRowSrcStride, eleLen, &rowSrcBytes)) {
            failStage = GATHER_STAGE_MTE_GATE;
            return false;
        }
        // kernel 以 (paddedRowBytes - rowBytes) / ubBlock 换算 dstStride，rowPad 后行宽须按 block 对齐。
        const int64_t paddedRowBytes = (rowCols + ubLayout.inRowPadElems) * eleLen;
        if (paddedRowBytes % ubBlockBytes != 0) {
            failStage = GATHER_STAGE_MTE_GATE;
            return false;
        }
    }
    const int64_t gmStrides[] = {
        ubLayout.axis0InSrcStride,     ubLayout.axis1InSrcStride,     ubLayout.axis2InSrcStride,
        ubLayout.axis0OutDstStride,    ubLayout.axis1OutDstStride,    ubLayout.axis2OutDstStride,
        ubLayout.inPadOuterSrcStride0, ubLayout.inPadOuterSrcStride1, ubLayout.inRowPadRowSrcStride};
    for (int64_t stride : gmStrides) {
        int64_t strideBytes = 0;
        if (stride < 0 || __builtin_mul_overflow(stride, eleLen, &strideBytes)) {
            failStage = GATHER_STAGE_MTE_GATE;
            return false;
        }
    }
    return true;
}

void TransposeGatherStrategy::BuildBlockSplitInfo(const CandidateMetrics& metrics, BlockSplitInfo& blk,
                                                  int64_t& usedCoreCnt) const
{
    blk = BlockSplitInfo{};
    const int8_t axisCount = static_cast<int8_t>(shapeInfo_.dim);
    int8_t outputPosOfAxis[GATHER_MAX_TRANS_AXIS_NUM] = {0};
    for (int8_t outputPos = 0; outputPos < axisCount; ++outputPos) {
        outputPosOfAxis[shapeInfo_.reducedPerm[outputPos]] = outputPos;
    }
    int64_t totalElems = 1;
    for (int8_t axisIndex = 0; axisIndex < axisCount; ++axisIndex) {
        int64_t axisFactor = 1;
        if (axisIndex == metrics.inCutAxis && metrics.ub.inUbCutAxisSize != metrics.ub.inUbCutAxisFactor) {
            axisFactor = metrics.ub.inUbCutAxisFactor;
            if (metrics.ub.inUbCutAxisSize % axisFactor != 0) {
                blk.blkInUbCutPos = blk.blkAxesCnt;
            }
        } else if (axisIndex == metrics.outCutAxis && axisIndex != metrics.inCutAxis &&
                   metrics.ub.outUbCutAxisSize != metrics.ub.outUbCutAxisFactor) {
            axisFactor = metrics.ub.outUbCutAxisFactor;
            if (metrics.ub.outUbCutAxisSize % axisFactor != 0) {
                blk.blkOutUbCutPos = blk.blkAxesCnt;
            }
        } else if (IsBlkAxis(axisIndex, metrics.blkFlags)) {
            axisFactor = 1;
        } else {
            continue;
        }
        const int64_t axisLpSize = Ops::Base::CeilDiv(shapeInfo_.reducedInShape[axisIndex], axisFactor);
        const int8_t axisSlot = blk.blkAxesCnt++;
        blk.blkAxes[axisSlot] = axisLpSize;
        blk.blkAxesInAOffset[axisSlot] = CalcShapeSize(shapeInfo_.reducedInShape, axisIndex + 1, axisCount) *
                                         axisFactor;
        blk.blkAxesOutAOffset[axisSlot] = CalcShapeSize(shapeInfo_.reducedOutShape, outputPosOfAxis[axisIndex] + 1,
                                                        axisCount) *
                                          axisFactor;
        // 各 block 轴长度为完整 shape 轴的切分/整轴结果（轴长/因子均为正，axisLpSize ≥ 1），
        // 总块数不超过总元素数；shape 总元素/字节数已由主类校验限制在 int64 内，乘积不会溢出。
        totalElems *= axisLpSize;
    }
    const int64_t coreNum = std::max<int64_t>(1, platformParams_.coreNum > 0 ? platformParams_.coreNum : coreNum_);
    usedCoreCnt = std::max<int64_t>(1, std::min<int64_t>(totalElems, coreNum));
    blk.usedCoreCnt = static_cast<uint32_t>(usedCoreCnt);
    blk.blkFactor = Ops::Base::FloorDiv(totalElems, usedCoreCnt);
    blk.blkTailFactor = totalElems - blk.blkFactor * usedCoreCnt;
}

bool TransposeGatherStrategy::InitUbSplitForLayout(const AxisSet& axisSet, bool borrow, uint32_t inFactor,
                                                   uint32_t outFactor, UbSplitInfo& ubLayout,
                                                   std::vector<int8_t>& axisAtPos, uint8_t& failStage) const
{
    ubLayout = UbSplitInfo{};
    const int8_t ubAxisCount = axisSet.ubAxesCnt;
    ubLayout.ubAxesCnt = ubAxisCount;
    // 切分因子/轴 extent 受 UB 预算约束，无需在此重复做 int32 上界校验（依据见 InitUbSplitAxes）。
    InitUbSplitAxes(axisSet, inFactor, outFactor, shapeInfo_.reducedInShape, ubLayout);
    axisAtPos = axisSet.axisAtPos;
    int8_t axisPosInUb[GATHER_MAX_TRANS_AXIS_NUM] = {0};
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        axisPosInUb[axisAtPos[ubAxisPos]] = ubAxisPos;
    }
    ubLayout.inUbCutAxisSize = shapeInfo_.reducedInShape[axisSet.curInAxis];
    ubLayout.outUbCutAxisSize = shapeInfo_.reducedInShape[axisSet.curOutAxis];
    ubLayout.inUbCutAxisFactor = static_cast<int32_t>(inFactor);
    ubLayout.outUbCutAxisFactor = static_cast<int32_t>(axisSet.sameCutAxis ? inFactor : outFactor);
    if (borrow) {
        // 借轴：若输出尾轴位于输入切分轴外侧，把它移到紧邻输入切分轴的位置以缩短内层连续段。
        const int8_t axisCount = axisSet.axisCount;
        const int8_t tailAxis = static_cast<int8_t>(shapeInfo_.reducedPerm[axisCount - 1]);
        const int8_t tailAxisPos = axisPosInUb[tailAxis];
        const int8_t targetAxisPos = static_cast<int8_t>(axisPosInUb[axisSet.curInAxis] - 1);
        if (targetAxisPos >= 0 && tailAxisPos >= 0 && tailAxisPos < targetAxisPos) {
            const int32_t movedExtent = ubLayout.inUbAxes[tailAxisPos];
            for (int8_t ubAxisPos = tailAxisPos; ubAxisPos < targetAxisPos; ++ubAxisPos) {
                axisAtPos[ubAxisPos] = axisAtPos[ubAxisPos + 1];
                ubLayout.inUbAxes[ubAxisPos] = ubLayout.inUbAxes[ubAxisPos + 1];
                axisPosInUb[axisAtPos[ubAxisPos]] = ubAxisPos;
            }
            axisAtPos[targetAxisPos] = tailAxis;
            ubLayout.inUbAxes[targetAxisPos] = movedExtent;
            axisPosInUb[tailAxis] = targetAxisPos;
        }
    }
    if (!FillUbCutPositions(axisSet, axisPosInUb, ubLayout)) {
        failStage = GATHER_STAGE_VIEW_LEVEL;
        return false;
    }
    return CheckViewLevelAndContiguousRuns(axisSet, axisAtPos, ubLayout, failStage);
}

void TransposeGatherStrategy::CalcPhaseStats(const UbSplitInfo& ubLayout, int64_t eleLen, int64_t vlData,
                                             int64_t ubBlockBytes, bool hasInTail, bool hasOutTail,
                                             int64_t inTailFactor, int64_t outTailFactor, int64_t inCutBlocksTotal,
                                             int64_t outCutBlocksTotal, CandidateMetrics& metrics) const
{
    const double inTailFrac = hasInTail ? (1.0 / static_cast<double>(inCutBlocksTotal)) : 0.0;
    const double outTailFrac = hasOutTail ? (1.0 / static_cast<double>(outCutBlocksTotal)) : 0.0;
    // 四个相位：主块 / in 尾 / out 尾 / 双尾；相位权重按切分块数占比估算
    const double phaseFrac[GATHER_PHASE_COUNT] = {
        (1.0 - inTailFrac) * (1.0 - outTailFrac),
        inTailFrac * (1.0 - outTailFrac),
        (1.0 - inTailFrac) * outTailFrac,
        inTailFrac * outTailFrac,
    };
    PhaseCostAccum costAccum;
    for (int phaseId = GATHER_PHASE_MAIN; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        if (!IsTailPhaseReachable(phaseId, hasInTail, hasOutTail) || phaseFrac[phaseId] <= 0.0) {
            continue;
        }
        AccumulatePhaseCost(ubLayout, phaseId, eleLen, vlData, ubBlockBytes, inTailFactor, outTailFactor,
                            phaseFrac[phaseId], costAccum);
    }
    metrics.inRunBytes = costAccum.mainInRunBytes;
    metrics.inRows = costAccum.mainInRows;
    metrics.inSegAvg = costAccum.inSegAvg;
    metrics.outSegAvg = costAccum.outSegAvg;
    metrics.vfBurstAvg = costAccum.vfAvg;
    const double avgBlocksPerCore = static_cast<double>(metrics.totalBlocks) /
                                    static_cast<double>(std::max<int64_t>(1, metrics.usedCores));
    metrics.vfBurstAvgCore = costAccum.vfAvg * avgBlocksPerCore;
    metrics.tailBlockFrac = (hasInTail || hasOutTail) ? (1.0 - phaseFrac[GATHER_PHASE_MAIN]) : 0.0;
    double tailRatioMin = 1.0;
    if (hasInTail) {
        tailRatioMin = std::min(tailRatioMin, static_cast<double>(inTailFactor) /
                                                  static_cast<double>(std::max<int64_t>(1, metrics.inFactor)));
    }
    if (hasOutTail) {
        tailRatioMin = std::min(tailRatioMin, static_cast<double>(outTailFactor) /
                                                  static_cast<double>(std::max<int64_t>(1, metrics.outFactor)));
    }
    metrics.tailRatioMin = tailRatioMin;
}

void TransposeGatherStrategy::CalcRankScore(int64_t idealHits, int64_t coreNum, int64_t maxBlocksPerCore,
                                            CandidateMetrics& metrics) const
{
    const double avgBlocksPerCore = static_cast<double>(metrics.totalBlocks) /
                                    static_cast<double>(std::max<int64_t>(1, metrics.usedCores));
    const double coreNumD = static_cast<double>(std::max<int64_t>(1, coreNum));
    metrics.underUtil = std::max(0.0, GATHER_RANK_UNDER_UTIL_BASE - static_cast<double>(metrics.usedCores) / coreNumD);
    const int64_t bankReplayThreshold = GATHER_RANK_BANK_REPLAY_THRESHOLD_MULT *
                                        std::max<int64_t>(idealHits, GATHER_RANK_BANK_REPLAY_MIN_IDEAL_HITS);
    const int64_t bankReplayExcess = std::max<int64_t>(0, metrics.bankMaxHits - bankReplayThreshold);
    double score = metrics.vfBurstAvgCore;
    score += GATHER_RANK_IN_SEG_WEIGHT * metrics.inSegAvg * avgBlocksPerCore;
    score += GATHER_RANK_OUT_SEG_WEIGHT * metrics.outSegAvg * avgBlocksPerCore;
    score += GATHER_RANK_BLOCK_WEIGHT * avgBlocksPerCore;
    if (metrics.tailBlockFrac > 0.0) {
        score += GATHER_RANK_TAIL_WEIGHT * avgBlocksPerCore * metrics.tailBlockFrac * (1.0 - metrics.tailRatioMin);
    }
    score += GATHER_RANK_BANK_REPLAY_WEIGHT * static_cast<double>(bankReplayExcess);
    score += GATHER_RANK_UNDER_UTIL_WEIGHT * metrics.underUtil * metrics.vfBurstAvgCore;
    score += GATHER_RANK_PHASE_WEIGHT * static_cast<double>(metrics.phaseCount) * avgBlocksPerCore;
    score += GATHER_RANK_SEG_BALANCE_WEIGHT * std::fabs(metrics.inSegAvg - metrics.outSegAvg) * avgBlocksPerCore;
    const int64_t ubSize = std::max<int64_t>(1, platformParams_.ubSize);
    const int64_t tileSoftCap = ubSize / std::max<int64_t>(1, GATHER_RANK_TILE_SOFT_CAP_DIVISOR);
    if (metrics.tileBytes > static_cast<uint64_t>(tileSoftCap)) {
        score += GATHER_RANK_TILE_SOFT_CAP_WEIGHT *
                 static_cast<double>(static_cast<int64_t>(metrics.tileBytes) - tileSoftCap) /
                 GATHER_RANK_TILE_OVER_CAP_DIVISOR;
    }
    metrics.rawRankScore = SaturatingRoundScore(score * GATHER_RANK_SCORE_SCALE);
    score = ApplyWavePenalty(score, metrics, avgBlocksPerCore, maxBlocksPerCore, heuristics_);
    metrics.rankScore = SaturatingRoundScore(score * GATHER_RANK_SCORE_SCALE);
    double legacyScore = metrics.vfBurstAvgCore + GATHER_RANK_IN_SEG_WEIGHT * metrics.inSegAvg * avgBlocksPerCore +
                         GATHER_RANK_OUT_SEG_WEIGHT * metrics.outSegAvg * avgBlocksPerCore +
                         GATHER_RANK_BLOCK_WEIGHT * avgBlocksPerCore;
    if (metrics.tailBlockFrac > 0.0) {
        legacyScore += GATHER_LEGACY_RANK_TAIL_WEIGHT * avgBlocksPerCore * metrics.tailBlockFrac *
                       (1.0 + (1.0 - metrics.tailRatioMin));
    }
    legacyScore += GATHER_RANK_BANK_REPLAY_WEIGHT * static_cast<double>(bankReplayExcess);
    legacyScore += GATHER_RANK_UNDER_UTIL_WEIGHT * metrics.underUtil * metrics.vfBurstAvgCore;
    legacyScore = ApplyWavePenalty(legacyScore, metrics, avgBlocksPerCore, maxBlocksPerCore, heuristics_);
    metrics.legacyRankScore = SaturatingRoundScore(legacyScore * GATHER_RANK_SCORE_SCALE);
}

bool TransposeGatherStrategy::CheckLayoutBudgetGates(int64_t inUbBytes, int64_t inUbElems, int64_t outRows,
                                                     int64_t pitch, int64_t effectiveBudget, int64_t indexBytes,
                                                     int64_t eleLen, uint8_t& failStage) const
{
    // inUbBytes/outRows/pitch/eleLen 由 UB 轴布局与平台 eleLen 保证为正，此处仅保留预算门禁。
    if (inUbBytes > effectiveBudget) {
        failStage = GATHER_STAGE_INPUT_UB;
        return false;
    }
    if (indexBytes == GATHER_INDEX_MIN_BYTES && inUbElems > GATHER_MAX_DATA_TENSOR_ELEMS_IDX_B2) {
        failStage = GATHER_STAGE_INDEX_BUF;
        return false;
    }
    int64_t outRowBytes = 0;
    int64_t outUbBytes = 0;
    if (__builtin_mul_overflow(outRows, pitch, &outRowBytes) ||
        __builtin_mul_overflow(outRowBytes, eleLen, &outUbBytes) || outUbBytes > effectiveBudget) {
        failStage = GATHER_STAGE_OUTPUT_UB;
        return false;
    }
    return true;
}

bool TransposeGatherStrategy::CheckLayoutUint16Gates(const UbSplitInfo& ubLayout, const CandidateMetrics& metrics,
                                                     int64_t eleLen, uint8_t& failStage) const
{
    // 与最终 TilingData 校验（ValidateTilingDataFields）共用同一份 uint16 门禁实现，避免两处口径漂移。
    if (ValidateUint16CopyFields(ubLayout, metrics, platformParams_, eleLen)) {
        return true;
    }
    failStage = GATHER_STAGE_MTE_GATE;
    return false;
}

bool TransposeGatherStrategy::CheckLayoutResourceGates(const AxisSet& axisSet, const UbSplitInfo& ubLayout,
                                                       int64_t inUbBytes, int64_t inUbElems, int64_t outRows,
                                                       int64_t pitch, int64_t effectiveBudget, int64_t indexBytes,
                                                       CandidateMetrics& metrics, uint8_t& failStage) const
{
    const int64_t eleLen = axisSet.eleLen;
    if (!CheckLayoutBudgetGates(inUbBytes, inUbElems, outRows, pitch, effectiveBudget, indexBytes, eleLen, failStage)) {
        return false;
    }
    if (!CheckLayoutUint16Gates(ubLayout, metrics, eleLen, failStage)) {
        return false;
    }
    return CheckLayoutCopyParamGates(axisSet, ubLayout, eleLen, pitch, effectiveBudget, failStage);
}

void TransposeGatherStrategy::ComputeBankAndBlocks(const AxisSet& axisSet, UbSplitInfo& ubLayout,
                                                   const std::vector<int8_t>& axisAtPos, int64_t eleLen,
                                                   int64_t elemPerBlock, int64_t idealHits, int64_t coreNum,
                                                   bool hasInTail, bool hasOutTail, int64_t inTailFactor,
                                                   int64_t outTailFactor, int64_t pad, CandidateMetrics& metrics) const
{
    CalcUbStride(axisSet, axisAtPos, ubLayout);
    metrics.ub = ubLayout;
    const int64_t slotLimitEarly = heuristics_.bankReplayLimit * idealHits;
    // 两个模式都用 slotLimit+1 作为提前返回上限：仅用于门禁判定，超过即可停止统计；
    // exact 模式关闭 burst 采样以保证 bank 结果精确，普通模式采样以控制评估开销。
    const uint32_t bankHitsCap = static_cast<uint32_t>(std::min<int64_t>(slotLimitEarly + 1, UINT32_MAX));
    const bool allowBankSample = !exactBankMode_;
    const int64_t bankMaxHits = CalcBankMaxHits(ubLayout, eleLen, elemPerBlock, hasInTail, hasOutTail, inTailFactor,
                                                outTailFactor, pad, bankHitsCap, allowBankSample);
    metrics.bankMaxHits = bankMaxHits;
    BuildBlockSplitInfo(metrics, metrics.blk, metrics.usedCores);
    metrics.totalBlocks = 1;
    for (int8_t blockAxisPos = 0; blockAxisPos < metrics.blk.blkAxesCnt; ++blockAxisPos) {
        metrics.totalBlocks *= metrics.blk.blkAxes[blockAxisPos];
    }
    metrics.blkFactor = metrics.blk.blkFactor;
    metrics.blkTailFactor = metrics.blk.blkTailFactor;
    metrics.fallbackCore = static_cast<int64_t>(metrics.usedCores) * GATHER_CORE_COUNT_GATE_MULTIPLIER < coreNum;
}

bool TransposeGatherStrategy::FinalizeLayoutCandidate(const AxisSet& axisSet, const UbSplitInfo& ubLayout,
                                                      int64_t eleLen, int64_t vlData, int64_t idealHits,
                                                      int64_t coreNum, bool hasInTail, bool hasOutTail,
                                                      int64_t inTailFactor, int64_t outTailFactor, int64_t inSize,
                                                      int64_t outSize, int64_t maxBlocksPerCore, uint8_t& failStage,
                                                      CandidateMetrics& metrics) const
{
    const int64_t inCutBlocksTotal = std::max<int64_t>(
        1, Ops::Base::CeilDiv(inSize, static_cast<int64_t>(metrics.inFactor)));
    const int64_t outCutBlocksTotal = axisSet.sameCutAxis ?
                                          inCutBlocksTotal :
                                          std::max<int64_t>(
                                              1, Ops::Base::CeilDiv(outSize, static_cast<int64_t>(metrics.outFactor)));
    const int64_t ubBlockBytes = std::max<int64_t>(1, platformParams_.ubBlockSize);
    CalcPhaseStats(ubLayout, eleLen, vlData, ubBlockBytes, hasInTail, hasOutTail, inTailFactor, outTailFactor,
                   inCutBlocksTotal, outCutBlocksTotal, metrics);
    CalcRankScore(idealHits, coreNum, maxBlocksPerCore, metrics);
    const int64_t slotLimit = heuristics_.bankReplayLimit * idealHits;
    if (metrics.bankMaxHits > slotLimit) {
        failStage = GATHER_STAGE_BANK_CONFLICT;
        return false;
    }
    return true;
}

bool TransposeGatherStrategy::PrepareLayoutSplitAndTile(const AxisSet& axisSet, bool borrow, uint32_t inFactor,
                                                        uint32_t outFactor, int64_t rowPadOverride,
                                                        UbSplitInfo& ubLayout, std::vector<int8_t>& axisAtPos,
                                                        LayoutGeometry& geo, uint8_t& failStage) const
{
    if (!InitUbSplitForLayout(axisSet, borrow, inFactor, outFactor, ubLayout, axisAtPos, failStage)) {
        return false;
    }
    const int8_t ubAxisCount = axisSet.ubAxesCnt;
    // rowPad 修复：指定 pad 必须满足 rowPad 资格（尾轴在 UB 尾维且未被切分），否则门禁失败
    // rowPadOverride 仅由已校验 rowPad 资格的 TryRowPadRepair 传入，此处直接应用。
    const int64_t rowPad = std::max<int64_t>(0, rowPadOverride);
    ApplyRowPadStrides(axisSet, axisAtPos, ubLayout, rowPad);
    geo.pad = rowPad;
    geo.inUbBytes = CalcInUbBytesExact(axisSet, ubLayout);
    geo.inUbElems = Ops::Base::FloorDiv(geo.inUbBytes, std::max<int64_t>(1, axisSet.eleLen));

    geo.outRun = 1;
    geo.outRows = 1;
    // 输出切分轴及其后的轴构成连续输出 run，切分轴之前的轴为输出行数。
    for (int8_t ubAxisPos = ubLayout.outUbOutCutPos; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        geo.outRun *= ubLayout.outUbAxes[ubAxisPos];
    }
    for (int8_t ubAxisPos = 0; ubAxisPos < ubLayout.outUbOutCutPos; ++ubAxisPos) {
        geo.outRows *= ubLayout.outUbAxes[ubAxisPos];
    }
    geo.tileElems = 1;
    for (int8_t ubAxisPos = 0; ubAxisPos < ubAxisCount; ++ubAxisPos) {
        geo.tileElems *= static_cast<uint64_t>(std::max<int32_t>(1, ubLayout.inUbAxes[ubAxisPos]));
    }
    geo.tileBytes = geo.tileElems * static_cast<uint64_t>(axisSet.eleLen);
    geo.inSize = shapeInfo_.reducedInShape[axisSet.curInAxis];
    geo.outSize = shapeInfo_.reducedInShape[axisSet.curOutAxis];
    geo.hasInTail = (inFactor > 0) && (geo.inSize % inFactor != 0);
    geo.hasOutTail = !axisSet.sameCutAxis && (outFactor > 0) && (geo.outSize % outFactor != 0);
    geo.inTailFactor = geo.hasInTail ? (geo.inSize % inFactor) : 0;
    geo.outTailFactor = geo.hasOutTail ? (geo.outSize % outFactor) : 0;
    return true;
}

bool TransposeGatherStrategy::CalcLayoutBudgetAndIndex(const AxisSet& axisSet, const UbSplitInfo& ubLayout,
                                                       int64_t dataBudget, LayoutGeometry& geo,
                                                       uint8_t& failStage) const
{
    const int64_t eleLen = axisSet.eleLen;
    const int64_t elemPerBlock = axisSet.elemPerBlock;
    const int64_t indexBytes = platformParams_.IndexBytes(eleLen);
    const int64_t ubBlock = platformParams_.ubBlockSize;
    const int64_t ubSize = platformParams_.ubSize;
    geo.phaseCount = 1;
    geo.indexNeedBytes = CalcIndexNeed(ubLayout, eleLen, indexBytes, geo.hasInTail, geo.hasOutTail, geo.inTailFactor,
                                       geo.outTailFactor, geo.phaseOffset, geo.phaseCount);
    geo.effectiveBudget = dataBudget;
    if (GATHER_DATA_SLOT_COUNT * dataBudget + geo.indexNeedBytes > ubSize) {
        geo.effectiveBudget = Ops::Base::FloorAlign(
            Ops::Base::FloorDiv(ubSize - geo.indexNeedBytes, GATHER_DATA_SLOT_COUNT), ubBlock);
        if (geo.effectiveBudget <= 0) {
            failStage = GATHER_STAGE_INDEX_BUF;
            return false;
        }
    }
    geo.pitch = CalcBudgetAwareRowPitch(geo.outRun, geo.outRows, ubLayout.outUbOutCutPos, eleLen, elemPerBlock,
                                        geo.effectiveBudget);
    geo.vlData = std::max<int64_t>(1, platformParams_.VregDataElems(eleLen));
    geo.laneUtil = static_cast<double>(geo.outRun) /
                   static_cast<double>(Ops::Base::CeilDiv(geo.outRun, geo.vlData) * geo.vlData);
    return true;
}

void TransposeGatherStrategy::InitCandidateMetrics(const AxisSet& axisSet, bool borrow, uint32_t inFactor,
                                                   uint32_t outFactor, CandidateMetrics& metrics) const
{
    metrics = CandidateMetrics{};
    metrics.inFactor = inFactor;
    metrics.outFactor = axisSet.sameCutAxis ? inFactor : outFactor;
    metrics.cap = axisSet.cap;
    metrics.inCutAxis = axisSet.curInAxis;
    metrics.outCutAxis = axisSet.curOutAxis;
    for (int8_t blkAxisIndex = 0; blkAxisIndex < GATHER_MAX_TRANS_AXIS_NUM; ++blkAxisIndex) {
        metrics.blkFlags[blkAxisIndex] = axisSet.blkFlags[blkAxisIndex];
    }
    metrics.borrow = borrow;
}

void TransposeGatherStrategy::ApplyLayoutGeometryToMetrics(const AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                                                           const UbSplitInfo& ubLayout, const LayoutGeometry& geo,
                                                           int64_t eleLen, CandidateMetrics& metrics) const
{
    for (int8_t ubAxisPos = 0; ubAxisPos < axisSet.ubAxesCnt; ++ubAxisPos) {
        metrics.axisAtPos[ubAxisPos] = axisAtPos[ubAxisPos];
    }
    metrics.dataBudget = geo.effectiveBudget;
    metrics.tileBytes = geo.tileBytes;
    metrics.outRun = geo.outRun;
    metrics.outRows = geo.outRows;
    metrics.outRowPitchElems = geo.pitch;
    metrics.outBurstScore = std::min<int64_t>(geo.outRun, platformParams_.OutLineElems(eleLen));
    metrics.rowPad = geo.pad;
    metrics.hasInTail = geo.hasInTail;
    metrics.hasOutTail = geo.hasOutTail;
    metrics.inTailFactor = geo.inTailFactor;
    metrics.outTailFactor = geo.outTailFactor;
    metrics.indexBytes = geo.indexNeedBytes;
    for (int phaseIndex = 0; phaseIndex < GATHER_PHASE_COUNT; ++phaseIndex) {
        metrics.indexPhaseOffsetElems[phaseIndex] = geo.phaseOffset[phaseIndex];
    }
    metrics.phaseCount = geo.phaseCount;
    metrics.laneUtil = geo.laneUtil;
    metrics.ub = ubLayout;
}

bool TransposeGatherStrategy::EvalLayout(const AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                                         int64_t dataBudget, int64_t rowPadOverride, uint8_t& failStage,
                                         CandidateMetrics& metrics) const
{
    failStage = GATHER_STAGE_NONE;
    InitCandidateMetrics(axisSet, borrow, inFactor, outFactor, metrics);
    const int64_t eleLen = axisSet.eleLen;
    const int64_t elemPerBlock = axisSet.elemPerBlock;
    const int64_t indexBytes = platformParams_.IndexBytes(eleLen);

    UbSplitInfo ubLayout{};
    std::vector<int8_t> axisAtPos;
    LayoutGeometry geo;
    if (!PrepareLayoutSplitAndTile(axisSet, borrow, inFactor, outFactor, rowPadOverride, ubLayout, axisAtPos, geo,
                                   failStage)) {
        return false;
    }
    if (!CalcLayoutBudgetAndIndex(axisSet, ubLayout, dataBudget, geo, failStage)) {
        return false;
    }
    ApplyLayoutGeometryToMetrics(axisSet, axisAtPos, ubLayout, geo, eleLen, metrics);
    if (!CheckLayoutResourceGates(axisSet, ubLayout, geo.inUbBytes, geo.inUbElems, geo.outRows, geo.pitch,
                                  geo.effectiveBudget, indexBytes, metrics, failStage)) {
        return false;
    }
    const int64_t idealHits = std::max<int64_t>(1, Ops::Base::CeilDiv(geo.vlData, platformParams_.ubSubbankPeriod));
    const int64_t coreNum = std::max<int64_t>(1, platformParams_.coreNum > 0 ? platformParams_.coreNum : coreNum_);
    ComputeBankAndBlocks(axisSet, ubLayout, axisAtPos, eleLen, elemPerBlock, idealHits, coreNum, geo.hasInTail,
                         geo.hasOutTail, geo.inTailFactor, geo.outTailFactor, geo.pad, metrics);
    const int64_t maxBlocksPerCore = metrics.blkFactor + (metrics.blkTailFactor > 0 ? 1 : 0);
    if (!FinalizeLayoutCandidate(axisSet, ubLayout, eleLen, geo.vlData, idealHits, coreNum, geo.hasInTail,
                                 geo.hasOutTail, geo.inTailFactor, geo.outTailFactor, geo.inSize, geo.outSize,
                                 maxBlocksPerCore, failStage, metrics)) {
        return false;
    }
    failStage = GATHER_STAGE_NONE;
    return true;
}

bool TransposeGatherStrategy::TryRowPadRepair(const AxisSet& axisSet, bool borrow, uint32_t inFactor,
                                              uint32_t outFactor, int64_t dataBudget, bool requireBank,
                                              const CandidateMetrics& initialMetrics, CandidateMetrics& metrics,
                                              uint8_t& failStage) const
{
    std::vector<int8_t> axisAtPos;
    for (int8_t ubAxisPos = 0; ubAxisPos < initialMetrics.ub.ubAxesCnt; ++ubAxisPos) {
        axisAtPos.push_back(initialMetrics.axisAtPos[ubAxisPos]);
    }
    if (!IsRowPadEligible(initialMetrics.ub, axisSet, axisAtPos)) {
        failStage = GATHER_STAGE_BANK_CONFLICT;
        return false;
    }
    const int8_t lastAxisPos = static_cast<int8_t>(initialMetrics.ub.ubAxesCnt - 1);
    const int64_t rowCols = initialMetrics.ub.inUbAxes[lastAxisPos];
    const int64_t elemPerBlock = axisSet.elemPerBlock;
    bool repaired = false;
    CandidateMetrics bestMetrics{};
    for (int64_t padStep = 0; padStep <= heuristics_.rowPadMaxSteps; ++padStep) {
        const int64_t rowPad = CalcAlignedRowPad(rowCols, elemPerBlock, padStep);
        if (rowPad <= 0) {
            continue;
        }
        CandidateMetrics padMetrics{};
        uint8_t padStage = GATHER_STAGE_NONE;
        const bool layoutValid = EvalLayout(axisSet, borrow, inFactor, outFactor, dataBudget, rowPad, padStage,
                                            padMetrics);
        if (layoutValid || (padStage == GATHER_STAGE_BANK_CONFLICT && !requireBank)) {
            bestMetrics = padMetrics;
            repaired = true;
            break;
        }
    }
    if (repaired) {
        metrics = bestMetrics;
        failStage = GATHER_STAGE_NONE;
        return true;
    }
    failStage = GATHER_STAGE_BANK_CONFLICT;
    return false;
}

bool TransposeGatherStrategy::EvalWithRepair(const AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                                             int64_t dataBudget, bool requireBank, uint8_t& failStage,
                                             CandidateMetrics& metrics) const
{
    uint8_t stage = GATHER_STAGE_NONE;
    CandidateMetrics initialMetrics{};
    if (EvalLayout(axisSet, borrow, inFactor, outFactor, dataBudget, GATHER_INVALID_CUT_POS, stage, initialMetrics)) {
        metrics = initialMetrics;
        failStage = GATHER_STAGE_NONE;
        return true;
    }
    if (stage == GATHER_STAGE_BANK_CONFLICT && !requireBank) {
        metrics = initialMetrics;
        failStage = stage;
        return true;
    }
    if (stage != GATHER_STAGE_BANK_CONFLICT) {
        failStage = stage;
        return false;
    }
    // 尝试在输入最内轴尾部追加 rowPad 步长以缓解 bank 冲突门禁失败。
    return TryRowPadRepair(axisSet, borrow, inFactor, outFactor, dataBudget, requireBank, initialMetrics, metrics,
                           failStage);
}

bool TransposeGatherStrategy::EvalNonBank(const AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                                          int64_t dataBudget, CandidateMetrics& metrics) const
{
    uint8_t stage = GATHER_STAGE_NONE;
    return EvalWithRepair(axisSet, borrow, inFactor, outFactor, dataBudget, false, stage, metrics);
}

bool TransposeGatherStrategy::ShrinkGreedyToFit(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                uint64_t baseElems, uint32_t& inFactor, uint32_t& outFactor,
                                                CandidateMetrics& currentMetrics) const
{
    const int64_t eleLen = axisSet.eleLen;
    // 先按数据预算解析收缩，避免大 base 因子逐 1 收缩（仅数据预算约束，不含 bank 门禁）
    for (int guard = 0; guard < GATHER_SHRINK_DATA_MAX_ITERS; ++guard) {
        const uint64_t tileBytes = baseElems * static_cast<uint64_t>(inFactor) * static_cast<uint64_t>(outFactor) *
                                   static_cast<uint64_t>(eleLen);
        if (tileBytes <= static_cast<uint64_t>(std::max<int64_t>(1, dataBudget))) {
            break;
        }
        if (inFactor >= outFactor && inFactor > 1) {
            const uint64_t denominator = std::max<uint64_t>(
                1, baseElems * static_cast<uint64_t>(outFactor) * static_cast<uint64_t>(eleLen));
            inFactor = static_cast<uint32_t>(std::max<int64_t>(
                1, std::min<int64_t>(static_cast<int64_t>(inFactor) - 1,
                                     static_cast<int64_t>(static_cast<uint64_t>(dataBudget) / denominator))));
        } else if (outFactor > 1) {
            const uint64_t denominator = std::max<uint64_t>(
                1, baseElems * static_cast<uint64_t>(inFactor) * static_cast<uint64_t>(eleLen));
            outFactor = static_cast<uint32_t>(std::max<int64_t>(
                1, std::min<int64_t>(static_cast<int64_t>(outFactor) - 1,
                                     static_cast<int64_t>(static_cast<uint64_t>(dataBudget) / denominator))));
        } else {
            break;
        }
    }
    bool valid = EvalNonBank(axisSet, borrow, inFactor, outFactor, dataBudget, currentMetrics);
    int shrinkAttempt = 0;
    // 收缩阶段：优先收缩当前 UB 占用较大的一侧，直到通过非 bank 门禁或无法再缩
    while (!valid && shrinkAttempt++ < GATHER_SHRINK_GATE_MAX_ITERS) {
        const int64_t inBytes = (currentMetrics.ub.ubAxesCnt > 0) ? CalcInUbBytesExact(axisSet, currentMetrics.ub) : 0;
        const int64_t outBytes = (currentMetrics.ub.ubAxesCnt > 0) ?
                                     currentMetrics.outRows * currentMetrics.outRowPitchElems * eleLen :
                                     static_cast<int64_t>(baseElems) * inFactor * outFactor * eleLen;
        const bool shrinkOutputSide = (outBytes >= inBytes);
        if (shrinkOutputSide && outFactor > 1) {
            --outFactor;
        } else if (!shrinkOutputSide && inFactor > 1) {
            --inFactor;
        } else if (inFactor > 1) {
            --inFactor;
        } else if (outFactor > 1) {
            --outFactor;
        } else {
            return false;
        }
        valid = EvalNonBank(axisSet, borrow, inFactor, outFactor, dataBudget, currentMetrics);
    }
    return valid;
}

uint32_t TransposeGatherStrategy::MaxFeasibleGrowFactor(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                        uint32_t inFactor, uint32_t outFactor, bool growOut,
                                                        uint32_t maxValue, int64_t free, uint64_t baseElems) const
{
    const int64_t eleLen = axisSet.eleLen;
    const uint32_t currentFactor = growOut ? outFactor : inFactor;
    if (currentFactor >= maxValue) {
        return currentFactor;
    }
    const uint64_t growUnit = growOut ?
                                  std::max<uint64_t>(
                                      1, baseElems * static_cast<uint64_t>(inFactor) * static_cast<uint64_t>(eleLen)) :
                                  std::max<uint64_t>(
                                      1, baseElems * static_cast<uint64_t>(outFactor) * static_cast<uint64_t>(eleLen));
    const uint64_t freeBudget = static_cast<uint64_t>(std::max<int64_t>(0, free));
    const uint32_t maxDelta = static_cast<uint32_t>(
        std::min<uint64_t>(freeBudget / growUnit, static_cast<uint64_t>(maxValue - currentFactor)));
    if (maxDelta == 0) {
        return currentFactor;
    }
    // 使用 64 位搜索边界，避免 midFactor == UINT32_MAX 时 midFactor + 1 回绕导致死循环。
    uint64_t highBound = static_cast<uint64_t>(currentFactor) + static_cast<uint64_t>(maxDelta);
    uint64_t lowBound = static_cast<uint64_t>(currentFactor) + 1U;
    uint32_t bestFactor = currentFactor;
    CandidateMetrics trialMetrics{};
    while (lowBound <= highBound) {
        const uint32_t midFactor = static_cast<uint32_t>(
            lowBound + (highBound - lowBound) / static_cast<uint64_t>(GATHER_BINARY_SEARCH_MID_DIVISOR));
        const bool valid = growOut ? EvalNonBank(axisSet, borrow, inFactor, midFactor, dataBudget, trialMetrics) :
                                     EvalNonBank(axisSet, borrow, midFactor, outFactor, dataBudget, trialMetrics);
        if (valid) {
            bestFactor = midFactor;
            lowBound = static_cast<uint64_t>(midFactor) + 1U;
        } else {
            highBound = (midFactor == 0) ? 0U : static_cast<uint64_t>(midFactor - 1U);
        }
    }
    return bestFactor;
}

bool TransposeGatherStrategy::GrowGreedyToBudget(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                 uint32_t maxIn, uint32_t maxOut, uint64_t baseElems, bool preferOut,
                                                 uint32_t& inFactor, uint32_t& outFactor) const
{
    const int64_t eleLen = axisSet.eleLen;
    // 贪心增长阶段：每轮按 preferOut 顺序尝试把剩余预算分配给 in/out 一侧，二分求该方向最大可行因子
    for (int iteration = 0; iteration < GATHER_GROW_DATA_MAX_ITERS; ++iteration) {
        CandidateMetrics currentMetrics{};
        if (!EvalNonBank(axisSet, borrow, inFactor, outFactor, dataBudget, currentMetrics)) {
            break;
        }
        const int64_t inBytes = CalcInUbBytesExact(axisSet, currentMetrics.ub);
        const int64_t outBytes = currentMetrics.outRows * currentMetrics.outRowPitchElems * eleLen;
        const int64_t usedBytes = std::max(inBytes, outBytes);
        const int64_t freeBytes = dataBudget - usedBytes;
        if (freeBytes <= 0) {
            break;
        }
        bool grewBudget = false;
        for (int attempt = 0; attempt < GATHER_GROW_DIRECTION_ATTEMPTS && !grewBudget; ++attempt) {
            const bool growOutputSide = (attempt == 0) ? preferOut : !preferOut;
            if (growOutputSide) {
                const uint32_t bestFactor = MaxFeasibleGrowFactor(axisSet, borrow, dataBudget, inFactor, outFactor,
                                                                  true, maxOut, freeBytes, baseElems);
                if (bestFactor > outFactor) {
                    outFactor = bestFactor;
                    grewBudget = true;
                }
            } else {
                const uint32_t bestFactor = MaxFeasibleGrowFactor(axisSet, borrow, dataBudget, inFactor, outFactor,
                                                                  false, maxIn, freeBytes, baseElems);
                if (bestFactor > inFactor) {
                    inFactor = bestFactor;
                    grewBudget = true;
                }
            }
        }
        if (!grewBudget) {
            break;
        }
    }
    return true;
}

bool TransposeGatherStrategy::RunGreedy(const AxisSet& axisSet, bool borrow, int64_t dataBudget, uint32_t startIn,
                                        uint32_t startOut, bool preferOut, uint32_t maxIn, uint32_t maxOut,
                                        uint64_t baseElems, GreedyResult& result) const
{
    uint32_t inFactor = std::clamp<uint32_t>(startIn, 1U, maxIn);
    uint32_t outFactor = std::clamp<uint32_t>(startOut, 1U, maxOut);
    CandidateMetrics currentMetrics{};
    if (!ShrinkGreedyToFit(axisSet, borrow, dataBudget, baseElems, inFactor, outFactor, currentMetrics)) {
        return false;
    }
    GrowGreedyToBudget(axisSet, borrow, dataBudget, maxIn, maxOut, baseElems, preferOut, inFactor, outFactor);
    CandidateMetrics finalMetrics{};
    if (!EvalNonBank(axisSet, borrow, inFactor, outFactor, dataBudget, finalMetrics)) {
        return false;
    }
    result.inFactor = inFactor;
    result.outFactor = outFactor;
    result.metrics = finalMetrics;
    return true;
}

int64_t TransposeGatherStrategy::CalcAxisBaseElems(const AxisSet& axisSet) const
{
    int64_t baseElems = 1;
    for (int8_t axis : axisSet.axisAtPos) {
        if (axis == axisSet.curInAxis || axis == axisSet.curOutAxis) {
            continue;
        }
        baseElems *= std::max<int64_t>(1, shapeInfo_.reducedInShape[axis]);
    }
    return baseElems;
}

int64_t TransposeGatherStrategy::CalcOutBaseRunAndCutPos(const AxisSet& axisSet, int8_t& outCutPos) const
{
    outCutPos = GATHER_INVALID_CUT_POS;
    for (size_t outAxisPos = 0; outAxisPos < axisSet.outOrdered.size(); ++outAxisPos) {
        if (axisSet.outOrdered[outAxisPos] == axisSet.curOutAxis) {
            outCutPos = static_cast<int8_t>(outAxisPos);
            break;
        }
    }
    int64_t outBaseRun = 1;
    if (outCutPos >= 0) {
        for (size_t outAxisPos = static_cast<size_t>(outCutPos) + 1; outAxisPos < axisSet.outOrdered.size();
             ++outAxisPos) {
            outBaseRun *= std::max<int64_t>(1, shapeInfo_.reducedInShape[axisSet.outOrdered[outAxisPos]]);
        }
    }
    return outBaseRun;
}

uint32_t TransposeGatherStrategy::SearchSameCutFactor(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                      uint32_t highBound) const
{
    CandidateMetrics trialMetrics{};
    if (EvalNonBank(axisSet, borrow, highBound, highBound, dataBudget, trialMetrics)) {
        return highBound;
    }
    uint32_t bestFactor = 0;
    uint32_t lowBound = 1;
    uint32_t searchHigh = (highBound > 0) ? (highBound - 1) : 0;
    while (lowBound <= searchHigh) {
        const uint32_t midFactor = lowBound + (searchHigh - lowBound) / GATHER_BINARY_SEARCH_MID_DIVISOR;
        if (EvalNonBank(axisSet, borrow, midFactor, midFactor, dataBudget, trialMetrics)) {
            bestFactor = midFactor;
            lowBound = midFactor + 1;
        } else {
            searchHigh = midFactor - 1;
        }
    }
    return bestFactor;
}

uint32_t TransposeGatherStrategy::ScanSameCutFactorFallback(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                            uint32_t highBound) const
{
    // 非单调门禁兜底：从 highBound 向下有限扫描（最多若干 UB block 对应步数）
    CandidateMetrics trialMetrics{};
    const uint32_t scanLimit = std::min<uint32_t>(
        highBound,
        static_cast<uint32_t>(std::max<int64_t>(1, platformParams_.ubBlockSize / std::max<int64_t>(1, axisSet.eleLen)) *
                                  GATHER_GROW_SCAN_BLOCK_MULT +
                              GATHER_GROW_SCAN_EXTRA_STEPS));
    for (uint32_t scanFactor = std::min(highBound, scanLimit); scanFactor >= 1; --scanFactor) {
        if (EvalNonBank(axisSet, borrow, scanFactor, scanFactor, dataBudget, trialMetrics)) {
            return scanFactor;
        }
        if (scanFactor == 1) {
            break;
        }
    }
    return 0;
}

bool TransposeGatherStrategy::GrowSameCutAxis(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                              uint32_t& outInFactor, uint32_t& outOutFactor,
                                              std::vector<CandidateMetrics>* outAllResults) const
{
    const int64_t eleLen = axisSet.eleLen;
    const uint64_t axisSize = std::max<uint64_t>(1, axisSet.inAxisSize);
    const uint64_t baseElems = static_cast<uint64_t>(CalcAxisBaseElems(axisSet));
    const uint64_t maxFactor64 = std::min<uint64_t>(
        axisSize, static_cast<uint64_t>(std::max<int64_t>(0, dataBudget)) /
                      std::max<uint64_t>(1, baseElems * static_cast<uint64_t>(eleLen)));
    uint32_t highBound = static_cast<uint32_t>(std::max<uint64_t>(1, std::min<uint64_t>(maxFactor64, UINT32_MAX)));
    uint32_t bestFactor = SearchSameCutFactor(axisSet, borrow, dataBudget, highBound);
    if (bestFactor == 0) {
        bestFactor = ScanSameCutFactorFallback(axisSet, borrow, dataBudget, highBound);
    }
    if (bestFactor == 0) {
        return false;
    }
    // bestFactor 来自通过的搜索/回退门禁；需校验重新评估成功后再提交完整指标，避免写入无效结果。
    CandidateMetrics trialMetrics{};
    if (!EvalNonBank(axisSet, borrow, bestFactor, bestFactor, dataBudget, trialMetrics)) {
        return false;
    }
    outInFactor = bestFactor;
    outOutFactor = bestFactor;
    if (outAllResults != nullptr) {
        outAllResults->push_back(trialMetrics);
    }
    return true;
}

bool TransposeGatherStrategy::GrowDifferentAxes(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                uint32_t& outInFactor, uint32_t& outOutFactor,
                                                std::vector<CandidateMetrics>* outAllResults) const
{
    const uint32_t maxIn = ClampAxisSizeToFactorBound(axisSet.inAxisSize);
    const uint32_t maxOut = ClampAxisSizeToFactorBound(axisSet.outAxisSize);
    uint32_t inBaseFactor = std::clamp<uint32_t>(axisSet.baseIn, 1U, maxIn);
    uint32_t outBaseFactor = std::clamp<uint32_t>(axisSet.baseOut, 1U, maxOut);
    // 异轴切分：从多个起点/优先侧贪心增长，再按确定性排序键选最优候选
    const uint64_t baseElems = static_cast<uint64_t>(CalcAxisBaseElems(axisSet));
    const StartSpec startSpecs[] = {
        {inBaseFactor, outBaseFactor, true},
        {inBaseFactor, outBaseFactor, false},
        {inBaseFactor, maxOut, false},
        {maxIn, outBaseFactor, true},
        {1U, maxOut, false},
        {maxIn, 1U, true},
    };
    std::vector<GreedyResult> results;
    for (const auto& startSpec : startSpecs) {
        GreedyResult greedyResult{};
        if (RunGreedy(axisSet, borrow, dataBudget, startSpec.inFactor, startSpec.outFactor, startSpec.preferOut, maxIn,
                      maxOut, baseElems, greedyResult)) {
            bool duplicate = false;
            for (const auto& existing : results) {
                if (existing.inFactor == greedyResult.inFactor && existing.outFactor == greedyResult.outFactor) {
                    duplicate = true;
                    break;
                }
            }
            if (!duplicate) {
                results.push_back(greedyResult);
            }
        }
    }
    if (results.empty()) {
        return false;
    }
    std::sort(results.begin(), results.end(), GreedyResultLess{});
    if (outAllResults != nullptr) {
        for (const auto& greedyItem : results) {
            outAllResults->push_back(greedyItem.metrics);
        }
    }
    outInFactor = results[0].inFactor;
    outOutFactor = results[0].outFactor;
    return true;
}

bool TransposeGatherStrategy::GrowMaxBlock(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                           uint32_t& outInFactor, uint32_t& outOutFactor,
                                           std::vector<CandidateMetrics>* outAllResults) const
{
    if (axisSet.sameCutAxis) {
        return GrowSameCutAxis(axisSet, borrow, dataBudget, outInFactor, outOutFactor, outAllResults);
    }
    return GrowDifferentAxes(axisSet, borrow, dataBudget, outInFactor, outOutFactor, outAllResults);
}

void TransposeGatherStrategy::ConsiderCandidate(const CandidateMetrics& metrics, SearchState& state) const
{
    DeterministicRanker ranker;
    CandidateMetrics& legacyBest = metrics.fallbackCore ? state.bestLegacyFallback : state.bestLegacyPrimary;
    bool& haveLegacy = metrics.fallbackCore ? state.haveLegacyFallback : state.haveLegacyPrimary;
    if (!haveLegacy || metrics.legacyRankScore < legacyBest.legacyRankScore ||
        (metrics.legacyRankScore == legacyBest.legacyRankScore && ranker.Better(metrics, legacyBest))) {
        haveLegacy = true;
        legacyBest = metrics;
    }
    if (metrics.fallbackCore) {
        if (!state.haveRawFallback || metrics.rawRankScore < state.rawFallback.rawRankScore ||
            (metrics.rawRankScore == state.rawFallback.rawRankScore && ranker.Better(metrics, state.rawFallback))) {
            state.rawFallback = metrics;
            state.haveRawFallback = true;
        }
        if (!state.haveFallback || ranker.Better(metrics, state.bestFallback)) {
            state.haveFallback = true;
            state.bestFallback = metrics;
        }
    } else {
        if (!state.haveRawPrimary || metrics.rawRankScore < state.rawPrimary.rawRankScore ||
            (metrics.rawRankScore == state.rawPrimary.rawRankScore && ranker.Better(metrics, state.rawPrimary))) {
            state.rawPrimary = metrics;
            state.haveRawPrimary = true;
        }
        if (!state.havePrimary || ranker.Better(metrics, state.bestPrimary)) {
            state.havePrimary = true;
            state.bestPrimary = metrics;
        }
    }
}

void TransposeGatherStrategy::TryShrinkForBank(const AxisSet& axisSet, bool borrow, uint32_t baseIn, uint32_t baseOut,
                                               int64_t dataBudget, SearchState& state) const
{
    if (axisSet.sameCutAxis) {
        for (uint32_t shrinkFactor : BuildShrinkLadder(baseIn, heuristics_.maxShrinkSteps)) {
            CandidateMetrics metrics{};
            uint8_t stage = GATHER_STAGE_NONE;
            if (EvalWithRepair(axisSet, borrow, shrinkFactor, shrinkFactor, dataBudget, true, stage, metrics)) {
                ConsiderCandidate(metrics, state);
            }
        }
        return;
    }
    // 异轴：先缩 outFactor，再缩 inFactor，最后固定组合缩小（1/2、3/4、1/3、1/4 同步缩两侧）
    for (uint32_t outFactor : BuildShrinkLadder(baseOut, heuristics_.maxShrinkSteps)) {
        CandidateMetrics metrics{};
        uint8_t stage = GATHER_STAGE_NONE;
        if (EvalWithRepair(axisSet, borrow, baseIn, outFactor, dataBudget, true, stage, metrics)) {
            ConsiderCandidate(metrics, state);
        }
    }
    for (uint32_t inFactor : BuildShrinkLadder(baseIn, heuristics_.maxShrinkSteps)) {
        CandidateMetrics metrics{};
        uint8_t stage = GATHER_STAGE_NONE;
        if (EvalWithRepair(axisSet, borrow, inFactor, baseOut, dataBudget, true, stage, metrics)) {
            ConsiderCandidate(metrics, state);
        }
    }
    const size_t comboCount = sizeof(GATHER_SHRINK_COMBO_NUMS) / sizeof(GATHER_SHRINK_COMBO_NUMS[0]);
    for (size_t comboIndex = 0; comboIndex < comboCount; ++comboIndex) {
        const uint32_t inFactor = static_cast<uint32_t>(
            std::max<int64_t>(1, static_cast<int64_t>(baseIn) * GATHER_SHRINK_COMBO_NUMS[comboIndex] /
                                     GATHER_SHRINK_COMBO_DENS[comboIndex]));
        const uint32_t outFactor = static_cast<uint32_t>(
            std::max<int64_t>(1, static_cast<int64_t>(baseOut) * GATHER_SHRINK_COMBO_NUMS[comboIndex] /
                                     GATHER_SHRINK_COMBO_DENS[comboIndex]));
        if (inFactor == baseIn && outFactor == baseOut) {
            continue;
        }
        CandidateMetrics metrics{};
        uint8_t stage = GATHER_STAGE_NONE;
        if (EvalWithRepair(axisSet, borrow, inFactor, outFactor, dataBudget, true, stage, metrics)) {
            ConsiderCandidate(metrics, state);
        }
    }
}

void TransposeGatherStrategy::CollectRefinedOutTargetPairs(uint32_t maxInU, uint32_t maxOutU, int64_t maxIn,
                                                           int64_t budgetElems, int64_t baseElems,
                                                           const std::vector<int64_t>& outTargets,
                                                           std::set<std::pair<uint32_t, uint32_t>>& tried,
                                                           int& refinedCount,
                                                           std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    for (int64_t outFactorTarget : outTargets) {
        const int64_t maxInAllowed = std::min<int64_t>(maxIn,
                                                       budgetElems / std::max<int64_t>(1, baseElems * outFactorTarget));
        if (maxInAllowed < 1) {
            continue;
        }
        AddCandidatePair(ClampFactorToUint32(maxInAllowed), ClampFactorToUint32(outFactorTarget), maxInU, maxOutU,
                         false, GATHER_REFINED_PAIR_LIMIT, pairs, tried, refinedCount);
        int64_t inUpperBound = maxInAllowed;
        for (int divisorLevel = 0; divisorLevel < GATHER_DIVISOR_LEVEL_COUNT; ++divisorLevel) {
            const int64_t inDivisor = FindDivisorLE(maxIn, inUpperBound, GATHER_DIVISOR_SCAN_STEPS_SHORT);
            AddCandidatePair(ClampFactorToUint32(inDivisor), ClampFactorToUint32(outFactorTarget), maxInU, maxOutU,
                             false, GATHER_REFINED_PAIR_LIMIT, pairs, tried, refinedCount);
            if (inDivisor <= 1) {
                break;
            }
            inUpperBound = inDivisor - 1;
        }
    }
}

void TransposeGatherStrategy::CollectRefinedSqrtDivisorPairs(uint32_t maxInU, uint32_t maxOutU, int64_t maxIn,
                                                             int64_t maxOut, int64_t budgetElems, int64_t baseElems,
                                                             int64_t stepOut,
                                                             std::set<std::pair<uint32_t, uint32_t>>& tried,
                                                             int& refinedCount,
                                                             std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const int64_t sqrtElems = static_cast<int64_t>(
        std::sqrt(static_cast<double>(budgetElems / std::max<int64_t>(1, baseElems))));
    int64_t inLimit = std::min<int64_t>(maxIn, std::max<int64_t>(1, sqrtElems * GATHER_REFINED_SQRT_MULT));
    for (int divisorLevel = 0; divisorLevel < GATHER_DIVISOR_LEVEL_COUNT; ++divisorLevel) {
        const int64_t inDivisor = FindDivisorLE(maxIn, inLimit, GATHER_DIVISOR_SCAN_STEPS_SHORT);
        const int64_t maxOutFactor = std::min<int64_t>(maxOut,
                                                       budgetElems / std::max<int64_t>(1, baseElems * inDivisor));
        if (maxOutFactor >= 1) {
            int64_t outFactor = maxOutFactor;
            if (stepOut > 1 && stepOut <= maxOutFactor) {
                outFactor = Ops::Base::FloorAlign(maxOutFactor, stepOut);
            }
            if (outFactor >= 1) {
                AddCandidatePair(ClampFactorToUint32(inDivisor), ClampFactorToUint32(outFactor), maxInU, maxOutU, false,
                                 GATHER_REFINED_PAIR_LIMIT, pairs, tried, refinedCount);
            }
            if (outFactor != maxOutFactor) {
                AddCandidatePair(ClampFactorToUint32(inDivisor), ClampFactorToUint32(maxOutFactor), maxInU, maxOutU,
                                 false, GATHER_REFINED_PAIR_LIMIT, pairs, tried, refinedCount);
            }
        }
        if (inDivisor <= 1) {
            break;
        }
        inLimit = inDivisor - 1;
    }
}

void TransposeGatherStrategy::CollectRefinedPairs(const AxisSet& axisSet, int64_t maxIn, int64_t maxOut,
                                                  int64_t budgetElems, int64_t baseElems, int64_t stepOut,
                                                  int64_t maxFeasibleOut,
                                                  const std::vector<CandidateMetrics>& growResults,
                                                  std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const uint32_t maxInU = ClampFactorToUint32(maxIn);
    const uint32_t maxOutU = ClampFactorToUint32(maxOut);
    std::set<std::pair<uint32_t, uint32_t>> tried;
    for (const auto& result : growResults) {
        const uint32_t inFactor = ClampFactorToUint32(result.inFactor);
        const uint32_t outFactor = axisSet.sameCutAxis ? inFactor : ClampFactorToUint32(result.outFactor);
        tried.insert({inFactor, outFactor});
    }
    int refinedCount = 0;
    const std::vector<int64_t> outTargets = BuildRefinedOutTargets(maxOut, maxFeasibleOut, stepOut);
    CollectRefinedOutTargetPairs(maxInU, maxOutU, maxIn, budgetElems, baseElems, outTargets, tried, refinedCount,
                                 pairs);
    CollectRefinedSqrtDivisorPairs(maxInU, maxOutU, maxIn, maxOut, budgetElems, baseElems, stepOut, tried, refinedCount,
                                   pairs);
}

void TransposeGatherStrategy::EvaluateCandidatePairs(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                     const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                                                     SearchState& state) const
{
    for (const auto& pair : pairs) {
        CandidateMetrics refinedMetrics{};
        uint8_t repairStage = GATHER_STAGE_NONE;
        if (EvalWithRepair(axisSet, borrow, pair.first, pair.second, dataBudget, true, repairStage, refinedMetrics)) {
            ConsiderCandidate(refinedMetrics, state);
        }
    }
}

void TransposeGatherStrategy::TryRefinedCandidates(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                   const std::vector<CandidateMetrics>& growResults,
                                                   SearchState& state) const
{
    const int64_t eleLen = axisSet.eleLen;
    const int64_t baseElems = CalcAxisBaseElems(axisSet);
    const int64_t budgetElems = std::max<int64_t>(1, dataBudget / std::max<int64_t>(1, eleLen));
    const int64_t maxIn = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.inAxisSize));
    const int64_t maxOut = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.outAxisSize));
    int8_t outCutPos = GATHER_INVALID_CUT_POS;
    const int64_t outBaseRun = CalcOutBaseRunAndCutPos(axisSet, outCutPos);
    const int64_t vlData = std::max<int64_t>(1, platformParams_.VregDataElems(eleLen));
    const int64_t stepOut = CalcOutStep(vlData, outBaseRun);
    const int64_t maxFeasibleOut = std::min<int64_t>(
        maxOut, std::max<int64_t>(1, budgetElems / std::max<int64_t>(1, baseElems)));
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    CollectRefinedPairs(axisSet, maxIn, maxOut, budgetElems, baseElems, stepOut, maxFeasibleOut, growResults, pairs);
    EvaluateCandidatePairs(axisSet, borrow, dataBudget, pairs, state);
}

void TransposeGatherStrategy::CollectWaveScaledPairs(const AxisSet& axisSet, uint32_t baseInW, uint32_t baseOutW,
                                                     std::set<std::pair<uint32_t, uint32_t>>& tried, int& triedCount,
                                                     std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    if (axisSet.sameCutAxis) {
        return;
    }
    const uint32_t maxInWU = ClampAxisSizeToFactorBound(axisSet.inAxisSize);
    const uint32_t maxOutWU = ClampAxisSizeToFactorBound(axisSet.outAxisSize);
    const size_t ratioCount = sizeof(GATHER_WAVE_RATIO_NUMS) / sizeof(GATHER_WAVE_RATIO_NUMS[0]);
    for (size_t ratioIndex = 0; ratioIndex < ratioCount; ++ratioIndex) {
        const uint32_t scaledInFactor = ClampFactorToUint32(
            static_cast<int64_t>(baseInW) * GATHER_WAVE_RATIO_NUMS[ratioIndex] / GATHER_WAVE_RATIO_DENS[ratioIndex]);
        const uint32_t scaledOutFactor = ClampFactorToUint32(
            static_cast<int64_t>(baseOutW) * GATHER_WAVE_RATIO_NUMS[ratioIndex] / GATHER_WAVE_RATIO_DENS[ratioIndex]);
        AddCandidatePair(scaledInFactor, scaledOutFactor, maxInWU, maxOutWU, axisSet.sameCutAxis,
                         GATHER_WAVE_PAIR_LIMIT, pairs, tried, triedCount);
        AddCandidatePair(scaledInFactor, baseOutW, maxInWU, maxOutWU, axisSet.sameCutAxis, GATHER_WAVE_PAIR_LIMIT,
                         pairs, tried, triedCount);
        AddCandidatePair(baseInW, scaledOutFactor, maxInWU, maxOutWU, axisSet.sameCutAxis, GATHER_WAVE_PAIR_LIMIT,
                         pairs, tried, triedCount);
    }
}

void TransposeGatherStrategy::CollectWaveSameCutPairs(int64_t targetCut, int64_t inSizeW, uint32_t maxInWU,
                                                      uint32_t maxOutWU, std::set<std::pair<uint32_t, uint32_t>>& tried,
                                                      int& triedCount,
                                                      std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const int64_t baseCutFactor = static_cast<int64_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(inSizeW), static_cast<uint64_t>(targetCut)));
    for (int64_t delta = -1; delta <= 1; ++delta) {
        const int64_t cutFactor = std::clamp<int64_t>(baseCutFactor + delta, 1, inSizeW);
        AddCandidatePair(ClampFactorToUint32(cutFactor), ClampFactorToUint32(cutFactor), maxInWU, maxOutWU, true,
                         GATHER_WAVE_PAIR_LIMIT, pairs, tried, triedCount);
    }
}

void TransposeGatherStrategy::CollectWaveDifferentAxisPairs(int64_t targetCut, uint32_t baseInW, uint32_t baseOutW,
                                                            int64_t budgetElemsW, int64_t baseElemsW, int64_t inSizeW,
                                                            int64_t outSizeW, uint32_t maxInWU, uint32_t maxOutWU,
                                                            std::set<std::pair<uint32_t, uint32_t>>& tried,
                                                            int& triedCount,
                                                            std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const int64_t curInBlocks = std::max<int64_t>(1, Ops::Base::CeilDiv(inSizeW, static_cast<int64_t>(baseInW)));
    const int64_t curOutBlocks = std::max<int64_t>(1, Ops::Base::CeilDiv(outSizeW, static_cast<int64_t>(baseOutW)));
    if (targetCut >= curInBlocks * curOutBlocks) {
        return;
    }
    const int64_t targetOutBlocks = std::max<int64_t>(1,
                                                      Ops::Base::CeilDiv(targetCut, std::max<int64_t>(1, curInBlocks)));
    const int64_t fOutTarget = static_cast<int64_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(outSizeW), static_cast<uint64_t>(targetOutBlocks)));
    for (int64_t delta = -1; delta <= 1; ++delta) {
        const int64_t outFactor = std::clamp<int64_t>(fOutTarget + delta, 1, outSizeW);
        const int64_t maxInForPair = std::min<int64_t>(maxInWU,
                                                       budgetElemsW / std::max<int64_t>(1, baseElemsW * outFactor));
        if (maxInForPair >= 1) {
            AddCandidatePair(ClampFactorToUint32(maxInForPair), ClampFactorToUint32(outFactor), maxInWU, maxOutWU,
                             false, GATHER_WAVE_PAIR_LIMIT, pairs, tried, triedCount);
        }
    }
    const int64_t targetInBlocks = std::max<int64_t>(1,
                                                     Ops::Base::CeilDiv(targetCut, std::max<int64_t>(1, curOutBlocks)));
    const int64_t fInTarget = static_cast<int64_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(inSizeW), static_cast<uint64_t>(targetInBlocks)));
    for (int64_t delta = -1; delta <= 1; ++delta) {
        const int64_t inFactor = std::clamp<int64_t>(fInTarget + delta, 1, inSizeW);
        const int64_t maxOutForPair = std::min<int64_t>(maxOutWU,
                                                        budgetElemsW / std::max<int64_t>(1, baseElemsW * inFactor));
        if (maxOutForPair >= 1) {
            AddCandidatePair(ClampFactorToUint32(inFactor), ClampFactorToUint32(maxOutForPair), maxInWU, maxOutWU,
                             false, GATHER_WAVE_PAIR_LIMIT, pairs, tried, triedCount);
        }
    }
}

void TransposeGatherStrategy::CollectWaveTargetPairs(const AxisSet& axisSet, uint32_t baseInW, uint32_t baseOutW,
                                                     int64_t dataBudget, int64_t baseElemsW,
                                                     std::set<std::pair<uint32_t, uint32_t>>& tried, int& triedCount,
                                                     std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const uint32_t maxInWU = ClampAxisSizeToFactorBound(axisSet.inAxisSize);
    const uint32_t maxOutWU = ClampAxisSizeToFactorBound(axisSet.outAxisSize);
    const int64_t budgetElemsW = std::max<int64_t>(1, dataBudget / std::max<int64_t>(1, axisSet.eleLen));
    int64_t otherBlocks = 1;
    for (int8_t axis = 0; axis < axisSet.axisCount; ++axis) {
        if (axis != axisSet.curInAxis && axis != axisSet.curOutAxis && IsBlkAxis(axis, axisSet.blkFlags)) {
            otherBlocks *= std::max<int64_t>(1, shapeInfo_.reducedInShape[axis]);
        }
    }
    const int64_t coreNumW = std::max<int64_t>(1, platformParams_.coreNum > 0 ? platformParams_.coreNum : coreNum_);
    const int64_t inSizeW = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.inAxisSize));
    const int64_t outSizeW = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.outAxisSize));
    for (int64_t blockMultiplier : GATHER_WAVE_BLOCK_MULTIPLIERS) {
        const int64_t targetCut = std::max<int64_t>(
            1, Ops::Base::CeilDiv(coreNumW * blockMultiplier, std::max<int64_t>(1, otherBlocks)));
        if (axisSet.sameCutAxis) {
            CollectWaveSameCutPairs(targetCut, inSizeW, maxInWU, maxOutWU, tried, triedCount, pairs);
            continue;
        }
        CollectWaveDifferentAxisPairs(targetCut, baseInW, baseOutW, budgetElemsW, baseElemsW, inSizeW, outSizeW,
                                      maxInWU, maxOutWU, tried, triedCount, pairs);
    }
}

void TransposeGatherStrategy::CollectWavePairs(const AxisSet& axisSet, int64_t dataBudget, uint32_t baseInW,
                                               uint32_t baseOutW,
                                               std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const int64_t baseElemsW = CalcAxisBaseElems(axisSet);
    std::set<std::pair<uint32_t, uint32_t>> waveTried;
    int waveTriedCount = 0;
    CollectWaveScaledPairs(axisSet, baseInW, baseOutW, waveTried, waveTriedCount, pairs);
    CollectWaveTargetPairs(axisSet, baseInW, baseOutW, dataBudget, baseElemsW, waveTried, waveTriedCount, pairs);
}

void TransposeGatherStrategy::TryWaveCandidates(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                SearchState& state) const
{
    // 简化 outRun/块数均衡候选：当基线每核块数低于目标时，围绕基线因子/目标切分数生成少量候选，
    // 由 EvalLayout 的单一波次不足惩罚统一排序；不引入多权重或形状特判。
    const CandidateMetrics* waveBaseline = state.haveRawPrimary ?
                                               &state.rawPrimary :
                                               (state.haveRawFallback ? &state.rawFallback : nullptr);
    if (waveBaseline == nullptr) {
        return;
    }
    const double baselineAvgBlocks = static_cast<double>(waveBaseline->totalBlocks) /
                                     static_cast<double>(std::max<int64_t>(1, waveBaseline->usedCores));
    const double waveTarget = std::max(0.0, heuristics_.waveTargetBlocksPerCore);
    if (!(waveTarget > 0.0 && waveBaseline->vfBurstAvgCore >= heuristics_.waveMinBurstCore &&
          baselineAvgBlocks < waveTarget)) {
        return;
    }
    const uint32_t baseInW = static_cast<uint32_t>(std::max<int64_t>(1, waveBaseline->inFactor));
    const uint32_t baseOutW = static_cast<uint32_t>(
        std::max<int64_t>(1, axisSet.sameCutAxis ? waveBaseline->inFactor : waveBaseline->outFactor));
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    CollectWavePairs(axisSet, dataBudget, baseInW, baseOutW, pairs);
    for (const auto& pair : pairs) {
        CandidateMetrics refinedMetrics{};
        uint8_t repairStage = GATHER_STAGE_NONE;
        if (EvalWithRepair(axisSet, borrow, pair.first, pair.second, dataBudget, true, repairStage, refinedMetrics) &&
            refinedMetrics.vfBurstAvgCore >= heuristics_.waveMinBurstCore &&
            refinedMetrics.tileBytes >= static_cast<uint64_t>(heuristics_.waveMinTileBytes)) {
            ConsiderCandidate(refinedMetrics, state);
        }
    }
}

void TransposeGatherStrategy::CollectCoreBalancePairs(const AxisSet& axisSet, uint32_t baseInFactor,
                                                      uint32_t baseOutFactor,
                                                      std::vector<std::pair<uint32_t, uint32_t>>& pairs) const
{
    const int64_t coreNum = std::max<int64_t>(1, platformParams_.coreNum > 0 ? platformParams_.coreNum : coreNum_);
    const int64_t minBlocks = std::max<int64_t>(
        1, static_cast<int64_t>(std::ceil(static_cast<double>(coreNum) * heuristics_.minCoreUtilRatio)));
    int64_t otherBlocks = 1;
    for (int8_t axis = 0; axis < axisSet.axisCount; ++axis) {
        if (axis != axisSet.curInAxis && axis != axisSet.curOutAxis && IsBlkAxis(axis, axisSet.blkFlags)) {
            otherBlocks *= std::max<int64_t>(1, shapeInfo_.reducedInShape[axis]);
        }
    }
    const int64_t targetCutBlocks = std::max<int64_t>(1, Ops::Base::CeilDiv(minBlocks, otherBlocks));
    if (axisSet.sameCutAxis) {
        const int64_t axisSize = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.inAxisSize));
        const int64_t fMaxCore = axisSize / targetCutBlocks;
        if (fMaxCore >= 1 && fMaxCore < static_cast<int64_t>(baseInFactor)) {
            const uint32_t fMaxCoreU = ClampFactorToUint32(fMaxCore);
            pairs.push_back({fMaxCoreU, fMaxCoreU});
        }
        return;
    }
    const int64_t inSize = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.inAxisSize));
    const int64_t outSize = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.outAxisSize));
    for (double scale : GATHER_CORE_BALANCE_SCALES) {
        uint32_t inFactor = ClampFactorToUint32(std::max<int64_t>(1, static_cast<int64_t>(baseInFactor * scale)));
        uint32_t outFactor = ClampFactorToUint32(std::max<int64_t>(1, static_cast<int64_t>(baseOutFactor * scale)));
        const int64_t cutBlocks = Ops::Base::CeilDiv(inSize, static_cast<int64_t>(inFactor)) *
                                  Ops::Base::CeilDiv(outSize, static_cast<int64_t>(outFactor));
        if (cutBlocks >= targetCutBlocks) {
            pairs.push_back({inFactor, outFactor});
            break;
        }
        while (inFactor > 1 || outFactor > 1) {
            if (inFactor >= outFactor && inFactor > 1) {
                inFactor = static_cast<uint32_t>(std::max<int64_t>(1, inFactor - 1));
            } else if (outFactor > 1) {
                outFactor = static_cast<uint32_t>(std::max<int64_t>(1, outFactor - 1));
            }
            const int64_t cutBlockCount = Ops::Base::CeilDiv(inSize, static_cast<int64_t>(inFactor)) *
                                          Ops::Base::CeilDiv(outSize, static_cast<int64_t>(outFactor));
            if (cutBlockCount >= targetCutBlocks) {
                pairs.push_back({inFactor, outFactor});
                break;
            }
        }
        break;
    }
}

void TransposeGatherStrategy::TryCoreBalanceCandidates(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                       uint32_t baseInFactor, uint32_t baseOutFactor,
                                                       SearchState& state) const
{
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    CollectCoreBalancePairs(axisSet, baseInFactor, baseOutFactor, pairs);
    EvaluateCandidatePairs(axisSet, borrow, dataBudget, pairs, state);
}

bool TransposeGatherStrategy::SearchAxisSet(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                            SearchState& state) const
{
    uint32_t inFactor = 1;
    uint32_t outFactor = 1;
    std::vector<CandidateMetrics> growResults;
    if (!GrowMaxBlock(axisSet, borrow, dataBudget, inFactor, outFactor, &growResults)) {
        return false;
    }
    bool anyEvaluated = false;
    for (const auto& result : growResults) {
        const uint32_t resultInFactor = static_cast<uint32_t>(result.inFactor);
        const uint32_t resultOutFactor = axisSet.sameCutAxis ? resultInFactor : static_cast<uint32_t>(result.outFactor);
        CandidateMetrics refinedMetrics{};
        uint8_t repairStage = GATHER_STAGE_NONE;
        if (EvalWithRepair(axisSet, borrow, resultInFactor, resultOutFactor, dataBudget, true, repairStage,
                           refinedMetrics)) {
            ConsiderCandidate(refinedMetrics, state);
            anyEvaluated = true;
        } else if (repairStage == GATHER_STAGE_BANK_CONFLICT) {
            TryShrinkForBank(axisSet, borrow, resultInFactor, resultOutFactor, dataBudget, state);
            anyEvaluated = true;
        }
    }
    if (!anyEvaluated) {
        return false;
    }
    TryRefinedCandidates(axisSet, borrow, dataBudget, growResults, state);
    TryWaveCandidates(axisSet, borrow, dataBudget, state);
    CandidateMetrics metrics{};
    uint8_t stage = GATHER_STAGE_NONE;
    if (EvalWithRepair(axisSet, borrow, inFactor, outFactor, dataBudget, true, stage, metrics)) {
        if (metrics.fallbackCore) {
            TryCoreBalanceCandidates(axisSet, borrow, dataBudget, inFactor, outFactor, state);
        }
    }
    if (!state.havePrimary && !state.haveFallback && stage == GATHER_STAGE_BANK_CONFLICT) {
        TryShrinkForBank(axisSet, borrow, inFactor, outFactor, dataBudget, state);
    }
    if (!state.havePrimary && !state.haveFallback) {
        return false;
    }
    return true;
}

bool TransposeGatherStrategy::SearchForBudget(int64_t dataBudget, SearchState& state) const
{
    if (dataBudget <= 0) {
        return false;
    }
    const int64_t eleLen = shapeInfo_.eleLenInBytes;
    const int64_t dataElems = std::max<int64_t>(1, dataBudget / std::max<int64_t>(1, eleLen));
    int64_t totalShapeElems = 1;
    for (int64_t axisIndex = 0; axisIndex < shapeInfo_.dim; ++axisIndex) {
        totalShapeElems *= std::max<int64_t>(1, shapeInfo_.reducedInShape[axisIndex]);
    }
    std::vector<uint32_t> deriveBudgets;
    // 预算阶梯 {1,2,4,8} + 9/8 派生：在边界 shape 上提供少量更小的派生预算，
    // 让双切分仍能找到可表达的轴集合，同时避免搜索空间膨胀。
    for (uint64_t divisor : GATHER_DERIVE_BUDGET_DIVISORS) {
        const uint64_t derivedBudget = static_cast<uint64_t>(dataElems) / divisor;
        if (derivedBudget == 0) {
            continue;
        }
        AddUniqueBudget(derivedBudget, deriveBudgets);
        if (divisor == GATHER_DERIVE_BUDGET_DIVISORS[0]) {
            const uint64_t altBudget = derivedBudget + Ops::Base::CeilDiv(derivedBudget, GATHER_ALT_BUDGET_DIVISOR);
            if (altBudget < static_cast<uint64_t>(totalShapeElems)) {
                AddUniqueBudget(altBudget, deriveBudgets);
            }
        }
    }
    bool any = false;
    for (int64_t cap : GATHER_MAX_CORE_AXIS_CANDIDATES) {
        for (uint32_t deriveBudget : deriveBudgets) {
            AxisSet axisSet{};
            if (!BuildAxisSet(deriveBudget, static_cast<size_t>(cap), axisSet)) {
                continue;
            }
            for (bool borrow : {true, false}) {
                if (SearchAxisSet(axisSet, borrow, dataBudget, state)) {
                    any = true;
                }
            }
        }
    }
    return any;
}

int64_t TransposeGatherStrategy::CalcInitialIndexReserve(int64_t eleLen, int64_t ubSize, int64_t ubBlock,
                                                         int64_t indexBytes) const
{
    int64_t initialIndexReserve = 0;
    if (eleLen == GATHER_ELEM_BYTES_8) {
        // 8B 数据两寄存器宽：索引预留按 sqrt(UB/eleLen) 的 8 组对齐，避免索引挤压数据槽
        const uint64_t elems = static_cast<uint64_t>(std::max<int64_t>(1, ubSize)) / static_cast<uint64_t>(eleLen);
        const uint64_t blockElems = static_cast<uint64_t>(std::max<int64_t>(1, ubBlock / eleLen));
        const uint64_t sqrtElems = Ops::Base::FloorAlign(static_cast<uint64_t>(std::sqrt(static_cast<double>(elems))),
                                                         blockElems);
        initialIndexReserve = static_cast<int64_t>(Ops::Base::CeilAlign(
            sqrtElems * static_cast<uint64_t>(indexBytes) * static_cast<uint64_t>(GATHER_INDEX_RESERVE_GROUP_COUNT),
            GATHER_INDEX_RESERVE_ALIGN_BYTES));
        if (initialIndexReserve >= ubSize) {
            initialIndexReserve = Ops::Base::CeilAlign(platformParams_.VregIndexElems(indexBytes) * indexBytes,
                                                       ubBlock);
        }
    } else {
        initialIndexReserve = Ops::Base::CeilAlign(platformParams_.VregIndexElems(indexBytes) * indexBytes, ubBlock);
    }
    return std::max<int64_t>(initialIndexReserve, ubBlock);
}

AxisSet TransposeGatherStrategy::RebuildAxisSetFromMetrics(const CandidateMetrics& metrics) const
{
    AxisSet axisSet{};
    const int8_t axisCount = static_cast<int8_t>(shapeInfo_.dim);
    const int64_t eleLen = shapeInfo_.eleLenInBytes;
    axisSet.axisCount = axisCount;
    axisSet.eleLen = eleLen;
    axisSet.elemPerBlock = std::max<int64_t>(1, platformParams_.ubBlockSize / std::max<int64_t>(1, eleLen));
    axisSet.curInAxis = metrics.inCutAxis;
    axisSet.curOutAxis = metrics.outCutAxis;
    axisSet.sameCutAxis = (metrics.inCutAxis == metrics.outCutAxis);
    axisSet.cap = metrics.cap;
    for (int8_t axisIndex = 0; axisIndex < axisCount; ++axisIndex) {
        axisSet.blkFlags[axisIndex] = metrics.blkFlags[axisIndex];
    }
    for (int8_t inputAxis = 0; inputAxis < axisCount; ++inputAxis) {
        if (!axisSet.blkFlags[inputAxis]) {
            axisSet.axisAtPos.push_back(inputAxis);
        }
    }
    for (int8_t outputPos = 0; outputPos < axisCount; ++outputPos) {
        const int8_t inputAxis = static_cast<int8_t>(shapeInfo_.reducedPerm[outputPos]);
        axisSet.outPosOfAxis[inputAxis] = outputPos;
        if (!axisSet.blkFlags[inputAxis]) {
            axisSet.outOrdered.push_back(inputAxis);
        }
    }
    axisSet.ubAxesCnt = static_cast<int8_t>(axisSet.axisAtPos.size());
    axisSet.baseIn = static_cast<uint32_t>(std::max<int64_t>(1, metrics.inFactor));
    axisSet.baseOut = static_cast<uint32_t>(std::max<int64_t>(1, metrics.outFactor));
    axisSet.inAxisSize = static_cast<uint64_t>(shapeInfo_.reducedInShape[axisSet.curInAxis]);
    axisSet.outAxisSize = static_cast<uint64_t>(shapeInfo_.reducedInShape[axisSet.curOutAxis]);
    return axisSet;
}

void TransposeGatherStrategy::TryGridCandidates(const AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                                SearchState& state) const
{
    const int64_t eleLen = axisSet.eleLen;
    const int64_t baseElems = CalcAxisBaseElems(axisSet);
    const int64_t budgetElems = std::max<int64_t>(1, dataBudget / std::max<int64_t>(1, eleLen));
    const int64_t rawMaxIn = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.inAxisSize));
    const int64_t rawMaxOut = static_cast<int64_t>(std::max<uint64_t>(1, axisSet.outAxisSize));
    const int64_t maxIn = static_cast<int64_t>(ClampAxisSizeToFactorBound(axisSet.inAxisSize));
    const int64_t maxOut = static_cast<int64_t>(ClampAxisSizeToFactorBound(axisSet.outAxisSize));
    int8_t outCutPos = GATHER_INVALID_CUT_POS;
    const int64_t outBaseRun = CalcOutBaseRunAndCutPos(axisSet, outCutPos);
    const int64_t vlData = std::max<int64_t>(1, platformParams_.VregDataElems(eleLen));
    const int64_t stepOut = CalcOutStep(vlData, outBaseRun);
    const int64_t fixedProd = std::max<int64_t>(1, baseElems);
    const int64_t budgetProd = std::max<int64_t>(1, budgetElems / fixedProd);
    const int64_t coreNum = std::max<int64_t>(1, platformParams_.coreNum > 0 ? platformParams_.coreNum : coreNum_);
    std::vector<uint32_t> inVals;
    std::vector<uint32_t> outVals;
    std::vector<uint32_t> inDivs;
    std::vector<uint32_t> outDivs;
    std::vector<uint32_t> inCuts;
    std::vector<uint32_t> outCuts;
    const int64_t root = static_cast<int64_t>(std::sqrt(static_cast<double>(budgetProd)));
    FillGridAxisAnchors(rawMaxIn, maxIn, static_cast<int64_t>(axisSet.baseIn), root, coreNum, inVals, inDivs, inCuts);
    FillGridAxisAnchors(rawMaxOut, maxOut, static_cast<int64_t>(axisSet.baseOut), root, coreNum, outVals, outDivs,
                        outCuts);
    const int64_t align = std::max<int64_t>(1, axisSet.elemPerBlock);
    std::vector<std::pair<uint32_t, uint32_t>> pairs;
    GridPairCollector collector(axisSet, maxIn, maxOut, budgetProd, align, stepOut, pairs);
    collector.Collect(inVals, outVals, inDivs, outDivs, inCuts, outCuts);
    EvaluateCandidatePairs(axisSet, borrow, dataBudget, pairs, state);
}

bool TransposeGatherStrategy::ConvergeBudgetFixedPoint(int64_t startD, bool capMode, int64_t ubSize, int64_t ubBlock,
                                                       int64_t capLimit, int64_t& dataBudget) const
{
    dataBudget = startD;
    bool valid = false;
    // UB/索引预算固定点：按当前最优候选的实际索引占用回收数据预算（4 数据槽），
    // 直到数据预算不再收缩（nextBudget >= dataBudget 即收敛）；预算过大时按 3/4 递减重试。
    for (int iteration = 0; iteration < GATHER_FIXED_POINT_MAX_ITERS; ++iteration) {
        SearchState iterState{};
        SearchForBudget(dataBudget, iterState);
        if (!iterState.havePrimary && !iterState.haveFallback) {
            dataBudget = Ops::Base::FloorAlign(
                dataBudget * GATHER_BUDGET_SHRINK_NUMERATOR / GATHER_BUDGET_SHRINK_DENOMINATOR, ubBlock);
            if (dataBudget <= 0) {
                break;
            }
            continue;
        }
        const CandidateMetrics& chosen = iterState.havePrimary ? iterState.bestPrimary : iterState.bestFallback;
        const int64_t indexAlloc = Ops::Base::CeilAlign(chosen.indexBytes, ubBlock);
        int64_t nextBudget = Ops::Base::FloorAlign(Ops::Base::FloorDiv(ubSize - indexAlloc, GATHER_DATA_SLOT_COUNT),
                                                   ubBlock);
        if (capMode) {
            nextBudget = std::min(nextBudget, capLimit);
        }
        if (nextBudget <= 0) {
            break;
        }
        if (nextBudget >= dataBudget) {
            // 保守固定点：数据预算不再收缩即收敛（避免 nextBudget>dataBudget 时重复搜索同一预算）
            valid = true;
            break;
        }
        dataBudget = nextBudget;
        valid = true;
        if (iteration == GATHER_FIXED_POINT_MAX_ITERS - 1) {
            break;
        }
    }
    return valid;
}

void TransposeGatherStrategy::ExtendStateWithGridCandidates(SearchState& state, int64_t dataBudget) const
{
    if (state.havePrimary) {
        const AxisSet gridAxisSet = RebuildAxisSetFromMetrics(state.bestPrimary);
        if (gridAxisSet.ubAxesCnt > 0) {
            TryGridCandidates(gridAxisSet, state.bestPrimary.borrow, dataBudget, state);
        }
    }
    if (state.haveFallback) {
        const AxisSet gridAxisSet = RebuildAxisSetFromMetrics(state.bestFallback);
        if (gridAxisSet.ubAxesCnt > 0) {
            TryGridCandidates(gridAxisSet, state.bestFallback.borrow, dataBudget, state);
        }
    }
}

void TransposeGatherStrategy::SearchBudgetFixedPoint(int64_t startD, bool capMode, int64_t ubSize, int64_t ubBlock,
                                                     int64_t capLimit, std::vector<CandidateMetrics>& candidates) const
{
    int64_t dataBudget = startD;
    if (!ConvergeBudgetFixedPoint(startD, capMode, ubSize, ubBlock, capLimit, dataBudget)) {
        return;
    }
    // 固定点收敛后按最终数据预算重新搜索，保证布局/预算一致
    SearchState finalState{};
    SearchForBudget(dataBudget, finalState);
    if (!finalState.havePrimary && !finalState.haveFallback) {
        return;
    }
    const bool havePreGridLegacy = finalState.haveLegacyPrimary || finalState.haveLegacyFallback;
    CandidateMetrics preGridLegacy{};
    if (havePreGridLegacy) {
        preGridLegacy = finalState.haveLegacyPrimary ? finalState.bestLegacyPrimary : finalState.bestLegacyFallback;
    }
    SearchState refinedState = finalState;
    ExtendStateWithGridCandidates(refinedState, dataBudget);
    finalState = refinedState;
    const CandidateMetrics& chosen = finalState.havePrimary ? finalState.bestPrimary : finalState.bestFallback;
    // 保留 grid 扩展前的 legacy 候选作为稳定锚点，避免扩展候选覆盖既有布局。
    if (havePreGridLegacy && GATHER_DATA_SLOT_COUNT * preGridLegacy.dataBudget + preGridLegacy.indexBytes <= ubSize) {
        preGridLegacy.preGridLegacy = true;
        candidates.push_back(preGridLegacy);
    }
    if (finalState.haveLegacyPrimary || finalState.haveLegacyFallback) {
        const CandidateMetrics& legacyChosen = finalState.haveLegacyPrimary ? finalState.bestLegacyPrimary :
                                                                              finalState.bestLegacyFallback;
        if (GATHER_DATA_SLOT_COUNT * legacyChosen.dataBudget + legacyChosen.indexBytes <= ubSize) {
            candidates.push_back(legacyChosen);
        }
    }
    candidates.push_back(chosen);
}

bool TransposeGatherStrategy::SelectExactBankCandidate(const std::vector<CandidateMetrics>& candidates, int64_t eleLen,
                                                       int64_t elemPerBlock, int64_t slotLimit,
                                                       CandidateMetrics& chosen) const
{
    // exact 模式的搜索阶段已按精确统计（不采样）执行并经 Finalize 门禁淘汰超限候选，
    // 候选的 bankMaxHits 即为精确值，直接取排序后首个满足上限的候选。
    if (exactBankMode_) {
        for (const auto& candidate : candidates) {
            if (candidate.bankMaxHits <= slotLimit) {
                chosen = candidate;
                return true;
            }
        }
        return false;
    }
    // 普通模式允许 burst 采样，可能低估冲突，这里按精确统计复核：
    // 以 slotLimit+1 作为提前返回上限（超限候选在首个超限 burst 立即返回），并跳过重复 UB 布局。
    const uint32_t exactHitsCap = static_cast<uint32_t>(
        std::max<int64_t>(1, std::min<int64_t>(slotLimit + 1, static_cast<int64_t>(UINT32_MAX))));
    std::set<std::vector<int64_t>> evaluatedLayouts;
    for (const auto& candidate : candidates) {
        if (candidate.ub.ubAxesCnt <= 0) {
            continue;
        }
        std::vector<int64_t> layoutKey = {candidate.inCutAxis,
                                          candidate.outCutAxis,
                                          candidate.inFactor,
                                          candidate.outFactor,
                                          candidate.rowPad,
                                          candidate.hasInTail ? 1 : 0,
                                          candidate.hasOutTail ? 1 : 0,
                                          candidate.inTailFactor,
                                          candidate.outTailFactor,
                                          candidate.ub.ubAxesCnt,
                                          candidate.ub.inUbInCutPos,
                                          candidate.ub.inUbOutCutPos,
                                          candidate.ub.outUbInCutPos,
                                          candidate.ub.outUbOutCutPos,
                                          candidate.ub.inUbCutAxisFactor,
                                          candidate.ub.outUbCutAxisFactor,
                                          candidate.ub.inRowPadElems};
        for (int8_t axisPos = 0; axisPos < candidate.ub.ubAxesCnt; ++axisPos) {
            layoutKey.push_back(candidate.ub.inUbAxes[axisPos]);
            layoutKey.push_back(candidate.ub.outUbAxes[axisPos]);
            layoutKey.push_back(candidate.ub.ubPerm[axisPos]);
        }
        if (!evaluatedLayouts.insert(layoutKey).second) {
            continue;
        }
        const int64_t exactHits = CalcBankMaxHits(candidate.ub, eleLen, elemPerBlock, candidate.hasInTail,
                                                  candidate.hasOutTail, candidate.inTailFactor, candidate.outTailFactor,
                                                  candidate.rowPad, exactHitsCap, false);
        if (exactHits <= slotLimit) {
            CandidateMetrics exactCandidate = candidate;
            exactCandidate.bankMaxHits = exactHits;
            chosen = exactCandidate;
            return true;
        }
    }
    return false;
}

void TransposeGatherStrategy::CollectBudgetCandidates(int64_t eleLen, int64_t ubSize, int64_t ubBlock,
                                                      int64_t indexBytes, int64_t capLimit,
                                                      std::vector<CandidateMetrics>& candidates) const
{
    const std::vector<bool> capModes = BuildCapModes(eleLen);
    for (bool capMode : capModes) {
        const int64_t initialIndexReserve = CalcInitialIndexReserve(eleLen, ubSize, ubBlock, indexBytes);
        int64_t maxBudget = Ops::Base::FloorAlign(
            Ops::Base::FloorDiv(ubSize - initialIndexReserve, GATHER_DATA_SLOT_COUNT), ubBlock);
        const int64_t legacyBudget = Ops::Base::FloorAlign(
            ubSize * eleLen / (GATHER_DATA_SLOT_COUNT * eleLen + indexBytes), ubBlock);
        if (capMode) {
            maxBudget = std::min(maxBudget, capLimit);
        }
        std::vector<int64_t> startBudgets;
        AddUniqueStartBudget(maxBudget, capMode, capLimit, startBudgets);
        AddUniqueStartBudget(legacyBudget, capMode, capLimit, startBudgets);
        for (int64_t startBudget : startBudgets) {
            SearchBudgetFixedPoint(startBudget, capMode, ubSize, ubBlock, capLimit, candidates);
        }
    }
}

void TransposeGatherStrategy::CollectFallbackCandidates(int64_t eleLen, int64_t ubSize, int64_t ubBlock,
                                                        int64_t indexBytes, int64_t capLimit,
                                                        std::vector<CandidateMetrics>& candidates) const
{
    // legacy 固定比例预算兜底
    const int64_t fallbackBudget = Ops::Base::FloorAlign(
        ubSize * eleLen / (GATHER_DATA_SLOT_COUNT * eleLen + indexBytes), ubBlock);
    const std::vector<bool> capModes = BuildCapModes(eleLen);
    for (bool capMode : capModes) {
        const int64_t usedBudget = capMode ? std::min(fallbackBudget, capLimit) : fallbackBudget;
        SearchState state{};
        SearchForBudget(usedBudget, state);
        if (state.havePrimary) {
            candidates.push_back(state.bestPrimary);
        } else if (state.haveFallback) {
            candidates.push_back(state.bestFallback);
        }
    }
}

void TransposeGatherStrategy::ApplyCandidateGuards(std::vector<CandidateMetrics>& candidates) const
{
    bool anyPrimary = false;
    for (const auto& candidate : candidates) {
        if (!candidate.fallbackCore) {
            anyPrimary = true;
            break;
        }
    }
    const CandidateMetrics* legacyBest = nullptr;
    const CandidateMetrics* preGridBest = nullptr;
    for (const auto& candidate : candidates) {
        if (anyPrimary && candidate.fallbackCore) {
            continue;
        }
        if (legacyBest == nullptr || candidate.legacyRankScore < legacyBest->legacyRankScore) {
            legacyBest = &candidate;
        }
        if (candidate.preGridLegacy &&
            (preGridBest == nullptr || candidate.legacyRankScore < preGridBest->legacyRankScore)) {
            preGridBest = &candidate;
        }
    }
    const CandidateMetrics* baseline = legacyBest;
    if (baseline != nullptr && preGridBest != nullptr && ShouldRollbackToPreGrid(*baseline, *preGridBest)) {
        // 稳定锚点修正：legacy 最佳候选仅无收益 tile 收缩或尾块恶化时回退 pre-grid legacy 基线。
        baseline = preGridBest;
    }
    const int64_t coreNumGuard = std::max<int64_t>(1, platformParams_.coreNum > 0 ? platformParams_.coreNum : coreNum_);
    std::vector<CandidateMetrics> guarded;
    guarded.reserve(candidates.size());
    for (const auto& candidate : candidates) {
        if (anyPrimary != !candidate.fallbackCore) {
            continue;
        }
        if (PassesBaseGuard(candidate, *baseline) && PassesOutSegGuard(candidate, *baseline) &&
            PassesBlockInflationGuard(candidate, *baseline, coreNumGuard) &&
            PassesHardBlockGuard(candidate, *baseline) && !IsNoGainTileShrink(candidate, *baseline) &&
            PassesPhaseCollapseGuard(candidate, *baseline)) {
            guarded.push_back(candidate);
        }
    }
    if (!guarded.empty()) {
        ApplyMinTileSpreadFilter(*baseline, coreNumGuard, guarded);
        candidates.swap(guarded);
    }
}

TilingStatus TransposeGatherStrategy::DoExecute()
{
    InitPlatformParams();
    const int64_t eleLen = shapeInfo_.eleLenInBytes;
    const int64_t ubSize = platformParams_.ubSize;
    const int64_t ubBlock = std::max<int64_t>(1, platformParams_.ubBlockSize);
    const int64_t indexBytes = platformParams_.IndexBytes(eleLen);
    std::vector<CandidateMetrics> candidates;
    const std::vector<bool> capModes = BuildCapModes(eleLen);
    const int64_t capLimit = (eleLen == GATHER_ELEM_BYTES_1) ?
                                 Ops::Base::FloorAlign(ubSize / heuristics_.byte1CapDivisor, ubBlock) :
                                 std::numeric_limits<int64_t>::max();
    CollectBudgetCandidates(eleLen, ubSize, ubBlock, indexBytes, capLimit, candidates);
    if (candidates.empty()) {
        CollectFallbackCandidates(eleLen, ubSize, ubBlock, indexBytes, capLimit, candidates);
    }
    if (candidates.empty()) {
        OP_LOGD(context_, "Gather no feasible layout, fallback.");
        return TilingStatus::FALLBACK;
    }
    ApplyCandidateGuards(candidates);
    std::sort(candidates.begin(), candidates.end(), OverallCandidateLess{});
    CandidateMetrics chosen{};
    const int64_t vlData = std::max<int64_t>(1, platformParams_.VregDataElems(eleLen));
    const int64_t idealHits = std::max<int64_t>(1, Ops::Base::CeilDiv(vlData, platformParams_.ubSubbankPeriod));
    const int64_t slotLimit = heuristics_.bankReplayLimit * idealHits;
    const int64_t elemPerBlock = std::max<int64_t>(1, ubBlock / std::max<int64_t>(1, eleLen));
    const bool foundExact = SelectExactBankCandidate(candidates, eleLen, elemPerBlock, slotLimit, chosen);
    if (!foundExact) {
        if (!exactBankMode_) {
            exactBankMode_ = true;
            return DoExecute();
        }
        OP_LOGD(context_, "Gather exact bank gate failed, fallback.");
        return TilingStatus::FALLBACK;
    }
    CommitChosenCandidate(chosen);
    if (!ValidateTilingDataFields(dataTensorSize_, indexTensorSize_, lastOutRowPitchElems_, ubSplitInfo_, blkSplitInfo_,
                                  lastMetrics_, platformParams_, eleLen)) {
        OP_LOGW(context_, "Gather chosen candidate tiling fields invalid, fallback.");
        return TilingStatus::FALLBACK;
    }
    return TilingStatus::SUCCESS;
}

bool TransposeGatherStrategy::SetTilingData()
{
    auto* tiling = context_->GetTilingData<TransposeGatherTilingData>();
    if (tiling == nullptr) {
        OP_LOGE(context_, "get tiling data failed, capacity is not enough!");
        return false;
    }
    tiling->dataTensorSize = dataTensorSize_;
    tiling->indexTensorSize = indexTensorSize_;
    tiling->blkAxesCnt = blkSplitInfo_.blkAxesCnt;
    tiling->blkInUbCutPos = blkSplitInfo_.blkInUbCutPos;
    tiling->blkOutUbCutPos = blkSplitInfo_.blkOutUbCutPos;
    tiling->ubAxesCnt = ubSplitInfo_.ubAxesCnt;
    tiling->inUbInCutPos = ubSplitInfo_.inUbInCutPos;
    tiling->inUbOutCutPos = ubSplitInfo_.inUbOutCutPos;
    tiling->outUbInCutPos = ubSplitInfo_.outUbInCutPos;
    tiling->outUbOutCutPos = ubSplitInfo_.outUbOutCutPos;
    tiling->blkFactor = blkSplitInfo_.blkFactor;
    tiling->blkTailFactor = blkSplitInfo_.blkTailFactor;
    tiling->inUbCutAxisSize = ubSplitInfo_.inUbCutAxisSize;
    tiling->outUbCutAxisSize = ubSplitInfo_.outUbCutAxisSize;
    tiling->inUbCutAxisFactor = ubSplitInfo_.inUbCutAxisFactor;
    tiling->outUbCutAxisFactor = ubSplitInfo_.outUbCutAxisFactor;
    tiling->inRowPadElems = static_cast<uint32_t>(std::max(ubSplitInfo_.inRowPadElems, 0));
    tiling->inPadOuterSrcStride0 = ubSplitInfo_.inPadOuterSrcStride0;
    tiling->inPadOuterSrcStride1 = ubSplitInfo_.inPadOuterSrcStride1;
    tiling->inRowPadRowSrcStride = ubSplitInfo_.inRowPadRowSrcStride;
    tiling->axis0InSrcStride = ubSplitInfo_.axis0InSrcStride;
    tiling->axis1InSrcStride = ubSplitInfo_.axis1InSrcStride;
    tiling->axis2InSrcStride = ubSplitInfo_.axis2InSrcStride;
    tiling->axis0OutDstStride = ubSplitInfo_.axis0OutDstStride;
    tiling->axis1OutDstStride = ubSplitInfo_.axis1OutDstStride;
    tiling->axis2OutDstStride = ubSplitInfo_.axis2OutDstStride;
    tiling->outRowPitchElems = static_cast<uint32_t>(std::max<int64_t>(0, lastOutRowPitchElems_));
    tiling->inTailFactor = static_cast<uint32_t>(lastMetrics_.hasInTail ? lastMetrics_.inTailFactor : 0);
    tiling->outTailFactor = static_cast<uint32_t>(lastMetrics_.hasOutTail ? lastMetrics_.outTailFactor : 0);
    std::copy(blkSplitInfo_.blkAxes, blkSplitInfo_.blkAxes + GATHER_MAX_TRANS_AXIS_NUM, tiling->blkAxes);
    std::copy(blkSplitInfo_.blkAxesInAOffset, blkSplitInfo_.blkAxesInAOffset + GATHER_MAX_TRANS_AXIS_NUM,
              tiling->blkAxesInAOffset);
    std::copy(blkSplitInfo_.blkAxesOutAOffset, blkSplitInfo_.blkAxesOutAOffset + GATHER_MAX_TRANS_AXIS_NUM,
              tiling->blkAxesOutAOffset);
    std::copy(ubSplitInfo_.inUbAxes, ubSplitInfo_.inUbAxes + GATHER_MAX_UB_AXIS_NUM, tiling->inUbAxes);
    std::copy(ubSplitInfo_.outUbAxes, ubSplitInfo_.outUbAxes + GATHER_MAX_UB_AXIS_NUM, tiling->outUbAxes);
    std::copy(ubSplitInfo_.ubPerm, ubSplitInfo_.ubPerm + GATHER_MAX_UB_AXIS_NUM, tiling->ubPerm);
    for (int phaseId = 0; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        tiling->indexPhaseOffsetElems[phaseId] = static_cast<uint32_t>(
            std::max<int64_t>(0, lastMetrics_.indexPhaseOffsetElems[phaseId]));
    }
    return true;
}

void TransposeGatherStrategy::CommitChosenCandidate(const CandidateMetrics& chosen)
{
    lastMetrics_ = chosen;
    dataTensorSize_ = static_cast<uint32_t>(chosen.dataBudget);
    indexTensorSize_ = static_cast<uint32_t>(chosen.indexBytes);
    ubSplitInfo_ = chosen.ub;
    blkSplitInfo_ = chosen.blk;
    lastOutRowPitchElems_ = chosen.outRowPitchElems;
}

/// 格式化日志用基础标量字段：数据/索引槽字节数与 block 轴计数、输入输出尾块轴位置。
static std::string BuildTilingBaseScalarLine(uint32_t dataTensorSize, uint32_t indexTensorSize,
                                             const BlockSplitInfo& blkSplitInfo)
{
    std::ostringstream oss;
    oss << "dataTensorSize=" << dataTensorSize << ", indexTensorSize=" << indexTensorSize
        << ", blkAxesCnt=" << static_cast<int32_t>(blkSplitInfo.blkAxesCnt)
        << ", blkInUbCutPos=" << static_cast<int32_t>(blkSplitInfo.blkInUbCutPos)
        << ", blkOutUbCutPos=" << static_cast<int32_t>(blkSplitInfo.blkOutUbCutPos) << ",";
    return oss.str();
}

/// 格式化日志用 UB 切分字段：UB 轴数、四个切轴位置与输入/输出切分轴尺寸/因子。
static std::string BuildTilingUbSplitLine(const UbSplitInfo& ubSplitInfo)
{
    std::ostringstream oss;
    oss << "ubAxesCnt=" << static_cast<int32_t>(ubSplitInfo.ubAxesCnt)
        << ", inUbInCutPos=" << static_cast<int32_t>(ubSplitInfo.inUbInCutPos)
        << ", inUbOutCutPos=" << static_cast<int32_t>(ubSplitInfo.inUbOutCutPos)
        << ", outUbInCutPos=" << static_cast<int32_t>(ubSplitInfo.outUbInCutPos)
        << ", outUbOutCutPos=" << static_cast<int32_t>(ubSplitInfo.outUbOutCutPos)
        << ", inUbCutAxisSize=" << ubSplitInfo.inUbCutAxisSize << ", outUbCutAxisSize=" << ubSplitInfo.outUbCutAxisSize
        << ", inUbCutAxisFactor=" << ubSplitInfo.inUbCutAxisFactor
        << ", outUbCutAxisFactor=" << ubSplitInfo.outUbCutAxisFactor << ",";
    return oss.str();
}

/// 格式化日志用分核/行距字段：blkFactor、blkTailFactor、rowPad、输出行距与输入输出尾块因子。
static std::string BuildTilingBlockFactorLine(int64_t outRowPitchElemsRaw, const UbSplitInfo& ubSplitInfo,
                                              const BlockSplitInfo& blkSplitInfo, const CandidateMetrics& lastMetrics)
{
    const uint32_t inRowPadElems = static_cast<uint32_t>(std::max(ubSplitInfo.inRowPadElems, 0));
    const uint32_t outRowPitchElems = static_cast<uint32_t>(std::max<int64_t>(0, outRowPitchElemsRaw));
    const uint32_t inTailFactor = static_cast<uint32_t>(lastMetrics.hasInTail ? lastMetrics.inTailFactor : 0);
    const uint32_t outTailFactor = static_cast<uint32_t>(lastMetrics.hasOutTail ? lastMetrics.outTailFactor : 0);
    std::ostringstream oss;
    oss << "blkFactor=" << blkSplitInfo.blkFactor << ", blkTailFactor=" << blkSplitInfo.blkTailFactor
        << ", inRowPadElems=" << inRowPadElems << ", outRowPitchElems=" << outRowPitchElems
        << ", inTailFactor=" << inTailFactor << ", outTailFactor=" << outTailFactor << ",";
    return oss.str();
}

/// 格式化日志用 GM 跨步字段：行距 pad 相关跨步与 loop0/1/2 的输入/输出跨步。
static std::string BuildTilingGmStrideLine(const UbSplitInfo& ubSplitInfo)
{
    std::ostringstream oss;
    oss << "inPadOuterSrcStride0=" << ubSplitInfo.inPadOuterSrcStride0
        << ", inPadOuterSrcStride1=" << ubSplitInfo.inPadOuterSrcStride1
        << ", inRowPadRowSrcStride=" << ubSplitInfo.inRowPadRowSrcStride
        << ", axis0InSrcStride=" << ubSplitInfo.axis0InSrcStride
        << ", axis1InSrcStride=" << ubSplitInfo.axis1InSrcStride
        << ", axis2InSrcStride=" << ubSplitInfo.axis2InSrcStride
        << ", axis0OutDstStride=" << ubSplitInfo.axis0OutDstStride
        << ", axis1OutDstStride=" << ubSplitInfo.axis1OutDstStride
        << ", axis2OutDstStride=" << ubSplitInfo.axis2OutDstStride << ",";
    return oss.str();
}

/// 格式化日志用 block 轴字段：各 block 轴尺寸与输入/输出偏移数组。
static std::string BuildTilingBlkAxisLine(const BlockSplitInfo& blkSplitInfo)
{
    std::ostringstream oss;
    oss << "blkAxes=[";
    for (int8_t i = 0; i < GATHER_MAX_TRANS_AXIS_NUM; ++i) {
        oss << (i == 0 ? "" : ",") << blkSplitInfo.blkAxes[i];
    }
    oss << "], blkAxesInAOffset=[";
    for (int8_t i = 0; i < GATHER_MAX_TRANS_AXIS_NUM; ++i) {
        oss << (i == 0 ? "" : ",") << blkSplitInfo.blkAxesInAOffset[i];
    }
    oss << "], blkAxesOutAOffset=[";
    for (int8_t i = 0; i < GATHER_MAX_TRANS_AXIS_NUM; ++i) {
        oss << (i == 0 ? "" : ",") << blkSplitInfo.blkAxesOutAOffset[i];
    }
    oss << "],";
    return oss.str();
}

/// 格式化日志用 UB 轴字段：输入/输出 UB 各轴长度与轴排列 ubPerm。
static std::string BuildTilingUbAxisLine(const UbSplitInfo& ubSplitInfo)
{
    std::ostringstream oss;
    oss << "inUbAxes=[";
    for (int8_t i = 0; i < GATHER_MAX_UB_AXIS_NUM; ++i) {
        oss << (i == 0 ? "" : ",") << ubSplitInfo.inUbAxes[i];
    }
    oss << "], outUbAxes=[";
    for (int8_t i = 0; i < GATHER_MAX_UB_AXIS_NUM; ++i) {
        oss << (i == 0 ? "" : ",") << ubSplitInfo.outUbAxes[i];
    }
    oss << "], ubPerm=[";
    for (int8_t i = 0; i < GATHER_MAX_UB_AXIS_NUM; ++i) {
        oss << (i == 0 ? "" : ",") << static_cast<int32_t>(ubSplitInfo.ubPerm[i]);
    }
    oss << "],";
    return oss.str();
}

/// 格式化日志用索引相位字段：各可达相位索引槽的起始元素偏移。
static std::string BuildTilingIndexPhaseLine(const CandidateMetrics& lastMetrics)
{
    std::ostringstream oss;
    oss << "indexPhaseOffsetElems=[";
    for (int64_t phaseId = 0; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        oss << (phaseId == 0 ? "" : ",")
            << static_cast<uint32_t>(std::max<int64_t>(0, lastMetrics.indexPhaseOffsetElems[phaseId]));
    }
    oss << "]";
    return oss.str();
}

void TransposeGatherStrategy::LogTilingData()
{
    OP_LOGI(context_, "The gather tiling data is: %s",
            BuildTilingBaseScalarLine(dataTensorSize_, indexTensorSize_, blkSplitInfo_).c_str());
    OP_LOGI(context_, "%s", BuildTilingUbSplitLine(ubSplitInfo_).c_str());
    OP_LOGI(context_, "%s",
            BuildTilingBlockFactorLine(lastOutRowPitchElems_, ubSplitInfo_, blkSplitInfo_, lastMetrics_).c_str());
    OP_LOGI(context_, "%s", BuildTilingGmStrideLine(ubSplitInfo_).c_str());
    OP_LOGI(context_, "%s", BuildTilingBlkAxisLine(blkSplitInfo_).c_str());
    OP_LOGI(context_, "%s", BuildTilingUbAxisLine(ubSplitInfo_).c_str());
    OP_LOGI(context_, "%s", BuildTilingIndexPhaseLine(lastMetrics_).c_str());
}

} // namespace optiling
