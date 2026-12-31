/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TEST_TRANSPOSE_TILING_GATHER_MODEL_H
#define TEST_TRANSPOSE_TILING_GATHER_MODEL_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "../../../../op_kernel/arch35/transpose_tiling_data.h"
#include "../../../../op_host/arch35/transpose_tiling_gather_platform.h"

namespace transpose_gather_ut {

using namespace optiling::TransposeGather;

struct GatherCase {
    std::string id;
    ge::DataType dtype;
    int64_t eleLen;
    std::vector<int64_t> shape;
    std::vector<int64_t> perm;
};

struct GatherCoverage {
    int64_t cases = 0;
    int64_t blocks = 0;
    bool sawNoTail = false;
    bool sawInTailOnly = false;
    bool sawOutTailOnly = false;
    bool sawBothTail = false;
    bool sawSameTailAxis = false;
    bool sawDiffTailAxis = false;
    bool sawNon32Burst = false;
    bool sawGmNon32 = false;
    bool saw16BitIndex = false;
    bool saw4ByteIndex = false;
    bool sawMultiLoop = false;
    std::set<int> dims;
    std::set<int> eleLens;
    std::set<int> inUbCutPositions;
    std::set<int> outUbCutPositions;
};

struct GatherPlatform {
    int64_t coreNum = 48;
    int64_t ubSize = 253952;
    int64_t ubBlock = 32;
    int64_t vectorRegBytes = 256;
    int64_t subbankPeriod = 64;
    int64_t subbankStride = 8;
    int64_t BankPeriod() const { return std::max<int64_t>(1, subbankPeriod * subbankStride); }
};

class GatherModel {
public:
    GatherModel(const Transpose::TransposeGatherTilingData& tilingData, const GatherCase& testCase, int64_t ubSize,
                int64_t coreNum)
        : tilingData_(tilingData), testCase_(testCase), ubSize_(ubSize), coreNum_(coreNum)
    {
        platform_.ubSize = ubSize;
        platform_.coreNum = coreNum;
        elemPerBlock_ = std::max<int64_t>(1, platform_.ubBlock / testCase_.eleLen);
    }

    GatherModel(const Transpose::TransposeGatherTilingData& tilingData, const GatherCase& testCase,
                const GatherPlatform& platform)
        : tilingData_(tilingData),
          testCase_(testCase),
          ubSize_(platform.ubSize),
          coreNum_(platform.coreNum),
          platform_(platform)
    {
        elemPerBlock_ = std::max<int64_t>(1, platform_.ubBlock / testCase_.eleLen);
    }

    void Run(GatherCoverage& cov)
    {
        failures_.clear();
        ++cov.cases;
        cov.dims.insert(static_cast<int>(testCase_.shape.size()));
        cov.eleLens.insert(static_cast<int>(testCase_.eleLen));
        cov.inUbCutPositions.insert(tilingData_.inUbInCutPos);
        cov.outUbCutPositions.insert(tilingData_.outUbOutCutPos);
        if (testCase_.eleLen <= GATHER_ELEM_BYTES_2) {
            cov.saw16BitIndex = true;
        } else if (testCase_.eleLen == GATHER_ELEM_BYTES_4) {
            cov.saw4ByteIndex = true;
        }
        ValidateHeader();
        if (!failures_.empty()) {
            return;
        }
        ValidateUbLayout();
        if (!failures_.empty()) {
            return;
        }
        ValidateBankGate();
        if (!failures_.empty()) {
            return;
        }
        int64_t totalBlocks = 1;
        for (int8_t axisIndex = 0; axisIndex < tilingData_.blkAxesCnt; ++axisIndex) {
            totalBlocks *= tilingData_.blkAxes[axisIndex];
        }
        for (int64_t blk = 0; blk < totalBlocks; ++blk) {
            ValidateBlock(blk, cov);
            if (failures_.size() > GATHER_MAX_MODEL_FAILURES) {
                return;
            }
        }
    }

    const std::vector<std::string>& Failures() const { return failures_; }

    // 仅校验 tiling 头部/UB 布局/bank 门禁，不逐 block 模拟（用于超大 shape 的元数据校验）。
    void ValidateLayoutOnly()
    {
        failures_.clear();
        ValidateHeader();
        if (!failures_.empty()) {
            return;
        }
        ValidateUbLayout();
        if (!failures_.empty()) {
            return;
        }
        ValidateBankGate();
    }

    int64_t MaxPhaseInputUbElems() const
    {
        const bool hasInTail = (tilingData_.blkInUbCutPos != -1) && (tilingData_.inTailFactor != 0);
        const bool hasOutTail = (tilingData_.blkOutUbCutPos != -1) && (tilingData_.outTailFactor != 0);
        int64_t maxElems = 0;
        for (int64_t phase = GATHER_PHASE_MAIN; phase < GATHER_PHASE_COUNT; ++phase) {
            const bool phaseInTail = (phase & GATHER_PHASE_BIT_IN_TAIL) != 0;
            const bool phaseOutTail = (phase & GATHER_PHASE_BIT_OUT_TAIL) != 0;
            if ((phaseInTail && !hasInTail) || (phaseOutTail && !hasOutTail)) {
                continue;
            }
            int64_t inAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            int64_t outAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            BuildPhaseUbAxes(phase, inAx, outAx);
            maxElems = std::max(maxElems, CalcInUbElems(inAx, tilingData_.ubAxesCnt));
        }
        return maxElems;
    }

    int64_t MaxMteBlockCount() const
    {
        const bool hasInTail = (tilingData_.blkInUbCutPos != -1) && (tilingData_.inTailFactor != 0);
        const bool hasOutTail = (tilingData_.blkOutUbCutPos != -1) && (tilingData_.outTailFactor != 0);
        int64_t maxBlockCount = 1;
        for (int64_t phase = GATHER_PHASE_MAIN; phase < GATHER_PHASE_COUNT; ++phase) {
            const bool phaseInTail = (phase & GATHER_PHASE_BIT_IN_TAIL) != 0;
            const bool phaseOutTail = (phase & GATHER_PHASE_BIT_OUT_TAIL) != 0;
            if ((phaseInTail && !hasInTail) || (phaseOutTail && !hasOutTail)) {
                continue;
            }
            int64_t inAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            int64_t outAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            BuildPhaseUbAxes(phase, inAx, outAx);
            const int64_t lastPos = tilingData_.ubAxesCnt - 1;
            int64_t inBlockCount = 1;
            if (tilingData_.inRowPadElems > 0 && lastPos >= 1) {
                inBlockCount = inAx[lastPos - 1];
            } else if (tilingData_.inUbInCutPos > 0) {
                inBlockCount = inAx[tilingData_.inUbInCutPos - 1];
            }
            const int64_t outBlockCount = (tilingData_.outUbOutCutPos > 0) ? outAx[tilingData_.outUbOutCutPos - 1] : 1;
            maxBlockCount = std::max(maxBlockCount, std::max(inBlockCount, outBlockCount));
        }
        return maxBlockCount;
    }

private:
    static constexpr int64_t GATHER_MAX_MODEL_FAILURES = 32;

    static int64_t CeilDiv(int64_t dividend, int64_t divisor)
    {
        return divisor <= 0 ? 0 : (dividend + divisor - 1) / divisor;
    }
    static int64_t CeilAlign(int64_t value, int64_t alignment)
    {
        return alignment <= 0 ? value : CeilDiv(value, alignment) * alignment;
    }

    void Fail(const std::string& msg)
    {
        std::ostringstream os;
        os << "case=" << testCase_.id << " " << msg;
        failures_.push_back(os.str());
    }

    int64_t ShapeSize(const std::vector<int64_t>& shape, int64_t beginAxis, int64_t endAxis) const
    {
        int64_t shapeSize = 1;
        for (int64_t axisIndex = beginAxis; axisIndex < endAxis; ++axisIndex) {
            shapeSize *= shape[static_cast<size_t>(axisIndex)];
        }
        return shapeSize;
    }

    int64_t InputStride(int64_t ubIndex) const
    {
        return ShapeSize(testCase_.shape, ubIndex + 1, static_cast<int64_t>(testCase_.shape.size()));
    }

    int64_t OutputStride(int64_t ubIndex) const
    {
        int64_t outPos = -1;
        for (size_t innerAxisPos = 0; innerAxisPos < testCase_.perm.size(); ++innerAxisPos) {
            if (testCase_.perm[innerAxisPos] == ubIndex) {
                outPos = static_cast<int64_t>(innerAxisPos);
                break;
            }
        }
        return outPos < 0 ? 0 : ShapeSize(OutShape(), outPos + 1, static_cast<int64_t>(testCase_.shape.size()));
    }

    std::vector<int64_t> OutShape() const
    {
        std::vector<int64_t> out(testCase_.perm.size(), 1);
        for (size_t axisIndex = 0; axisIndex < testCase_.perm.size(); ++axisIndex) {
            out[axisIndex] = testCase_.shape[static_cast<size_t>(testCase_.perm[axisIndex])];
        }
        return out;
    }

    int64_t UbAxesInOffset(int8_t begIdx, const int64_t* inUb, int64_t ubAxesCnt, int64_t inUbInCutPos) const
    {
        int64_t computedValue = 1;
        if (begIdx + 1 >= inUbInCutPos) {
            for (int64_t axisIndex = begIdx + 1; axisIndex < ubAxesCnt; ++axisIndex) {
                computedValue *= inUb[axisIndex];
            }
        } else {
            for (int64_t axisIndex = inUbInCutPos - 1; axisIndex < ubAxesCnt; ++axisIndex) {
                computedValue *= inUb[axisIndex];
            }
            computedValue = CeilAlign(computedValue, elemPerBlock_);
            for (int64_t innerAxisPos = begIdx + 1; innerAxisPos < inUbInCutPos - 1; ++innerAxisPos) {
                computedValue *= inUb[innerAxisPos];
            }
        }
        return computedValue;
    }

    int64_t UbAxesOutOffset(int8_t begIdx, const int64_t* outUb, int64_t ubAxesCnt) const
    {
        int64_t computedValue = 1;
        for (int64_t axisIndex = begIdx + 1; axisIndex < ubAxesCnt; ++axisIndex) {
            computedValue *= outUb[axisIndex];
        }
        return computedValue;
    }

    int64_t CalcOutLenAlign(int64_t outLen, int8_t outCutPos, const int64_t* outUb, int64_t ubAxesCnt,
                            int64_t outRows) const
    {
        const int64_t eleLen = testCase_.eleLen;
        const int64_t compactAlign = CeilAlign(outLen, elemPerBlock_);
        if (outCutPos <= 0) {
            return compactAlign;
        }
        const int64_t bankPeriod = platform_.BankPeriod();
        const int64_t rowOddAlign = std::max<int64_t>(eleLen, bankPeriod / GATHER_HALF_BANK_DIVISOR);
        const int64_t compactBytes = compactAlign * eleLen;
        if (compactBytes % bankPeriod != 0) {
            return compactAlign;
        }
        if (outLen * eleLen < rowOddAlign) {
            return compactAlign;
        }
        const int64_t elemsPerUnit = std::max<int64_t>(1, rowOddAlign / eleLen);
        int64_t units = CeilDiv(compactAlign, elemsPerUnit);
        if (units % GATHER_PARITY_MODULUS == 0) {
            ++units;
        }
        int64_t oddAlign = units * elemsPerUnit;
        if (oddAlign % elemPerBlock_ != 0) {
            oddAlign = CeilAlign(oddAlign, elemPerBlock_);
        }
        const bool tooMuchPad = (oddAlign - outLen) * GATHER_DEFAULT_ROW_PAD_MAX_RATIO > outLen;
        const int64_t dataSize = static_cast<int64_t>(tilingData_.dataTensorSize);
        const bool overBudget = outRows * oddAlign * eleLen > dataSize;
        if (oddAlign > compactAlign && oddAlign % elemPerBlock_ == 0 && !tooMuchPad && !overBudget) {
            return oddAlign;
        }
        (void)outUb;
        (void)ubAxesCnt;
        return compactAlign;
    }

    void ValidateHeader()
    {
        if (tilingData_.dataTensorSize == 0 || tilingData_.indexTensorSize == 0) {
            Fail("tensor size is zero");
            return;
        }
        if (tilingData_.dataTensorSize % platform_.ubBlock != 0 ||
            tilingData_.indexTensorSize % platform_.ubBlock != 0) {
            Fail("data/index tensor size not 32B aligned");
        }
        const uint64_t ubUse = static_cast<uint64_t>(GATHER_DATA_SLOT_COUNT) * tilingData_.dataTensorSize +
                               tilingData_.indexTensorSize;
        if (ubUse > static_cast<uint64_t>(ubSize_)) {
            Fail("UB usage overflow: " + std::to_string(ubUse) + " > " + std::to_string(ubSize_));
        }
        if (tilingData_.ubAxesCnt <= 0 || tilingData_.ubAxesCnt > Transpose::TP_GATHER_UB_MAX_DIM_NUM) {
            Fail("invalid ubAxesCnt=" + std::to_string(tilingData_.ubAxesCnt));
        }
        if (tilingData_.blkAxesCnt < 0 || tilingData_.blkAxesCnt > Transpose::TP_GATHER_MAX_AXIS_NUM) {
            Fail("invalid blkAxesCnt=" + std::to_string(tilingData_.blkAxesCnt));
        }
        if (tilingData_.inUbInCutPos < 0 || tilingData_.inUbInCutPos >= tilingData_.ubAxesCnt ||
            tilingData_.inUbOutCutPos < 0 || tilingData_.inUbOutCutPos >= tilingData_.ubAxesCnt ||
            tilingData_.outUbInCutPos < 0 || tilingData_.outUbInCutPos >= tilingData_.ubAxesCnt ||
            tilingData_.outUbOutCutPos < 0 || tilingData_.outUbOutCutPos >= tilingData_.ubAxesCnt) {
            Fail("invalid ub cut position");
            return;
        }
        if (tilingData_.blkInUbCutPos < -1 || tilingData_.blkInUbCutPos >= tilingData_.blkAxesCnt ||
            tilingData_.blkOutUbCutPos < -1 || tilingData_.blkOutUbCutPos >= tilingData_.blkAxesCnt) {
            Fail("invalid blk cut position");
        }
        if (tilingData_.inUbCutAxisFactor <= 0 || tilingData_.outUbCutAxisFactor <= 0 ||
            tilingData_.inUbCutAxisSize <= 0 || tilingData_.outUbCutAxisSize <= 0) {
            Fail("invalid cut axis size/factor");
        }
        if (tilingData_.inRowPadElems > 0) {
            const int64_t cols = tilingData_.inUbAxes[tilingData_.ubAxesCnt - 1];
            if (((cols + tilingData_.inRowPadElems) * testCase_.eleLen) % platform_.ubBlock != 0) {
                Fail("rowPad aligned row width not 32B aligned");
            }
            if (tilingData_.ubAxesCnt < GATHER_DIM_COUNT_2 || tilingData_.ubAxesCnt > GATHER_MAX_ROW_PAD_AXIS_COUNT) {
                Fail("rowPad requires 2..4 ub axes");
            }
            if (tilingData_.inRowPadRowSrcStride <= 0) {
                Fail("rowPad row src stride not set");
            }
        }
        if (tilingData_.inUbCutAxisFactor > tilingData_.inUbCutAxisSize ||
            tilingData_.outUbCutAxisFactor > tilingData_.outUbCutAxisSize) {
            Fail("cut factor exceeds axis size");
        }
        {
            const int64_t dim = static_cast<int64_t>(testCase_.shape.size());
            std::set<int64_t> validInStrides{0};
            std::set<int64_t> validOutStrides{0};
            const std::vector<int64_t> outShape = OutShape();
            for (int64_t axisIndex = 0; axisIndex < dim; ++axisIndex) {
                validInStrides.insert(ShapeSize(testCase_.shape, axisIndex + 1, dim));
                validOutStrides.insert(ShapeSize(outShape, axisIndex + 1, dim));
            }
            const int64_t inStrideFields[] = {tilingData_.axis0InSrcStride,     tilingData_.axis1InSrcStride,
                                              tilingData_.axis2InSrcStride,     tilingData_.inPadOuterSrcStride0,
                                              tilingData_.inPadOuterSrcStride1, tilingData_.inRowPadRowSrcStride};
            for (int64_t stride : inStrideFields) {
                if (validInStrides.find(stride) == validInStrides.end()) {
                    Fail("input GM stride mismatch or truncated: " + std::to_string(stride));
                }
            }
            const int64_t outStrideFields[] = {tilingData_.axis0OutDstStride, tilingData_.axis1OutDstStride,
                                               tilingData_.axis2OutDstStride};
            for (int64_t stride : outStrideFields) {
                if (validOutStrides.find(stride) == validOutStrides.end()) {
                    Fail("output GM stride mismatch or truncated: " + std::to_string(stride));
                }
            }
        }
        std::set<int> permSet;
        for (int8_t axisIndex = 0; axisIndex < tilingData_.ubAxesCnt; ++axisIndex) {
            if (tilingData_.inUbAxes[axisIndex] <= 0 || tilingData_.outUbAxes[axisIndex] <= 0 ||
                tilingData_.inUbAxes[axisIndex] > std::numeric_limits<int32_t>::max() ||
                tilingData_.outUbAxes[axisIndex] > std::numeric_limits<int32_t>::max()) {
                Fail("non-positive or out-of-int32-range ub axis");
            }
            if (tilingData_.ubPerm[axisIndex] < 0 || tilingData_.ubPerm[axisIndex] >= tilingData_.ubAxesCnt) {
                Fail("ubPerm out of range");
            } else if (!permSet.insert(tilingData_.ubPerm[axisIndex]).second) {
                Fail("ubPerm is not a permutation");
            }
        }
        const bool degenerateSingleBurst = (tilingData_.inUbInCutPos == 0 && tilingData_.outUbOutCutPos == 0);
        int64_t totalBlocks = 1;
        for (int8_t axisIndex = 0; axisIndex < tilingData_.blkAxesCnt; ++axisIndex) {
            if (tilingData_.blkAxes[axisIndex] <= 0 || tilingData_.blkAxesInAOffset[axisIndex] <= 0 ||
                tilingData_.blkAxesOutAOffset[axisIndex] <= 0) {
                Fail("invalid block axis metadata");
            }
            totalBlocks *= tilingData_.blkAxes[axisIndex];
        }
        if (tilingData_.blkFactor <= 0 || tilingData_.blkTailFactor < 0 || totalBlocks < tilingData_.blkTailFactor ||
            (totalBlocks - tilingData_.blkTailFactor) % tilingData_.blkFactor != 0) {
            Fail("block distribution mismatch totalBlocks=" + std::to_string(totalBlocks));
        } else {
            const int64_t used = (totalBlocks - tilingData_.blkTailFactor) / tilingData_.blkFactor;
            if (used <= 0 || used > coreNum_ || tilingData_.blkTailFactor >= used) {
                Fail("block distribution mismatch totalBlocks=" + std::to_string(totalBlocks));
            }
        }
        if (tilingData_.inUbCutAxisFactor > 0) {
            const int64_t expectInTail = (tilingData_.blkInUbCutPos != -1) ?
                                             (tilingData_.inUbCutAxisSize % tilingData_.inUbCutAxisFactor) :
                                             0;
            if (static_cast<int64_t>(tilingData_.inTailFactor) != expectInTail) {
                Fail("inTailFactor mismatch");
            }
        }
        if (tilingData_.outUbCutAxisFactor > 0) {
            const int64_t expectOutTail = (tilingData_.blkOutUbCutPos != -1) ?
                                              (tilingData_.outUbCutAxisSize % tilingData_.outUbCutAxisFactor) :
                                              0;
            if (static_cast<int64_t>(tilingData_.outTailFactor) != expectOutTail) {
                Fail("outTailFactor mismatch");
            }
        }
        const int64_t indexElementBytes = std::clamp<int64_t>(testCase_.eleLen, GATHER_INDEX_MIN_BYTES,
                                                              GATHER_INDEX_MAX_BYTES);
        const bool hasInTail = (tilingData_.blkInUbCutPos != -1) && (tilingData_.inTailFactor != 0);
        const bool hasOutTail = (tilingData_.blkOutUbCutPos != -1) && (tilingData_.outTailFactor != 0);
        if (tilingData_.indexTensorSize % GATHER_INDEX_SLOT_ALIGN_BYTES != 0) {
            Fail("indexTensorSize not 256B aligned");
        }
        for (int phase = GATHER_PHASE_MAIN; phase < GATHER_PHASE_COUNT; ++phase) {
            const bool phaseInTail = (phase & GATHER_PHASE_BIT_IN_TAIL) != 0;
            const bool phaseOutTail = (phase & GATHER_PHASE_BIT_OUT_TAIL) != 0;
            const bool reachable = (phase == GATHER_PHASE_MAIN) ||
                                   (phaseInTail && phaseOutTail && hasInTail && hasOutTail) ||
                                   (phaseInTail && !phaseOutTail && hasInTail) ||
                                   (!phaseInTail && phaseOutTail && hasOutTail);
            if (!reachable) {
                if (tilingData_.indexPhaseOffsetElems[phase] != 0) {
                    Fail("unreachable phase index offset must be 0");
                }
                continue;
            }
            const uint64_t offsetBytes = static_cast<uint64_t>(tilingData_.indexPhaseOffsetElems[phase]) *
                                         static_cast<uint64_t>(indexElementBytes);
            if (offsetBytes % GATHER_INDEX_SLOT_ALIGN_BYTES != 0) {
                Fail("phase index slot offset not 256B aligned");
            }
            if (phase == GATHER_PHASE_MAIN && tilingData_.indexPhaseOffsetElems[0] != 0) {
                Fail("phase0 index offset must be 0");
            }
        }
        if (tilingData_.outRowPitchElems == 0) {
            Fail("outRowPitchElems not set");
        } else {
            int64_t outUb64[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            for (int64_t ubAxisPos = 0; ubAxisPos < tilingData_.ubAxesCnt; ++ubAxisPos) {
                outUb64[ubAxisPos] = tilingData_.outUbAxes[ubAxisPos];
            }
            const int64_t outRun = UbAxesOutOffset(static_cast<int8_t>(tilingData_.outUbOutCutPos - 1), outUb64,
                                                   tilingData_.ubAxesCnt);
            int64_t outRows = 1;
            for (int64_t ubAxisPos = 0; ubAxisPos < tilingData_.outUbOutCutPos; ++ubAxisPos) {
                outRows *= tilingData_.outUbAxes[ubAxisPos];
            }
            const int64_t expectPitch = CalcOutLenAlign(outRun, tilingData_.outUbOutCutPos, outUb64,
                                                        tilingData_.ubAxesCnt, outRows);
            if (static_cast<int64_t>(tilingData_.outRowPitchElems) != expectPitch) {
                Fail("outRowPitchElems mismatch host pitch");
            }
        }
        {
            const int64_t idxBytes = std::clamp<int64_t>(testCase_.eleLen, GATHER_INDEX_MIN_BYTES,
                                                         GATHER_INDEX_MAX_BYTES);
            const int64_t castVreg = (platform_.vectorRegBytes /
                                      std::max<int64_t>(testCase_.eleLen, GATHER_CAST_MIN_BYTES)) *
                                     (testCase_.eleLen == GATHER_ELEM_BYTES_8 ? GATHER_REG_COUNT_2 : 1);
            const int64_t idxVreg = platform_.vectorRegBytes / idxBytes;
            for (int8_t pos = 0;
                 pos < tilingData_.outUbOutCutPos && pos < static_cast<int8_t>(GATHER_MAX_COPY_LOOP_LEVELS); ++pos) {
                if (tilingData_.outUbAxes[pos] > GATHER_MAX_DATACOPY_BLOCK_COUNT) {
                    Fail("outUbAxis exceeds uint16");
                }
            }
            for (int64_t phase = GATHER_PHASE_MAIN; phase < GATHER_PHASE_COUNT; ++phase) {
                const bool phaseInTail = (phase & GATHER_PHASE_BIT_IN_TAIL) != 0;
                const bool phaseOutTail = (phase & GATHER_PHASE_BIT_OUT_TAIL) != 0;
                if ((phaseInTail && !hasInTail) || (phaseOutTail && !hasOutTail)) {
                    continue;
                }
                int64_t inAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
                int64_t outAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
                BuildPhaseUbAxes(phase, inAx, outAx);
                (void)inAx;
                int64_t phaseRun = 1;
                for (int8_t pos = tilingData_.outUbOutCutPos; pos < tilingData_.ubAxesCnt; ++pos) {
                    phaseRun *= outAx[pos];
                }
                if (phaseRun <= 0 || CeilDiv(phaseRun, castVreg) > GATHER_MAX_DATACOPY_BLOCK_COUNT ||
                    CeilDiv(phaseRun, idxVreg) > GATHER_MAX_DATACOPY_BLOCK_COUNT) {
                    Fail("VF/index burst loop exceeds uint16");
                }
            }
        }
    }

    void CheckBankPhase(const int64_t* inAx, const int64_t* outAx, int64_t tag, int64_t ubCnt, int64_t rowPad,
                        int64_t castVreg, uint32_t slotLimit)
    {
        int64_t inOff[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        for (int64_t outputAxisPos = 0; outputAxisPos < ubCnt; ++outputAxisPos) {
            const int64_t axisPos = tilingData_.ubPerm[outputAxisPos];
            int64_t axisOffset = 1;
            if (axisPos + 1 >= tilingData_.inUbInCutPos) {
                for (int64_t axisIndex = axisPos + 1; axisIndex < ubCnt; ++axisIndex) {
                    axisOffset *= inAx[axisIndex] + ((axisIndex == ubCnt - 1) ? rowPad : 0);
                }
            } else {
                for (int64_t axisIndex = tilingData_.inUbInCutPos - 1; axisIndex < ubCnt; ++axisIndex) {
                    axisOffset *= inAx[axisIndex] + ((axisIndex == ubCnt - 1) ? rowPad : 0);
                }
                axisOffset = CeilAlign(axisOffset, elemPerBlock_);
                for (int64_t innerAxisPos = axisPos + 1; innerAxisPos < tilingData_.inUbInCutPos - 1; ++innerAxisPos) {
                    axisOffset *= inAx[innerAxisPos];
                }
            }
            inOff[outputAxisPos] = axisOffset;
        }
        int64_t outStride[Transpose::TP_GATHER_UB_MAX_DIM_NUM + 1] = {};
        outStride[ubCnt] = 1;
        for (int64_t outputAxisPos = ubCnt - 1; outputAxisPos >= 0; --outputAxisPos) {
            outStride[outputAxisPos] = outStride[outputAxisPos + 1] * outAx[outputAxisPos];
        }
        const int64_t qStart = tilingData_.outUbOutCutPos;
        const int64_t outLen = outStride[qStart];
        const int64_t evalLanes = outLen;
        for (int64_t burstStart = 0; burstStart < evalLanes; burstStart += castVreg) {
            const int64_t burstLanes = std::min<int64_t>(castVreg, evalLanes - burstStart);
            std::vector<uint32_t> slotHits(static_cast<size_t>(platform_.subbankPeriod), 0U);
            for (int64_t outElemIndex = burstStart; outElemIndex < burstStart + burstLanes; ++outElemIndex) {
                int64_t elementIndex = 0;
                for (int64_t outputAxisPos = qStart; outputAxisPos < ubCnt; ++outputAxisPos) {
                    const int64_t coord = (outElemIndex / outStride[outputAxisPos + 1]) % outAx[outputAxisPos];
                    elementIndex += coord * inOff[outputAxisPos];
                }
                const uint64_t byteOff = static_cast<uint64_t>(elementIndex) * static_cast<uint64_t>(testCase_.eleLen);
                const uint32_t slot = static_cast<uint32_t>((byteOff / static_cast<uint64_t>(platform_.subbankStride)) %
                                                            static_cast<uint64_t>(platform_.subbankPeriod));
                if (++slotHits[slot] > slotLimit) {
                    Fail("bank hits exceed limit phase " + std::to_string(tag) + " slot " + std::to_string(slot) +
                         " hits " + std::to_string(slotHits[slot]) + " limit " + std::to_string(slotLimit));
                    return;
                }
            }
        }
    }

    int64_t BlkOffset(int8_t blkAxisPos) const
    {
        int64_t offsetElems = 1;
        for (int8_t axisIndex = static_cast<int8_t>(blkAxisPos + 1); axisIndex < tilingData_.blkAxesCnt; ++axisIndex) {
            offsetElems *= tilingData_.blkAxes[axisIndex];
        }
        return offsetElems;
    }

    int64_t InExtent(int64_t ubAxisPos, int64_t lastAxisPos, const int64_t* inUb) const
    {
        return inUb[ubAxisPos] + ((ubAxisPos == lastAxisPos) ? static_cast<int64_t>(tilingData_.inRowPadElems) : 0);
    }

    int64_t CalcInUbElems(const int64_t* inUb, int64_t ubAxesCnt) const
    {
        const int64_t lastPos = ubAxesCnt - 1;
        if (tilingData_.inUbInCutPos >= GATHER_DIM_COUNT_2) {
            int64_t outer = 1;
            for (int64_t ubAxisPos = 0; ubAxisPos < tilingData_.inUbInCutPos - 1; ++ubAxisPos) {
                outer *= inUb[ubAxisPos];
            }
            int64_t inner = 1;
            for (int64_t ubAxisPos = tilingData_.inUbInCutPos - 1; ubAxisPos < ubAxesCnt; ++ubAxisPos) {
                inner *= InExtent(ubAxisPos, lastPos, inUb);
            }
            return outer * CeilAlign(inner, elemPerBlock_);
        }
        int64_t all = 1;
        for (int64_t ubAxisPos = 0; ubAxisPos < ubAxesCnt; ++ubAxisPos) {
            all *= InExtent(ubAxisPos, lastPos, inUb);
        }
        return all;
    }

    void BuildPhaseUbAxes(int64_t phase, int64_t* inAx, int64_t* outAx) const
    {
        for (int64_t axisPos = 0; axisPos < tilingData_.ubAxesCnt; ++axisPos) {
            inAx[axisPos] = tilingData_.inUbAxes[axisPos];
            outAx[axisPos] = tilingData_.outUbAxes[axisPos];
        }
        if ((phase & GATHER_PHASE_BIT_IN_TAIL) != 0) {
            inAx[tilingData_.inUbInCutPos] = tilingData_.inTailFactor;
            outAx[tilingData_.outUbInCutPos] = tilingData_.inTailFactor;
        }
        if ((phase & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
            inAx[tilingData_.inUbOutCutPos] = tilingData_.outTailFactor;
            outAx[tilingData_.outUbOutCutPos] = tilingData_.outTailFactor;
        }
    }

    int64_t ExpectedPhaseIndexSlotBytes(int64_t phase, int64_t idxBytes) const
    {
        int64_t inAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        int64_t outAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        BuildPhaseUbAxes(phase, inAx, outAx);
        (void)inAx;
        const int64_t ubAxesCnt = tilingData_.ubAxesCnt;
        int64_t phaseRun = 1;
        for (int64_t ubAxisPos = tilingData_.outUbOutCutPos; ubAxisPos < ubAxesCnt; ++ubAxisPos) {
            phaseRun *= outAx[ubAxisPos];
        }
        const int64_t idxVreg = platform_.vectorRegBytes / idxBytes;
        const int64_t castVreg = (platform_.vectorRegBytes /
                                  std::max<int64_t>(testCase_.eleLen, GATHER_CAST_MIN_BYTES)) *
                                 (testCase_.eleLen == GATHER_ELEM_BYTES_8 ? GATHER_REG_COUNT_2 : 1);
        const int64_t bursts = CeilDiv(phaseRun, castVreg);
        const int64_t loadEnd = (bursts - 1) * castVreg + idxVreg;
        const int64_t genEnd = CeilDiv(phaseRun, idxVreg) * idxVreg;
        const int64_t phaseEnd = std::max(loadEnd, genEnd);
        return CeilAlign(phaseEnd * idxBytes, GATHER_INDEX_SLOT_ALIGN_BYTES);
    }

    void ValidateUbLayout()
    {
        const int64_t dataSize = static_cast<int64_t>(tilingData_.dataTensorSize);
        const int64_t indexSize = static_cast<int64_t>(tilingData_.indexTensorSize);
        const int64_t ubBlock = platform_.ubBlock;
        if (dataSize <= 0 || indexSize <= 0) {
            Fail("UB slot size is zero");
            return;
        }
        if (dataSize % ubBlock != 0 || indexSize % ubBlock != 0) {
            Fail("UB slot size not aligned to ubBlock");
        }
        int64_t previousEnd = 0;
        for (int64_t slotIndex = 0; slotIndex < GATHER_DATA_SLOT_COUNT; ++slotIndex) {
            const int64_t slotStart = slotIndex * dataSize;
            const int64_t slotEnd = slotStart + dataSize;
            if (slotStart < previousEnd) {
                Fail("UB data slot overlap");
            }
            if (slotStart % ubBlock != 0 || slotEnd % ubBlock != 0) {
                Fail("UB data slot alignment invalid");
            }
            previousEnd = slotEnd;
        }
        const int64_t indexStart = GATHER_DATA_SLOT_COUNT * dataSize;
        if (indexStart != previousEnd) {
            Fail("UB index slot start mismatch");
        }
        if (indexStart % ubBlock != 0) {
            Fail("UB index slot start not aligned");
        }
        if (previousEnd + indexSize > ubSize_) {
            Fail("UB total usage exceeds ubSize");
        }
        const int64_t idxBytes = std::clamp<int64_t>(testCase_.eleLen, GATHER_INDEX_MIN_BYTES, GATHER_INDEX_MAX_BYTES);
        const bool hasInTail = (tilingData_.blkInUbCutPos != -1) && (tilingData_.inTailFactor != 0);
        const bool hasOutTail = (tilingData_.blkOutUbCutPos != -1) && (tilingData_.outTailFactor != 0);
        int64_t indexCursorBytes = 0;
        for (int64_t phase = GATHER_PHASE_MAIN; phase < GATHER_PHASE_COUNT; ++phase) {
            const bool phaseInTail = (phase & GATHER_PHASE_BIT_IN_TAIL) != 0;
            const bool phaseOutTail = (phase & GATHER_PHASE_BIT_OUT_TAIL) != 0;
            const bool reachable = (phase == GATHER_PHASE_MAIN) ||
                                   (phaseInTail && phaseOutTail && hasInTail && hasOutTail) ||
                                   (phaseInTail && !phaseOutTail && hasInTail) ||
                                   (!phaseInTail && phaseOutTail && hasOutTail);
            if (!reachable) {
                if (tilingData_.indexPhaseOffsetElems[phase] != 0) {
                    Fail("unreachable phase index offset must be zero");
                }
                continue;
            }
            const int64_t offsetBytes = static_cast<int64_t>(tilingData_.indexPhaseOffsetElems[phase]) * idxBytes;
            if (offsetBytes % GATHER_INDEX_SLOT_ALIGN_BYTES != 0) {
                Fail("phase index slot offset not aligned");
            }
            if (phase == GATHER_PHASE_MAIN && offsetBytes != 0) {
                Fail("phase0 index offset must be zero");
            }
            if (offsetBytes < indexCursorBytes) {
                Fail("phase index slots overlap");
            }
            const int64_t slotBytes = ExpectedPhaseIndexSlotBytes(phase, idxBytes);
            if (offsetBytes + slotBytes > indexSize) {
                Fail("phase index slot exceeds indexTensorSize");
            }
            indexCursorBytes = offsetBytes + slotBytes;
            int64_t inAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            int64_t outAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            BuildPhaseUbAxes(phase, inAx, outAx);
            const int64_t inUbElems = CalcInUbElems(inAx, tilingData_.ubAxesCnt);
            if (inUbElems * testCase_.eleLen > dataSize) {
                Fail("phase input UB usage exceeds data slot");
            }
            if (testCase_.eleLen <= GATHER_ELEM_BYTES_2 && inUbElems > GATHER_MAX_16BIT_INDEX_ELEMS) {
                Fail("phase input UB element count exceeds 16bit index range");
            }
            int64_t outRows = 1;
            int64_t outRun = 1;
            for (int64_t ubAxisPos = 0; ubAxisPos < tilingData_.outUbOutCutPos; ++ubAxisPos) {
                outRows *= outAx[ubAxisPos];
            }
            for (int64_t ubAxisPos = tilingData_.outUbOutCutPos; ubAxisPos < tilingData_.ubAxesCnt; ++ubAxisPos) {
                outRun *= outAx[ubAxisPos];
            }
            const int64_t outPitch = tilingData_.outRowPitchElems;
            if (outRun <= 0 || outRows <= 0 || outPitch < outRun || outPitch < 1) {
                Fail("phase output layout invalid");
            }
            if (outRows * outPitch * testCase_.eleLen > dataSize) {
                Fail("phase output UB usage exceeds data slot");
            }
        }
        if (indexCursorBytes != indexSize) {
            Fail("phase index slots do not cover indexTensorSize");
        }
    }

    void ValidateBankGate()
    {
        const int64_t ubCnt = tilingData_.ubAxesCnt;
        const int64_t castVreg = (platform_.vectorRegBytes /
                                  std::max<int64_t>(testCase_.eleLen, GATHER_CAST_MIN_BYTES)) *
                                 (testCase_.eleLen == GATHER_ELEM_BYTES_8 ? GATHER_REG_COUNT_2 : 1);
        const uint32_t idealHits = static_cast<uint32_t>(
            std::max<int64_t>(1, CeilDiv(castVreg, platform_.subbankPeriod)));
        const int64_t bankReplayLimit = GatherHeuristics{}.bankReplayLimit;
        const uint32_t slotLimit = static_cast<uint32_t>(bankReplayLimit) * idealHits;
        const int64_t rowPad = std::max<int64_t>(0, tilingData_.inRowPadElems);
        int64_t baseIn[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        int64_t baseOut[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        for (int64_t ubAxisPos = 0; ubAxisPos < ubCnt; ++ubAxisPos) {
            baseIn[ubAxisPos] = tilingData_.inUbAxes[ubAxisPos];
            baseOut[ubAxisPos] = tilingData_.outUbAxes[ubAxisPos];
        }
        CheckBankPhase(baseIn, baseOut, 0, ubCnt, rowPad, castVreg, slotLimit);
        if (!failures_.empty()) {
            return;
        }
        const int64_t inTailFactor = tilingData_.inTailFactor;
        const int64_t outTailFactor = tilingData_.outTailFactor;
        const bool hasInTail = (tilingData_.blkInUbCutPos != -1) && (inTailFactor != 0);
        const bool hasOutTail = (tilingData_.blkOutUbCutPos != -1) && (outTailFactor != 0);
        for (int64_t phaseId = GATHER_PHASE_IN_TAIL; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
            const bool phaseInTail = (phaseId & GATHER_PHASE_BIT_IN_TAIL) != 0;
            const bool phaseOutTail = (phaseId & GATHER_PHASE_BIT_OUT_TAIL) != 0;
            if ((phaseInTail && !hasInTail) || (phaseOutTail && !hasOutTail)) {
                continue;
            }
            int64_t inAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            int64_t outAx[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            std::copy(baseIn, baseIn + Transpose::TP_GATHER_UB_MAX_DIM_NUM, inAx);
            std::copy(baseOut, baseOut + Transpose::TP_GATHER_UB_MAX_DIM_NUM, outAx);
            if (phaseInTail) {
                inAx[tilingData_.inUbInCutPos] = inTailFactor;
                outAx[tilingData_.outUbInCutPos] = inTailFactor;
            }
            if (phaseOutTail) {
                inAx[tilingData_.inUbOutCutPos] = outTailFactor;
                outAx[tilingData_.outUbOutCutPos] = outTailFactor;
            }
            CheckBankPhase(inAx, outAx, phaseId, ubCnt, rowPad, castVreg, slotLimit);
            if (!failures_.empty()) {
                return;
            }
        }
    }

    void ValidateBlock(int64_t blk, GatherCoverage& cov)
    {
        const int64_t ubAxesCnt = tilingData_.ubAxesCnt;
        int64_t inUb[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        int64_t outUb[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
        for (int64_t axisIndex = 0; axisIndex < ubAxesCnt; ++axisIndex) {
            inUb[axisIndex] = tilingData_.inUbAxes[axisIndex];
            outUb[axisIndex] = tilingData_.outUbAxes[axisIndex];
        }
        const bool inTail = tilingData_.blkInUbCutPos != -1 && ((blk / BlkOffset(tilingData_.blkInUbCutPos)) %
                                                                    tilingData_.blkAxes[tilingData_.blkInUbCutPos] ==
                                                                tilingData_.blkAxes[tilingData_.blkInUbCutPos] - 1);
        const bool outTail = tilingData_.blkOutUbCutPos != -1 && ((blk / BlkOffset(tilingData_.blkOutUbCutPos)) %
                                                                      tilingData_.blkAxes[tilingData_.blkOutUbCutPos] ==
                                                                  tilingData_.blkAxes[tilingData_.blkOutUbCutPos] - 1);
        const int64_t inTailFactor = tilingData_.inTailFactor;
        const int64_t outTailFactor = tilingData_.outTailFactor;
        if (tilingData_.blkInUbCutPos != -1 && inTailFactor <= 0) {
            Fail("in tail position set but remainder is zero");
        }
        if (tilingData_.blkOutUbCutPos != -1 && outTailFactor <= 0) {
            Fail("out tail position set but remainder is zero");
        }
        if (inTail) {
            inUb[tilingData_.inUbInCutPos] = inTailFactor;
            outUb[tilingData_.outUbInCutPos] = inTailFactor;
        }
        if (outTail) {
            inUb[tilingData_.inUbOutCutPos] = outTailFactor;
            outUb[tilingData_.outUbOutCutPos] = outTailFactor;
        }
        if (inTail && outTail) {
            cov.sawBothTail = true;
        } else if (inTail) {
            cov.sawInTailOnly = true;
        } else if (outTail) {
            cov.sawOutTailOnly = true;
        } else {
            cov.sawNoTail = true;
        }
        if (inTail || outTail) {
            if (tilingData_.inUbInCutPos == tilingData_.inUbOutCutPos) {
                cov.sawSameTailAxis = true;
            } else {
                cov.sawDiffTailAxis = true;
            }
        }
        ++cov.blocks;

        int64_t blkInAddr = 0;
        int64_t blkOutAddr = 0;
        for (int8_t axisIndex = 0; axisIndex < tilingData_.blkAxesCnt; ++axisIndex) {
            const int64_t axisOffset = BlkOffset(axisIndex);
            const int64_t elementIndex = (blk / axisOffset) % tilingData_.blkAxes[axisIndex];
            blkInAddr += elementIndex * tilingData_.blkAxesInAOffset[axisIndex];
            blkOutAddr += elementIndex * tilingData_.blkAxesOutAOffset[axisIndex];
        }
        const int64_t totalElems = ShapeSize(testCase_.shape, 0, static_cast<int64_t>(testCase_.shape.size()));
        if (blkInAddr < 0 || blkOutAddr < 0 || blkInAddr >= totalElems || blkOutAddr >= totalElems) {
            Fail("block base address out of range");
            return;
        }
        const bool degenerateSingleBurst = (tilingData_.inUbInCutPos == 0 && tilingData_.outUbOutCutPos == 0);
        if (degenerateSingleBurst && ((blkInAddr * testCase_.eleLen) % platform_.ubBlock != 0 ||
                                      (blkOutAddr * testCase_.eleLen) % platform_.ubBlock != 0)) {
            // 退化单 burst 非 32B 对齐：要求 Kernel 两侧 blockCount 均为 1（已修复负 stride）
            if (tilingData_.inUbInCutPos != 0 || tilingData_.outUbOutCutPos != 0) {
                Fail("unaligned degenerate layout not single burst");
            }
            cov.sawGmNon32 = true;
        }

        const int8_t lastPos = static_cast<int8_t>(ubAxesCnt - 1);
        const int64_t inUbElems = CalcInUbElems(inUb, ubAxesCnt);
        if (inUbElems * testCase_.eleLen > static_cast<int64_t>(tilingData_.dataTensorSize)) {
            Fail("input UB overflow");
        }
        if (testCase_.eleLen <= GATHER_ELEM_BYTES_2 && inUbElems > GATHER_MAX_16BIT_INDEX + 1) {
            Fail("input UB element count exceeds 16bit index range");
        }
        if (tilingData_.inRowPadElems > 0 && ubAxesCnt >= GATHER_DIM_COUNT_2) {
            const int64_t cols = inUb[lastPos];
            const int64_t rows = inUb[lastPos - 1];
            const int64_t rowBytes = cols * testCase_.eleLen;
            const int64_t paddedRowBytes = (cols + static_cast<int64_t>(tilingData_.inRowPadElems)) * testCase_.eleLen;
            const int64_t inBlockCount = rows;
            const int64_t inBlockLen = rowBytes;
            const int64_t inSrcStride = (inBlockCount > 1) ?
                                            (tilingData_.inRowPadRowSrcStride * testCase_.eleLen - rowBytes) :
                                            0;
            const int64_t outer1 = (lastPos >= GATHER_DIM_COUNT_2) ? inUb[lastPos - GATHER_DIM_COUNT_2] : 1;
            const int64_t outer2 = (lastPos >= GATHER_DIM_COUNT_3) ? inUb[lastPos - GATHER_DIM_COUNT_3] : 1;
            const int64_t inLoop1SrcStride = tilingData_.inPadOuterSrcStride0 * testCase_.eleLen;
            const int64_t inLoop2SrcStride = tilingData_.inPadOuterSrcStride1 * testCase_.eleLen;
            const int64_t inLoop1DstStride = rows * paddedRowBytes;
            const int64_t inLoop2DstStride = outer1 * inLoop1DstStride;
            if (inBlockCount < 1 || inBlockCount > GATHER_MAX_DATACOPY_BLOCK_COUNT || inBlockLen <= 0 ||
                inBlockLen % testCase_.eleLen != 0) {
                Fail("invalid input rowPad DataCopyPad block params");
            }
            if (inBlockCount > 1 && (tilingData_.inRowPadRowSrcStride < cols || inSrcStride < 0)) {
                Fail("rowPad row GM stride overlap");
            }
            if (paddedRowBytes <= 0 || (paddedRowBytes - rowBytes) < 0) {
                Fail("rowPad padded row bytes invalid");
            }
            if (inLoop1DstStride > GATHER_MAX_DATACOPY_BLOCK_COUNT * platform_.ubBlock ||
                inLoop2DstStride > GATHER_MAX_DATACOPY_BLOCK_COUNT * platform_.ubBlock) {
                Fail("rowPad input LoopMode dst stride exceeds UB payload");
            }
            if (paddedRowBytes % platform_.ubBlock != 0) {
                Fail("rowPad aligned row width not 32B aligned");
            }
            if (inLoop1DstStride % platform_.ubBlock != 0 || inLoop2DstStride % platform_.ubBlock != 0) {
                Fail("rowPad input LoopMode dst stride not 32B aligned");
            }
            const int64_t inUbMaxBytes = (outer2 - 1) * inLoop2DstStride + (outer1 - 1) * inLoop1DstStride +
                                         (rows - 1) * paddedRowBytes + rowBytes;
            if (inUbMaxBytes > static_cast<int64_t>(tilingData_.dataTensorSize)) {
                Fail("rowPad input UB end overflow");
            }
            const int64_t inMaxElems = blkInAddr + (outer2 - 1) * tilingData_.inPadOuterSrcStride1 +
                                       (outer1 - 1) * tilingData_.inPadOuterSrcStride0 +
                                       (rows - 1) * tilingData_.inRowPadRowSrcStride + cols;
            if (inMaxElems > totalElems) {
                Fail("rowPad input GM access out of range");
            }
            if (outer1 > 1 || outer2 > 1) {
                cov.sawMultiLoop = true;
            }
            if (rowBytes % platform_.ubBlock != 0) {
                cov.sawNon32Burst = true;
            }
        } else {
            int64_t inUbAxis0 = 1;
            int64_t inUbAxis1 = 1;
            int64_t inUbAxis2 = 1;
            if (tilingData_.inUbInCutPos == GATHER_DIM_COUNT_1) {
                inUbAxis0 = inUb[GATHER_AXIS_INDEX_0];
            } else if (tilingData_.inUbInCutPos == GATHER_DIM_COUNT_2) {
                inUbAxis0 = inUb[GATHER_AXIS_INDEX_1];
                inUbAxis1 = inUb[GATHER_AXIS_INDEX_0];
            } else if (tilingData_.inUbInCutPos == GATHER_DIM_COUNT_3) {
                inUbAxis0 = inUb[GATHER_AXIS_INDEX_2];
                inUbAxis1 = inUb[GATHER_AXIS_INDEX_1];
                inUbAxis2 = inUb[GATHER_AXIS_INDEX_0];
            }
            const int64_t inRunElems = UbAxesInOffset(static_cast<int8_t>(tilingData_.inUbInCutPos - 1), inUb,
                                                      ubAxesCnt, tilingData_.inUbInCutPos);
            const int64_t inCube = inRunElems * testCase_.eleLen;
            const int64_t inBlockCount = inUbAxis0;
            const int64_t inBlockLen = inCube;
            const int64_t inSrcStride = (inBlockCount > 1) ?
                                            (tilingData_.axis0InSrcStride * testCase_.eleLen - inCube) :
                                            0;
            const int64_t inLoop1SrcStride = tilingData_.axis1InSrcStride * testCase_.eleLen;
            const int64_t inLoop2SrcStride = tilingData_.axis2InSrcStride * testCase_.eleLen;
            const int64_t inLoop1DstStride = CeilAlign(inBlockCount * inBlockLen, platform_.ubBlock);
            const int64_t inLoop2DstStride = inUbAxis1 * inLoop1DstStride;
            if (inBlockCount < 1 || inBlockCount > GATHER_MAX_DATACOPY_BLOCK_COUNT || inBlockLen <= 0 ||
                inBlockLen % testCase_.eleLen != 0) {
                Fail("invalid input DataCopyPad block params");
            }
            if (inBlockCount > 1 && inSrcStride < 0) {
                Fail("negative input srcStride with blockCount>1");
            }
            if (tilingData_.axis0InSrcStride < 0 || tilingData_.axis1InSrcStride < 0 ||
                tilingData_.axis2InSrcStride < 0) {
                Fail("negative input axis stride");
            }
            if (inLoop1DstStride % platform_.ubBlock != 0 || inLoop2DstStride % platform_.ubBlock != 0) {
                Fail("input LoopMode dst stride not 32B aligned");
            }
            if (inLoop1DstStride > GATHER_MAX_DATACOPY_BLOCK_COUNT * platform_.ubBlock ||
                inLoop2DstStride > GATHER_MAX_DATACOPY_BLOCK_COUNT * platform_.ubBlock) {
                Fail("input LoopMode dst stride exceeds UB payload");
            }
            if (inUbAxis1 > 1 || inUbAxis2 > 1) {
                cov.sawMultiLoop = true;
            }
            const int64_t inUbMaxBytes = (inUbAxis2 - 1) * inLoop2DstStride + (inUbAxis1 - 1) * inLoop1DstStride +
                                         inBlockCount * inBlockLen;
            if (inUbMaxBytes > static_cast<int64_t>(tilingData_.dataTensorSize)) {
                Fail("input LoopMode UB end overflow");
            }
            const int64_t inLastBlockElems = (inBlockCount - 1) * tilingData_.axis0InSrcStride +
                                             inBlockLen / testCase_.eleLen;
            const int64_t inMaxElems = blkInAddr + (inUbAxis2 - 1) * tilingData_.axis2InSrcStride +
                                       (inUbAxis1 - 1) * tilingData_.axis1InSrcStride + inLastBlockElems;
            if (inMaxElems > totalElems) {
                Fail("input GM access out of range");
            }
            if (inBlockLen % platform_.ubBlock != 0) {
                cov.sawNon32Burst = true;
            }
            if (blkInAddr * testCase_.eleLen % platform_.ubBlock != 0) {
                cov.sawGmNon32 = true;
            }
        }

        const int64_t outLen = UbAxesOutOffset(static_cast<int8_t>(tilingData_.outUbOutCutPos - 1), outUb, ubAxesCnt);
        const int64_t outCube = outLen * testCase_.eleLen;
        int64_t outUbAxis0 = 1;
        int64_t outUbAxis1 = 1;
        int64_t outUbAxis2 = 1;
        if (tilingData_.outUbOutCutPos == GATHER_DIM_COUNT_1) {
            outUbAxis0 = outUb[GATHER_AXIS_INDEX_0];
        } else if (tilingData_.outUbOutCutPos == GATHER_DIM_COUNT_2) {
            outUbAxis0 = outUb[GATHER_AXIS_INDEX_1];
            outUbAxis1 = outUb[GATHER_AXIS_INDEX_0];
        } else if (tilingData_.outUbOutCutPos == GATHER_DIM_COUNT_3) {
            outUbAxis0 = outUb[GATHER_AXIS_INDEX_2];
            outUbAxis1 = outUb[GATHER_AXIS_INDEX_1];
            outUbAxis2 = outUb[GATHER_AXIS_INDEX_0];
        }
        int64_t outRowsForAlign = 1;
        for (int64_t ubAxisPos = 0; ubAxisPos < tilingData_.outUbOutCutPos; ++ubAxisPos) {
            outRowsForAlign *= outUb[ubAxisPos];
        }
        const int64_t outLenAlign = tilingData_.outRowPitchElems;
        const int64_t outRowPitch = outLenAlign * testCase_.eleLen;
        const int64_t outCubeAlign = CeilAlign(outCube, platform_.ubBlock);
        const int64_t outSrcStride = (outUbAxis0 > 1) ? ((outRowPitch - outCubeAlign) / platform_.ubBlock) : 0;
        const int64_t outDstStride = (outUbAxis0 > 1) ? (tilingData_.axis0OutDstStride * testCase_.eleLen - outCube) :
                                                        0;
        const int64_t outLoop1SrcStride = outUbAxis0 * outRowPitch;
        const int64_t outLoop2SrcStride = outUbAxis1 * outLoop1SrcStride;
        const int64_t outLoop1DstStride = tilingData_.axis1OutDstStride * testCase_.eleLen;
        const int64_t outLoop2DstStride = tilingData_.axis2OutDstStride * testCase_.eleLen;
        int64_t outRows = 1;
        for (int64_t ubAxisPos = 0; ubAxisPos < tilingData_.outUbOutCutPos; ++ubAxisPos) {
            outRows *= outUb[ubAxisPos];
        }
        if (outUbAxis0 < 1 || outUbAxis0 > GATHER_MAX_DATACOPY_BLOCK_COUNT || outCube <= 0) {
            Fail("invalid output DataCopyPad block params");
        }
        if (outRowPitch < outCubeAlign || (outRowPitch - outCubeAlign) % platform_.ubBlock != 0 || outSrcStride < 0) {
            Fail("invalid output srcStride");
        }
        if (outUbAxis0 > 1 && outDstStride < 0) {
            Fail("negative output dstStride with blockCount>1");
        }
        if (tilingData_.axis0OutDstStride < 0 || tilingData_.axis1OutDstStride < 0 ||
            tilingData_.axis2OutDstStride < 0) {
            Fail("negative output axis stride");
        }
        if (outUbAxis1 > 1 && outLoop1SrcStride % platform_.ubBlock != 0) {
            Fail("output LoopMode loop1SrcStride not 32B aligned");
        }
        if (outUbAxis2 > 1 && outLoop2SrcStride % platform_.ubBlock != 0) {
            Fail("output LoopMode loop2SrcStride not 32B aligned");
        }
        if (outUbAxis1 > 1 && outLoop1DstStride < 0) {
            Fail("negative output loop1DstStride");
        }
        if (outUbAxis2 > 1 && outLoop2DstStride < 0) {
            Fail("negative output loop2DstStride");
        }
        if (outLoop1SrcStride > GATHER_MAX_DATACOPY_BLOCK_COUNT * platform_.ubBlock ||
            outLoop2SrcStride > GATHER_MAX_DATACOPY_BLOCK_COUNT * platform_.ubBlock) {
            Fail("output LoopMode src stride exceeds UB payload");
        }
        if (outRows * outRowPitch > static_cast<int64_t>(tilingData_.dataTensorSize)) {
            Fail("output UB overflow");
        }
        if (outRows != outUbAxis0 * outUbAxis1 * outUbAxis2) {
            Fail("output loop axis product mismatch rows");
        }
        const int64_t outLastBlockElems = (outUbAxis0 - 1) * tilingData_.axis0OutDstStride + outLen;
        const int64_t outMaxElems = blkOutAddr + (outUbAxis2 - 1) * tilingData_.axis2OutDstStride +
                                    (outUbAxis1 - 1) * tilingData_.axis1OutDstStride + outLastBlockElems;
        if (outMaxElems > totalElems) {
            Fail("output GM access out of range");
        }
        if (outCube % platform_.ubBlock != 0) {
            cov.sawNon32Burst = true;
        }
        if (blkOutAddr * testCase_.eleLen % platform_.ubBlock != 0) {
            cov.sawGmNon32 = true;
        }
        if (outUbAxis1 > 1 || outUbAxis2 > 1) {
            cov.sawMultiLoop = true;
        }

        ValidateIndexes(inUb, outUb, ubAxesCnt, inTailFactor, outTailFactor);
    }

    void ValidateIndexes(const int64_t* inUb, const int64_t* outUb, int64_t ubAxesCnt, int64_t inTailFactor,
                         int64_t outTailFactor)
    {
        (void)inUb;
        (void)outUb;
        const int64_t idxBytes = std::clamp<int64_t>(testCase_.eleLen, GATHER_INDEX_MIN_BYTES, GATHER_INDEX_MAX_BYTES);
        const int64_t idxVreg = platform_.vectorRegBytes / idxBytes;
        const int64_t castVreg = (platform_.vectorRegBytes /
                                  std::max<int64_t>(testCase_.eleLen, GATHER_CAST_MIN_BYTES)) *
                                 (testCase_.eleLen == GATHER_ELEM_BYTES_8 ? GATHER_REG_COUNT_2 : 1);
        const bool hasInTail = (tilingData_.blkInUbCutPos != -1) && (inTailFactor != 0);
        const bool hasOutTail = (tilingData_.blkOutUbCutPos != -1) && (outTailFactor != 0);
        std::vector<int64_t> phases{GATHER_PHASE_MAIN};
        if (hasInTail) {
            phases.push_back(GATHER_PHASE_IN_TAIL);
        }
        if (hasOutTail) {
            phases.push_back(GATHER_PHASE_OUT_TAIL);
        }
        if (hasInTail && hasOutTail) {
            phases.push_back(GATHER_PHASE_BOTH_TAIL);
        }
        int64_t expectedCursorBytes = 0;
        for (int64_t phase : phases) {
            int64_t phaseUb[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            for (int64_t ubAxisPos = 0; ubAxisPos < ubAxesCnt; ++ubAxisPos) {
                phaseUb[ubAxisPos] = tilingData_.outUbAxes[ubAxisPos];
            }
            if ((phase & GATHER_PHASE_BIT_IN_TAIL) != 0) {
                phaseUb[tilingData_.outUbInCutPos] = inTailFactor;
            }
            if ((phase & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
                phaseUb[tilingData_.outUbOutCutPos] = outTailFactor;
            }
            int64_t phaseRun = 1;
            for (int64_t ubAxisPos = tilingData_.outUbOutCutPos; ubAxisPos < ubAxesCnt; ++ubAxisPos) {
                phaseRun *= phaseUb[ubAxisPos];
            }
            const int64_t bursts = CeilDiv(phaseRun, castVreg);
            const int64_t loadEnd = (bursts - 1) * castVreg + idxVreg;
            const int64_t genEnd = CeilDiv(phaseRun, idxVreg) * idxVreg;
            const int64_t phaseEnd = std::max(loadEnd, genEnd);
            const int64_t expectedSlotBytes = CeilAlign(phaseEnd * idxBytes, GATHER_INDEX_SLOT_ALIGN_BYTES);
            const int64_t expectedOffsetElems = expectedCursorBytes / idxBytes;
            if (static_cast<int64_t>(tilingData_.indexPhaseOffsetElems[phase]) != expectedOffsetElems) {
                Fail("phase " + std::to_string(phase) + " slot offset mismatch");
            }
            if ((static_cast<int64_t>(tilingData_.indexPhaseOffsetElems[phase]) * idxBytes) %
                    GATHER_INDEX_SLOT_ALIGN_BYTES !=
                0) {
                Fail("phase " + std::to_string(phase) + " slot offset not 256B aligned");
            }
            if (expectedCursorBytes + expectedSlotBytes > static_cast<int64_t>(tilingData_.indexTensorSize)) {
                Fail("phase " + std::to_string(phase) + " slot exceeds indexTensorSize");
            }
            expectedCursorBytes += expectedSlotBytes;
            int64_t phaseIn[Transpose::TP_GATHER_UB_MAX_DIM_NUM] = {1, 1, 1, 1, 1, 1};
            for (int64_t ubAxisPos = 0; ubAxisPos < ubAxesCnt; ++ubAxisPos) {
                phaseIn[ubAxisPos] = tilingData_.inUbAxes[ubAxisPos] +
                                     ((ubAxisPos == ubAxesCnt - 1) ? static_cast<int64_t>(tilingData_.inRowPadElems) :
                                                                     0);
            }
            if ((phase & GATHER_PHASE_BIT_IN_TAIL) != 0) {
                phaseIn[tilingData_.inUbInCutPos] = inTailFactor;
            }
            if ((phase & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
                phaseIn[tilingData_.inUbOutCutPos] = outTailFactor;
            }
            int64_t index = 0;
            for (int64_t outputAxisPos = 0; outputAxisPos < ubAxesCnt; ++outputAxisPos) {
                const int64_t inOffset = UbAxesInOffset(tilingData_.ubPerm[outputAxisPos], phaseIn, ubAxesCnt,
                                                        tilingData_.inUbInCutPos);
                index += (phaseUb[outputAxisPos] - 1) * inOffset;
            }
            if (index < 0 || index * testCase_.eleLen >= static_cast<int64_t>(tilingData_.dataTensorSize)) {
                Fail("gather index out of input UB range");
            }
            if (testCase_.eleLen <= GATHER_ELEM_BYTES_2 && index > GATHER_MAX_16BIT_INDEX) {
                Fail("gather index exceeds 16bit range: " + std::to_string(index));
            }
        }
        if (expectedCursorBytes != static_cast<int64_t>(tilingData_.indexTensorSize)) {
            Fail("indexTensorSize mismatch sum of phase slots");
        }
    }

    const Transpose::TransposeGatherTilingData& tilingData_;
    const GatherCase& testCase_;
    int64_t ubSize_;
    int64_t coreNum_;
    GatherPlatform platform_;
    int64_t elemPerBlock_;
    std::vector<std::string> failures_;
};

} // namespace transpose_gather_ut

#endif // TEST_TRANSPOSE_TILING_GATHER_MODEL_H
