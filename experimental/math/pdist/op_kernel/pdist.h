/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDIST_H
#define PDIST_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "pdist_tiling_data.h"
#include "pdist_tiling_key.h"
#include "pdist_constants.h"

namespace NsPdist {

constexpr uint32_t PDIST_MASK_ALIGN_ELEMS = 64U; // 256B vector repeat width (64 x fp32)
constexpr uint32_t PDIST_BITS_PER_BYTE = 8U;
constexpr uint32_t PDIST_BYTES_PER_U16 = sizeof(uint16_t);
constexpr uint32_t PDIST_REDUCE_PER_REP_OUTPUT = 2U; // Level-2 ReduceMax outputs (value, index) per repeat
constexpr uint8_t PDIST_DEFAULT_REP_STRIDE = 8U;
constexpr float PDIST_P_EUCLIDEAN = 2.0f;
constexpr uint32_t PDIST_UB_BLOCK_BYTES = static_cast<uint32_t>(AscendC::GetDataBlockSizeInBytes());
constexpr uint32_t PDIST_BLOCK_MASK_U16_COUNT = PDIST_UB_BLOCK_BYTES / PDIST_BYTES_PER_U16;

__aicore__ inline constexpr uint32_t RoundUp(uint32_t value, uint32_t align)
{
    return ((value + align - 1U) / align) * align;
}

template <typename T>
class Pdist {
public:
    __aicore__ inline Pdist(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const PdistTilingData* tilingData);
    __aicore__ inline void Process();

private:
    template <AscendC::HardEvent Ev>
    __aicore__ inline void SyncPipe();
    __aicore__ inline static uint64_t IsqrtU64(uint64_t value);
    __aicore__ inline void GetIJFromIndex(uint64_t idx, uint32_t& rowI, uint32_t& rowJ);
    __aicore__ inline void ProcessBlock(uint64_t startIdx, uint64_t blockSize);
    __aicore__ inline void LoadDiff(uint32_t rowI, uint32_t rowJ, uint32_t colOffset, uint32_t length,
                                    AscendC::LocalTensor<float>& src1, AscendC::LocalTensor<float>& src2);
    __aicore__ inline void BuildNonZeroOrNanMask(AscendC::LocalTensor<uint8_t>& cmpLocal,
                                                 const AscendC::LocalTensor<float>& src, uint32_t align256Len);
    __aicore__ inline void ComputeChunkDistance(AscendC::LocalTensor<float>& src1, AscendC::LocalTensor<float>& src2,
                                                uint32_t length, AscendC::LocalTensor<float>& workLocal,
                                                AscendC::LocalTensor<float>& tempLocal);
    __aicore__ inline void RestoreUnitBase(AscendC::LocalTensor<float>& invPLocal,
                                           const AscendC::LocalTensor<float>& outLocal);
    __aicore__ inline void ApplyInvP(AscendC::LocalTensor<float>& outLocal, uint32_t blockSize);
    __aicore__ inline void WriteOutput(AscendC::LocalTensor<float>& outLocal, uint64_t startIdx, uint32_t blockSize);

    AscendC::GlobalTensor<T> inputGM;
    AscendC::GlobalTensor<T> outputGM;

    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueSrc1;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> inQueueSrc2;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> workBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tempBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> cmpBuf;
    AscendC::TQue<AscendC::QuePosition::VECIN, 1> fp16Queue;

    bool active_ = false;
    uint32_t rows_ = 0;
    uint32_t cols_ = 0;
    float pValue_ = 0.0f;
    uint64_t computeNum_ = 0;
    uint32_t ubTensorEachLoop_ = 0;
    uint32_t coreNumVar_ = 0;
    uint32_t tilingKey_ = 1;
    uint32_t reduceBufSize_ = 0;
    uint64_t numBlockEachCore_ = 0;
    uint64_t lastNumsBlocks_ = 0;
    uint64_t lastNumsNoneFullBlock_ = 0;
};

template <typename T>
template <AscendC::HardEvent Ev>
__aicore__ inline void Pdist<T>::SyncPipe()
{
    const event_t evId = static_cast<event_t>(pipe.AllocEventID<Ev>());
    AscendC::SetFlag<Ev>(evId);
    AscendC::WaitFlag<Ev>(evId);
    pipe.ReleaseEventID<Ev>(evId);
}

template <typename T>
__aicore__ inline uint64_t Pdist<T>::IsqrtU64(uint64_t value)
{
    if (value <= 1ULL) {
        return value;
    }
    uint64_t guess = 1ULL;
    uint64_t shiftedValue = value;
    while (shiftedValue >= 4ULL) {
        shiftedValue >>= 2U;
        guess <<= 1U;
    }
    guess = (guess << 1U) - 1ULL;
    while (guess > 0ULL) {
        uint64_t nextGuess = (guess + value / guess) >> 1U;
        if (nextGuess >= guess) {
            return guess;
        }
        guess = nextGuess;
    }
    return 0ULL;
}

template <typename T>
__aicore__ inline void Pdist<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, const PdistTilingData* tilingData)
{
    (void)workspace;
    active_ = false;
    if (tilingData == nullptr || tilingData->rows < 2U || tilingData->cols == 0U || tilingData->computeNum == 0ULL ||
        tilingData->ubTensorEachLoop == 0U || tilingData->coreNumVar == 0U) {
        return;
    }
    rows_ = tilingData->rows;
    cols_ = tilingData->cols;
    pValue_ = tilingData->pValue;
    computeNum_ = tilingData->computeNum;
    ubTensorEachLoop_ = tilingData->ubTensorEachLoop;
    coreNumVar_ = tilingData->coreNumVar;
    tilingKey_ = tilingData->tilingKey;
    reduceBufSize_ = tilingData->reduceBufSize;
    numBlockEachCore_ = tilingData->numBlockEachCore;
    lastNumsBlocks_ = tilingData->lastNumsBlocks;
    lastNumsNoneFullBlock_ = tilingData->lastNumsNoneFullBlock;

    int64_t totalInputElements = static_cast<int64_t>(rows_) * cols_;
    inputGM.SetGlobalBuffer((__gm__ T*)x, totalInputElements);
    outputGM.SetGlobalBuffer((__gm__ T*)y, computeNum_);

    // Round UB allocations up to one 256B vector repeat (64 fp32 elems) so mask ops over align256Len never OOB.
    const uint32_t bufElems = RoundUp(ubTensorEachLoop_, PDIST_MASK_ALIGN_ELEMS);
    const uint32_t reduceRepeats = (bufElems > PDIST_MASK_ALIGN_ELEMS) ? (bufElems / PDIST_MASK_ALIGN_ELEMS) : 1U;
    const uint32_t minWorkBytes = RoundUp(reduceRepeats * PDIST_REDUCE_PER_REP_OUTPUT * sizeof(float),
                                          PDIST_UB_BLOCK_BYTES);
    const uint32_t workBufBytes = (reduceBufSize_ >= minWorkBytes) ? RoundUp(reduceBufSize_, PDIST_UB_BLOCK_BYTES) :
                                                                     minWorkBytes;
    const uint32_t cmpBufSize = RoundUp(bufElems / PDIST_BITS_PER_BYTE, PDIST_UB_BLOCK_BYTES);

    bool ok = pipe.InitBuffer(inQueueSrc1, 1, bufElems * sizeof(float)) &&
              pipe.InitBuffer(inQueueSrc2, 1, bufElems * sizeof(float)) &&
              pipe.InitBuffer(outQueue, 1, PDIST_SUM_TENSOR_SIZE * sizeof(float)) &&
              pipe.InitBuffer(workBuf, workBufBytes) &&
              pipe.InitBuffer(tempBuf, PDIST_SUM_TENSOR_SIZE * sizeof(float)) && pipe.InitBuffer(cmpBuf, cmpBufSize);
    if constexpr (std::is_same_v<T, half>) {
        ok = ok && pipe.InitBuffer(fp16Queue, 1, bufElems * sizeof(half));
    }
    if (!ok) {
        return;
    }
    active_ = true;
}

template <typename T>
__aicore__ inline void Pdist<T>::GetIJFromIndex(uint64_t idx, uint32_t& rowI, uint32_t& rowJ)
{
    const uint64_t rowCount = rows_;
    const uint64_t total = rowCount * (rowCount - 1ULL) / 2ULL;
    if (idx >= total) {
        rowI = 0U;
        rowJ = 0U;
        return;
    }
    const uint64_t revIdx = total - 1ULL - idx;
    const uint64_t disc = 1ULL + 8ULL * revIdx;
    const uint64_t sqrtDisc = IsqrtU64(disc);
    uint64_t rowIdx = rowCount - 2ULL - (sqrtDisc - 1ULL) / 2ULL;
    uint64_t cumI = rowIdx * (2ULL * rowCount - rowIdx - 1ULL) / 2ULL;
    if (idx < cumI && rowIdx > 0ULL) {
        --rowIdx;
        cumI = rowIdx * (2ULL * rowCount - rowIdx - 1ULL) / 2ULL;
    } else if (idx >= cumI + (rowCount - 1ULL - rowIdx) && rowIdx + 1ULL < rowCount) {
        cumI += (rowCount - 1ULL - rowIdx);
        ++rowIdx;
    }
    rowI = static_cast<uint32_t>(rowIdx);
    rowJ = static_cast<uint32_t>(idx - cumI + rowIdx + 1ULL);
}

template <typename T>
__aicore__ inline void Pdist<T>::Process()
{
    if (!active_) {
        return;
    }
    uint64_t dataEachBlock = 8;
    uint32_t coreId = AscendC::GetBlockIdx();

    uint64_t baseIdx = coreId * numBlockEachCore_ * dataEachBlock;

    for (uint64_t blockId = 0; blockId < numBlockEachCore_; blockId++) {
        ProcessBlock(baseIdx + blockId * dataEachBlock, dataEachBlock);
    }

    uint64_t lastBaseIdx = coreNumVar_ * numBlockEachCore_ * dataEachBlock;
    if (coreId < lastNumsBlocks_) {
        ProcessBlock(lastBaseIdx + coreId * dataEachBlock, dataEachBlock);
    }

    if (lastNumsNoneFullBlock_ > 0 && coreId == lastNumsBlocks_) {
        ProcessBlock(lastBaseIdx + lastNumsBlocks_ * dataEachBlock, lastNumsNoneFullBlock_);
    }
}

template <typename T>
__aicore__ inline void Pdist<T>::LoadDiff(uint32_t rowI, uint32_t rowJ, uint32_t colOffset, uint32_t length,
                                          AscendC::LocalTensor<float>& src1, AscendC::LocalTensor<float>& src2)
{
    int64_t gmOffI = static_cast<int64_t>(rowI) * cols_ + colOffset;
    int64_t gmOffJ = static_cast<int64_t>(rowJ) * cols_ + colOffset;

    AscendC::DataCopyExtParams cpParams{};
    cpParams.blockCount = 1U;
    cpParams.blockLen = length * static_cast<uint32_t>(sizeof(T));
    cpParams.srcStride = 0U;
    cpParams.dstStride = 0U;
    const AscendC::DataCopyPadExtParams<T> padParams{false, 0U, 0U, static_cast<T>(0)};

    const uint32_t align256Len = RoundUp(length, PDIST_MASK_ALIGN_ELEMS);
    if constexpr (std::is_same_v<T, half>) {
        AscendC::Duplicate(src1, 0.0f, align256Len);
        AscendC::Duplicate(src2, 0.0f, align256Len);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::LocalTensor<half> fp16Tmp = fp16Queue.AllocTensor<half>();
        AscendC::DataCopyPad(fp16Tmp, inputGM[gmOffI], cpParams, padParams);
        fp16Queue.EnQue(fp16Tmp);
        AscendC::LocalTensor<half> fp16In = fp16Queue.DeQue<half>();
        AscendC::Cast(src1, fp16In, AscendC::RoundMode::CAST_NONE, length);
        fp16Queue.FreeTensor(fp16In);

        fp16Tmp = fp16Queue.AllocTensor<half>();
        AscendC::DataCopyPad(fp16Tmp, inputGM[gmOffJ], cpParams, padParams);
        fp16Queue.EnQue(fp16Tmp);
        fp16In = fp16Queue.DeQue<half>();
        AscendC::Cast(src2, fp16In, AscendC::RoundMode::CAST_NONE, length);
        fp16Queue.FreeTensor(fp16In);
        AscendC::PipeBarrier<PIPE_V>();
    } else {
        if (length < align256Len) {
            AscendC::Duplicate(src1, 0.0f, align256Len);
            AscendC::Duplicate(src2, 0.0f, align256Len);
            SyncPipe<AscendC::HardEvent::V_MTE2>();
        }
        AscendC::DataCopyPad(src1, inputGM[gmOffI], cpParams, padParams);
        AscendC::DataCopyPad(src2, inputGM[gmOffJ], cpParams, padParams);
        inQueueSrc1.EnQue(src1);
        inQueueSrc2.EnQue(src2);
        src1 = inQueueSrc1.DeQue<float>();
        src2 = inQueueSrc2.DeQue<float>();
    }

    AscendC::Sub(src1, src1, src2, length);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Pdist<T>::BuildNonZeroOrNanMask(AscendC::LocalTensor<uint8_t>& cmpLocal,
                                                       const AscendC::LocalTensor<float>& src, uint32_t align256Len)
{
    // On dav_c220, CompareScalar(..., CMPMODE::GT/NE) evaluates to 0 for NaN, whereas CMPMODE::EQ
    // evaluates to 1 strictly for +/-0.0f and 0 for both non-zero values and NaN.
    const uint32_t maskU16Count = RoundUp(align256Len / PDIST_BITS_PER_BYTE, PDIST_UB_BLOCK_BYTES) /
                                  PDIST_BYTES_PER_U16;
    AscendC::LocalTensor<uint16_t> cmpMaskU16 = cmpLocal.ReinterpretCast<uint16_t>();
    AscendC::Duplicate(cmpMaskU16, static_cast<uint16_t>(0U), maskU16Count);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar(cmpLocal, src, 0.0f, AscendC::CMPMODE::EQ, align256Len);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Not(cmpMaskU16, cmpMaskU16, maskU16Count);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Pdist<T>::ComputeChunkDistance(AscendC::LocalTensor<float>& src1,
                                                      AscendC::LocalTensor<float>& src2, uint32_t length,
                                                      AscendC::LocalTensor<float>& workLocal,
                                                      AscendC::LocalTensor<float>& tempLocal)
{
    if (tilingKey_ == 0U) {
        const uint32_t align256Len = RoundUp(length, PDIST_MASK_ALIGN_ELEMS);
        AscendC::LocalTensor<uint8_t> cmpLocal = cmpBuf.Get<uint8_t>();
        AscendC::Abs(src1, src1, length);
        AscendC::PipeBarrier<PIPE_V>();
        // IEEE-754 |diff| > 0 yields 1 for finite/inf non-zero diffs and 0 for +/-0.0f and NaN;
        // selecting src1 on 0 preserves +/-0.0f and propagates NaN matching torch.nn.functional.pdist.
        AscendC::CompareScalar(cmpLocal, src1, 0.0f, AscendC::CMPMODE::GT, align256Len);
        AscendC::Duplicate(src2, 1.0f, align256Len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Select(src1, cmpLocal, src2, src1, AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE, align256Len);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceSum(tempLocal, src1, workLocal, length);
    } else if (tilingKey_ == 1U) {
        AscendC::Abs(src1, src1, length);
        AscendC::PipeBarrier<PIPE_V>();
        if (pValue_ == PDIST_P_EUCLIDEAN) {
            AscendC::Mul(src1, src1, src1, length);
            AscendC::PipeBarrier<PIPE_V>();
        } else if (pValue_ != 1.0f) {
            const uint32_t align256Len = RoundUp(length, PDIST_MASK_ALIGN_ELEMS);
            AscendC::LocalTensor<uint8_t> cmpLocal = cmpBuf.Get<uint8_t>();
            BuildNonZeroOrNanMask(cmpLocal, src1, align256Len);
            AscendC::Select(src2, cmpLocal, src1, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, align256Len);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Ln(src2, src2, length);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Muls(src2, src2, pValue_, length);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Exp(src2, src2, length);
            AscendC::PipeBarrier<PIPE_V>();
            AscendC::Select(src1, cmpLocal, src2, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE, align256Len);
            AscendC::PipeBarrier<PIPE_V>();
        }
        AscendC::ReduceSum(tempLocal, src1, workLocal, length);
    } else {
        AscendC::Abs(src1, src1, length);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::ReduceMax(tempLocal, src1, workLocal, length, false);
    }
}

template <typename T>
__aicore__ inline void Pdist<T>::RestoreUnitBase(AscendC::LocalTensor<float>& invPLocal,
                                                 const AscendC::LocalTensor<float>& outLocal)
{
    AscendC::LocalTensor<uint8_t> oneMask = workBuf.Get<uint8_t>();
    AscendC::LocalTensor<uint16_t> oneMaskU16 = oneMask.ReinterpretCast<uint16_t>();
    AscendC::Duplicate(oneMaskU16, static_cast<uint16_t>(0U), PDIST_BLOCK_MASK_U16_COUNT);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::CompareScalar(oneMask, outLocal, 1.0f, AscendC::CMPMODE::EQ, static_cast<uint64_t>(PDIST_SUM_TENSOR_SIZE),
                           static_cast<uint8_t>(1), {1, 1, PDIST_DEFAULT_REP_STRIDE, PDIST_DEFAULT_REP_STRIDE});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Not(oneMaskU16, oneMaskU16, PDIST_BLOCK_MASK_U16_COUNT);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(invPLocal, oneMask, invPLocal, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    PDIST_SUM_TENSOR_SIZE);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Pdist<T>::ApplyInvP(AscendC::LocalTensor<float>& outLocal, uint32_t blockSize)
{
    (void)blockSize;
    if (tilingKey_ != 1U || pValue_ <= 0.0f || pValue_ == 1.0f) {
        return;
    }
    const float invP = 1.0f / pValue_;

    AscendC::LocalTensor<float> invPLocal = tempBuf.Get<float>();
    AscendC::LocalTensor<uint8_t> cmpLocal = cmpBuf.Get<uint8_t>();
    AscendC::LocalTensor<uint16_t> cmpMaskU16 = cmpLocal.ReinterpretCast<uint16_t>();
    AscendC::Duplicate(cmpMaskU16, static_cast<uint16_t>(0U), PDIST_BLOCK_MASK_U16_COUNT);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::CompareScalar(cmpLocal, outLocal, 0.0f, AscendC::CMPMODE::EQ, static_cast<uint64_t>(PDIST_SUM_TENSOR_SIZE),
                           static_cast<uint8_t>(1), {1, 1, PDIST_DEFAULT_REP_STRIDE, PDIST_DEFAULT_REP_STRIDE});
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Not(cmpMaskU16, cmpMaskU16, PDIST_BLOCK_MASK_U16_COUNT);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Select(invPLocal, cmpLocal, outLocal, 1.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    PDIST_SUM_TENSOR_SIZE);
    AscendC::PipeBarrier<PIPE_V>();

    if (pValue_ == PDIST_P_EUCLIDEAN) {
        AscendC::Sqrt(invPLocal, invPLocal, PDIST_SUM_TENSOR_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
    } else if (pValue_ != 1.0f) {
        AscendC::Ln(invPLocal, invPLocal, PDIST_SUM_TENSOR_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Muls(invPLocal, invPLocal, invP, PDIST_SUM_TENSOR_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Exp(invPLocal, invPLocal, PDIST_SUM_TENSOR_SIZE);
        AscendC::PipeBarrier<PIPE_V>();
        RestoreUnitBase(invPLocal, outLocal);
    }

    AscendC::Select(outLocal, cmpLocal, invPLocal, 0.0f, AscendC::SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    PDIST_SUM_TENSOR_SIZE);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T>
__aicore__ inline void Pdist<T>::WriteOutput(AscendC::LocalTensor<float>& outLocal, uint64_t startIdx,
                                             uint32_t blockSize)
{
    AscendC::DataCopyExtParams outParams{};
    outParams.blockCount = 1U;
    outParams.blockLen = blockSize * static_cast<uint32_t>(sizeof(T));
    outParams.srcStride = 0U;
    outParams.dstStride = 0U;

    if constexpr (std::is_same_v<T, half>) {
        AscendC::LocalTensor<half> outFp16 = tempBuf.Get<half>();
        AscendC::Cast(outFp16, outLocal, AscendC::RoundMode::CAST_RINT, PDIST_SUM_TENSOR_SIZE);
        SyncPipe<AscendC::HardEvent::V_MTE3>();
        AscendC::DataCopyPad(outputGM[startIdx], outFp16, outParams);
        SyncPipe<AscendC::HardEvent::MTE3_V>();
        outQueue.EnQue(outLocal);
        outLocal = outQueue.DeQue<float>();
    } else {
        outQueue.EnQue(outLocal);
        outLocal = outQueue.DeQue<float>();
        AscendC::DataCopyPad(outputGM[startIdx], outLocal, outParams);
    }

    outQueue.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void Pdist<T>::ProcessBlock(uint64_t startIdx, uint64_t blockSize)
{
    AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();
    AscendC::Duplicate(outLocal, 0.0f, PDIST_SUM_TENSOR_SIZE);
    SyncPipe<AscendC::HardEvent::V_S>();

    AscendC::LocalTensor<float> workLocal = workBuf.Get<float>();
    AscendC::LocalTensor<float> tempLocal = tempBuf.Get<float>();

    for (uint64_t k = 0; k < blockSize; k++) {
        uint64_t globalIdx = startIdx + k;
        if (globalIdx >= computeNum_) {
            break;
        }
        uint32_t rowI = 0U;
        uint32_t rowJ = 0U;
        GetIJFromIndex(globalIdx, rowI, rowJ);

        float accum = 0.0f;
        uint32_t remaining = cols_;
        uint32_t colOffset = 0U;
        while (remaining > 0U) {
            uint32_t length = (remaining > ubTensorEachLoop_) ? ubTensorEachLoop_ : remaining;

            AscendC::LocalTensor<float> src1 = inQueueSrc1.AllocTensor<float>();
            AscendC::LocalTensor<float> src2 = inQueueSrc2.AllocTensor<float>();

            LoadDiff(rowI, rowJ, colOffset, length, src1, src2);
            ComputeChunkDistance(src1, src2, length, workLocal, tempLocal);
            SyncPipe<AscendC::HardEvent::V_S>();

            float chunkVal = tempLocal.GetValue(0);
            SyncPipe<AscendC::HardEvent::S_V>();
            if (tilingKey_ == 2U) {
                if (accum == accum && (chunkVal != chunkVal || chunkVal > accum)) {
                    accum = chunkVal;
                }
            } else {
                accum += chunkVal;
            }

            inQueueSrc1.FreeTensor(src1);
            inQueueSrc2.FreeTensor(src2);

            colOffset += length;
            remaining -= length;
        }
        outLocal.SetValue(k, accum);
    }

    SyncPipe<AscendC::HardEvent::S_V>();
    SyncPipe<AscendC::HardEvent::S_MTE3>();
    ApplyInvP(outLocal, static_cast<uint32_t>(blockSize));
    WriteOutput(outLocal, startIdx, static_cast<uint32_t>(blockSize));
}

} // namespace NsPdist
#endif // PDIST_H
