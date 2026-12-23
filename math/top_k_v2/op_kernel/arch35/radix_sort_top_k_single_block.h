/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file radix_sort_top_k_single_block.h
 * \brief radix_sort_top_k_single_blcok impl
 */

#ifndef RADIX_SORT_TOP_K_SINGLE_BLOCK_H
#define RADIX_SORT_TOP_K_SINGLE_BLOCK_H

#include "kernel_operator.h"
#include "radix_sort_top_k_base.h"
#include "top_k_util_type_simd.h"
#ifdef __CCE_AICORE_SUPPORT_SIMT__
// bitonic 收尾和 UB input-select 依赖 SIMT/256B-VL 小 k 网络；
#include "top_k_small_size_bitonic_sort.h"
#include "top_k_small_k_ub_radix_select.h"
#endif

#include <algorithm>

using namespace AscendC;
using namespace topkV2;
// radix_topk_util.h 中使用了未限定的 topkV2::is_same，需在 using 指令之后再包含
// （950 上由 radix_sort_top_k.h 的包含链提前引入了该命名空间）。
#include "radix_topk_util.h"
template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT = false>
struct RadixSortTopKSingleBlock : public RadixSortTopKBase<T, T_INDEX, T_INDEX_TO> {
    __aicore__ inline RadixSortTopKSingleBlock(){};
    __aicore__ inline void Init(GM_ADDR inputValue, GM_ADDR k, GM_ADDR value, GM_ADDR indices, GM_ADDR workSpace,
                                const TopKV2TilingDataSimd* topkV2TilingData, TPipe* tPipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline bool HasTileWork(uint64_t loopTime) const;
    __aicore__ inline void CopyInTile(uint64_t loopTime);
    __aicore__ inline void GetTileOffset(uint64_t loopTime, uint32_t& parallelBatchNum, uint64_t& tileOffset,
                                         uint64_t& outTileOffset);
    __aicore__ inline void ComputeTopK(LocalTensor<T> xLocal, uint32_t parallelBatchNum);
    __aicore__ inline void CopyIn(uint64_t offset, uint32_t coun, uint32_t parallelBatchNum);
    __aicore__ inline void CopyOut(uint64_t offset, uint32_t topKValue);

private:
    // 同时处理的行数
    uint32_t unsortedDimParallel_ = 0;
    // UB可以放的Batch轴个数
    uint32_t batchNumInUb_ = 1;
    // 最后一次循环每个核处理的行数
    uint32_t tailLoopBatchNum_ = 0;
    // 最后一次循环的尾行个数
    uint32_t tailBatchNum_ = 0;
    bool inputSelect_ = false;
    bool pipeline_ = false;
    uint32_t inputRowStride_ = 0U;
    uint32_t valueRowStride_ = 0U;
    uint32_t indexRowStride_ = 0U;
};

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO,
                                                IS_BITONIC_SORT>::Init(GM_ADDR inputValue, GM_ADDR k, GM_ADDR value,
                                                                       GM_ADDR indices, GM_ADDR workSpace,
                                                                       const TopKV2TilingDataSimd* topkV2TilingData,
                                                                       TPipe* tPipe)
{
    this->BaseInit(inputValue, k, value, indices, topkV2TilingData, tPipe);

    unsortedDimParallel_ = topkV2TilingData->unsortedDimParallel;
    batchNumInUb_ = topkV2TilingData->batchNumInUb;
    tailLoopBatchNum_ = topkV2TilingData->tailLoopBatchNum;
    tailBatchNum_ = topkV2TilingData->tailBatchNum;

#ifdef __CCE_AICORE_SUPPORT_SIMT__
    inputSelect_ = (topkV2TilingData->keyParams5 == INPUT_SELECT_TILING_FLAG ||
                    topkV2TilingData->keyParams5 == INPUT_SELECT_PREFETCH_TILING_FLAG) &&
                   UseTopKUbRadixSelect<T, IS_BITONIC_SORT>(this->numTileData_, this->k_);
    pipeline_ = inputSelect_ && topkV2TilingData->keyParams5 == INPUT_SELECT_PREFETCH_TILING_FLAG;
    inputRowStride_ = inputSelect_ ? TopKInputSelectStride(this->numTileData_) : ROUND_UP_AGLIN(this->numTileData_);
#else
    // 非SIMT：UB input-select 与 bitonic 收尾不可达，走纯 AscendC::TopK 路径。
    inputSelect_ = false;
    pipeline_ = false;
    inputRowStride_ = ROUND_UP_AGLIN(this->numTileData_);
#endif
    valueRowStride_ = inputSelect_ ? INPUT_SELECT_CANDIDATES : ROUND_UP_AGLIN(this->k_ * sizeof(T)) / sizeof(T);
    indexRowStride_ = inputSelect_ ? INPUT_SELECT_CANDIDATES :
                                     ROUND_UP_AGLIN(this->k_ * sizeof(int32_t)) / sizeof(int32_t);
    uint32_t guard = inputSelect_ ? INPUT_SELECT_LOAD_GUARD_BYTES : 0U;
    this->tPipe_->InitBuffer(this->inputXQue_, pipeline_ ? 2 : 1, batchNumInUb_ * inputRowStride_ * sizeof(T) + guard);
    this->tPipe_->InitBuffer(this->valuesQue_, 1, batchNumInUb_ * valueRowStride_ * sizeof(T));
    uint32_t indexBytes = inputSelect_ ? batchNumInUb_ * indexRowStride_ * sizeof(T_INDEX_TO) + guard :
                                         batchNumInUb_ * ROUND_UP_AGLIN(this->k_ * sizeof(T_INDEX_TO));
    this->tPipe_->InitBuffer(this->indicesQue_, 1, indexBytes);
    if (!inputSelect_ || std::is_same_v<T_INDEX_TO, int64_t>) {
        this->tPipe_->InitBuffer(this->indicesOutTbuf_, batchNumInUb_ * indexRowStride_ * sizeof(int32_t) + guard);
    }
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    uint32_t scratchSize = inputSelect_ ? TopKUbRadixSelectKeyBytes<T>(inputRowStride_, batchNumInUb_) +
                                              INPUT_SELECT_GROUP_ROWS * INPUT_SELECT_HIST_STRIDE * sizeof(int32_t) :
                                          ROUND_UP_AGLIN(this->topKApiTmpSize_);
#else
    uint32_t scratchSize = ROUND_UP_AGLIN(this->topKApiTmpSize_);
#endif
    this->tPipe_->InitBuffer(this->topKApiTmpTBuf_, scratchSize);
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void
RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>::Process()
{
    // One queued input may overlap the current tile's Compute (which waits V_S).
    // The host-budgeted second input buffer holds that next tile, not outputs.
    if (pipeline_) {
        CopyInTile(0);
    }
    for (uint64_t i = 0; i < this->sortLoopTimes_; ++i) {
        if (!HasTileWork(i)) {
            continue;
        }
        uint32_t parallelBatchNum = 0;
        uint64_t tileOffset = 0;
        uint64_t outTileOffset = 0;
        GetTileOffset(i, parallelBatchNum, tileOffset, outTileOffset);
        if (!pipeline_) {
            uint64_t loopOffset = i * unsortedDimParallel_ * batchNumInUb_ * this->lastAxisNum_;
            CopyIn(loopOffset + tileOffset, this->numTileData_, parallelBatchNum);
        }
        LocalTensor<T> xLocal = this->inputXQue_.template DeQue<T>();
        if (pipeline_ && i + 1 < this->sortLoopTimes_) {
            CopyInTile(i + 1);
        }
        ComputeTopK(xLocal, parallelBatchNum);
        uint64_t gmOffset = i * unsortedDimParallel_ * batchNumInUb_ * this->k_;
        CopyOut(gmOffset + outTileOffset, parallelBatchNum);
        this->inputXQue_.template FreeTensor(xLocal);
    }
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO,
                                                IS_BITONIC_SORT>::CopyIn(uint64_t offset, uint32_t count,
                                                                         uint32_t parallelBatchNum)
{
    LocalTensor<T> xLocal = this->inputXQue_.template AllocTensor<T>();
    uint32_t countAlign = inputRowStride_;
    T defaultValue = IS_LARGEST ? GetTypeMinValue<T>() : GetTypeMaxValue<T>();
    if (!inputSelect_) {
        Duplicate(xLocal, defaultValue, countAlign * parallelBatchNum);
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
    }
    for (uint32_t i = 0; i < parallelBatchNum; i++) {
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        padParams.rightPadding = 0;
        padParams.paddingValue = 0;
        DataCopyExtParams dataCopyParam;
        dataCopyParam.blockCount = 1;
        dataCopyParam.blockLen = count * sizeof(T);
        dataCopyParam.srcStride = 0;
        dataCopyParam.dstStride = 0;
        DataCopyPad(xLocal[i * countAlign], this->inputXGm_[offset + i * count], dataCopyParam, padParams);
    }
    this->inputXQue_.template EnQue(xLocal);
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline bool RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO,
                                                IS_BITONIC_SORT>::HasTileWork(uint64_t loopTime) const
{
    if (this->blockIndex_ >= unsortedDimParallel_) {
        return false;
    }
    return !(loopTime == this->sortLoopTimes_ - 1 && tailLoopBatchNum_ == 0 && tailBatchNum_ != 0 &&
             this->blockIndex_ >= tailBatchNum_);
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO,
                                                IS_BITONIC_SORT>::CopyInTile(uint64_t loopTime)
{
    if (!HasTileWork(loopTime)) {
        return;
    }

    uint32_t parallelBatchNum = 0;
    uint64_t tileOffset = 0;
    uint64_t outTileOffset = 0;
    GetTileOffset(loopTime, parallelBatchNum, tileOffset, outTileOffset);
    uint64_t loopOffset = loopTime * unsortedDimParallel_ * batchNumInUb_ * this->lastAxisNum_;

    CopyIn(loopOffset + tileOffset, this->numTileData_, parallelBatchNum);
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void
RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO, IS_BITONIC_SORT>::GetTileOffset(
    uint64_t loopTime, uint32_t& parallelBatchNum, uint64_t& tileOffset, uint64_t& outTileOffset)
{
    parallelBatchNum = batchNumInUb_;
    tileOffset = this->blockIndex_ * parallelBatchNum * this->numTileData_;
    outTileOffset = this->blockIndex_ * parallelBatchNum * this->k_;

    // 如果是最后一次循环且是带尾行的情况，循环的Batch轴个数需单独处理
    if (loopTime == this->sortLoopTimes_ - 1 && (tailLoopBatchNum_ != 0 || tailBatchNum_ != 0)) {
        parallelBatchNum = tailLoopBatchNum_;
        parallelBatchNum = this->blockIndex_ < tailBatchNum_ ? parallelBatchNum + 1 : parallelBatchNum;
        tileOffset = this->blockIndex_ < tailBatchNum_ ?
                         this->blockIndex_ * parallelBatchNum * this->numTileData_ :
                         (this->blockIndex_ * parallelBatchNum + tailBatchNum_) * this->numTileData_;
        outTileOffset = this->blockIndex_ < tailBatchNum_ ?
                            this->blockIndex_ * parallelBatchNum * this->k_ :
                            (this->blockIndex_ * parallelBatchNum + tailBatchNum_) * this->k_;
    }
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO,
                                                IS_BITONIC_SORT>::ComputeTopK(LocalTensor<T> xLocal,
                                                                              uint32_t parallelBatchNum)
{
    LocalTensor<bool> emptyFinishLocal;
    TopkTiling emptyTopkTiling;
    uint32_t aglinNum = inputRowStride_;
    uint32_t aglinValuesOffset = valueRowStride_;
    uint32_t aglinIndicesOffset = indexRowStride_;
    TopKInfo topKInfo;
    topKInfo.outter = 1;
    topKInfo.inner = aglinNum;
    topKInfo.n = this->numTileData_;

    AscendC::LocalTensor<T> valuesLocal = this->valuesQue_.template AllocTensor<T>();
    AscendC::LocalTensor<T_INDEX_TO> indicesLocal = this->indicesQue_.template AllocTensor<T_INDEX_TO>();
    AscendC::LocalTensor<uint8_t> tmpBuffer = this->topKApiTmpTBuf_.template Get<uint8_t>();

    static constexpr TopKConfig topkConfig{TopKAlgo::RADIX_SELECT, TopKOrder::UNSET, IS_SORT};
    bool needsCast = IsSameType<T_INDEX_TO, int64_t>::value;
    AscendC::LocalTensor<int32_t> indicesOutTmp = needsCast ? this->indicesOutTbuf_.template AllocTensor<int32_t>() :
                                                              indicesLocal.template ReinterpretCast<int32_t>();
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    if (inputSelect_) {
        RunTopKSmallKUbRadixSelect<T, IS_LARGEST>(
            xLocal, valuesLocal, indicesOutTmp.template ReinterpretCast<uint32_t>(), tmpBuffer, this->numTileData_,
            this->k_, parallelBatchNum, batchNumInUb_, aglinNum, aglinValuesOffset, aglinIndicesOffset);
    }
#endif
    if (!inputSelect_) {
        for (int16_t i = 0; i < parallelBatchNum; i++) {
            AscendC::TopK<T, false, false, false, TopKMode::TOPK_NORMAL, topkConfig>(
                valuesLocal[i * aglinValuesOffset], indicesOutTmp[i * aglinIndicesOffset], xLocal[i * aglinNum],
                this->srcIndexLocal, emptyFinishLocal, tmpBuffer, static_cast<int32_t>(this->k_), emptyTopkTiling,
                topKInfo, IS_LARGEST);
        }
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        if constexpr (IS_BITONIC_SORT) {
            RunBitonicSmallTopKFinalize<T, int32_t, IS_LARGEST>(valuesLocal, indicesOutTmp, this->k_,
                                                                static_cast<uint32_t>(parallelBatchNum),
                                                                aglinValuesOffset, aglinIndicesOffset);
        }
#endif
    }
    if (needsCast) {
        AscendC::Cast(indicesLocal, indicesOutTmp, RoundMode::CAST_NONE,
                      static_cast<int32_t>(parallelBatchNum * aglinIndicesOffset));
        this->indicesOutTbuf_.FreeTensor(indicesOutTmp);
    }
    this->valuesQue_.template EnQue<T>(valuesLocal);
    this->indicesQue_.template EnQue<T_INDEX_TO>(indicesLocal);
}

template <typename T, typename UNSIGNED_TYPE, bool IS_LARGEST, bool IS_SORT, typename T_INDEX, typename T_INDEX_TO,
          bool IS_BITONIC_SORT>
__aicore__ inline void RadixSortTopKSingleBlock<T, UNSIGNED_TYPE, IS_LARGEST, IS_SORT, T_INDEX, T_INDEX_TO,
                                                IS_BITONIC_SORT>::CopyOut(uint64_t offset, uint32_t parallelBatchNum)
{
    // copy sorted value
    AscendC::LocalTensor<T> valuesLocal = this->valuesQue_.template DeQue<T>();
    AscendC::DataCopyExtParams dataCopyParamValue{
        static_cast<uint16_t>(parallelBatchNum), static_cast<uint32_t>(this->k_ * sizeof(T)),
        static_cast<int64_t>(inputSelect_ ? (valueRowStride_ * sizeof(T) - ROUND_UP_AGLIN(this->k_ * sizeof(T))) /
                                                topkV2::UB_AGLIN_VALUE :
                                            0U),
        0, 0};
    AscendC::DataCopyPad(this->valuesGm_[offset], valuesLocal, dataCopyParamValue);
    this->valuesQue_.template FreeTensor(valuesLocal);

    // copy sorted value index, UB_AGLIN_VALUE = 32
    uint32_t aglinIndicesOffset = indexRowStride_;
    uint32_t blockCastIntervalBytes = (aglinIndicesOffset - this->k_) * sizeof(T_INDEX_TO);
    bool needsCast = IsSameType<T_INDEX_TO, int64_t>::value;
    uint32_t srcStride = inputSelect_ ?
                             (indexRowStride_ * sizeof(T_INDEX_TO) - ROUND_UP_AGLIN(this->k_ * sizeof(T_INDEX_TO))) /
                                 topkV2::UB_AGLIN_VALUE :
                             (needsCast && blockCastIntervalBytes >= topkV2::UB_AGLIN_VALUE && parallelBatchNum >= 2 ?
                                  1U :
                                  0U);
    AscendC::LocalTensor<T_INDEX_TO> indicesLocal = this->indicesQue_.template DeQue<T_INDEX_TO>();
    AscendC::DataCopyExtParams dataCopyParamIndex{
        static_cast<uint16_t>(parallelBatchNum), static_cast<uint32_t>(this->k_ * sizeof(T_INDEX_TO)), srcStride, 0, 0};
    AscendC::DataCopyPad(this->indicesGm_[offset], indicesLocal, dataCopyParamIndex);
    this->indicesQue_.template FreeTensor(indicesLocal);
}
#endif // RADIX_SORT_TOP_K_SINGLE_BLOCK_H
