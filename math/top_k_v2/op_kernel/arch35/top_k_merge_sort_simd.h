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
 * \file top_k_merge_sort_simd.h
 * \brief top_k_merge_sort kernel entry
 */
#ifndef TOP_K_MERGE_SORT_SIMD_H
#define TOP_K_MERGE_SORT_SIMD_H
#include "kernel_operator.h"
#include "top_k_util_type_simd.h"
#include "top_k_constant_var_simd.h"
#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "top_k_small_size_bitonic_sort.h"
#endif

using namespace AscendC;
namespace topkV2 {
#if (__NPU_ARCH__ == 5162)
// Ascend5162A 上旧版 vbs Sort（repeat-time 重载）仅支持 half。
// 对 float/half/bfloat16 改用高级 Sort API（RADIX_SORT），
// 同时保持旧版方向约定（降序），以保留现有升序输出的符号位翻转逻辑。
// 内核侧 SortConfig 只包含 type/isDescend；索引输出由带 dstIndex 的 Sort 重载决定。
constexpr SortConfig MakeMergeSort5162Config()
{
    SortConfig config{};
    config.type = SortType::RADIX_SORT;
    config.isDescend = true;
    return config;
}
constexpr SortConfig MERGE_SORT_5162_CONFIG = MakeMergeSort5162Config();
#endif
template <typename T, typename CONVERT_TYPE, bool IS_DESCEND, bool IS_BITONIC_SORT = false>
struct KernelVbsMergeSort {
public:
    __aicore__ inline KernelVbsMergeSort() {}
    __aicore__ inline void MergeSortInitBuffer(uint32_t currTileSize, uint32_t oneCoreRowNum,
                                               uint32_t mergSortAcApiNeedBufferSize);
    __aicore__ inline void VbsMergeSort(LocalTensor<T> xLocal, LocalTensor<T> sortedValueLocal,
                                        LocalTensor<uint32_t> sortedValueIndexLocal, uint32_t currTileSize,
                                        uint32_t nowCoreRealRowNum, uint32_t outputK);
    __aicore__ inline void VbsMergeSortBf16(LocalTensor<bfloat16_t> xLocal, LocalTensor<T> sortedValueLocal,
                                            LocalTensor<uint32_t> sortedValueIndexLocal, uint32_t currTileSize,
                                            uint32_t nowCoreRealRowNum, uint32_t outputK);
#if (__NPU_ARCH__ == 5162)
    __aicore__ inline void VbsMergeSort5162(LocalTensor<T> xLocal, LocalTensor<T> sortedValueLocal,
                                            LocalTensor<uint32_t> sortedValueIndexLocal, uint32_t currTileSize,
                                            uint32_t nowCoreRealRowNum);
#endif
    __aicore__ inline void flipSignBit(LocalTensor<CONVERT_TYPE> xLocal, uint32_t offsetOneRow, uint32_t aglinTileSize);
    __aicore__ inline void SetPipe(TPipe* pipe) { Ppipe = pipe; }

public:
    TPipe* Ppipe = nullptr;
    // merg sort
    TBuf<TPosition::VECCALC> contCatTmpTbuf_;
    TBuf<TPosition::VECCALC> indeXLocalTbuf_;
    TBuf<TPosition::VECCALC> sortedTmpLocalTbuf_;
    TBuf<TPosition::VECCALC> sortedLocalResTbuf_;
    TBuf<TPosition::VECCALC> xLocalCastTbuf_;
    TBuf<TPosition::VECCALC> sortedValueLocalCastTbuf_;
    LocalTensor<uint32_t> indexLocal_;
};

template <typename T, typename CONVERT_TYPE, bool IS_DESCEND, bool IS_BITONIC_SORT>
__aicore__ inline void KernelVbsMergeSort<T, CONVERT_TYPE, IS_DESCEND, IS_BITONIC_SORT>::MergeSortInitBuffer(
    uint32_t currTileSize, uint32_t oneCoreRowNum, uint32_t mergSortAcApiNeedBufferSize)
{
    uint32_t aglinTileSize = ((currTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE) * UB_AGLIN_VALUE;
    uint32_t byteSize = 8;
    uint32_t tmpBufferSize = aglinTileSize * byteSize;
    Ppipe->InitBuffer(indeXLocalTbuf_, ROUND_UP_AGLIN(aglinTileSize * sizeof(uint32_t)));
    Ppipe->InitBuffer(contCatTmpTbuf_, ROUND_UP_AGLIN(mergSortAcApiNeedBufferSize));
    Ppipe->InitBuffer(sortedTmpLocalTbuf_, ROUND_UP_AGLIN(tmpBufferSize * sizeof(CONVERT_TYPE)));
    Ppipe->InitBuffer(sortedLocalResTbuf_, ROUND_UP_AGLIN(tmpBufferSize * sizeof(CONVERT_TYPE)));
    Ppipe->InitBuffer(xLocalCastTbuf_, ROUND_UP_AGLIN(aglinTileSize * sizeof(CONVERT_TYPE)) * oneCoreRowNum);
    Ppipe->InitBuffer(sortedValueLocalCastTbuf_, ROUND_UP_AGLIN(aglinTileSize * sizeof(CONVERT_TYPE)) * oneCoreRowNum);
    indexLocal_ = indeXLocalTbuf_.AllocTensor<uint32_t>();
    // init indexLocal value
    __ubuf__ int32_t* indexValuePtr = (__ubuf__ int32_t*)indexLocal_.GetPhyAddr();
    // 根据平台 VL 推导每个向量寄存器容纳的元素数（950: 256B -> 64，5162: 32B -> 8）。
    constexpr uint32_t elemsPerVreg = Ops::Base::GetVRegSize() / sizeof(int32_t);
    uint16_t repateTime = static_cast<uint16_t>((aglinTileSize + elemsPerVreg - 1) / elemsPerVreg);
    uint32_t aglinTileSizeCopy = aglinTileSize;
    __VEC_SCOPE__
    {
        Reg::RegTensor<int32_t> vciTensor;
        Reg::RegTensor<int32_t> indexTensor;
        Reg::Arange(vciTensor, 0);
        for (uint16_t i = 0; i < repateTime; i++) {
            Reg::MaskReg vciMask = Reg::UpdateMask<uint32_t>(aglinTileSizeCopy);
            Reg::Adds(indexTensor, vciTensor, i * elemsPerVreg, vciMask);
            Reg::StoreAlign<int32_t, Reg::PostLiteral::POST_MODE_UPDATE>(indexValuePtr, indexTensor, elemsPerVreg,
                                                                         vciMask);
        }
    }
}

template <typename T, typename CONVERT_TYPE, bool IS_DESCEND, bool IS_BITONIC_SORT>
__aicore__ inline void KernelVbsMergeSort<T, CONVERT_TYPE, IS_DESCEND, IS_BITONIC_SORT>::VbsMergeSort(
    LocalTensor<T> xLocal, LocalTensor<T> sortedValueLocal, LocalTensor<uint32_t> sortedValueIndexLocal,
    uint32_t currTileSize, uint32_t nowCoreRealRowNum, uint32_t outputK)
{
    uint32_t aglinTileSize = ((currTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE) * UB_AGLIN_VALUE;
    uint32_t sortRepeatTimes = (aglinTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE;
    uint32_t concatRepeatTimes = (aglinTileSize + CONCAT_AGLIN_VALUE - 1) / CONCAT_AGLIN_VALUE;
    uint32_t extractRepeatTimes = (aglinTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE;

    AscendC::LocalTensor<CONVERT_TYPE> concatTmpLocal = contCatTmpTbuf_.Get<CONVERT_TYPE>();
    AscendC::LocalTensor<CONVERT_TYPE> sortedLocal = sortedLocalResTbuf_.Get<CONVERT_TYPE>();
    AscendC::LocalTensor<CONVERT_TYPE> sortTmpLocal = sortedTmpLocalTbuf_.Get<CONVERT_TYPE>();
    // Rows share the same direction transform; issue it once for the complete tile
    if constexpr (!IS_DESCEND) {
        flipSignBit(xLocal, 0U, aglinTileSize * nowCoreRealRowNum);
    }
    for (int32_t round = 0; round < nowCoreRealRowNum; round++) {
        uint32_t offsetOneRow = round * aglinTileSize;
        AscendC::LocalTensor<CONVERT_TYPE> concatLocal;
        AscendC::Concat(concatLocal, xLocal[offsetOneRow], concatTmpLocal, concatRepeatTimes);
        AscendC::Sort<CONVERT_TYPE, true>(sortedLocal, concatLocal, indexLocal_, sortTmpLocal, sortRepeatTimes);
        AscendC::Extract(sortedValueLocal[offsetOneRow], sortedValueIndexLocal[offsetOneRow], sortedLocal,
                         extractRepeatTimes);
    }
    if constexpr (!IS_DESCEND) {
        flipSignBit(sortedValueLocal, 0U, aglinTileSize * nowCoreRealRowNum);
    }
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    if constexpr (IS_BITONIC_SORT) {
        RunBitonicSmallTopKFinalizeWithFlags<T, uint32_t, IS_DESCEND>(
            sortedValueLocal, sortedValueIndexLocal, (__ubuf__ uint32_t*)sortTmpLocal.GetPhyAddr(), outputK,
            static_cast<uint32_t>(nowCoreRealRowNum), aglinTileSize, aglinTileSize);
    }
#endif
}

template <typename T, typename CONVERT_TYPE, bool IS_DESCEND, bool IS_BITONIC_SORT>
__aicore__ inline void KernelVbsMergeSort<T, CONVERT_TYPE, IS_DESCEND, IS_BITONIC_SORT>::VbsMergeSortBf16(
    LocalTensor<bfloat16_t> xLocal, LocalTensor<T> sortedValueLocal, LocalTensor<uint32_t> sortedValueIndexLocal,
    uint32_t currTileSize, uint32_t nowCoreRealRowNum, uint32_t outputK)
{
    uint32_t aglinTileSize = ((currTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE) * UB_AGLIN_VALUE;
    uint32_t sortRepeatTimes = (aglinTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE;
    uint32_t concatRepeatTimes = (aglinTileSize + CONCAT_AGLIN_VALUE - 1) / CONCAT_AGLIN_VALUE;
    uint32_t extractRepeatTimes = (aglinTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE;

    AscendC::LocalTensor<CONVERT_TYPE> concatTmpLocal = contCatTmpTbuf_.Get<CONVERT_TYPE>();
    AscendC::LocalTensor<CONVERT_TYPE> sortedLocal = sortedLocalResTbuf_.Get<CONVERT_TYPE>();
    AscendC::LocalTensor<CONVERT_TYPE> sortTmpLocal = sortedTmpLocalTbuf_.Get<CONVERT_TYPE>();
    AscendC::LocalTensor<CONVERT_TYPE> xLocalCast = xLocalCastTbuf_.Get<CONVERT_TYPE>();
    AscendC::LocalTensor<CONVERT_TYPE> sortedValueLocalCast = sortedValueLocalCastTbuf_.Get<CONVERT_TYPE>();
    AscendC::Cast(xLocalCast, xLocal, AscendC::RoundMode::CAST_NONE, aglinTileSize * nowCoreRealRowNum);
    if constexpr (!IS_DESCEND) {
        flipSignBit(xLocalCast, 0U, aglinTileSize * nowCoreRealRowNum);
    }
    for (int32_t round = 0; round < nowCoreRealRowNum; round++) {
        uint32_t offsetOneRow = round * aglinTileSize;
        AscendC::LocalTensor<CONVERT_TYPE> concatLocal;
        AscendC::Concat(concatLocal, xLocalCast[offsetOneRow], concatTmpLocal, concatRepeatTimes);
        AscendC::Sort<CONVERT_TYPE, true>(sortedLocal, concatLocal, indexLocal_, sortTmpLocal, sortRepeatTimes);
        AscendC::Extract(sortedValueLocalCast[offsetOneRow], sortedValueIndexLocal[offsetOneRow], sortedLocal,
                         extractRepeatTimes);
    }
    if constexpr (!IS_DESCEND) {
        flipSignBit(sortedValueLocalCast, 0U, aglinTileSize * nowCoreRealRowNum);
    }
    AscendC::Cast(sortedValueLocal, sortedValueLocalCast, AscendC::RoundMode::CAST_RINT,
                  aglinTileSize * nowCoreRealRowNum);
#ifdef __CCE_AICORE_SUPPORT_SIMT__
    if constexpr (IS_BITONIC_SORT) {
        RunBitonicSmallTopKFinalizeWithFlags<T, uint32_t, IS_DESCEND>(
            sortedValueLocal, sortedValueIndexLocal, (__ubuf__ uint32_t*)sortTmpLocal.GetPhyAddr(), outputK,
            static_cast<uint32_t>(nowCoreRealRowNum), aglinTileSize, aglinTileSize);
    }
#endif
}

#if (__NPU_ARCH__ == 5162)
template <typename T, typename CONVERT_TYPE, bool IS_DESCEND, bool IS_BITONIC_SORT>
__aicore__ inline void KernelVbsMergeSort<T, CONVERT_TYPE, IS_DESCEND, IS_BITONIC_SORT>::VbsMergeSort5162(
    LocalTensor<T> xLocal, LocalTensor<T> sortedValueLocal, LocalTensor<uint32_t> sortedValueIndexLocal,
    uint32_t currTileSize, uint32_t nowCoreRealRowNum)
{
    uint32_t aglinTileSize = ((currTileSize + UB_AGLIN_VALUE - 1) / UB_AGLIN_VALUE) * UB_AGLIN_VALUE;
    AscendC::LocalTensor<uint8_t> sortTmpBuffer = sortedTmpLocalTbuf_.Get<uint8_t>();
    // 高级 Sort 模板参数为 <T, IndexT, isReuseSource, config>，
    // 排序方向由 config.isDescend（true，降序）控制，与旧版 Sort 约定一致。
    if constexpr (is_same<T, CONVERT_TYPE>::value) {
        // 5162 上旧版 vbs Sort 仅支持 half，float 直接走高级 RADIX_SORT。
        if constexpr (!IS_DESCEND) {
            flipSignBit(xLocal, 0U, aglinTileSize * nowCoreRealRowNum);
        }
        for (int32_t round = 0; round < nowCoreRealRowNum; round++) {
            uint32_t offsetOneRow = round * aglinTileSize;
            AscendC::LocalTensor<CONVERT_TYPE> dstValue = sortedValueLocal[offsetOneRow];
            AscendC::LocalTensor<uint32_t> dstIndex = sortedValueIndexLocal[offsetOneRow];
            AscendC::Sort<CONVERT_TYPE, uint32_t, false, MERGE_SORT_5162_CONFIG>(
                dstValue, dstIndex, xLocal[offsetOneRow], indexLocal_, sortTmpBuffer, aglinTileSize);
        }
        if constexpr (!IS_DESCEND) {
            flipSignBit(sortedValueLocal, 0U, aglinTileSize * nowCoreRealRowNum);
        }
    } else {
        // half/bf16 先 cast 到 float 再排序，避免旧版 half Sort/Extract 缺陷。
        AscendC::LocalTensor<CONVERT_TYPE> xLocalCast = xLocalCastTbuf_.Get<CONVERT_TYPE>();
        AscendC::LocalTensor<CONVERT_TYPE> sortedValueLocalCast = sortedValueLocalCastTbuf_.Get<CONVERT_TYPE>();
        AscendC::Cast(xLocalCast, xLocal, AscendC::RoundMode::CAST_NONE, aglinTileSize * nowCoreRealRowNum);
        if constexpr (!IS_DESCEND) {
            flipSignBit(xLocalCast, 0U, aglinTileSize * nowCoreRealRowNum);
        }
        for (int32_t round = 0; round < nowCoreRealRowNum; round++) {
            uint32_t offsetOneRow = round * aglinTileSize;
            AscendC::LocalTensor<CONVERT_TYPE> dstValue = sortedValueLocalCast[offsetOneRow];
            AscendC::LocalTensor<uint32_t> dstIndex = sortedValueIndexLocal[offsetOneRow];
            AscendC::Sort<CONVERT_TYPE, uint32_t, false, MERGE_SORT_5162_CONFIG>(
                dstValue, dstIndex, xLocalCast[offsetOneRow], indexLocal_, sortTmpBuffer, aglinTileSize);
        }
        if constexpr (!IS_DESCEND) {
            flipSignBit(sortedValueLocalCast, 0U, aglinTileSize * nowCoreRealRowNum);
        }
        AscendC::Cast(sortedValueLocal, sortedValueLocalCast, AscendC::RoundMode::CAST_RINT,
                      aglinTileSize * nowCoreRealRowNum);
    }
}
#endif

template <typename T, typename CONVERT_TYPE, bool IS_DESCEND, bool IS_BITONIC_SORT>
__aicore__ inline void KernelVbsMergeSort<T, CONVERT_TYPE, IS_DESCEND, IS_BITONIC_SORT>::flipSignBit(
    LocalTensor<CONVERT_TYPE> xLocal, uint32_t offsetOneRow, uint32_t aglinTileSize)
{
    if constexpr (is_same<float, CONVERT_TYPE>::value) {
        AscendC::LocalTensor<int32_t> castTensor = xLocal[offsetOneRow].template ReinterpretCast<int32_t>();
        AscendC::Adds(castTensor, castTensor, XOR_OP_VALUE_FP, aglinTileSize);
    } else if constexpr (is_same<half, CONVERT_TYPE>::value) {
        AscendC::LocalTensor<int16_t> castTensor = xLocal[offsetOneRow].template ReinterpretCast<int16_t>();
        AscendC::Adds(castTensor, castTensor, XOR_OP_VALUE_HALF, aglinTileSize);
    }
}
} // namespace topkV2
#endif
