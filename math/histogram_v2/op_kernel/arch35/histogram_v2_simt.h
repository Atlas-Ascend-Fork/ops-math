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
 * \file histogram_v2_simt.h
 * \brief Unified arch35 HistogramV2 SIMT kernel.
 *
 * One template class parameterised by load mode and the deterministic-fp32out
 * scheme (schId, see histogram_v2_tiling_key.h), replacing the legacy six
 * per-variant headers. The bin-index semantics live in exactly one place
 * (HistogramV2Common::ComputeBinIndex, histogram_v2_simt_common.h); all mode
 * differences are compile-time pruned via if constexpr.
 *
 * Deterministic fp32 output (schId >= 3) is a three-phase algorithm with no
 * float atomicAdd on GM:
 *   Phase 1: clearY cores zero the output GM (as int32) -> SyncAll
 *   Phase 2: x cores accumulate int32 (UB histogram + SetAtomicAdd, or direct
 *            GM asc_atomic_add on the GM_ATOMIC mode) -> SyncAll
 *   Phase 3: clearY cores cast their GM int32 slice in place to GM fp32
 * The GM_ATOMIC deterministic variant (schId 5) is new: the legacy 1311/1317
 * tiling keys silently ran the non-deterministic float GM atomic path.
 */
#ifndef HISTOGRAM_V2_SIMT_H
#define HISTOGRAM_V2_SIMT_H

#include "simt_api/device_warp_functions.h"
#include "histogram_v2_tiling_key.h"
#include "histogram_v2_simt_base.h"

namespace HistogramV2SIMT {
using namespace AscendC;

// Clear y GM by SIMT threads (all cores enter; cores beyond clearYCoreNum no-op).
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtCleanVf(__gm__ T* yGmAddr, const int32_t blockIdx,
                                                                        const int64_t clearYCoreNum,
                                                                        const int64_t clearYIndexBase,
                                                                        const int64_t clearYDataLength)
{
    if (blockIdx >= clearYCoreNum) {
        return;
    }
    for (int32_t index = static_cast<int32_t>(threadIdx.x); index < clearYDataLength;
         index += static_cast<int32_t>(blockDim.x)) {
        int64_t yIndex = clearYIndexBase + index;
        yGmAddr[yIndex] = static_cast<T>(0);
    }
}

// Accumulate VF, single copy for all load modes. MODE == TPL_SCH_ID_UB_FULL (0):
// UB histogram, no window filter; MODE == TPL_SCH_ID_UB_WINDOW (1): UB histogram
// for the [ubLoop * winStep, (ubLoop + 1) * winStep) bin window;
// MODE == TPL_SCH_ID_GM_ATOMIC (2): direct GM atomic add (yLocalAddr unused).
// Caller guarantees the core actually participates (blockIdx < needXCoreNum).
template <typename X_TYPE, typename COMPUTE_TYPE, typename ACCUM_TYPE, uint64_t MODE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulateVf(
    __gm__ X_TYPE* xGmAddr, __ubuf__ ACCUM_TYPE* yLocalAddr, __gm__ ACCUM_TYPE* yGmAddr, const int64_t xIndexBase,
    const int64_t coreDataLength, const COMPUTE_TYPE minValue, const COMPUTE_TYPE maxValue,
    const COMPUTE_TYPE minMaxLength, const int64_t bins, const int64_t ubLoop, const int64_t winStep)
{
    for (int32_t index = static_cast<int32_t>(threadIdx.x); index < coreDataLength;
         index += static_cast<int32_t>(blockDim.x)) {
        int64_t xIndex = xIndexBase + index;
        COMPUTE_TYPE value = HistogramV2Common::SimtCastTo<COMPUTE_TYPE>(xGmAddr[xIndex]);
        int32_t indexBin = 0;
        if (!HistogramV2Common::ComputeBinIndex(value, minValue, maxValue, minMaxLength, bins, indexBin)) {
            continue;
        }
        if constexpr (MODE == TPL_SCH_ID_UB_WINDOW) {
            if (indexBin < ubLoop * winStep || indexBin >= (ubLoop + 1) * winStep) {
                continue;
            }
            indexBin -= static_cast<int32_t>(ubLoop * winStep);
        }
        if constexpr (MODE == TPL_SCH_ID_GM_ATOMIC) {
            asc_atomic_add(yGmAddr + indexBin, static_cast<ACCUM_TYPE>(1));
        } else {
            asc_atomic_add(yLocalAddr + indexBin, static_cast<ACCUM_TYPE>(1));
        }
    }
}

// UB_WINDOW accumulate VF (3+ windows only): vectorized float4 loads (for fp32 input,
// with scalar head alignment to 16B and scalar tail) plus a conservative value-range
// prefilter [winLoVal, winHiVal]. The prefilter only skips values provably outside the
// window; every surviving value still goes through ComputeBinIndex and the exact bin
// window filter, so counts are identical to the scalar UB_WINDOW loop.
template <typename X_TYPE, typename COMPUTE_TYPE, typename ACCUM_TYPE>
__simt_callee__ __aicore__ inline void WindowAccumOne(__ubuf__ ACCUM_TYPE* yLocalAddr, const X_TYPE rawValue,
                                                      const COMPUTE_TYPE minValue, const COMPUTE_TYPE maxValue,
                                                      const COMPUTE_TYPE minMaxLength, const int64_t bins,
                                                      const COMPUTE_TYPE winLoVal, const COMPUTE_TYPE winHiVal,
                                                      const int32_t winLoBin, const int32_t winHiBin)
{
    COMPUTE_TYPE value = HistogramV2Common::SimtCastTo<COMPUTE_TYPE>(rawValue);
    if (!(value >= winLoVal && value <= winHiVal)) {
        return;
    }
    int32_t indexBin = 0;
    if (HistogramV2Common::ComputeBinIndex(value, minValue, maxValue, minMaxLength, bins, indexBin) &&
        indexBin >= winLoBin && indexBin < winHiBin) {
        asc_atomic_add(yLocalAddr + (indexBin - winLoBin), static_cast<ACCUM_TYPE>(1));
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE, typename ACCUM_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulateWindowVf(
    __gm__ X_TYPE* xGmAddr, __ubuf__ ACCUM_TYPE* yLocalAddr, const int64_t xIndexBase, const int64_t coreDataLength,
    const COMPUTE_TYPE minValue, const COMPUTE_TYPE maxValue, const COMPUTE_TYPE minMaxLength, const int64_t bins,
    const int64_t winBase, const int64_t winEnd, const COMPUTE_TYPE winLoVal, const COMPUTE_TYPE winHiVal)
{
    __gm__ X_TYPE* xCore = xGmAddr + xIndexBase;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t winLoBin = static_cast<int32_t>(winBase);
    const int32_t winHiBin = static_cast<int32_t>(winEnd);

    if constexpr (IsSameType<X_TYPE, float>::value) {
        __gm__ float* xFloat = reinterpret_cast<__gm__ float*>(xCore);
        const uint64_t addr = reinterpret_cast<uint64_t>(xFloat);
        int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 4;
        if (headCount > coreDataLength) {
            headCount = static_cast<int32_t>(coreDataLength);
        }
        for (int32_t index = tid; index < headCount; index += nthreads) {
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, xFloat[index], minValue, maxValue,
                                                             minMaxLength, bins, winLoVal, winHiVal, winLoBin,
                                                             winHiBin);
        }
        const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 4);
        __gm__ float4* xFloat4 = reinterpret_cast<__gm__ float4*>(xFloat + headCount);
        for (int32_t v = tid; v < vecCount; v += nthreads) {
            float4 vecVal = xFloat4[v];
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, vecVal.x, minValue, maxValue, minMaxLength,
                                                             bins, winLoVal, winHiVal, winLoBin, winHiBin);
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, vecVal.y, minValue, maxValue, minMaxLength,
                                                             bins, winLoVal, winHiVal, winLoBin, winHiBin);
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, vecVal.z, minValue, maxValue, minMaxLength,
                                                             bins, winLoVal, winHiVal, winLoBin, winHiBin);
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, vecVal.w, minValue, maxValue, minMaxLength,
                                                             bins, winLoVal, winHiVal, winLoBin, winHiBin);
        }
        const int32_t tailStart = headCount + vecCount * 4;
        for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, xFloat[index], minValue, maxValue,
                                                             minMaxLength, bins, winLoVal, winHiVal, winLoBin,
                                                             winHiBin);
        }
    } else {
        for (int64_t index = tid; index < coreDataLength; index += nthreads) {
            WindowAccumOne<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>(yLocalAddr, xCore[index], minValue, maxValue, minMaxLength,
                                                             bins, winLoVal, winHiVal, winLoBin, winHiBin);
        }
    }
}

// Per-thread private UB sub-histogram accumulate (small bins UB_FULL): each thread
// owns a private int32 bin column (row stride = blockDim.x, bin-major layout), so
// updates are plain non-atomic UB reads/writes with no cross-lane races. Warps then
// reduce the columns cooperatively via asc_reduce_add and atomically add each bin
// total to GM. Uses exact integer counts, so bit-identical to integer UB atomics.
template <typename X_TYPE, typename COMPUTE_TYPE>
__simt_callee__ __aicore__ inline void PrivUbAccumOne(__ubuf__ int32_t* privHist, const int32_t rowStride,
                                                      const int32_t tid, const X_TYPE rawValue,
                                                      const COMPUTE_TYPE minValue, const COMPUTE_TYPE maxValue,
                                                      const COMPUTE_TYPE minMaxLength, const int64_t bins)
{
    COMPUTE_TYPE value = HistogramV2Common::SimtCastTo<COMPUTE_TYPE>(rawValue);
    int32_t indexBin = 0;
    if (HistogramV2Common::ComputeBinIndex(value, minValue, maxValue, minMaxLength, bins, indexBin)) {
        __ubuf__ int32_t* cell = privHist + indexBin * rowStride + tid;
        *cell = *cell + 1;
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE, typename ACCUM_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulatePrivUbFullVf(
    __gm__ X_TYPE* xGmAddr, __gm__ ACCUM_TYPE* yGmAddr, __ubuf__ int32_t* privHist, const int64_t xIndexBase,
    const int64_t coreDataLength, const COMPUTE_TYPE minValue, const COMPUTE_TYPE maxValue,
    const COMPUTE_TYPE minMaxLength, const int32_t bins)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t lane = tid & 31;
    const int32_t warpId = tid >> 5;
    const int32_t numWarps = nthreads >> 5;
    const int32_t rowStride = nthreads;
    const int32_t ubCells = static_cast<int32_t>(bins * rowStride);
    for (int32_t i = tid; i < ubCells; i += nthreads) {
        privHist[i] = 0;
    }
    asc_syncthreads();

    __gm__ X_TYPE* xCore = xGmAddr + xIndexBase;
    if constexpr (IsSameType<X_TYPE, float>::value) {
        __gm__ float* xFloat = reinterpret_cast<__gm__ float*>(xCore);
        const uint64_t addr = reinterpret_cast<uint64_t>(xFloat);
        int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 4;
        if (headCount > coreDataLength) {
            headCount = static_cast<int32_t>(coreDataLength);
        }
        for (int32_t index = tid; index < headCount; index += nthreads) {
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, xFloat[index], minValue, maxValue,
                                                 minMaxLength, bins);
        }
        const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 4);
        __gm__ float4* xFloat4 = reinterpret_cast<__gm__ float4*>(xFloat + headCount);
        for (int32_t v = tid; v < vecCount; v += nthreads) {
            float4 vecVal = xFloat4[v];
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, vecVal.x, minValue, maxValue, minMaxLength,
                                                 bins);
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, vecVal.y, minValue, maxValue, minMaxLength,
                                                 bins);
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, vecVal.z, minValue, maxValue, minMaxLength,
                                                 bins);
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, vecVal.w, minValue, maxValue, minMaxLength,
                                                 bins);
        }
        const int32_t tailStart = headCount + vecCount * 4;
        for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, xFloat[index], minValue, maxValue,
                                                 minMaxLength, bins);
        }
    } else {
        for (int64_t index = tid; index < coreDataLength; index += nthreads) {
            PrivUbAccumOne<X_TYPE, COMPUTE_TYPE>(privHist, rowStride, tid, xCore[index], minValue, maxValue,
                                                 minMaxLength, bins);
        }
    }
    asc_syncthreads();

    for (int32_t b = warpId; b < bins; b += numWarps) {
        __ubuf__ int32_t* row = privHist + b * rowStride;
        int32_t sum = 0;
        for (int32_t t = lane; t < nthreads; t += 32) {
            sum += row[t];
        }
        sum = asc_reduce_add(sum);
        if (lane == 0 && sum != 0) {
            asc_atomic_add(yGmAddr + b, static_cast<ACCUM_TYPE>(sum));
        }
    }
}

// Int32-only VFs: keep the other dtypes on the original VFs above so their
// parameter lists, register allocation and instruction scheduling stay unchanged.
template <typename ACCUM_TYPE, uint64_t MODE>
__simt_callee__ __aicore__ inline void Int32AccumOne(__ubuf__ ACCUM_TYPE* yLocalAddr, __gm__ ACCUM_TYPE* yGmAddr,
                                                     const int32_t rawValue, const int64_t minValue,
                                                     const int64_t maxValue, const int64_t minMaxLength,
                                                     const int64_t bins, const uint64_t divMagic,
                                                     const uint64_t divShift, const int64_t ubLoop,
                                                     const int64_t winStep)
{
    int32_t indexBin = 0;
    if (!HistogramV2Common::ComputeBinIndexInt32(static_cast<int64_t>(rawValue), minValue, maxValue, minMaxLength, bins,
                                                 divMagic, divShift, indexBin)) {
        return;
    }
    if constexpr (MODE == TPL_SCH_ID_UB_WINDOW) {
        if (indexBin < ubLoop * winStep || indexBin >= (ubLoop + 1) * winStep) {
            return;
        }
        indexBin -= static_cast<int32_t>(ubLoop * winStep);
    }
    if constexpr (MODE == TPL_SCH_ID_GM_ATOMIC) {
        asc_atomic_add(yGmAddr + indexBin, static_cast<ACCUM_TYPE>(1));
    } else {
        asc_atomic_add(yLocalAddr + indexBin, static_cast<ACCUM_TYPE>(1));
    }
}

template <typename ACCUM_TYPE, uint64_t MODE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulateInt32Vf(
    __gm__ int32_t* xGmAddr, __ubuf__ ACCUM_TYPE* yLocalAddr, __gm__ ACCUM_TYPE* yGmAddr, const int64_t xIndexBase,
    const int64_t coreDataLength, const int64_t minValue, const int64_t maxValue, const int64_t minMaxLength,
    const int64_t bins, const uint64_t divMagic, const uint64_t divShift, const int64_t ubLoop, const int64_t winStep)
{
    __gm__ int32_t* xCore = xGmAddr + xIndexBase;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const uint64_t addr = reinterpret_cast<uint64_t>(xCore);
    int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 4;
    if (headCount > coreDataLength) {
        headCount = static_cast<int32_t>(coreDataLength);
    }
    for (int32_t index = tid; index < headCount; index += nthreads) {
        Int32AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, xCore[index], minValue, maxValue, minMaxLength, bins,
                                        divMagic, divShift, ubLoop, winStep);
    }
    const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 4);
    __gm__ int4* xInt4 = reinterpret_cast<__gm__ int4*>(xCore + headCount);
    for (int32_t v = tid; v < vecCount; v += nthreads) {
        int4 vecVal = xInt4[v];
        Int32AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, vecVal.x, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, ubLoop, winStep);
        Int32AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, vecVal.y, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, ubLoop, winStep);
        Int32AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, vecVal.z, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, ubLoop, winStep);
        Int32AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, vecVal.w, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, ubLoop, winStep);
    }
    const int32_t tailStart = headCount + vecCount * 4;
    for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
        Int32AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, xCore[index], minValue, maxValue, minMaxLength, bins,
                                        divMagic, divShift, ubLoop, winStep);
    }
}

template <typename ACCUM_TYPE>
__simt_callee__ __aicore__ inline void WindowAccumOneInt32(__ubuf__ ACCUM_TYPE* yLocalAddr, const int32_t rawValue,
                                                           const int64_t minValue, const int64_t maxValue,
                                                           const int64_t minMaxLength, const int64_t bins,
                                                           const uint64_t divMagic, const uint64_t divShift,
                                                           const int64_t winLoVal, const int64_t winHiVal,
                                                           const int32_t winLoBin, const int32_t winHiBin)
{
    const int64_t value = static_cast<int64_t>(rawValue);
    if (!(value >= winLoVal && value <= winHiVal)) {
        return;
    }
    int32_t indexBin = 0;
    if (HistogramV2Common::ComputeBinIndexInt32(value, minValue, maxValue, minMaxLength, bins, divMagic, divShift,
                                                indexBin) &&
        indexBin >= winLoBin && indexBin < winHiBin) {
        asc_atomic_add(yLocalAddr + (indexBin - winLoBin), static_cast<ACCUM_TYPE>(1));
    }
}

template <typename ACCUM_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(FAST_WINDOW_THREAD_NUM) inline void SimtAccumulateWindowInt32Vf(
    __gm__ int32_t* xGmAddr, __ubuf__ ACCUM_TYPE* yLocalAddr, const int64_t xIndexBase, const int64_t coreDataLength,
    const int64_t minValue, const int64_t maxValue, const int64_t minMaxLength, const int64_t bins,
    const uint64_t divMagic, const uint64_t divShift, const int64_t winBase, const int64_t winEnd,
    const int64_t winLoVal, const int64_t winHiVal)
{
    __gm__ int32_t* xCore = xGmAddr + xIndexBase;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t winLoBin = static_cast<int32_t>(winBase);
    const int32_t winHiBin = static_cast<int32_t>(winEnd);
    const uint64_t addr = reinterpret_cast<uint64_t>(xCore);
    int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 4;
    if (headCount > coreDataLength) {
        headCount = static_cast<int32_t>(coreDataLength);
    }
    for (int32_t index = tid; index < headCount; index += nthreads) {
        WindowAccumOneInt32<ACCUM_TYPE>(yLocalAddr, xCore[index], minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, winLoVal, winHiVal, winLoBin, winHiBin);
    }
    const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 4);
    __gm__ int4* xInt4 = reinterpret_cast<__gm__ int4*>(xCore + headCount);
    for (int32_t v = tid; v < vecCount; v += nthreads) {
        int4 vecVal = xInt4[v];
        WindowAccumOneInt32<ACCUM_TYPE>(yLocalAddr, vecVal.x, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, winLoVal, winHiVal, winLoBin, winHiBin);
        WindowAccumOneInt32<ACCUM_TYPE>(yLocalAddr, vecVal.y, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, winLoVal, winHiVal, winLoBin, winHiBin);
        WindowAccumOneInt32<ACCUM_TYPE>(yLocalAddr, vecVal.z, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, winLoVal, winHiVal, winLoBin, winHiBin);
        WindowAccumOneInt32<ACCUM_TYPE>(yLocalAddr, vecVal.w, minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, winLoVal, winHiVal, winLoBin, winHiBin);
    }
    const int32_t tailStart = headCount + vecCount * 4;
    for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
        WindowAccumOneInt32<ACCUM_TYPE>(yLocalAddr, xCore[index], minValue, maxValue, minMaxLength, bins, divMagic,
                                        divShift, winLoVal, winHiVal, winLoBin, winHiBin);
    }
}

__simt_callee__ __aicore__ inline void PrivUbAccumOneInt32(__ubuf__ int32_t* privHist, const int32_t rowStride,
                                                           const int32_t tid, const int32_t rawValue,
                                                           const int64_t minValue, const int64_t maxValue,
                                                           const int64_t minMaxLength, const int64_t bins,
                                                           const uint64_t divMagic, const uint64_t divShift)
{
    int32_t indexBin = 0;
    if (HistogramV2Common::ComputeBinIndexInt32(static_cast<int64_t>(rawValue), minValue, maxValue, minMaxLength, bins,
                                                divMagic, divShift, indexBin)) {
        __ubuf__ int32_t* cell = privHist + indexBin * rowStride + tid;
        *cell = *cell + 1;
    }
}

template <typename ACCUM_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulatePrivUbFullInt32Vf(
    __gm__ int32_t* xGmAddr, __gm__ ACCUM_TYPE* yGmAddr, __ubuf__ int32_t* privHist, const int64_t xIndexBase,
    const int64_t coreDataLength, const int64_t minValue, const int64_t maxValue, const int64_t minMaxLength,
    const int32_t bins, const uint64_t divMagic, const uint64_t divShift)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t lane = tid & 31;
    const int32_t warpId = tid >> 5;
    const int32_t numWarps = nthreads >> 5;
    const int32_t rowStride = nthreads;
    const int32_t ubCells = static_cast<int32_t>(bins * rowStride);
    for (int32_t i = tid; i < ubCells; i += nthreads) {
        privHist[i] = 0;
    }
    asc_syncthreads();

    __gm__ int32_t* xCore = xGmAddr + xIndexBase;
    const uint64_t addr = reinterpret_cast<uint64_t>(xCore);
    int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 4;
    if (headCount > coreDataLength) {
        headCount = static_cast<int32_t>(coreDataLength);
    }
    for (int32_t index = tid; index < headCount; index += nthreads) {
        PrivUbAccumOneInt32(privHist, rowStride, tid, xCore[index], minValue, maxValue, minMaxLength, bins, divMagic,
                            divShift);
    }
    const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 4);
    __gm__ int4* xInt4 = reinterpret_cast<__gm__ int4*>(xCore + headCount);
    for (int32_t v = tid; v < vecCount; v += nthreads) {
        int4 vecVal = xInt4[v];
        PrivUbAccumOneInt32(privHist, rowStride, tid, vecVal.x, minValue, maxValue, minMaxLength, bins, divMagic,
                            divShift);
        PrivUbAccumOneInt32(privHist, rowStride, tid, vecVal.y, minValue, maxValue, minMaxLength, bins, divMagic,
                            divShift);
        PrivUbAccumOneInt32(privHist, rowStride, tid, vecVal.z, minValue, maxValue, minMaxLength, bins, divMagic,
                            divShift);
        PrivUbAccumOneInt32(privHist, rowStride, tid, vecVal.w, minValue, maxValue, minMaxLength, bins, divMagic,
                            divShift);
    }
    const int32_t tailStart = headCount + vecCount * 4;
    for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
        PrivUbAccumOneInt32(privHist, rowStride, tid, xCore[index], minValue, maxValue, minMaxLength, bins, divMagic,
                            divShift);
    }
    asc_syncthreads();

    for (int32_t b = warpId; b < bins; b += numWarps) {
        __ubuf__ int32_t* row = privHist + b * rowStride;
        int32_t sum = 0;
        for (int32_t t = lane; t < nthreads; t += 32) {
            sum += row[t];
        }
        sum = asc_reduce_add(sum);
        if (lane == 0 && sum != 0) {
            asc_atomic_add(yGmAddr + b, static_cast<ACCUM_TYPE>(sum));
        }
    }
}

// Int64 fast VFs: native 16B longlong2 loads. useUintDiv is a uniform runtime
// guard proved by the scalar side; unsafe full-range inputs keep signed division.
template <typename ACCUM_TYPE, uint64_t MODE>
__simt_callee__ __aicore__ inline void Int64AccumOne(__ubuf__ ACCUM_TYPE* yLocalAddr, __gm__ ACCUM_TYPE* yGmAddr,
                                                     const int64_t rawValue, const int64_t minValue,
                                                     const int64_t maxValue, const int64_t minMaxLength,
                                                     const int64_t bins, const bool useUintDiv, const uint64_t divMagic,
                                                     const uint64_t divShift, const int64_t ubLoop,
                                                     const int64_t winStep)
{
    int32_t indexBin = 0;
    if (!HistogramV2Common::ComputeBinIndexInt64(rawValue, minValue, maxValue, minMaxLength, bins, useUintDiv, divMagic,
                                                 divShift, indexBin)) {
        return;
    }
    if constexpr (MODE == TPL_SCH_ID_UB_WINDOW) {
        if (indexBin < ubLoop * winStep || indexBin >= (ubLoop + 1) * winStep) {
            return;
        }
        indexBin -= static_cast<int32_t>(ubLoop * winStep);
    }
    if constexpr (MODE == TPL_SCH_ID_GM_ATOMIC) {
        asc_atomic_add(yGmAddr + indexBin, static_cast<ACCUM_TYPE>(1));
    } else {
        asc_atomic_add(yLocalAddr + indexBin, static_cast<ACCUM_TYPE>(1));
    }
}

template <typename ACCUM_TYPE, uint64_t MODE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulateInt64Vf(
    __gm__ int64_t* xGmAddr, __ubuf__ ACCUM_TYPE* yLocalAddr, __gm__ ACCUM_TYPE* yGmAddr, const int64_t xIndexBase,
    const int64_t coreDataLength, const int64_t minValue, const int64_t maxValue, const int64_t minMaxLength,
    const int64_t bins, const bool useUintDiv, const uint64_t divMagic, const uint64_t divShift, const int64_t ubLoop,
    const int64_t winStep)
{
    __gm__ int64_t* xCore = xGmAddr + xIndexBase;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const uint64_t addr = reinterpret_cast<uint64_t>(xCore);
    int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 8;
    if (headCount > coreDataLength) {
        headCount = static_cast<int32_t>(coreDataLength);
    }
    for (int32_t index = tid; index < headCount; index += nthreads) {
        Int64AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, xCore[index], minValue, maxValue, minMaxLength, bins,
                                        useUintDiv, divMagic, divShift, ubLoop, winStep);
    }
    const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 2);
    __gm__ longlong2* xInt64x2 = reinterpret_cast<__gm__ longlong2*>(xCore + headCount);
    for (int32_t v = tid; v < vecCount; v += nthreads) {
        longlong2 vecVal = xInt64x2[v];
        Int64AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, vecVal.x, minValue, maxValue, minMaxLength, bins,
                                        useUintDiv, divMagic, divShift, ubLoop, winStep);
        Int64AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, vecVal.y, minValue, maxValue, minMaxLength, bins,
                                        useUintDiv, divMagic, divShift, ubLoop, winStep);
    }
    const int32_t tailStart = headCount + vecCount * 2;
    for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
        Int64AccumOne<ACCUM_TYPE, MODE>(yLocalAddr, yGmAddr, xCore[index], minValue, maxValue, minMaxLength, bins,
                                        useUintDiv, divMagic, divShift, ubLoop, winStep);
    }
}

template <typename ACCUM_TYPE>
__simt_callee__ __aicore__ inline void WindowAccumOneInt64(__ubuf__ ACCUM_TYPE* yLocalAddr, const int64_t rawValue,
                                                           const int64_t minValue, const int64_t maxValue,
                                                           const int64_t minMaxLength, const int64_t bins,
                                                           const bool useUintDiv, const uint64_t divMagic,
                                                           const uint64_t divShift, const int64_t winLoVal,
                                                           const int64_t winHiVal, const int32_t winLoBin,
                                                           const int32_t winHiBin)
{
    if (!(rawValue >= winLoVal && rawValue <= winHiVal)) {
        return;
    }
    int32_t indexBin = 0;
    if (HistogramV2Common::ComputeBinIndexInt64(rawValue, minValue, maxValue, minMaxLength, bins, useUintDiv, divMagic,
                                                divShift, indexBin) &&
        indexBin >= winLoBin && indexBin < winHiBin) {
        asc_atomic_add(yLocalAddr + (indexBin - winLoBin), static_cast<ACCUM_TYPE>(1));
    }
}

template <typename ACCUM_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(FAST_WINDOW_THREAD_NUM) inline void SimtAccumulateWindowInt64Vf(
    __gm__ int64_t* xGmAddr, __ubuf__ ACCUM_TYPE* yLocalAddr, const int64_t xIndexBase, const int64_t coreDataLength,
    const int64_t minValue, const int64_t maxValue, const int64_t minMaxLength, const int64_t bins,
    const bool useUintDiv, const uint64_t divMagic, const uint64_t divShift, const int64_t winBase,
    const int64_t winEnd, const int64_t winLoVal, const int64_t winHiVal)
{
    __gm__ int64_t* xCore = xGmAddr + xIndexBase;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t winLoBin = static_cast<int32_t>(winBase);
    const int32_t winHiBin = static_cast<int32_t>(winEnd);
    const uint64_t addr = reinterpret_cast<uint64_t>(xCore);
    int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 8;
    if (headCount > coreDataLength) {
        headCount = static_cast<int32_t>(coreDataLength);
    }
    for (int32_t index = tid; index < headCount; index += nthreads) {
        WindowAccumOneInt64<ACCUM_TYPE>(yLocalAddr, xCore[index], minValue, maxValue, minMaxLength, bins, useUintDiv,
                                        divMagic, divShift, winLoVal, winHiVal, winLoBin, winHiBin);
    }
    const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 2);
    __gm__ longlong2* xInt64x2 = reinterpret_cast<__gm__ longlong2*>(xCore + headCount);
    for (int32_t v = tid; v < vecCount; v += nthreads) {
        longlong2 vecVal = xInt64x2[v];
        WindowAccumOneInt64<ACCUM_TYPE>(yLocalAddr, vecVal.x, minValue, maxValue, minMaxLength, bins, useUintDiv,
                                        divMagic, divShift, winLoVal, winHiVal, winLoBin, winHiBin);
        WindowAccumOneInt64<ACCUM_TYPE>(yLocalAddr, vecVal.y, minValue, maxValue, minMaxLength, bins, useUintDiv,
                                        divMagic, divShift, winLoVal, winHiVal, winLoBin, winHiBin);
    }
    const int32_t tailStart = headCount + vecCount * 2;
    for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
        WindowAccumOneInt64<ACCUM_TYPE>(yLocalAddr, xCore[index], minValue, maxValue, minMaxLength, bins, useUintDiv,
                                        divMagic, divShift, winLoVal, winHiVal, winLoBin, winHiBin);
    }
}

__simt_callee__ __aicore__ inline void PrivUbAccumOneInt64(__ubuf__ int32_t* privHist, const int32_t rowStride,
                                                           const int32_t tid, const int64_t rawValue,
                                                           const int64_t minValue, const int64_t maxValue,
                                                           const int64_t minMaxLength, const int64_t bins,
                                                           const bool useUintDiv, const uint64_t divMagic,
                                                           const uint64_t divShift)
{
    int32_t indexBin = 0;
    if (HistogramV2Common::ComputeBinIndexInt64(rawValue, minValue, maxValue, minMaxLength, bins, useUintDiv, divMagic,
                                                divShift, indexBin)) {
        __ubuf__ int32_t* cell = privHist + indexBin * rowStride + tid;
        *cell = *cell + 1;
    }
}

template <typename ACCUM_TYPE>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SimtAccumulatePrivUbFullInt64Vf(
    __gm__ int64_t* xGmAddr, __gm__ ACCUM_TYPE* yGmAddr, __ubuf__ int32_t* privHist, const int64_t xIndexBase,
    const int64_t coreDataLength, const int64_t minValue, const int64_t maxValue, const int64_t minMaxLength,
    const int32_t bins, const bool useUintDiv, const uint64_t divMagic, const uint64_t divShift)
{
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t nthreads = static_cast<int32_t>(blockDim.x);
    const int32_t lane = tid & 31;
    const int32_t warpId = tid >> 5;
    const int32_t numWarps = nthreads >> 5;
    const int32_t rowStride = nthreads;
    const int32_t ubCells = static_cast<int32_t>(bins * rowStride);
    for (int32_t i = tid; i < ubCells; i += nthreads) {
        privHist[i] = 0;
    }
    asc_syncthreads();

    __gm__ int64_t* xCore = xGmAddr + xIndexBase;
    const uint64_t addr = reinterpret_cast<uint64_t>(xCore);
    int32_t headCount = static_cast<int32_t>((16 - (addr & 15)) & 15) / 8;
    if (headCount > coreDataLength) {
        headCount = static_cast<int32_t>(coreDataLength);
    }
    for (int32_t index = tid; index < headCount; index += nthreads) {
        PrivUbAccumOneInt64(privHist, rowStride, tid, xCore[index], minValue, maxValue, minMaxLength, bins, useUintDiv,
                            divMagic, divShift);
    }
    const int32_t vecCount = static_cast<int32_t>((coreDataLength - headCount) / 2);
    __gm__ longlong2* xInt64x2 = reinterpret_cast<__gm__ longlong2*>(xCore + headCount);
    for (int32_t v = tid; v < vecCount; v += nthreads) {
        longlong2 vecVal = xInt64x2[v];
        PrivUbAccumOneInt64(privHist, rowStride, tid, vecVal.x, minValue, maxValue, minMaxLength, bins, useUintDiv,
                            divMagic, divShift);
        PrivUbAccumOneInt64(privHist, rowStride, tid, vecVal.y, minValue, maxValue, minMaxLength, bins, useUintDiv,
                            divMagic, divShift);
    }
    const int32_t tailStart = headCount + vecCount * 2;
    for (int32_t index = tailStart + tid; index < coreDataLength; index += nthreads) {
        PrivUbAccumOneInt64(privHist, rowStride, tid, xCore[index], minValue, maxValue, minMaxLength, bins, useUintDiv,
                            divMagic, divShift);
    }
    asc_syncthreads();

    for (int32_t b = warpId; b < bins; b += numWarps) {
        __ubuf__ int32_t* row = privHist + b * rowStride;
        int32_t sum = 0;
        for (int32_t t = lane; t < nthreads; t += 32) {
            sum += row[t];
        }
        sum = asc_reduce_add(sum);
        if (lane == 0 && sum != 0) {
            asc_atomic_add(yGmAddr + b, static_cast<ACCUM_TYPE>(sum));
        }
    }
}

// Deterministic Phase 3: cast a GM slice in place from int32 to float.
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void GmCastIntToFp32Vf(__gm__ int32_t* yGmIntAddr,
                                                                              __gm__ float* yGmFloatAddr,
                                                                              const int64_t indexBase,
                                                                              const int64_t dataLength)
{
    for (int32_t index = static_cast<int32_t>(threadIdx.x); index < dataLength;
         index += static_cast<int32_t>(blockDim.x)) {
        int64_t yIndex = indexBase + index;
        int32_t yValue = yGmIntAddr[yIndex];
        yGmFloatAddr[yIndex] = static_cast<float>(yValue);
    }
}

template <typename X_TYPE, typename COMPUTE_TYPE, typename OUT_TYPE, uint64_t SCH_ID>
class HistogramV2Simt : public HistogramV2SimtBase<X_TYPE, COMPUTE_TYPE, OUT_TYPE> {
public:
    static constexpr uint64_t kMode = (SCH_ID >= TPL_SCH_ID_INT32_FAST) ? (SCH_ID - TPL_SCH_ID_INT32_FAST) :
                                                                          (SCH_ID % 3);
    // Deterministic scheme only applies to fp32 output; int32 output is already
    // deterministic (integer atomic add) and the host never emits det schIds for it.
    static constexpr bool kDetFp32Out = (SCH_ID >= TPL_SCH_ID_UB_FULL_DET && SCH_ID < TPL_SCH_ID_INT32_FAST) &&
                                        IsSameType<OUT_TYPE, float>::value;
    static constexpr bool kInt32Fast = (SCH_ID >= TPL_SCH_ID_INT32_FAST) && IsSameType<X_TYPE, int32_t>::value;
    static constexpr bool kInt64Fast = (SCH_ID >= TPL_SCH_ID_INT32_FAST) && IsSameType<X_TYPE, int64_t>::value;
    using ACCUM_TYPE = typename ConditionalType<kDetFp32Out, int32_t, OUT_TYPE>::Type;

    __aicore__ inline HistogramV2Simt(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR min, GM_ADDR max, GM_ADDR y,
                                const HistogramV2SimtTilingData* __restrict tilingData, TPipe* tPipe)
    {
        this->BaseInit(x, min, max, y, tilingData, tPipe);
        if constexpr (kMode != TPL_SCH_ID_GM_ATOMIC) {
            int64_t ubElems = (kMode == TPL_SCH_ID_UB_FULL) ? this->bins_ : this->ubNumCanUse_;
            if (UsePrivUbFull()) {
                ubElems = this->bins_ * THREAD_NUM;
            }
            this->pipe_->InitBuffer(this->yQue_, 1, ubElems * sizeof(ACCUM_TYPE));
        }
    }

    __aicore__ inline void Process()
    {
        if (this->blockIdx_ >= GetBlockNum()) {
            return;
        }
        this->ProcessMinMaxValue(kInt32Fast || kInt64Fast);
        if constexpr (kDetFp32Out) {
            ProcessDetFp32Out();
        } else {
            ProcessNonDet();
        }
    }

private:
    // Small-bin UB_FULL per-thread private UB histogram eligibility. Uniform across
    // all cores (uses formerLength_, not tail-dependent CoreDataLength()) and fits
    // strictly inside the existing UB budget without changing SIMT_DCACHE_SIZE.
    __aicore__ inline bool UsePrivUbFull() const
    {
        if constexpr (kMode != TPL_SCH_ID_UB_FULL || THREAD_NUM != 512) {
            return false;
        } else {
            constexpr int64_t kPrivMaxBins = 96;
            constexpr int64_t kPrivMinFormerLength = 32768;
            return this->bins_ > 0 && this->bins_ <= kPrivMaxBins && this->bins_ * THREAD_NUM <= this->ubNumCanUse_ &&
                   this->formerLength_ >= kPrivMinFormerLength;
        }
    }

    // ---------------- non-deterministic paths (single SyncAll) ----------------
    __aicore__ inline void ProcessNonDet()
    {
        if constexpr (kMode == TPL_SCH_ID_UB_FULL) {
            // One Duplicate serves both as the clear source and as the accumulation
            // buffer zero-init (legacy full-load behaviour).
            yLocal_ = this->yQue_.template AllocTensor<ACCUM_TYPE>();
            Duplicate(yLocal_, static_cast<ACCUM_TYPE>(0), this->bins_);
            ClearYViaUb();
            this->SyncAllIfNotUt();
            AccumulateFullLoad();
            this->yQue_.template FreeTensor<ACCUM_TYPE>(yLocal_);
        } else {
            ClearYViaSimt();
            this->SyncAllIfNotUt();
            if constexpr (kMode == TPL_SCH_ID_UB_WINDOW) {
                AccumulateWindow();
            } else {
                AccumulateGmAtomic();
            }
        }
    }

    // ---------------- deterministic fp32-out paths (three phases) ----------------
    __aicore__ inline void ProcessDetFp32Out()
    {
        // Phase 1: zero the output GM (int32 view)
        if constexpr (kMode == TPL_SCH_ID_GM_ATOMIC) {
            ClearYViaSimt();
        } else {
            ClearYViaUb();
        }
        this->SyncAllIfNotUt();
        // Phase 2: int32 accumulate
        if constexpr (kMode == TPL_SCH_ID_UB_FULL) {
            AccumulateFullLoad();
        } else if constexpr (kMode == TPL_SCH_ID_UB_WINDOW) {
            AccumulateWindow();
        } else {
            AccumulateGmAtomic();
        }
        this->SyncAllIfNotUt();
        // Phase 3: in-place GM int32 -> fp32 cast
        CastGmIntToFp32();
    }

    // Clear via UB: Duplicate + DataCopyPad of this core's slice. FULL mode: yLocal_
    // is the accumulation buffer already zeroed over bins (non-det) or a scratch
    // buffer (det); det mode duplicates only the clear slice, matching the legacy
    // det variants.
    __aicore__ inline void ClearYViaUb()
    {
        if (this->blockIdx_ >= this->clearYCoreNum_) {
            return;
        }
        if constexpr (kDetFp32Out) {
            LocalTensor<ACCUM_TYPE> yLocal = this->yQue_.template AllocTensor<ACCUM_TYPE>();
            Duplicate(yLocal, static_cast<ACCUM_TYPE>(0), this->ClearYDataLength());
            this->yQue_.EnQue(yLocal);
            yLocal = this->yQue_.template DeQue<ACCUM_TYPE>();
            DataCopyExtParams dataCopyExtParams{static_cast<uint16_t>(1),
                                                static_cast<uint32_t>(this->ClearYDataLength() * sizeof(ACCUM_TYPE)), 0,
                                                0, 0};
            DataCopyPad(this->yGmInt_[this->ClearYIndexBase()], yLocal, dataCopyExtParams);
            this->yQue_.template FreeTensor<ACCUM_TYPE>(yLocal);
        } else {
            this->yQue_.EnQue(yLocal_);
            yLocal_ = this->yQue_.template DeQue<ACCUM_TYPE>();
            DataCopyExtParams dataCopyExtParams{static_cast<uint16_t>(1),
                                                static_cast<uint32_t>(this->ClearYDataLength() * sizeof(ACCUM_TYPE)), 0,
                                                0, 0};
            DataCopyPad(this->yGm_[this->ClearYIndexBase()], yLocal_, dataCopyExtParams);
        }
    }

    // Clear via SIMT threads writing GM directly (ACCUM_TYPE view of y).
    __aicore__ inline void ClearYViaSimt()
    {
        __gm__ ACCUM_TYPE* yGmAddr = (__gm__ ACCUM_TYPE*)this->yGm_.GetPhyAddr();
        asc_vf_call<SimtCleanVf<ACCUM_TYPE>>(dim3{THREAD_NUM, 1, 1}, yGmAddr, this->blockIdx_, this->clearYCoreNum_,
                                             this->ClearYIndexBase(), this->ClearYDataLength());
    }

    // UB_FULL accumulate: VF into the (already zeroed) UB histogram, then one
    // atomic DataCopyPad of the whole bins range to GM.
    __aicore__ inline void AccumulateFullLoad()
    {
        if (this->blockIdx_ >= this->needXCoreNum_) {
            return;
        }
        if (UsePrivUbFull()) {
            AccumulatePrivUbFull();
            return;
        }
        if constexpr (kDetFp32Out) {
            // Det Phase 2 uses a freshly allocated, fully zeroed UB buffer (the
            // Phase 1 scratch tensor was freed).
            yLocal_ = this->yQue_.template AllocTensor<ACCUM_TYPE>();
            Duplicate(yLocal_, static_cast<ACCUM_TYPE>(0), this->bins_);
            this->yQue_.EnQue(yLocal_);
            yLocal_ = this->yQue_.template DeQue<ACCUM_TYPE>();
        }
        __gm__ X_TYPE* xGmAddr = (__gm__ X_TYPE*)this->xGm_.GetPhyAddr();
        __ubuf__ ACCUM_TYPE* yLocalAddr = (__ubuf__ ACCUM_TYPE*)yLocal_.GetPhyAddr();
        if constexpr (kInt32Fast) {
            asc_vf_call<SimtAccumulateInt32Vf<ACCUM_TYPE, TPL_SCH_ID_UB_FULL>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, nullptr, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, this->divMagic_, this->divShift_, 0,
                0);
        } else if constexpr (kInt64Fast) {
            asc_vf_call<SimtAccumulateInt64Vf<ACCUM_TYPE, TPL_SCH_ID_UB_FULL>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, nullptr, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, this->useUintDiv_, this->divMagic_,
                this->divShift_, 0, 0);
        } else {
            asc_vf_call<SimtAccumulateVf<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE, TPL_SCH_ID_UB_FULL>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, nullptr, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, 0, 0);
        }
        WaitSimdCompute();
        WritebackUbToGm(0, this->bins_);
        if constexpr (kDetFp32Out) {
            this->yQue_.template FreeTensor<ACCUM_TYPE>(yLocal_);
        }
    }

    // Per-thread private UB histogram accumulate for small bins; VF zeroes its own
    // scratch and atomically adds per-bin integer totals to GM y (int32 view on det).
    __aicore__ inline void AccumulatePrivUbFull()
    {
        if constexpr (kDetFp32Out) {
            yLocal_ = this->yQue_.template AllocTensor<ACCUM_TYPE>();
        }
        __gm__ X_TYPE* xGmAddr = (__gm__ X_TYPE*)this->xGm_.GetPhyAddr();
        __ubuf__ int32_t* privHist = (__ubuf__ int32_t*)yLocal_.GetPhyAddr();
        __gm__ ACCUM_TYPE* yGmAddr = (__gm__ ACCUM_TYPE*)this->yGm_.GetPhyAddr();
        if constexpr (kInt32Fast) {
            asc_vf_call<SimtAccumulatePrivUbFullInt32Vf<ACCUM_TYPE>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, yGmAddr, privHist, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, static_cast<int32_t>(this->bins_),
                this->divMagic_, this->divShift_);
        } else if constexpr (kInt64Fast) {
            asc_vf_call<SimtAccumulatePrivUbFullInt64Vf<ACCUM_TYPE>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, yGmAddr, privHist, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, static_cast<int32_t>(this->bins_),
                this->useUintDiv_, this->divMagic_, this->divShift_);
        } else {
            asc_vf_call<SimtAccumulatePrivUbFullVf<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, yGmAddr, privHist, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, static_cast<int32_t>(this->bins_));
        }
        WaitSimdCompute();
        if constexpr (kDetFp32Out) {
            this->yQue_.template FreeTensor<ACCUM_TYPE>(yLocal_);
        }
    }

    // UB_WINDOW accumulate: loop over bin windows, per-window UB histogram +
    // atomic writeback of the window slice.
    __aicore__ inline void AccumulateWindow()
    {
        if (this->blockIdx_ >= this->needXCoreNum_) {
            return;
        }
        __gm__ X_TYPE* xGmAddr = (__gm__ X_TYPE*)this->xGm_.GetPhyAddr();
        // Balanced window width so windows split bins evenly (winStep <= ubNumCanUse_).
        const int64_t winStep = (this->bins_ + this->ubLoopNum_ - 1) / this->ubLoopNum_;
        for (int64_t ubLoop = 0; ubLoop < this->ubLoopNum_; ubLoop++) {
            const int64_t winBase = ubLoop * winStep;
            int64_t yLocalNum = (this->bins_ - winBase < winStep) ? (this->bins_ - winBase) : winStep;
            const int64_t winEnd = winBase + yLocalNum;
            yLocal_ = this->yQue_.template AllocTensor<ACCUM_TYPE>();
            Duplicate(yLocal_, static_cast<ACCUM_TYPE>(0), yLocalNum);
            this->yQue_.EnQue(yLocal_);
            yLocal_ = this->yQue_.template DeQue<ACCUM_TYPE>();
            __ubuf__ ACCUM_TYPE* yLocalAddr = (__ubuf__ ACCUM_TYPE*)yLocal_.GetPhyAddr();

            // <=2 windows keep the original scalar loop: with a single window the value
            // prefilter would be an identity filter, and with 1-2 windows the float4
            // regrouping aligns same-phase lanes onto the same bin, which loses more on
            // UB atomic patterns (uniform/narrow ~+4%) than the prefilter gains; the
            // scalar+prefilter variant was also measured and regresses x4 (~+2.4%).
            if (this->ubLoopNum_ <= 2) {
                if constexpr (kInt32Fast) {
                    asc_vf_call<SimtAccumulateInt32Vf<ACCUM_TYPE, TPL_SCH_ID_UB_WINDOW>>(
                        dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, nullptr, this->XIndexBase(),
                        this->CoreDataLength(), this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_,
                        this->divMagic_, this->divShift_, ubLoop, winStep);
                } else if constexpr (kInt64Fast) {
                    asc_vf_call<SimtAccumulateInt64Vf<ACCUM_TYPE, TPL_SCH_ID_UB_WINDOW>>(
                        dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, nullptr, this->XIndexBase(),
                        this->CoreDataLength(), this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_,
                        this->useUintDiv_, this->divMagic_, this->divShift_, ubLoop, winStep);
                } else {
                    asc_vf_call<SimtAccumulateVf<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE, TPL_SCH_ID_UB_WINDOW>>(
                        dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, nullptr, this->XIndexBase(),
                        this->CoreDataLength(), this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_,
                        ubLoop, winStep);
                }
                WaitSimdCompute();
                WritebackUbToGm(winBase, yLocalNum);
                this->yQue_.template FreeTensor<ACCUM_TYPE>(yLocal_);
                continue;
            }

            // Conservative value prefilter bounds (computed in MainScalar once per window).
            // All arithmetic stays clamped inside [minValue, maxValue] so nothing can overflow;
            // pathological subnormal scales fall back to [minValue, maxValue] (an identity
            // filter given ComputeBinIndex's own range check).
            const COMPUTE_TYPE span = this->minMaxLength_;
            COMPUTE_TYPE winLoVal = this->minValue_;
            COMPUTE_TYPE winHiVal = this->maxValue_;
            if constexpr (IsSameType<COMPUTE_TYPE, float>::value) {
                const COMPUTE_TYPE perBin = span / static_cast<COMPUTE_TYPE>(this->bins_);
                if (perBin >= 1e-30f && span > 0) {
                    const COMPUTE_TYPE magMin = (this->minValue_ < 0) ? -this->minValue_ : this->minValue_;
                    const COMPUTE_TYPE magMax = (this->maxValue_ < 0) ? -this->maxValue_ : this->maxValue_;
                    const COMPUTE_TYPE mag = (magMin > magMax) ? magMin : magMax;
                    COMPUTE_TYPE slack = perBin * static_cast<COMPUTE_TYPE>(64) +
                                         span * static_cast<COMPUTE_TYPE>(1e-5f) +
                                         mag * static_cast<COMPUTE_TYPE>(1e-4f);
                    if (!(slack >= 0) || slack > span) {
                        slack = span;
                    }
                    COMPUTE_TYPE offLo = static_cast<COMPUTE_TYPE>(winBase) * perBin;
                    COMPUTE_TYPE offHi = static_cast<COMPUTE_TYPE>(winEnd) * perBin;
                    if (!(offLo >= 0)) {
                        offLo = 0;
                    } else if (offLo > span) {
                        offLo = span;
                    }
                    if (!(offHi >= 0)) {
                        offHi = 0;
                    } else if (offHi > span) {
                        offHi = span;
                    }
                    const COMPUTE_TYPE subOffLo = (offLo <= slack) ? static_cast<COMPUTE_TYPE>(0) : (offLo - slack);
                    const COMPUTE_TYPE subOffHi = (slack >= (span - offHi)) ? span : (offHi + slack);
                    winLoVal = this->minValue_ + subOffLo;
                    winHiVal = this->minValue_ + subOffHi;
                    if (!(winLoVal >= this->minValue_)) {
                        winLoVal = this->minValue_;
                    }
                    if (!(winHiVal <= this->maxValue_)) {
                        winHiVal = this->maxValue_;
                    }
                    if (winEnd == this->bins_) {
                        // Last window: minValue_+span can round BELOW maxValue_ in fp32,
                        // which would wrongly prefilter the top-ULP band of samples.
                        // Take maxValue_ directly (no margin needed at the outer edge).
                        winHiVal = this->maxValue_;
                    }
                    if (winBase == 0) {
                        winLoVal = this->minValue_;
                    }
                }
            } else {
                // Exact integer floor(k*span/bins) = k*spanQ + (k*spanR)/bins for 0 <= k <= bins.
                // k < bins and spanR < bins give k*spanR < bins^2 < 2^62 (bins <= INT32_MAX): no overflow.
                const int64_t spanI = static_cast<int64_t>(span);
                const int64_t binsI = this->bins_;
                if (spanI > 0 && binsI > 0) {
                    const int64_t spanQ = spanI / binsI;
                    const int64_t spanR = spanI % binsI;
                    const int64_t kLo = (winBase < 0) ? 0 : ((winBase > binsI) ? binsI : winBase);
                    const int64_t kHi = (winEnd < 0) ? 0 : ((winEnd > binsI) ? binsI : winEnd);
                    const int64_t baseLo = (kLo >= binsI) ? spanI : (kLo * spanQ + (kLo * spanR) / binsI);
                    const int64_t baseHi = (kHi >= binsI) ? spanI : (kHi * spanQ + (kHi * spanR) / binsI);
                    int64_t margin = (spanQ > spanI / 2) ? (spanI / 2) : spanQ;
                    margin = margin + spanI / 65536;
                    if (margin > spanI) {
                        margin = spanI;
                    } else if (spanI - margin > 64) {
                        margin += 64;
                    } else {
                        margin = spanI;
                    }
                    const int64_t subOffLo = (baseLo <= margin) ? 0 : (baseLo - margin);
                    const int64_t subOffHi = (margin >= (spanI - baseHi)) ? spanI : (baseHi + margin);
                    winLoVal = this->minValue_ + static_cast<COMPUTE_TYPE>(subOffLo);
                    winHiVal = this->minValue_ + static_cast<COMPUTE_TYPE>(subOffHi);
                }
            }

            if constexpr (kInt32Fast) {
                asc_vf_call<SimtAccumulateWindowInt32Vf<ACCUM_TYPE>>(
                    dim3{FAST_WINDOW_THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, this->XIndexBase(), this->CoreDataLength(),
                    this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, this->divMagic_,
                    this->divShift_, winBase, winEnd, winLoVal, winHiVal);
            } else if constexpr (kInt64Fast) {
                asc_vf_call<SimtAccumulateWindowInt64Vf<ACCUM_TYPE>>(
                    dim3{FAST_WINDOW_THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, this->XIndexBase(), this->CoreDataLength(),
                    this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, this->useUintDiv_,
                    this->divMagic_, this->divShift_, winBase, winEnd, winLoVal, winHiVal);
            } else {
                asc_vf_call<SimtAccumulateWindowVf<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE>>(
                    dim3{THREAD_NUM, 1, 1}, xGmAddr, yLocalAddr, this->XIndexBase(), this->CoreDataLength(),
                    this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, winBase, winEnd, winLoVal,
                    winHiVal);
            }
            WaitSimdCompute();
            WritebackUbToGm(winBase, yLocalNum);
            this->yQue_.template FreeTensor<ACCUM_TYPE>(yLocal_);
        }
    }

    // GM_ATOMIC accumulate: direct GM atomic add, no UB usage.
    __aicore__ inline void AccumulateGmAtomic()
    {
        if (this->blockIdx_ >= this->needXCoreNum_) {
            return;
        }
        __gm__ X_TYPE* xGmAddr = (__gm__ X_TYPE*)this->xGm_.GetPhyAddr();
        __gm__ ACCUM_TYPE* yGmAddr = (__gm__ ACCUM_TYPE*)this->yGm_.GetPhyAddr();
        if constexpr (kInt32Fast) {
            asc_vf_call<SimtAccumulateInt32Vf<ACCUM_TYPE, TPL_SCH_ID_GM_ATOMIC>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, nullptr, yGmAddr, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, this->divMagic_, this->divShift_, 0,
                0);
        } else if constexpr (kInt64Fast) {
            asc_vf_call<SimtAccumulateInt64Vf<ACCUM_TYPE, TPL_SCH_ID_GM_ATOMIC>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, nullptr, yGmAddr, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, this->useUintDiv_, this->divMagic_,
                this->divShift_, 0, 0);
        } else {
            asc_vf_call<SimtAccumulateVf<X_TYPE, COMPUTE_TYPE, ACCUM_TYPE, TPL_SCH_ID_GM_ATOMIC>>(
                dim3{THREAD_NUM, 1, 1}, xGmAddr, nullptr, yGmAddr, this->XIndexBase(), this->CoreDataLength(),
                this->minValue_, this->maxValue_, this->minMaxLength_, this->bins_, 0, 0);
        }
    }

    // Atomic writeback of a UB histogram slice to GM: int32 view on the
    // deterministic path, OUT_TYPE view otherwise.
    __aicore__ inline void WritebackUbToGm(int64_t gmOffset, int64_t numElems)
    {
        DataCopyExtParams dataCopyExtParamsAdd{static_cast<uint16_t>(1),
                                               static_cast<uint32_t>(numElems * sizeof(ACCUM_TYPE)), 0, 0, 0};
        if constexpr (kDetFp32Out) {
            SetAtomicAdd<int32_t>();
            DataCopyPad(this->yGmInt_[gmOffset], yLocal_, dataCopyExtParamsAdd);
        } else {
            SetAtomicAdd<OUT_TYPE>();
            DataCopyPad(this->yGm_[gmOffset], yLocal_, dataCopyExtParamsAdd);
        }
        SetAtomicNone();
    }

    // Deterministic Phase 3: clearY cores cast their GM slice int32 -> fp32.
    __aicore__ inline void CastGmIntToFp32()
    {
        if (this->blockIdx_ >= this->clearYCoreNum_) {
            return;
        }
        __gm__ int32_t* yGmIntAddr = (__gm__ int32_t*)this->yGmInt_.GetPhyAddr();
        __gm__ float* yGmFloatAddr = (__gm__ float*)this->yGmFloat_.GetPhyAddr();
        asc_vf_call<GmCastIntToFp32Vf>(dim3{THREAD_NUM, 1, 1}, yGmIntAddr, yGmFloatAddr, this->ClearYIndexBase(),
                                       this->ClearYDataLength());
    }

    __aicore__ inline void WaitSimdCompute()
    {
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
    }

private:
    // Accumulation buffer for the UB modes. Non-det FULL keeps it alive across
    // clear and accumulate; other paths alloc/free locally per use.
    LocalTensor<ACCUM_TYPE> yLocal_;
};

} // namespace HistogramV2SIMT

#endif // HISTOGRAM_V2_SIMT_H
