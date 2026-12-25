/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file one_hot_direct.h
 * \brief Direct SIMT one-hot kernel for small outputs (key 1002).
 */

#ifndef ONE_HOT_DIRECT_IMPL_H
#define ONE_HOT_DIRECT_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"

using namespace AscendC;

#ifndef ONE_HOT_DIRECT_THREAD_NUM
#define ONE_HOT_DIRECT_THREAD_NUM (1024)
#endif

namespace OneHot {

constexpr uint64_t THREAD_ALIGN = 32;
constexpr uint64_t THREAD_ALIGN_MASK = THREAD_ALIGN - 1;
constexpr uint64_t INT64_BYTES = 8;
constexpr uint64_t PAIR_MAX_OUTPUT_BYTES = 4;
constexpr uint32_t PAIR_STRIDE = 2;
constexpr uint32_t PACK_SHIFT_BITS = 32;

enum DirectLayout { DL_SINGLE, DL_LAST, DL_FIRST, DL_GENERAL };

__aicore__ inline uint32_t DirectThreads(uint64_t count)
{
    constexpr uint32_t limit = ONE_HOT_DIRECT_THREAD_NUM;
    if (count >= limit) {
        return limit;
    }
    return static_cast<uint32_t>((count + THREAD_ALIGN_MASK) & ~THREAD_ALIGN_MASK);
}

// Magic-number division parameters:
// depthMagic/depthShift compute flatIndex / depth, suffixMagic/suffixShift compute
// flatIndex / suffix using (__umulhi(q, magic) + q) >> shift.
template <DirectLayout layout>
__simt_callee__ inline void DirectCoordinates(uint32_t flatIndex, uint32_t depth, uint32_t suffix, uint32_t depthMagic,
                                              uint32_t depthShift, uint32_t suffixMagic, uint32_t suffixShift,
                                              uint32_t& labelIndex, uint32_t& depthIndex)
{
    labelIndex = flatIndex;
    depthIndex = 0;
    if constexpr (layout == DL_LAST) {
        labelIndex = (__umulhi(flatIndex, depthMagic) + flatIndex) >> depthShift;
        depthIndex = flatIndex - labelIndex * depth;
    } else if constexpr (layout == DL_FIRST || layout == DL_GENERAL) {
        uint32_t prefixDepthIndex = (__umulhi(flatIndex, suffixMagic) + flatIndex) >> suffixShift;
        uint32_t suffixIndex = flatIndex - prefixDepthIndex * suffix;
        uint32_t prefixIndex = layout == DL_FIRST ?
                                   0u :
                                   (__umulhi(prefixDepthIndex, depthMagic) + prefixDepthIndex) >> depthShift;
        labelIndex = prefixIndex * suffix + suffixIndex;
        depthIndex = prefixDepthIndex - prefixIndex * depth;
    }
}

template <typename X>
__simt_callee__ inline bool DirectMatches(X label, uint32_t depthIndex)
{
    return sizeof(X) == INT64_BYTES ? static_cast<int64_t>(label) == static_cast<int64_t>(depthIndex) :
                                      static_cast<uint32_t>(label) == depthIndex;
}

template <DirectLayout layout, typename X, typename Y>
__simt_vf__ __aicore__ LAUNCH_BOUND(ONE_HOT_DIRECT_THREAD_NUM) inline void SimtDirectWrite(
    __gm__ const X* x, __gm__ const Y* on, __gm__ const Y* off, __gm__ Y* y, uint32_t lo, uint32_t hi, uint32_t depth,
    uint32_t suffix, uint32_t depthMagic, uint32_t depthShift, uint32_t suffixMagic, uint32_t suffixShift)
{
    Y yes = on[0];
    Y no = off[0];
    uint32_t flatIndex = lo + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(blockDim.x);
    uint32_t labelIndex = 0;
    uint32_t depthIndex = 0;
    if (flatIndex < hi) {
        DirectCoordinates<layout>(flatIndex, depth, suffix, depthMagic, depthShift, suffixMagic, suffixShift,
                                  labelIndex, depthIndex);
        y[flatIndex] = DirectMatches(x[labelIndex], depthIndex) ? yes : no;
        flatIndex += stride;
    }
    while (flatIndex < hi) {
        DirectCoordinates<layout>(flatIndex, depth, suffix, depthMagic, depthShift, suffixMagic, suffixShift,
                                  labelIndex, depthIndex);
        y[flatIndex] = DirectMatches(x[labelIndex], depthIndex) ? yes : no;
        flatIndex += stride;
    }
}

// Pair mode: one task writes (2u, 2u+1) sharing the same x load.
template <typename X, typename Y>
__simt_vf__ __aicore__ LAUNCH_BOUND(ONE_HOT_DIRECT_THREAD_NUM) inline void SimtDirectWritePair(
    __gm__ const X* x, __gm__ const Y* on, __gm__ const Y* off, __gm__ Y* y, uint32_t taskLo, uint32_t taskHi,
    uint32_t depth, uint32_t depthMagic, uint32_t depthShift)
{
    Y yes = on[0];
    Y no = off[0];
    uint32_t task = taskLo + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(blockDim.x);
    for (; task < taskHi; task += stride) {
        uint32_t flatIndex = PAIR_STRIDE * task;
        uint32_t labelIndex = (__umulhi(flatIndex, depthMagic) + flatIndex) >> depthShift;
        uint32_t depthIndex = flatIndex - labelIndex * depth;
        X label = x[labelIndex];
        Y first = DirectMatches(label, depthIndex) ? yes : no;
        Y second = DirectMatches(label, depthIndex + 1) ? yes : no;
        if constexpr (sizeof(Y) <= PAIR_MAX_OUTPUT_BYTES) {
            using Pair = Y __attribute__((ext_vector_type(PAIR_STRIDE), may_alias));
            if ((reinterpret_cast<uint64_t>(y) & (PAIR_STRIDE * sizeof(Y) - 1)) == 0) {
                reinterpret_cast<__gm__ Pair*>(y)[task] = Pair{first, second};
                continue;
            }
        }
        y[flatIndex] = first;
        y[flatIndex + 1] = second;
    }
}

template <typename T1, typename T2, typename T3>
class OneHotDirect {
public:
    __aicore__ inline OneHotDirect(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                const OneHotTilingData* tilingData);
    __aicore__ inline void Process();

private:
    int32_t blockIdx_;
    uint32_t total_;
    uint32_t span_;
    uint32_t depth_;
    uint32_t suffix_;
    uint32_t prefix_;
    uint32_t depthMagic_;
    uint32_t depthShift_;
    uint32_t suffixMagic_;
    uint32_t suffixShift_;
    int32_t pair_;
    GM_ADDR xAddr_;
    GM_ADDR onAddr_;
    GM_ADDR offAddr_;
    GM_ADDR yAddr_;
};

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotDirect<T1, T2, T3>::Init(GM_ADDR x, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                                      const OneHotTilingData* tilingData)
{
    blockIdx_ = GetBlockIdx();
    xAddr_ = x;
    onAddr_ = on_value;
    offAddr_ = off_value;
    yAddr_ = y;
    total_ = static_cast<uint32_t>(tilingData->dirTotal);
    span_ = static_cast<uint32_t>(tilingData->dirSpan);
    depth_ = static_cast<uint32_t>(tilingData->runtimeDepth);
    suffix_ = static_cast<uint32_t>(tilingData->suffixDim);
    prefix_ = static_cast<uint32_t>(tilingData->prefixDim);
    uint64_t depthMagicPacked = static_cast<uint64_t>(tilingData->dirDepthMagic);
    uint64_t suffixMagicPacked = static_cast<uint64_t>(tilingData->dirSuffixMagic);
    depthMagic_ = static_cast<uint32_t>(depthMagicPacked);
    depthShift_ = static_cast<uint32_t>(depthMagicPacked >> PACK_SHIFT_BITS);
    suffixMagic_ = static_cast<uint32_t>(suffixMagicPacked);
    suffixShift_ = static_cast<uint32_t>(suffixMagicPacked >> PACK_SHIFT_BITS);
    pair_ = static_cast<int32_t>(tilingData->dirPair);
}

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotDirect<T1, T2, T3>::Process()
{
    uint32_t lo = static_cast<uint32_t>(blockIdx_) * span_;
    uint32_t hi = lo + span_;
    if (hi > total_) {
        hi = total_;
    }
    uint64_t count = total_ < span_ ? total_ : span_;
    auto threads = cce::dim3{DirectThreads(count)};
    __gm__ T1* xp = (__gm__ T1*)xAddr_;
    __gm__ T3* onp = (__gm__ T3*)onAddr_;
    __gm__ T3* offp = (__gm__ T3*)offAddr_;
    __gm__ T3* yp = (__gm__ T3*)yAddr_;
    if (pair_ != 0) {
        asc_vf_call<SimtDirectWritePair<T1, T3>>(threads, xp, onp, offp, yp, lo, hi, depth_, depthMagic_, depthShift_);
        return;
    }
#define ONE_HOT_DIRECT_CALL(mode)                                                                                \
    asc_vf_call<SimtDirectWrite<mode, T1, T3>>(threads, xp, onp, offp, yp, lo, hi, depth_, suffix_, depthMagic_, \
                                               depthShift_, suffixMagic_, suffixShift_)
    if (depth_ == 1) {
        ONE_HOT_DIRECT_CALL(DL_SINGLE);
    } else if (suffix_ == 1) {
        ONE_HOT_DIRECT_CALL(DL_LAST);
    } else if (prefix_ == 1) {
        ONE_HOT_DIRECT_CALL(DL_FIRST);
    } else {
        ONE_HOT_DIRECT_CALL(DL_GENERAL);
    }
#undef ONE_HOT_DIRECT_CALL
}
} // namespace OneHot
#endif
