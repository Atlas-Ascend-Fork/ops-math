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

enum DirectLayout { DL_SINGLE, DL_LAST, DL_FIRST, DL_GENERAL };

__aicore__ inline uint32_t DirectThreads(uint64_t count)
{
    constexpr uint32_t limit = ONE_HOT_DIRECT_THREAD_NUM;
    if (count >= limit) {
        return limit;
    }
    return static_cast<uint32_t>((count + 31ULL) & ~31ULL);
}

template <DirectLayout layout>
__simt_callee__ inline void DirectCoordinates(uint32_t q, uint32_t d, uint32_t s, uint32_t md, uint32_t hd, uint32_t ms,
                                              uint32_t hs, uint32_t& index, uint32_t& k)
{
    index = q;
    k = 0;
    if constexpr (layout == DL_LAST) {
        index = (__umulhi(q, md) + q) >> hd;
        k = q - index * d;
    } else if constexpr (layout == DL_FIRST || layout == DL_GENERAL) {
        uint32_t t = (__umulhi(q, ms) + q) >> hs;
        uint32_t j = q - t * s;
        uint32_t p = layout == DL_FIRST ? 0u : (__umulhi(t, md) + t) >> hd;
        index = p * s + j;
        k = t - p * d;
    }
}

template <typename X>
__simt_callee__ inline bool DirectMatches(X label, uint32_t k)
{
    return sizeof(X) == 8 ? static_cast<int64_t>(label) == static_cast<int64_t>(k) : static_cast<uint32_t>(label) == k;
}

template <DirectLayout layout, typename X, typename Y>
__simt_vf__ __aicore__ LAUNCH_BOUND(ONE_HOT_DIRECT_THREAD_NUM) inline void SimtDirectWrite(
    __gm__ X* x, __gm__ Y* on, __gm__ Y* off, __gm__ Y* y, uint32_t lo, uint32_t hi, uint32_t d, uint32_t s,
    uint32_t md, uint32_t hd, uint32_t ms, uint32_t hs)
{
    Y yes = on[0];
    Y no = off[0];
    uint32_t q = lo + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(blockDim.x);
    uint32_t index = 0;
    uint32_t k = 0;
    if (q < hi) {
        DirectCoordinates<layout>(q, d, s, md, hd, ms, hs, index, k);
        y[q] = DirectMatches(x[index], k) ? yes : no;
        q += stride;
    }
    while (q < hi) {
        DirectCoordinates<layout>(q, d, s, md, hd, ms, hs, index, k);
        y[q] = DirectMatches(x[index], k) ? yes : no;
        q += stride;
    }
}

// Pair mode: one task writes (2u, 2u+1) sharing the same x load.
template <typename X, typename Y>
__simt_vf__ __aicore__ LAUNCH_BOUND(ONE_HOT_DIRECT_THREAD_NUM) inline void SimtDirectWritePair(
    __gm__ X* x, __gm__ Y* on, __gm__ Y* off, __gm__ Y* y, uint32_t uLo, uint32_t uHi, uint32_t d, uint32_t md,
    uint32_t hd)
{
    Y yes = on[0];
    Y no = off[0];
    uint32_t u = uLo + static_cast<uint32_t>(threadIdx.x);
    const uint32_t stride = static_cast<uint32_t>(blockDim.x);
    for (; u < uHi; u += stride) {
        uint32_t q = 2 * u;
        uint32_t index = (__umulhi(q, md) + q) >> hd;
        uint32_t k = q - index * d;
        X label = x[index];
        Y first = DirectMatches(label, k) ? yes : no;
        Y second = DirectMatches(label, k + 1) ? yes : no;
        if constexpr (sizeof(Y) <= 4) {
            using Pair = Y __attribute__((ext_vector_type(2), may_alias));
            if ((reinterpret_cast<uint64_t>(y) & (2 * sizeof(Y) - 1)) == 0) {
                reinterpret_cast<__gm__ Pair*>(y)[u] = Pair{first, second};
                continue;
            }
        }
        y[q] = first;
        y[q + 1] = second;
    }
}

template <typename T1, typename T2, typename T3>
class OneHotDirect {
public:
    __aicore__ inline OneHotDirect(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                const __gm__ OneHotTilingData* tilingData);
    __aicore__ inline void Process();

private:
    int32_t blockIdx_;
    uint32_t total_;
    uint32_t span_;
    uint32_t depth_;
    uint32_t suffix_;
    uint32_t prefix_;
    uint32_t md_;
    uint32_t hd_;
    uint32_t ms_;
    uint32_t hs_;
    int32_t pair_;
    GM_ADDR xAddr_;
    GM_ADDR onAddr_;
    GM_ADDR offAddr_;
    GM_ADDR yAddr_;
};

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotDirect<T1, T2, T3>::Init(GM_ADDR x, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                                      const __gm__ OneHotTilingData* tilingData)
{
    blockIdx_ = GetBlockIdx();
    xAddr_ = x;
    onAddr_ = on_value;
    offAddr_ = off_value;
    yAddr_ = y;
    total_ = static_cast<uint32_t>(tilingData->dirTotal);
    span_ = static_cast<uint32_t>(tilingData->dirSpan);
    depth_ = static_cast<uint32_t>(tilingData->dirDepth);
    suffix_ = static_cast<uint32_t>(tilingData->suffixDim);
    prefix_ = static_cast<uint32_t>(tilingData->prefixDim);
    uint64_t dm = static_cast<uint64_t>(tilingData->dirDepthMagic);
    uint64_t sm = static_cast<uint64_t>(tilingData->dirSuffixMagic);
    md_ = static_cast<uint32_t>(dm);
    hd_ = static_cast<uint32_t>(dm >> 32);
    ms_ = static_cast<uint32_t>(sm);
    hs_ = static_cast<uint32_t>(sm >> 32);
    pair_ = tilingData->dirPair;
}

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotDirect<T1, T2, T3>::Process()
{
    if (total_ == 0 || span_ == 0) {
        return;
    }
    uint32_t lo = static_cast<uint32_t>(blockIdx_) * span_;
    if (lo >= total_) {
        return;
    }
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
        asc_vf_call<SimtDirectWritePair<T1, T3>>(threads, xp, onp, offp, yp, lo, hi, depth_, md_, hd_);
        return;
    }
#define ONE_HOT_DIRECT_CALL(mode) \
    asc_vf_call<SimtDirectWrite<mode, T1, T3>>(threads, xp, onp, offp, yp, lo, hi, depth_, suffix_, md_, hd_, ms_, hs_)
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
