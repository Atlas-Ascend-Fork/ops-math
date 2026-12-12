/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Deterministic reductions for long inputs and sparse output matrices.
#ifndef CONFUSION_MATRIX_PARALLEL_H
#define CONFUSION_MATRIX_PARALLEL_H

namespace ConfusionMatrixSimt {
template <typename Y>
using WideSum = typename std::conditional<std::is_integral<Y>::value, uint32_t, float>::type;

template <typename Y, bool weighted>
__simt_callee__ __aicore__ inline WideSum<Y> Contribution(__gm__ Y* weights, uint32_t i)
{
    if constexpr (!weighted) {
        return 1;
    } else if constexpr (std::is_same<Y, half>::value) {
        return __half2float(weights[i]);
    } else {
        return static_cast<WideSum<Y>>(weights[i]);
    }
}

template <typename L, typename P>
__simt_callee__ __aicore__ inline uint32_t Bin(__gm__ L* labels, __gm__ P* preds, uint32_t i, uint32_t classes)
{
    const int64_t l = static_cast<int64_t>(labels[i]);
    const int64_t p = static_cast<int64_t>(preds[i]);
    return IsValidIndex(l, p, classes) ? static_cast<uint32_t>(l) * classes + static_cast<uint32_t>(p) : UINT32_MAX;
}

template <typename S>
__simt_callee__ __aicore__ inline void AddWeight(S& sum, S value, float& correction)
{
    if constexpr (std::is_same<S, float>::value) {
        const float adjusted = value - correction;
        const float next = sum + adjusted;
        correction = isfinite(next) ? (next - sum) - adjusted : 0.0f;
        sum = next;
    } else {
        sum += value;
    }
}

template <typename L, typename P, typename Y, bool weighted>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void ReduceSmallBins(__gm__ L* labels, __gm__ P* preds,
                                                                            __gm__ Y* weights, __gm__ Y* out,
                                                                            __ubuf__ WideSum<Y>* warpSums, uint32_t n,
                                                                            uint32_t classes, uint32_t core,
                                                                            uint32_t cores)
{
    const uint32_t tid = threadIdx.x;
    for (uint32_t bin = core; bin < classes * classes; bin += cores) {
        WideSum<Y> sum = 0;
        float correction = 0;
        for (uint32_t i = tid; i < n; i += THREAD_NUM) {
            if (Bin(labels, preds, i, classes) == bin) {
                AddWeight(sum, Contribution<Y, weighted>(weights, i), correction);
            }
        }
        sum = asc_reduce_add(sum);
        if (tid % warpSize == 0) {
            warpSums[tid / warpSize] = sum;
        }
        asc_syncthreads();
        if (tid < warpSize) {
            sum = tid < THREAD_NUM / warpSize ? warpSums[tid] : 0;
            sum = asc_reduce_add(sum);
            if (tid == 0) {
                out[bin] = static_cast<Y>(sum);
            }
        }
        asc_syncthreads();
    }
}

template <typename L, typename P>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void LinkBins(__gm__ L* labels, __gm__ P* preds,
                                                                     __gm__ uint32_t* heads, __gm__ uint32_t* links,
                                                                     uint32_t n, uint32_t classes, uint32_t core,
                                                                     uint32_t cores)
{
    for (uint32_t i = core * THREAD_NUM + threadIdx.x; i < n; i += cores * THREAD_NUM) {
        const uint32_t bin = Bin(labels, preds, i, classes);
        if (bin != UINT32_MAX) {
            links[i] = asc_atomic_exch(heads + bin, i + 1);
        }
    }
}

template <typename L, typename P, typename Y, bool weighted>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void GatherBins(__gm__ L* labels, __gm__ P* preds,
                                                                       __gm__ Y* weights, __gm__ Y* out,
                                                                       __gm__ uint32_t* heads, __gm__ uint32_t* links,
                                                                       uint32_t n, uint32_t classes, uint32_t core,
                                                                       uint32_t cores)
{
    for (uint32_t i = core * THREAD_NUM + threadIdx.x; i < n; i += cores * THREAD_NUM) {
        const uint32_t bin = Bin(labels, preds, i, classes);
        if (bin == UINT32_MAX || heads[bin] != i + 1) {
            continue;
        }
        WideSum<Y> sum = 0;
        if constexpr (!weighted || std::is_integral<Y>::value) {
            uint32_t count = 0;
            for (uint32_t node = i + 1; node; node = links[node - 1]) {
                if constexpr (weighted) {
                    sum += Contribution<Y, true>(weights, node - 1);
                } else {
                    ++count;
                }
            }
            if constexpr (!weighted) {
                sum = static_cast<WideSum<Y>>(count);
            }
        } else if (links[i] == 0) {
            sum = Contribution<Y, true>(weights, i);
        } else {
            // Express a bin's finite FP32 weights in units of its smallest mantissa bit.
            // The integer sum is independent of the insertion order. Reserve enough
            // sign and carry bits for every member before taking this fast path.
            uint32_t lowExp = 255;
            uint32_t highExp = 0;
            uint32_t count = 0;
            for (uint32_t node = i + 1; node; node = links[node - 1]) {
                const uint32_t bits = __float_as_uint(Contribution<Y, true>(weights, node - 1));
                if ((bits & 0x7fffffffU) != 0) {
                    const uint32_t exp = (bits >> 23) & 255;
                    const uint32_t effectiveExp = exp ? exp : 1;
                    lowExp = effectiveExp < lowExp ? effectiveExp : lowExp;
                    highExp = effectiveExp > highExp ? effectiveExp : highExp;
                }
                ++count;
            }
            if (highExp != 0 && highExp < 255 &&
                highExp - lowExp + 24 + (32 - __clz(static_cast<int32_t>(count))) <= 63) {
                int64_t units = 0;
                for (uint32_t node = i + 1; node; node = links[node - 1]) {
                    const uint32_t bits = __float_as_uint(Contribution<Y, true>(weights, node - 1));
                    if ((bits & 0x7fffffffU) != 0) {
                        const uint32_t exp = (bits >> 23) & 255;
                        const uint32_t mantissa = (bits & 0x7fffffU) | (exp ? 0x800000U : 0U);
                        const int64_t term = static_cast<int64_t>(mantissa) << ((exp ? exp : 1) - lowExp);
                        units += (bits >> 31) ? -term : term;
                    }
                }
                sum = ldexpf(static_cast<float>(units), static_cast<int32_t>(lowExp) - 150);
            } else if (highExp != 0) {
                // Wide exponent ranges and special values retain input-order compensated summation.
                float correction = 0;
                for (uint32_t j = 0; j < n; ++j) {
                    if (Bin(labels, preds, j, classes) == bin) {
                        AddWeight(sum, Contribution<Y, true>(weights, j), correction);
                    }
                }
            }
        }
        out[bin] = static_cast<Y>(sum);
    }
}

template <typename L, typename P, typename Y, bool weighted>
__aicore__ inline void ParallelDetermine(GM_ADDR labels, GM_ADDR preds, GM_ADDR weights, GM_ADDR y, GM_ADDR workspace,
                                         const ConfusionMatrixTilingData* t, TPipe& pipe)
{
    auto l = reinterpret_cast<__gm__ L*>(labels);
    auto p = reinterpret_cast<__gm__ P*>(preds);
    auto w = reinterpret_cast<__gm__ Y*>(weights);
    auto out = reinterpret_cast<__gm__ Y*>(y);
    const uint32_t core = GetBlockIdx();
    const uint32_t cores = GetBlockNum();
    const uint32_t classes = t->numClasses;
    const uint32_t n = t->inputSize;
    if (t->parallelMode == 1) {
        TBuf<TPosition::VECCALC> scratch;
        pipe.InitBuffer(scratch, THREAD_NUM * sizeof(WideSum<Y>));
        auto sums = scratch.Get<WideSum<Y>>();
        asc_vf_call<ReduceSmallBins<L, P, Y, weighted>>(
            dim3{THREAD_NUM}, l, p, w, out, (__ubuf__ WideSum<Y>*)sums.GetPhyAddr(), n, classes, core, cores);
        return;
    }
    const uint32_t bins = classes * classes;
    const uint32_t span = ((static_cast<int64_t>(bins) + cores * 32 - 1) / (cores * 32)) * 32;
    const uint64_t start = static_cast<uint64_t>(span) * core;
    auto heads = reinterpret_cast<__gm__ uint32_t*>(GetUserWorkspace(workspace));
    auto links = heads + bins;
    if (start < bins) {
        const uint32_t len = bins - start < span ? bins - start : span;
        GlobalTensor<uint32_t> headTensor;
        GlobalTensor<Y> outTensor;
        headTensor.SetGlobalBuffer(heads + start);
        outTensor.SetGlobalBuffer(out + start);
        InitOutput<uint32_t>(headTensor, len, 0);
        InitOutput<Y>(outTensor, len, static_cast<Y>(0));
    }
    PipeBarrier<PIPE_ALL>();
    SyncAll();
    asc_vf_call<LinkBins<L, P>>(dim3{THREAD_NUM}, l, p, heads, links, n, classes, core, cores);
    SyncAll();
    asc_vf_call<GatherBins<L, P, Y, weighted>>(dim3{THREAD_NUM}, l, p, w, out, heads, links, n, classes, core, cores);
}
} // namespace ConfusionMatrixSimt
#endif
