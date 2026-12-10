/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CUMULATIVE_LOGSUMEXP_SIMT_H
#define CUMULATIVE_LOGSUMEXP_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "cumulative_logsumexp_tiling_data.h"

#include <type_traits>

namespace NsCumulativeLogsumexp {
using namespace AscendC;

constexpr uint32_t THREAD_NUM = CUMULATIVE_LOGSUMEXP_THREADS;

template <typename T>
__simt_callee__ __aicore__ inline float LoadAsFloat(__gm__ T* input, int64_t offset)
{
    if constexpr (std::is_same_v<T, half>) {
        return __half2float(input[offset]);
    } else {
        return static_cast<float>(input[offset]);
    }
}

template <typename T>
__simt_callee__ __aicore__ inline void StoreFromFloat(__gm__ T* output, int64_t offset, float value)
{
    if constexpr (std::is_same_v<T, half>) {
        output[offset] = __float2half_rn(value);
    } else {
        output[offset] = value;
    }
}

// Keep one maximum term implicit. The remaining exponentials are summed in
// linear space so that small contributions survive long scans.
struct LogSumExpState {
    float maximum;
    float remainder;
    float correction;
};

__simt_callee__ __aicore__ inline float Accumulate(LogSumExpState& state, float value)
{
    if (state.maximum != state.maximum || value != value) {
        state.maximum += value;
        return state.maximum;
    }
    if (value > state.maximum) {
        float scale = expf(state.maximum - value);
        state.remainder = ((state.remainder - state.correction) * scale) + scale;
        state.correction = 0.0f;
        state.maximum = value;
    } else if (!isinf(state.maximum)) {
        float term = expf(value - state.maximum) - state.correction;
        float next = state.remainder + term;
        state.correction = (next - state.remainder) - term;
        state.remainder = next;
    }
    return state.maximum + log1pf(state.remainder);
}

template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void CumulativeLogsumexpKernel(
    __gm__ T* x, __gm__ T* y, int64_t totalNum, int64_t outerNum, int64_t axisNum, int64_t innerNum, int64_t exclusive,
    int64_t reverse)
{
    (void)totalNum;
    uint64_t threadNum = static_cast<uint64_t>(Simt::GetThreadNum());
    uint64_t blockNum = static_cast<uint64_t>(Simt::GetBlockNum());
    uint64_t stride = threadNum * blockNum;
    float negInf = -__builtin_inff();
    int64_t axisVectorNum = outerNum * innerNum;

    // O(N) single-pass scan: each thread owns whole axis vectors and keeps a
    // running accumulator along the axis, so every element is touched once.
    for (int64_t vecId = static_cast<int64_t>(Simt::GetBlockIdx()) * static_cast<int64_t>(threadNum) +
                         static_cast<int64_t>(Simt::GetThreadIdx());
         vecId < axisVectorNum; vecId += static_cast<int64_t>(stride)) {
        int64_t outerIdx = vecId / innerNum;
        int64_t innerIdx = vecId % innerNum;
        int64_t base = outerIdx * axisNum * innerNum + innerIdx;
        LogSumExpState state{negInf, 0.0f, 0.0f};
        float acc = negInf;
        if (reverse != 0) {
            for (int64_t i = axisNum - 1; i >= 0; --i) {
                float prev = acc;
                acc = Accumulate(state, LoadAsFloat<T>(x, base + i * innerNum));
                StoreFromFloat<T>(y, base + i * innerNum, exclusive != 0 ? prev : acc);
            }
        } else {
            for (int64_t i = 0; i < axisNum; ++i) {
                float prev = acc;
                acc = Accumulate(state, LoadAsFloat<T>(x, base + i * innerNum));
                StoreFromFloat<T>(y, base + i * innerNum, exclusive != 0 ? prev : acc);
            }
        }
    }
}

// Each lane scans a contiguous slice. Merge slice summaries before emitting
// the per-element prefix, so the full axis is distributed across the block.
struct SliceSum {
    float maximum;
    float remainder;
};

__simt_callee__ __aicore__ inline SliceSum MergeSlices(SliceSum a, SliceSum b)
{
    if (a.maximum != a.maximum || b.maximum != b.maximum) {
        return {a.maximum + b.maximum, 0.0f};
    }
    if (a.maximum < b.maximum) {
        SliceSum tmp = a;
        a = b;
        b = tmp;
    }
    if (isinf(a.maximum)) {
        return a;
    }
    float scale = expf(b.maximum - a.maximum);
    return {a.maximum, a.remainder + (scale + scale * b.remainder)};
}

__simt_callee__ __aicore__ inline SliceSum WarpPrefix(SliceSum value, uint32_t lane)
{
    for (uint32_t offset = 1; offset < 32; offset *= 2) {
        SliceSum prev{asc_shfl_up(value.maximum, offset), asc_shfl_up(value.remainder, offset)};
        if (lane >= offset) {
            value = MergeSlices(prev, value);
        }
    }
    return value;
}

template <typename T, bool warpPerRow>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void SliceKernel(__gm__ T* x, __gm__ T* y, uint32_t rows,
                                                                        uint32_t axisNum, uint32_t innerNum,
                                                                        bool exclusive, bool reverse,
                                                                        __ubuf__ float* scratch)
{
    uint32_t thread = threadIdx.x;
    uint32_t lane = thread % 32;
    uint32_t warp = thread / 32;
    constexpr uint32_t warps = THREAD_NUM / 32;
    const float empty = -__builtin_inff();
    constexpr uint32_t scanThreads = warpPerRow ? 32 : THREAD_NUM;
    uint32_t width = (axisNum + scanThreads - 1) / scanThreads;
    uint32_t begin = (warpPerRow ? lane : thread) * width;
    uint32_t end = begin + width < axisNum ? begin + width : axisNum;
    uint32_t firstRow = warpPerRow ? blockIdx.x * warps + warp : blockIdx.x;
    uint32_t rowStride = warpPerRow ? gridDim.x * warps : gridDim.x;
    for (uint32_t row = firstRow; row < rows; row += rowStride) {
        uint32_t base = row / innerNum * axisNum * innerNum + row % innerNum;
        LogSumExpState local{empty, 0.0f, 0.0f};
        for (uint32_t j = begin; j < end; ++j) {
            uint32_t offset = base + (reverse ? axisNum - 1 - j : j) * innerNum;
            Accumulate(local, LoadAsFloat<T>(x, offset));
        }
        SliceSum sum = WarpPrefix({local.maximum, local.remainder}, lane);
        if constexpr (!warpPerRow) {
            if (lane == 31) {
                scratch[warp] = sum.maximum;
                scratch[warps + warp] = sum.remainder;
            }
            asc_syncthreads();
            if (warp == 0) {
                SliceSum warpSum{empty, 0.0f};
                if (lane < warps) {
                    warpSum = {scratch[lane], scratch[warps + lane]};
                }
                warpSum = WarpPrefix(warpSum, lane);
                if (lane < warps) {
                    scratch[lane] = warpSum.maximum;
                    scratch[warps + lane] = warpSum.remainder;
                }
            }
            asc_syncthreads();
        }
        SliceSum prefix{asc_shfl_up(sum.maximum, 1U), asc_shfl_up(sum.remainder, 1U)};
        if (lane == 0) {
            prefix = {empty, 0.0f};
        }
        if constexpr (!warpPerRow) {
            if (warp > 0) {
                prefix = MergeSlices({scratch[warp - 1], scratch[warps + warp - 1]}, prefix);
            }
            asc_syncthreads();
        }
        LogSumExpState state{prefix.maximum, prefix.remainder, 0.0f};
        float acc = prefix.maximum + log1pf(prefix.remainder);
        for (uint32_t j = begin; j < end; ++j) {
            uint32_t offset = base + (reverse ? axisNum - 1 - j : j) * innerNum;
            float previous = acc;
            acc = Accumulate(state, LoadAsFloat<T>(x, offset));
            StoreFromFloat<T>(y, offset, exclusive ? previous : acc);
        }
    }
}

class CumulativeLogsumexpSimt {
public:
    template <typename T>
    __aicore__ static inline void Process(GM_ADDR x, GM_ADDR y, const CumulativeLogsumexpTilingData* tiling)
    {
        __gm__ T* xGm = (__gm__ T*)x;
        __gm__ T* yGm = (__gm__ T*)y;
        if (tiling->scanMode == CUMULATIVE_LOGSUMEXP_WARP_SCAN) {
            asc_vf_call<SliceKernel<T, true>>(
                dim3(THREAD_NUM), xGm, yGm, static_cast<uint32_t>(tiling->outerNum * tiling->innerNum),
                static_cast<uint32_t>(tiling->axisNum), static_cast<uint32_t>(tiling->innerNum), tiling->exclusive != 0,
                tiling->reverse != 0, (__ubuf__ float*)nullptr);
            return;
        }
        if (tiling->scanMode == CUMULATIVE_LOGSUMEXP_BLOCK_SCAN) {
            LocalMemAllocator<Hardware::UB> allocator;
            auto scratch = allocator.Alloc<float>(CUMULATIVE_LOGSUMEXP_SCRATCH_FLOATS);
            asc_vf_call<SliceKernel<T, false>>(
                dim3(THREAD_NUM), xGm, yGm, static_cast<uint32_t>(tiling->outerNum * tiling->innerNum),
                static_cast<uint32_t>(tiling->axisNum), static_cast<uint32_t>(tiling->innerNum), tiling->exclusive != 0,
                tiling->reverse != 0, (__ubuf__ float*)scratch.GetPhyAddr());
            return;
        }
        Simt::VF_CALL<CumulativeLogsumexpKernel<T>>(Simt::Dim3(THREAD_NUM), xGm, yGm, tiling->totalNum,
                                                    tiling->outerNum, tiling->axisNum, tiling->innerNum,
                                                    tiling->exclusive, tiling->reverse);
    }
};

} // namespace NsCumulativeLogsumexp

#endif // CUMULATIVE_LOGSUMEXP_SIMT_H
