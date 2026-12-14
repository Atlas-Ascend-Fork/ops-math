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
 * \file stateless_exponential.cpp
 * \brief Kernel entry point for StatelessExponential.
 *
 * The per-element computation (Philox4x32-10 -> uniform -> -log/lambda -> cast) is identical
 * to SimThreadExponential, so this file reuses SimThreadExponential::ExponentialTransform<T>.
 *
 * Difference from SimThreadExponential: seed/offset are tensor INPUTS (not attrs). Callers
 * such as aclnnMultinomialTensor pass an offset that is a device-computed intermediate
 * (l0op::Add output) with no host value at tiling time, so the tiling layer cannot read
 * their values (host-gathering an unmapped device page faults). Following the stateless_normal
 * reference, the kernel reads the real seed/offset directly from GM at runtime and applies
 * them here. The real offset from GM is added on top of the block's kernelOffset (0 for this
 * operator, since tiling stores placeholders).
 *
 * Split execution is shape-invariant: the Philox stream is generated over the global element
 * index, so every split block shares the whole-tensor thread window and the user offset and
 * a split run is element-wise identical to a single-block run. To keep this fix confined to
 * StatelessExponential, the global-index kernel is defined locally below instead of changing
 * the shared PhiloxSimtKernelDiscontinuous used by the other random operators.
 */
#include "../sim_thread_exponential/arch35/sim_thread_exponential_simt.h"

namespace StatelessExponential {
using namespace AscendC;
using namespace RandomKernelBase;

template <typename T, typename TransformFunc, uint32_t UNROLL = 4>
__simt_vf__ __aicore__ LAUNCH_BOUND(DEFAULT_SIMT_THREAD_NUM) inline void PhiloxKernelGlobal(
    __gm__ volatile T* outputGm, int64_t offset, int64_t seed, uint64_t outputSize, uint64_t globalOffset,
    uint64_t totalThreads, TransformFunc transform)
{
    uint32_t key[ALG_KEY_SIZE] = {0, 0};
    uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
    PhiloxAlgParsInit(key, counter, seed, offset);

    uint64_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t window = totalThreads * UNROLL;
    const uint64_t endGlobal = globalOffset + outputSize;
    const uint64_t beginLoop = globalOffset / window;
    const uint64_t endLoop = (endGlobal + window - 1) / window;

    for (uint64_t loopIdx = beginLoop; loopIdx < endLoop; ++loopIdx) {
        for (uint64_t linearIndex = idx; linearIndex < totalThreads; linearIndex += blockDim.x * gridDim.x) {
            uint32_t counterTmp[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
            CopyArray<ALG_COUNTER_SIZE>(counterTmp, counter);
            FlashCounter(linearIndex, loopIdx, counterTmp);

            uint32_t results[SIMT_STEP];
            PhiloxRandomSimt(key, counterTmp, results);
            for (uint32_t iStep = 0; iStep < UNROLL; ++iStep) {
                uint64_t li = linearIndex + loopIdx * window + totalThreads * iStep;
                if (li >= globalOffset && li < endGlobal) {
                    transform(outputGm, li - globalOffset, results, iStep, SIMT_STEP / UNROLL);
                }
            }
        }
    }
}

template <typename T>
struct StatelessExponentialLauncher {
    int64_t seed_;
    int64_t realOffset_;
    float lambda_;
    GM_ADDR baseAddr_;

    __aicore__ StatelessExponentialLauncher(int64_t seed, int64_t realOffset, float lambda, GM_ADDR baseAddr)
        : seed_(seed), realOffset_(realOffset), lambda_(lambda), baseAddr_(baseAddr)
    {}

    __aicore__ inline void operator()([[maybe_unused]] const ExecutionPolicyKernel& policy, int64_t gmOffset,
                                      int64_t kernelOffset, int64_t numel, [[maybe_unused]] int64_t grid,
                                      int64_t totalThreads)
    {
        __gm__ volatile T* gmPtr = (__gm__ volatile T*)baseAddr_ + gmOffset;
        SimThreadExponential::ExponentialTransform<T> transform(lambda_);
        // C-style SIMT launch API (the C++ launch wrapper is blocked by the ops-math code check).
        asc_vf_call<PhiloxKernelGlobal<T, SimThreadExponential::ExponentialTransform<T>>>(
            dim3(DEFAULT_SIMT_THREAD_NUM), gmPtr, realOffset_ + kernelOffset, seed_, numel,
            static_cast<uint64_t>(gmOffset), static_cast<uint64_t>(totalThreads), transform);
    }
};

// self is both input and output (in-place). seed/offset are scalar INT64 GM tensors.
template <typename T>
__aicore__ inline void Process(GM_ADDR self, GM_ADDR seed, GM_ADDR offset,
                               const RandomUnifiedSimtTilingDataStruct* __restrict tilingData)
{
    if (AscendC::GetBlockIdx() >= static_cast<uint32_t>(tilingData->usedCoreNum))
        return;

    // Read real seed/offset from GM (tiling filled 0 placeholders; the Add producing offset
    // has already executed by kernel launch time).
    int64_t realSeed = *(reinterpret_cast<__gm__ int64_t*>(seed));
    int64_t realOffset = *(reinterpret_cast<__gm__ int64_t*>(offset));

    StatelessExponentialLauncher<T> launcher(realSeed, realOffset, tilingData->prob, self);
    ProcessWithSplitBlocks(tilingData, launcher);
}
} // namespace StatelessExponential

extern "C" __global__ __aicore__ void stateless_exponential(GM_ADDR self, GM_ADDR seed, GM_ADDR offset, GM_ADDR selfOut,
                                                            GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(RandomUnifiedSimtTilingDataStruct);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA_WITH_STRUCT(RandomUnifiedSimtTilingDataStruct, tilingData, tiling);

    if (TILING_KEY_IS(3)) {
        StatelessExponential::Process<float>(self, seed, offset, &tilingData);
    } else if (TILING_KEY_IS(1)) {
        StatelessExponential::Process<half>(self, seed, offset, &tilingData);
    } else if (TILING_KEY_IS(2)) {
        StatelessExponential::Process<bfloat16_t>(self, seed, offset, &tilingData);
    }
}
