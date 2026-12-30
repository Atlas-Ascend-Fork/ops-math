/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_exponential.cpp
 * \brief Kernel entry point for StatelessExponential.
 *
 * SIMD implementation via random_common SIMD template. Per-element computation is identical
 * to SimThreadExponential (Philox4x32-10 -> uniform -> -log/lambda -> cast), value chain
 * store reused from SimThreadExponential::ExponentialSimdStore<T>.
 *
 * seed/offset are tensor INPUTS (not attrs). Callers such as aclnnMultinomialTensor pass an
 * offset that is a device-computed intermediate (l0op::Add output) with no host value at
 * tiling time, so the kernel reads the real seed/offset directly from GM at runtime.
 */
#include "../sim_thread_exponential/arch35/sim_thread_exponential_simd_impl.h"
#include "arch35/stateless_exponential_simd_impl.h"

#define STATELESS_EXPONENTIAL_FP16_KEY 1
#define STATELESS_EXPONENTIAL_BF16_KEY 2
#define STATELESS_EXPONENTIAL_FP32_KEY 3

namespace StatelessExponential {
template <typename T>
__aicore__ inline void RunSimd(GM_ADDR self, GM_ADDR seed, GM_ADDR offset,
                               const StatelessExponentialSimdTilingData* tilingData, AscendC::TPipe* pipe)
{
    StatelessExponentialSimdImpl<T> op;
    op.Init(self, seed, offset, tilingData, pipe);
    op.Process(tilingData);
}
} // namespace StatelessExponential

extern "C" __global__ __aicore__ void stateless_exponential(GM_ADDR self, GM_ADDR seed, GM_ADDR offset, GM_ADDR selfOut,
                                                            GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(StatelessExponentialSimdTilingData);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    GET_TILING_DATA_WITH_STRUCT(StatelessExponentialSimdTilingData, tilingData, tiling);
    AscendC::TPipe pipe;

    if (TILING_KEY_IS(STATELESS_EXPONENTIAL_FP32_KEY)) {
        StatelessExponential::RunSimd<float>(self, seed, offset, &tilingData, &pipe);
    } else if (TILING_KEY_IS(STATELESS_EXPONENTIAL_FP16_KEY)) {
        StatelessExponential::RunSimd<half>(self, seed, offset, &tilingData, &pipe);
    } else if (TILING_KEY_IS(STATELESS_EXPONENTIAL_BF16_KEY)) {
        StatelessExponential::RunSimd<bfloat16_t>(self, seed, offset, &tilingData, &pipe);
    }
}
