/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef STATELESS_EXPONENTIAL_SIMD_IMPL_H
#define STATELESS_EXPONENTIAL_SIMD_IMPL_H

#include "../../random_common/arch35/random_kernel_simd_base.h"
#include "stateless_exponential_tiling_data_arch35.h"

// StatelessExponential SIMD 实现：流布局与值链同 SimThreadExponentialSimdImpl。

namespace StatelessExponential {
using namespace AscendC;
using namespace RandomSimdBase;

template <typename T>
class StatelessExponentialSimdImpl
    : public RandomSimdImpl<StatelessExponentialSimdImpl<T>, T, StatelessExponentialSimdTilingData> {
public:
    using RandomBase = RandomSimdImpl<StatelessExponentialSimdImpl<T>, T, StatelessExponentialSimdTilingData>;

    __aicore__ inline StatelessExponentialSimdImpl(){};

    // Init：基础初始化 + seed/offset GM 读取 + lambd 从 tiling data 读取
    __aicore__ inline void Init(GM_ADDR self, GM_ADDR seed, GM_ADDR offset,
                                const StatelessExponentialSimdTilingData* tilingData, TPipe* pipe)
    {
        RandomBase::Init(self, tilingData, pipe);
        GlobalTensor<int64_t> seedGm;
        seedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed));
        RandomBase::realSeed_ = seedGm.GetValue(0);
        GlobalTensor<int64_t> offsetGm;
        offsetGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offset));
        RandomBase::realOffset_ = offsetGm.GetValue(0);
        negInvLambd_ = -1.0f / tilingData->lambd;
    }

    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        asc_vf_call<SimThreadExponential::ExponentialConsumeVecDisContVF<T>>(
            ctrBufPtr, outputPtr, fullBatches, batchStride, ctrStride, currRows, cols, lastColRows, negInvLambd_);
    }

private:
    float negInvLambd_ = -1.0f;
};

} // namespace StatelessExponential
#endif // STATELESS_EXPONENTIAL_SIMD_IMPL_H
