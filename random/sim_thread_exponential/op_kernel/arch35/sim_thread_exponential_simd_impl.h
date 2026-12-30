/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIM_THREAD_EXPONENTIAL_SIMD_IMPL_H
#define SIM_THREAD_EXPONENTIAL_SIMD_IMPL_H

#include "../../random_common/arch35/random_kernel_simd_base.h"
#include "sim_thread_exponential_tiling_data_arch35.h"

namespace SimThreadExponential {
using namespace AscendC;
using namespace RandomSimdBase;

static constexpr Reg::CastTrait castTraitExpB32ToB16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr float HALF_FLOAT_EPSILON = 1.1920929e-07f / 2.0f; // f32 epsilon 的一半（守护阈值）

template <typename T>
__simd_callee__ inline void ExponentialSimdStore(__ubuf__ T* outputPtr, Reg::RegTensor<float>& randReg,
                                                 float negInvLambd, Reg::MaskReg& pg)
{
    // 守护：u >= 1 - eps/2 时 log(u) 舍入到 0，退化为 -eps/2（与 SIMT 同式）
    Reg::RegTensor<float> thresholdReg;
    Reg::RegTensor<float> guardValReg;
    Reg::RegTensor<float> logReg;
    Reg::Duplicate(thresholdReg, 1.0f - HALF_FLOAT_EPSILON);
    Reg::Duplicate(guardValReg, -HALF_FLOAT_EPSILON);

    Reg::Log(logReg, randReg, pg);

    Reg::MaskReg geMask;
    MicroAPI::Compare<float, CMPMODE::GE>(geMask, randReg, thresholdReg, pg);
    Reg::Select<float>(logReg, guardValReg, logReg, geMask);

    // x = (-1/lambd) * logVal（-1/lambd 由 Init 预计算标量，f32 单乘，与 SIMT 同式）
    Reg::RegTensor<float> negInvLambdReg;
    Reg::RegTensor<float> xReg;
    Reg::Duplicate(negInvLambdReg, negInvLambd);
    Reg::Mul(xReg, logReg, negInvLambdReg, pg);

    if constexpr (IsSameType<T, float>::value) {
        Reg::StoreAlign<float>(outputPtr, xReg, pg);
    } else {
        Reg::RegTensor<T> outReg;
        Reg::Cast<T, float, castTraitExpB32ToB16>(outReg, xReg, pg);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputPtr, outReg, pg);
    }
}

template <typename T>
__simd_vf__ inline void ExponentialConsumeVecDisContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                       uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                       uint32_t currRows, uint32_t cols, uint32_t lastColRows,
                                                       float negInvLambd)
{
    using namespace AscendC;
    using namespace RandomSimdBase;
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> mask16Reg;
    Reg::Duplicate(mask16Reg, MASK_16BIT_LOW);

    Reg::RegTensor<float> cHiReg;
    Reg::RegTensor<float> cInvReg;
    Reg::RegTensor<float> cInvHalfReg;
    Reg::Duplicate(cHiReg, HIFLOAT_MULS);
    Reg::Duplicate(cInvReg, RAND_2POW32_INV);
    Reg::Duplicate(cInvHalfReg, RAND_2POW32_INV_HALF);

    // 换序：col 块外层 + 块内 batch 512B 顺序流（原 batch×cols 内层跨步 currRows 访存散布；
    // 换序后块内顺序流 + 长内层循环建立深软件流水）
    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ uint32_t* colCtrPtr = ctrBufPtr + colIdx * ctrStride;
        __ubuf__ T* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            Reg::RegTensor<uint32_t> ctr0;
            Reg::RegTensor<float> rand0;
            rand0 = cInvHalfReg;
            Reg::LoadAlign<uint32_t>(ctr0, colCtrPtr + batch * batchStride);
            PhiloxCtrConvertUniform(ctr0, mask16Reg, cHiReg, cInvReg, pg, rand0);
            SimThreadExponential::ExponentialSimdStore<T>(colOutputPtr + batch * batchStride, rand0, negInvLambd, pg);
        }
    }
    { // lastCol 行独立段：仅在 lastColRows 覆盖的 batch 区间处理，逐批掩码
        __ubuf__ uint32_t* lastColCtrPtr = ctrBufPtr + cols * ctrStride;
        __ubuf__ T* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            Reg::RegTensor<uint32_t> ctr1;
            Reg::RegTensor<float> rand1;
            rand1 = cInvHalfReg;
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            Reg::LoadAlign<uint32_t>(ctr1, lastColCtrPtr + batch * batchStride);
            PhiloxCtrConvertUniform(ctr1, mask16Reg, cHiReg, cInvReg, mask, rand1);
            SimThreadExponential::ExponentialSimdStore<T>(lastColOutputPtr + batch * batchStride, rand1, negInvLambd,
                                                          mask);
        }
    }

    { // 尾 batch
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        pg = Reg::UpdateMask<uint32_t>(tailRows);

        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            Reg::RegTensor<uint32_t> ctr0;
            Reg::RegTensor<float> rand0;
            rand0 = cInvHalfReg;
            Reg::LoadAlign<uint32_t>(ctr0, bufPtr + colIdx * ctrStride);
            PhiloxCtrConvertUniform(ctr0, mask16Reg, cHiReg, cInvReg, pg, rand0);
            SimThreadExponential::ExponentialSimdStore<T>(batchOutputPtr + colIdx * ctrStride, rand0, negInvLambd, pg);
        }
        if (lastColRows > fullBatches * batchStride) {
            Reg::RegTensor<uint32_t> ctr1;
            Reg::RegTensor<float> rand1;
            rand1 = cInvHalfReg;
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            Reg::LoadAlign<uint32_t>(ctr1, bufPtr + cols * ctrStride);
            PhiloxCtrConvertUniform(ctr1, mask16Reg, cHiReg, cInvReg, mask, rand1);
            SimThreadExponential::ExponentialSimdStore<T>(batchOutputPtr + cols * ctrStride, rand1, negInvLambd, mask);
        }
    }
}

} // namespace SimThreadExponential

namespace SimThreadExponential {

template <typename T>
class SimThreadExponentialSimdImpl
    : public RandomSimdImpl<SimThreadExponentialSimdImpl<T>, T, SimThreadExponentialSimdTilingData> {
public:
    using RandomBase = RandomSimdImpl<SimThreadExponentialSimdImpl<T>, T, SimThreadExponentialSimdTilingData>;

    __aicore__ inline SimThreadExponentialSimdImpl(){};

    __aicore__ inline void Init(GM_ADDR self, const SimThreadExponentialSimdTilingData* tilingData, TPipe* pipe)
    {
        RandomBase::Init(self, tilingData, pipe);
        RandomBase::realSeed_ = tilingData->seed;
        RandomBase::realOffset_ = tilingData->offset;
        negInvLambd_ = -1.0f / tilingData->lambd;
    }

    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        asc_vf_call<ExponentialConsumeVecDisContVF<T>>(ctrBufPtr, outputPtr, fullBatches, batchStride, ctrStride,
                                                       currRows, cols, lastColRows, negInvLambd_);
    }

private:
    float negInvLambd_ = -1.0f;
};

} // namespace SimThreadExponential
#endif // SIM_THREAD_EXPONENTIAL_SIMD_IMPL_H
