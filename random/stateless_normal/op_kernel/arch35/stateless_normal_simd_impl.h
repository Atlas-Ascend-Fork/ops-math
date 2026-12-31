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
 * \file stateless_normal_simd_impl.h
 * \brief StatelessNormal SIMD 子类（公共基类零改动）。
 *
 *        复用 RandomSimdImpl 的向量 Philox 生成（PhiloxProduceVF）、分片循环与 CopyOut；
 *        子类只做：
 *          - Init：基类初始化 + seed/offset/mean/stdev 读取
 *          - PhiloxConsumeVecDisCont：NormalProduceVF（ctr→uniform→Box-Muller→sin/cos→z）
 *            + NormalConsumeVecDisContVF（z*stdev+mean→cast/store）
 *
 *        Box-Muller 在寄存器内计算半径和角度，使用 AscendC 向量 Sin/Cos 多项式近似，
 *        与 SIMT 标量实现允许 ULP 级差异（按算子精度容差验收）。
 */
#ifndef STATELESS_NORMAL_SIMD_IMPL_H
#define STATELESS_NORMAL_SIMD_IMPL_H

#include "../../random_common/arch35/random_kernel_simd_base.h"
#include "adv_api/math/cos.h"
#include "adv_api/math/sin.h"
#include "stateless_normal_simd_tiling_data_arch35.h"

namespace StatelessNormal {
using namespace AscendC;
using namespace RandomSimdBase;

constexpr float SIMD_DOUBLE_MULTIPLE = 2.0f;
constexpr float SIMD_PI = 3.14159265358979323846f;
constexpr float SIMD_DOUBLE_PI = SIMD_DOUBLE_MULTIPLE * SIMD_PI;

static constexpr Reg::CastTrait castTraitB16ToB32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// 一对 Philox 分量完成 Box-Muller：u1/u2 → radius/angle → (r*sin, r*cos)，结果原位写回 ctr 行。
__simd_callee__ inline void NormalBoxMullerSlot(Reg::RegTensor<uint32_t>& mask16Reg, Reg::RegTensor<float>& cHiReg,
                                                Reg::RegTensor<float>& cInvReg, Reg::RegTensor<float>& cInvHalfReg,
                                                __ubuf__ uint32_t* ctr0Ptr, __ubuf__ uint32_t* ctr1Ptr,
                                                __ubuf__ float* z0Ptr, __ubuf__ float* z1Ptr, Reg::MaskReg& pg)
{
    Reg::RegTensor<uint32_t> ctr0;
    Reg::RegTensor<uint32_t> ctr1;
    Reg::RegTensor<float> u1;
    Reg::RegTensor<float> u2;
    u1 = cInvHalfReg;
    u2 = cInvHalfReg;
    Reg::LoadAlign<uint32_t>(ctr0, ctr0Ptr);
    Reg::LoadAlign<uint32_t>(ctr1, ctr1Ptr);
    PhiloxCtrConvertUniform(ctr0, mask16Reg, cHiReg, cInvReg, pg, u1);
    PhiloxCtrConvertUniform(ctr1, mask16Reg, cHiReg, cInvReg, pg, u2);

    Reg::RegTensor<float> radius;
    Reg::RegTensor<float> angle;
    Reg::Ln(radius, u1, pg);
    Reg::Muls(radius, radius, -SIMD_DOUBLE_MULTIPLE, pg);
    Reg::Sqrt(radius, radius, pg);
    Reg::Muls(angle, u2, SIMD_DOUBLE_PI, pg);

    Reg::RegTensor<float> sinVal;
    Reg::RegTensor<float> cosVal;
    Reg::RegTensor<float> xReg;
    Reg::RegTensor<float> round;
    Reg::RegTensor<float> kTimesPi;
    AscendC::Reg::Sin::SinPolynomialApproximation(sinVal, angle, xReg, round, kTimesPi, pg);
    AscendC::Internal::CosPolynomialApproximation(cosVal, angle, xReg, round, kTimesPi, pg);
    Reg::Mul(sinVal, sinVal, radius, pg);
    Reg::Mul(cosVal, cosVal, radius, pg);
    Reg::StoreAlign<float>(z0Ptr, sinVal, pg);
    Reg::StoreAlign<float>(z1Ptr, cosVal, pg);
}

// produce 阶段（vec 非连续）：按基类 PhiloxProduceVF 的 batch 循环骨架，每批处理
// 分量槽，完成 uniform 转换、Box-Muller 半径/角度、sin/cos 与半径乘法，z 原位写回
// ctr 缓冲（float 视图），供 consume 阶段缩放平移写出。
// ProcessSecondPair=false 时仅处理第一对分量槽，跳过完全无效的第二对。
// 满 batch 用全掩码，尾 batch 用尾行掩码。
template <bool ProcessSecondPair>
__simd_vf__ inline void NormalBoxMullerVF(__ubuf__ uint32_t* ctrBufPtr, uint32_t fullBatches, uint32_t batchStride,
                                          uint32_t ctrStride, uint32_t currRows)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> mask16Reg;
    Reg::RegTensor<float> cHiReg;
    Reg::RegTensor<float> cInvReg;
    Reg::RegTensor<float> cInvHalfReg;
    Reg::Duplicate(mask16Reg, MASK_16BIT_LOW);
    Reg::Duplicate(cHiReg, HIFLOAT_MULS);
    Reg::Duplicate(cInvReg, RAND_2POW32_INV);
    Reg::Duplicate(cInvHalfReg, RAND_2POW32_INV_HALF);

    __ubuf__ float* zBufPtr = reinterpret_cast<__ubuf__ float*>(ctrBufPtr);

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        const uint32_t off = batch * batchStride;
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + off;
        __ubuf__ float* zPtr = zBufPtr + off;

        NormalBoxMullerSlot(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr, bufPtr + ctrStride, zPtr, zPtr + ctrStride,
                            pg);
        if constexpr (ProcessSecondPair) {
            NormalBoxMullerSlot(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + NUM_2 * ctrStride,
                                bufPtr + NUM_3 * ctrStride, zPtr + NUM_2 * ctrStride, zPtr + NUM_3 * ctrStride, pg);
        }
    }

    { // 尾 batch
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ float* zPtr = zBufPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        uint32_t tailMaskCount = tailRows;
        Reg::MaskReg tailMask = Reg::UpdateMask<float>(tailMaskCount);

        NormalBoxMullerSlot(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr, bufPtr + ctrStride, zPtr, zPtr + ctrStride,
                            tailMask);
        if constexpr (ProcessSecondPair) {
            NormalBoxMullerSlot(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + NUM_2 * ctrStride,
                                bufPtr + NUM_3 * ctrStride, zPtr + NUM_2 * ctrStride, zPtr + NUM_3 * ctrStride,
                                tailMask);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// consume 元素链：z → z*stdev+mean → 按 T 存储（float 直存 / b16 Cast+PACK）。
template <typename T>
__simd_callee__ inline void NormalTransformSlot(__ubuf__ float* zPtr, __ubuf__ T* outputPtr,
                                                Reg::RegTensor<float>& stdevReg, Reg::RegTensor<float>& meanReg,
                                                Reg::MaskReg& pg)
{
    Reg::RegTensor<float> z;
    Reg::LoadAlign(z, zPtr);
    Reg::Mul(z, z, stdevReg, pg);
    Reg::Add(z, z, meanReg, pg);
    if constexpr (IsSameType<T, float>::value) {
        Reg::StoreAlign<float>(outputPtr, z, pg);
    } else {
        Reg::RegTensor<T> outReg;
        Reg::Cast<T, float, RandomSimdBase::castTraitB32ToB16>(outReg, z, pg);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputPtr, outReg, pg);
    }
}

// consume 阶段（vec 非连续）：按基类 PhiloxConsumeVecDisContVF 骨架消费 z 缓冲，
// 列外层 + batch 内层，尾列独立段按 lastColRows 掩码，尾 batch 按尾行数共掩码。
template <typename T>
__simd_vf__ inline void NormalConsumeVecDisContVF(__ubuf__ float* zBufPtr, __ubuf__ T* outputPtr, uint32_t fullBatches,
                                                  uint32_t batchStride, uint32_t ctrStride, uint32_t currRows,
                                                  uint32_t cols, uint32_t lastColRows, float stdev, float mean)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<float> stdevReg;
    Reg::RegTensor<float> meanReg;
    Reg::Duplicate(stdevReg, stdev);
    Reg::Duplicate(meanReg, mean);

    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ float* colZPtr = zBufPtr + colIdx * ctrStride;
        __ubuf__ T* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            const uint32_t off = batch * batchStride;
            NormalTransformSlot<T>(colZPtr + off, colOutputPtr + off, stdevReg, meanReg, pg);
        }
    }
    { // lastCol 行独立段：仅在 lastColRows 覆盖的 batch 区间处理，逐批掩码
        __ubuf__ float* lastColZPtr = zBufPtr + cols * ctrStride;
        __ubuf__ T* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<float>(batchLens);
            const uint32_t off = batch * batchStride;
            NormalTransformSlot<T>(lastColZPtr + off, lastColOutputPtr + off, stdevReg, meanReg, mask);
        }
    }

    { // 尾 batch
        __ubuf__ float* zPtr = zBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        uint32_t tailMaskCount = tailRows;
        Reg::MaskReg tailMask = Reg::UpdateMask<float>(tailMaskCount);

        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            NormalTransformSlot<T>(zPtr + colIdx * ctrStride, batchOutputPtr + colIdx * ctrStride, stdevReg, meanReg,
                                   tailMask);
        }
        if (lastColRows > fullBatches * batchStride) {
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<float>(batchLens);
            NormalTransformSlot<T>(zPtr + cols * ctrStride, batchOutputPtr + cols * ctrStride, stdevReg, meanReg, mask);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename Tp>
__simd_vf__ inline void NormalCastScalarVF(__ubuf__ Tp* src, __ubuf__ float* dst)
{
    Reg::RegTensor<Tp> b16;
    Reg::RegTensor<float> value;
    uint32_t count = 1U;
    Reg::MaskReg pg = Reg::UpdateMask<float>(count);
    Reg::LoadAlign<Tp, Reg::LoadDist::DIST_UNPACK_B16>(b16, src);
    Reg::Cast<float, Tp, castTraitB16ToB32>(value, b16, pg);
    Reg::StoreAlign(dst, value, pg);
}

template <typename T, typename M_T, typename S_T>
class StatelessNormalSimdImpl
    : public RandomSimdImpl<StatelessNormalSimdImpl<T, M_T, S_T>, T, StatelessNormalSimdTilingData> {
public:
    using RandomBase = RandomSimdImpl<StatelessNormalSimdImpl<T, M_T, S_T>, T, StatelessNormalSimdTilingData>;

    __aicore__ inline void Init(GM_ADDR y, GM_ADDR seed, GM_ADDR offset, GM_ADDR mean, GM_ADDR stdev,
                                const StatelessNormalSimdTilingData* tilingData, TPipe* pipe)
    {
        RandomBase::Init(y, tilingData, pipe);
        // 标量 GM 读取统一走 GlobalTensor::GetValue，保证 SuperKernel 场景下缓存一致性。
        GlobalTensor<int64_t> seedGm;
        GlobalTensor<int64_t> offsetGm;
        seedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed));
        offsetGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offset));
        RandomBase::realSeed_ = seedGm.GetValue(0);
        RandomBase::realOffset_ = offsetGm.GetValue(0);
        mean_ = ReadScalarAsFloat<M_T>(mean);
        stdev_ = ReadScalarAsFloat<S_T>(stdev);
    }

    // 整个 UB 分片分两阶段消费：produce 完成 Box-Muller 得 z，consume 完成缩放平移与写出。
    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        __ubuf__ float* zBufPtr = reinterpret_cast<__ubuf__ float*>(ctrBufPtr);
        const uint32_t totalCols = cols + (lastColRows != 0U ? 1U : 0U);
        if (totalCols > static_cast<uint32_t>(NUM_2)) {
            asc_vf_call<NormalBoxMullerVF<true>>(ctrBufPtr, fullBatches, batchStride, ctrStride, currRows);
        } else {
            asc_vf_call<NormalBoxMullerVF<false>>(ctrBufPtr, fullBatches, batchStride, ctrStride, currRows);
        }
        asc_vf_call<NormalConsumeVecDisContVF<T>>(zBufPtr, outputPtr, fullBatches, batchStride, ctrStride, currRows,
                                                  cols, lastColRows, stdev_, mean_);
    }

private:
    // 标量 mean/stdev 读取：float 直接读；half/bf16 走 GM→UB→Reg Cast，
    // 避免普通 __aicore__ 上下文中的标量 bf16 cast（后端不支持）。
    template <typename Tp>
    __aicore__ inline float ReadScalarAsFloat(GM_ADDR ptr)
    {
        // 标量 GM 读取统一走 GlobalTensor::GetValue，保证 SuperKernel 场景下缓存一致性。
        GlobalTensor<Tp> scalarGm;
        scalarGm.SetGlobalBuffer(reinterpret_cast<__gm__ Tp*>(ptr));
        if constexpr (IsSameType<Tp, float>::value) {
            return scalarGm.GetValue(0);
        } else {
            // 仅在 Init 中调用，此时 Philox 尚未生成计数器。
            LocalTensor<Tp> b16 = RandomBase::randomFloatBuf_.template Get<Tp>();
            b16.SetValue(0, scalarGm.GetValue(0));
            // 标量和向量复用同一块 UB，转换前后都需同步读写。
            const TEventID scalarToVector = RandomBase::pipe_->FetchEventID(HardEvent::S_V);
            SetFlag<HardEvent::S_V>(scalarToVector);
            WaitFlag<HardEvent::S_V>(scalarToVector);
            auto fbuf = RandomBase::randomFloatBuf_.template Get<float>();
            asc_vf_call<NormalCastScalarVF<Tp>>(reinterpret_cast<__ubuf__ Tp*>(b16.GetPhyAddr()),
                                                reinterpret_cast<__ubuf__ float*>(fbuf.GetPhyAddr()));
            const TEventID vectorToScalar = RandomBase::pipe_->FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(vectorToScalar);
            WaitFlag<HardEvent::V_S>(vectorToScalar);
            return fbuf.GetValue(0);
        }
    }

    float mean_ = 0.0f;
    float stdev_ = 0.0f;
};

} // namespace StatelessNormal

#endif // STATELESS_NORMAL_SIMD_IMPL_H
