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
 * \file stateless_random_simd_impl.h
 * \brief Consume raw Philox words in the integer domain. Only the final store converts to the output dtype.
 */
#ifndef STATELESS_RANDOM_SIMD_IMPL_H
#define STATELESS_RANDOM_SIMD_IMPL_H

#include "../../random_common/arch35/random_kernel_simd_base.h"
#include "stateless_random_simd_tiling_data_arch35.h"

namespace StatelessRandom {
using namespace AscendC;
using namespace RandomSimdBase;

template <typename T>
__simd_callee__ inline void StoreMapped(__ubuf__ T* dst, Reg::RegTensor<int32_t>& mapped, Reg::MaskReg& pg)
{
    if constexpr (IsSameType<T, int32_t>::value) {
        Reg::StoreAlign<int32_t>(dst, mapped, pg);
    } else if constexpr (IsSameType<T, int16_t>::value) {
        Reg::StoreAlign<int16_t, Reg::StoreDist::DIST_PACK_B32>(dst, (Reg::RegTensor<int16_t>&)mapped, pg);
    } else if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value || IsSameType<T, bool>::value) {
        if constexpr (IsSameType<T, bool>::value) {
            Reg::RegTensor<uint32_t> one;
            Reg::Duplicate(one, 1U);
            Reg::Min((Reg::RegTensor<uint32_t>&)mapped, (Reg::RegTensor<uint32_t>&)mapped, one, pg);
        }
        Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ uint8_t*>(dst),
                                                                 (Reg::RegTensor<uint8_t>&)mapped, pg);
    } else {
        Reg::RegTensor<float> result;
        Reg::Cast<float, int32_t, castTraitI32ToF32>(result, mapped, pg);
        RandomSimdBase::PhiloxCtrCastStore<T>(dst, result, pg);
    }
}

template <typename T>
__simd_callee__ inline void StoreMapped64(__ubuf__ T* dst, Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& mapped,
                                          Reg::MaskReg& pg)
{
    if constexpr (IsSameType<T, int64_t>::value) {
        Reg::StoreAlign<uint64_t>(reinterpret_cast<__ubuf__ uint64_t*>(dst), mapped, pg);
    } else if constexpr (IsSameType<T, float>::value || IsSameType<T, half>::value ||
                         IsSameType<T, bfloat16_t>::value) {
        Reg::RegTensor<float> result;
        Reg::Cast<float, int64_t, castTraitI32ToF32>(result, (Reg::RegTensor<int64_t, Reg::RegTraitNumTwo>&)mapped, pg);
        RandomSimdBase::PhiloxCtrCastStore<T>(dst, result, pg);
    } else {
        Reg::RegTensor<uint32_t> low = (Reg::RegTensor<uint32_t>&)mapped.reg[0];
        if constexpr (IsSameType<T, bool>::value) {
            // 高低字合并后由 StoreMapped 执行非零归一化。
            Reg::Or(low, low, (Reg::RegTensor<uint32_t>&)mapped.reg[1], pg);
        }
        StoreMapped(dst, (Reg::RegTensor<int32_t>&)low, pg);
    }
}

// 单字元素链：ctr → Barrett 取余 → 加 from → 按 T 存储（宽加法只改变 from 的表示）。
template <typename T, bool wideAdd>
__simd_callee__ inline void RandomWordComputeStore(Reg::RegTensor<uint32_t>& divReg,
                                                   Reg::RegTensor<uint32_t>& reciprocalReg, __ubuf__ uint32_t* ctrPtr,
                                                   __ubuf__ T* outputPtr, Reg::MaskReg& pg, int64_t start)
{
    Reg::RegTensor<uint32_t> x;
    Reg::RegTensor<uint32_t> low;
    Reg::RegTensor<uint32_t> quotient;
    Reg::RegTensor<uint32_t> product;
    Reg::RegTensor<uint32_t> rem;
    Reg::RegTensor<uint32_t> corrected;
    Reg::LoadAlign<uint32_t>(x, ctrPtr);
    // high32(x * floor((2^32 - 1) / d)) 至多低估商 1，故余数只需修正一次。
    Reg::Mull(low, quotient, x, reciprocalReg, pg);
    Reg::Mul(product, quotient, divReg, pg);
    Reg::Sub(rem, x, product, pg);
    Reg::Sub(corrected, rem, divReg, pg);
    Reg::Min(rem, rem, corrected, pg);
    if constexpr (wideAdd || IsSameType<T, int64_t>::value) {
        Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> wide;
        Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> result;
        (Reg::RegTensor<uint32_t>&)wide.reg[0] = rem;
        Reg::Duplicate((Reg::RegTensor<uint32_t>&)wide.reg[1], 0U);
        Reg::Adds(result, wide, static_cast<uint64_t>(start), pg);
        StoreMapped64(outputPtr, result, pg);
    } else {
        Reg::RegTensor<int32_t> mapped;
        Reg::Adds(mapped, (Reg::RegTensor<int32_t>&)rem, static_cast<int32_t>(start), pg);
        StoreMapped(outputPtr, mapped, pg);
    }
}

// 计算 x * y 的高 64 位。两个交叉项分别累加，保留中间字产生的两次进位。
__simd_callee__ inline void MulHigh64(Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& result,
                                      Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& x,
                                      Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& y, Reg::MaskReg& pg)
{
    Reg::RegTensor<uint32_t> low;
    Reg::RegTensor<uint32_t> middle;
    Reg::RegTensor<uint32_t> crossLo;
    Reg::RegTensor<uint32_t> crossHi;
    Reg::RegTensor<uint32_t> zero;
    Reg::MaskReg carry;
    Reg::Duplicate(zero, 0U);
    Reg::Mull(low, middle, (Reg::RegTensor<uint32_t>&)x.reg[0], (Reg::RegTensor<uint32_t>&)y.reg[0], pg);
    Reg::Mull((Reg::RegTensor<uint32_t>&)result.reg[0], (Reg::RegTensor<uint32_t>&)result.reg[1],
              (Reg::RegTensor<uint32_t>&)x.reg[1], (Reg::RegTensor<uint32_t>&)y.reg[1], pg);
    Reg::Mull(crossLo, crossHi, (Reg::RegTensor<uint32_t>&)x.reg[0], (Reg::RegTensor<uint32_t>&)y.reg[1], pg);
    Reg::AddCarryOut(carry, middle, middle, crossLo, pg);
    Reg::AddCarryOuts(carry, (Reg::RegTensor<uint32_t>&)result.reg[0], (Reg::RegTensor<uint32_t>&)result.reg[0],
                      crossHi, carry, pg);
    Reg::AddCarryOuts(carry, (Reg::RegTensor<uint32_t>&)result.reg[1], (Reg::RegTensor<uint32_t>&)result.reg[1], zero,
                      carry, pg);
    Reg::Mull(crossLo, crossHi, (Reg::RegTensor<uint32_t>&)x.reg[1], (Reg::RegTensor<uint32_t>&)y.reg[0], pg);
    Reg::AddCarryOut(carry, middle, middle, crossLo, pg);
    Reg::AddCarryOuts(carry, (Reg::RegTensor<uint32_t>&)result.reg[0], (Reg::RegTensor<uint32_t>&)result.reg[0],
                      crossHi, carry, pg);
    Reg::AddCarryOuts(carry, (Reg::RegTensor<uint32_t>&)result.reg[1], (Reg::RegTensor<uint32_t>&)result.reg[1], zero,
                      carry, pg);
}

// 双字元素链：high/low 两个字拼 64 位 → Barrett/位与取余 → 加 from → 按 T 存储。
template <typename T, bool powerOfTwo>
__simd_callee__ inline void RandomPairComputeStore(Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& divisor,
                                                   Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& magic,
                                                   Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo>& base,
                                                   __ubuf__ uint32_t* high, __ubuf__ uint32_t* low,
                                                   __ubuf__ T* outputPtr, Reg::MaskReg& pg)
{
    Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> x;
    Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> rem;
    Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> result;
    Reg::LoadAlign<uint32_t>((Reg::RegTensor<uint32_t>&)x.reg[0], low);
    Reg::LoadAlign<uint32_t>((Reg::RegTensor<uint32_t>&)x.reg[1], high);
    if constexpr (powerOfTwo) {
        Reg::And(rem, x, divisor, pg);
    } else {
        Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> quotient;
        Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> product;
        Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> estimate;
        Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> corrected;
        MulHigh64(quotient, x, magic, pg);
        Reg::Mul(product, quotient, divisor, pg);
        Reg::Sub(estimate, x, product, pg);
        Reg::Sub(corrected, estimate, divisor, pg);
        Reg::Min(rem, estimate, corrected, pg);
    }
    Reg::Add(result, rem, base, pg);
    StoreMapped64(outputPtr, result, pg);
}

// 单字模式 consume VF（randNum != 2）：完全参照基类 PhiloxConsumeVecDisContVF 骨架，
// 列外层 + batch 内层，尾列独立段按 lastColRows 掩码，尾 batch 按尾行数共掩码；
// wideAdd / int64 通过模板参数在编译期确定，循环直接在 VF 内完成。
template <typename T, bool wideAdd>
__simd_vf__ inline void RandomConsumeVecDisContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                  uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                  uint32_t currRows, uint32_t cols, uint32_t lastColRows,
                                                  uint32_t divisor, uint32_t reciprocal, int64_t start)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint32_t> divReg;
    Reg::RegTensor<uint32_t> reciprocalReg;
    Reg::Duplicate(divReg, divisor);
    Reg::Duplicate(reciprocalReg, reciprocal);

    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ uint32_t* colCtrPtr = ctrBufPtr + colIdx * ctrStride;
        __ubuf__ T* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            const uint32_t off = batch * batchStride;
            RandomWordComputeStore<T, wideAdd>(divReg, reciprocalReg, colCtrPtr + off, colOutputPtr + off, pg, start);
        }
    }
    { // lastCol 行独立段：仅在 lastColRows 覆盖的 batch 区间处理，逐批掩码
        __ubuf__ uint32_t* lastColCtrPtr = ctrBufPtr + cols * ctrStride;
        __ubuf__ T* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            const uint32_t off = batch * batchStride;
            RandomWordComputeStore<T, wideAdd>(divReg, reciprocalReg, lastColCtrPtr + off, lastColOutputPtr + off, mask,
                                               start);
        }
    }

    { // 尾 batch
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        pg = Reg::UpdateMask<uint32_t>(tailRows);
        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            RandomWordComputeStore<T, wideAdd>(divReg, reciprocalReg, bufPtr + colIdx * ctrStride,
                                               batchOutputPtr + colIdx * ctrStride, pg, start);
        }
        if (lastColRows > fullBatches * batchStride) {
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            RandomWordComputeStore<T, wideAdd>(divReg, reciprocalReg, bufPtr + cols * ctrStride,
                                               batchOutputPtr + cols * ctrStride, mask, start);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

struct RandomPairMode {};

// 双字模式 consume VF（randNum == 2）：完全参照基类 PhiloxConsumeVecDisContVF 骨架，
// 每列消费相邻两个 ctr 槽（high/low），列外层 + batch 内层，尾列/尾 batch 掩码同基类；
// 2 的幂判断下沉到元素级存储路径，循环直接在 VF 内完成。
template <typename T, bool powerOfTwo, typename ModeTag>
__simd_vf__ inline void RandomConsumeVecDisContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                  uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                  uint32_t currRows, uint32_t cols, uint32_t lastColRows,
                                                  uint64_t rangeVal, uint64_t reciprocal, uint64_t start)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();
    Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> divisor;
    Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> base;
    Reg::RegTensor<uint64_t, Reg::RegTraitNumTwo> magic;
    Reg::Duplicate(magic, reciprocal);
    if constexpr (powerOfTwo) {
        Reg::Duplicate(divisor, rangeVal - 1);
    } else {
        Reg::Duplicate(divisor, rangeVal);
    }
    Reg::Duplicate(base, start);

    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ uint32_t* colHighPtr = ctrBufPtr + NUM_2 * colIdx * ctrStride;
        __ubuf__ uint32_t* colLowPtr = colHighPtr + ctrStride;
        __ubuf__ T* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            const uint32_t off = batch * batchStride;
            RandomPairComputeStore<T, powerOfTwo>(divisor, magic, base, colHighPtr + off, colLowPtr + off,
                                                  colOutputPtr + off, pg);
        }
    }
    { // lastCol 行独立段
        __ubuf__ uint32_t* lastColHighPtr = ctrBufPtr + NUM_2 * cols * ctrStride;
        __ubuf__ uint32_t* lastColLowPtr = lastColHighPtr + ctrStride;
        __ubuf__ T* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            const uint32_t off = batch * batchStride;
            RandomPairComputeStore<T, powerOfTwo>(divisor, magic, base, lastColHighPtr + off, lastColLowPtr + off,
                                                  lastColOutputPtr + off, mask);
        }
    }

    { // 尾 batch
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        pg = Reg::UpdateMask<uint32_t>(tailRows);
        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            __ubuf__ uint32_t* highPtr = bufPtr + NUM_2 * colIdx * ctrStride;
            __ubuf__ uint32_t* lowPtr = highPtr + ctrStride;
            RandomPairComputeStore<T, powerOfTwo>(divisor, magic, base, highPtr, lowPtr,
                                                  batchOutputPtr + colIdx * ctrStride, pg);
        }
        if (lastColRows > fullBatches * batchStride) {
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            __ubuf__ uint32_t* highPtr = bufPtr + NUM_2 * cols * ctrStride;
            __ubuf__ uint32_t* lowPtr = highPtr + ctrStride;
            RandomPairComputeStore<T, powerOfTwo>(divisor, magic, base, highPtr, lowPtr,
                                                  batchOutputPtr + cols * ctrStride, mask);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename T>
class StatelessRandomSimdImpl : public RandomSimdImpl<StatelessRandomSimdImpl<T>, T, StatelessRandomSimdTilingData> {
public:
    using RandomBase = RandomSimdImpl<StatelessRandomSimdImpl<T>, T, StatelessRandomSimdTilingData>;

    __aicore__ inline void Init(GM_ADDR y, GM_ADDR seed, GM_ADDR offset,
                                const StatelessRandomSimdTilingData* tilingData, TPipe* pipe)
    {
        RandomBase::Init(y, tilingData, pipe);
        // 标量 GM 读取统一走 GlobalTensor::GetValue，保证 SuperKernel 场景下缓存一致性。
        GlobalTensor<int64_t> seedGm;
        GlobalTensor<int64_t> offsetGm;
        seedGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed));
        offsetGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offset));
        RandomBase::realSeed_ = seedGm.GetValue(0);
        RandomBase::realOffset_ = offsetGm.GetValue(0);
        from_ = tilingData->from;
        range_ = tilingData->range;
        if (RandomBase::randNum_ != NUM_2) {
            reciprocal_ = UINT32_MAX / static_cast<uint32_t>(range_);
            wideAdd_ = from_ < INT32_MIN || from_ > static_cast<int64_t>(INT32_MAX) - static_cast<int64_t>(range_ - 1);
            return;
        }
        if ((range_ & (range_ - 1)) != 0) {
            reciprocal_ = UINT64_MAX / range_;
        }
        if (tilingData->splitBlockCount > 1) {
            // 首块预推进和后续块增量都以输出元素计，每个输出消耗两个随机字。
            auto* table = reinterpret_cast<__ubuf__ RandomSimdSplitBlock*>(
                RandomBase::splitTableBuf_.template Get<int64_t>().GetPhyAddr());
            for (int64_t i = 0; i < tilingData->splitBlockCount; ++i) {
                table[i].offsetDelta *= NUM_2;
            }
        }
    }

    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        if (RandomBase::randNum_ != NUM_2) {
            const uint32_t divisor = static_cast<uint32_t>(range_);
            const uint32_t reciprocal = static_cast<uint32_t>(reciprocal_);
            if constexpr (!IsSameType<T, int64_t>::value) {
                if (!wideAdd_) {
                    asc_vf_call<RandomConsumeVecDisContVF<T, false>>(ctrBufPtr, outputPtr, fullBatches, batchStride,
                                                                     ctrStride, currRows, cols, lastColRows, divisor,
                                                                     reciprocal, from_);
                    return;
                }
            }
            asc_vf_call<RandomConsumeVecDisContVF<T, true>>(ctrBufPtr, outputPtr, fullBatches, batchStride, ctrStride,
                                                            currRows, cols, lastColRows, divisor, reciprocal, from_);
            return;
        }
        const uint64_t start = static_cast<uint64_t>(from_);
        if (reciprocal_ == 0) {
            asc_vf_call<RandomConsumeVecDisContVF<T, true, RandomPairMode>>(ctrBufPtr, outputPtr, fullBatches,
                                                                            batchStride, ctrStride, currRows, cols,
                                                                            lastColRows, range_, reciprocal_, start);
        } else {
            asc_vf_call<RandomConsumeVecDisContVF<T, false, RandomPairMode>>(ctrBufPtr, outputPtr, fullBatches,
                                                                             batchStride, ctrStride, currRows, cols,
                                                                             lastColRows, range_, reciprocal_, start);
        }
    }

private:
    int64_t from_ = 0;
    uint64_t range_ = 0;
    uint64_t reciprocal_ = 0;
    bool wideAdd_ = false;
};

} // namespace StatelessRandom

#endif // STATELESS_RANDOM_SIMD_IMPL_H
