/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef DROP_OUT_V3_SIMD_IMPL_H
#define DROP_OUT_V3_SIMD_IMPL_H

#include <cmath>

#include "../../random_common/arch35/random_kernel_simd_base.h"
#include "drop_out_v3_tiling_data_arch35.h"

namespace DropOutV3 {
using namespace AscendC;
using namespace RandomSimdBase;

static constexpr Reg::CastTrait castTraitB16ToB32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait castTraitB32ToB16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                     Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// y = x * (rand < prob ? 1 : 0) * scale，b16 输入输出自动经 fp32 中转（dropout 语义）
template <typename T>
__simd_callee__ inline void PhiloxDropoutApply(Reg::RegTensor<float>& randReg, Reg::RegTensor<float>& zeroFloatReg,
                                               Reg::RegTensor<float>& oneFloatReg, Reg::MaskReg& pg, float scale,
                                               float prob, __ubuf__ T* inputPtr, __ubuf__ T* outputPtr)
{
    Reg::MaskReg dropoutMask;
    Reg::CompareScalar<float, CMPMODE::LT>(dropoutMask, randReg, prob, pg);
    Reg::RegTensor<float> maskBitReg;
    Reg::Select<float>(maskBitReg, oneFloatReg, zeroFloatReg, dropoutMask);

    Reg::RegTensor<float> inputFloatReg;
    if constexpr (IsSameType<T, float>::value) {
        Reg::LoadAlign<float>(inputFloatReg, inputPtr);
    } else {
        Reg::RegTensor<T> inputReg;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputReg, inputPtr);
        Reg::Cast<float, T, castTraitB16ToB32>(inputFloatReg, inputReg, pg);
    }

    Reg::RegTensor<float> outputFloatReg;
    Reg::Mul<float>(outputFloatReg, inputFloatReg, maskBitReg, pg);
    Reg::Muls<float>(outputFloatReg, outputFloatReg, scale, pg);

    if constexpr (IsSameType<T, float>::value) {
        Reg::StoreAlign<float>(outputPtr, outputFloatReg, pg);
    } else {
        Reg::RegTensor<T> outputReg;
        Reg::Cast<T, float, castTraitB32ToB16>(outputReg, outputFloatReg, pg);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputPtr, outputReg, pg);
    }
}

/*
 * dropout 单 slot 消费（常量寄存器组由 VF 顶部一次构建、经引用传入）：ctr → uniform →
 * rand 写回 randomFloat 槽位（供 mask 生成）→ DropoutApply（y = x*maskBit*scale 写输出槽位）。
 */
template <typename T>
__simd_callee__ inline void DropoutSlot(Reg::RegTensor<uint32_t>& mask16Reg, Reg::RegTensor<float>& cHiReg,
                                        Reg::RegTensor<float>& cInvReg, Reg::RegTensor<float>& cInvHalfReg,
                                        Reg::RegTensor<float>& zeroFloatReg, Reg::RegTensor<float>& oneFloatReg,
                                        __ubuf__ uint32_t* ctrPtr, __ubuf__ float* randomFloatSlotPtr,
                                        __ubuf__ T* inputSlotPtr, __ubuf__ T* outputSlotPtr, Reg::MaskReg& pg,
                                        float scale, float prob)
{
    Reg::RegTensor<uint32_t> ctr;
    Reg::RegTensor<float> rand;
    rand = cInvHalfReg;
    Reg::LoadAlign<uint32_t>(ctr, ctrPtr);
    PhiloxCtrConvertUniform(ctr, mask16Reg, cHiReg, cInvReg, pg, rand);
    Reg::StoreAlign<float>(randomFloatSlotPtr, rand, pg);
    PhiloxDropoutApply<T>(rand, zeroFloatReg, oneFloatReg, pg, scale, prob, inputSlotPtr, outputSlotPtr);
}

/*
 * dropout consume VF 体（vec 连续）：逐 batch/slot 均匀转换 + DropoutApply（y = x*maskBit*scale），
 * rand 以 float 写回 ctrBufPtr 同址（供 mask 生成）；尾 batch 按剩余量逐 slot 掩码。
 * 输入指针三联（ctrBufPtr/outputPtr/inputPtr）与标量捕获（scale/prob）均经 asc_vf_call 传参。
 */
template <int32_t VEC, typename T>
__simd_vf__ inline void DropoutConsumeVecContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                __ubuf__ T* inputPtr, uint32_t fullBatches, uint32_t batchStride,
                                                uint32_t ctrStride, uint32_t elemPerBatch, uint32_t currElements,
                                                float scale, float prob)
{
    __ubuf__ float* randomFloatPtr = (__ubuf__ float*)ctrBufPtr;

    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> mask16Reg;
    Reg::Duplicate(mask16Reg, MASK_16BIT_LOW);

    Reg::RegTensor<float> cHiReg;
    Reg::RegTensor<float> cInvReg;
    Reg::RegTensor<float> cInvHalfReg;
    Reg::Duplicate(cHiReg, HIFLOAT_MULS);
    Reg::Duplicate(cInvReg, RAND_2POW32_INV);
    Reg::Duplicate(cInvHalfReg, RAND_2POW32_INV_HALF);

    Reg::RegTensor<float> zeroFloatReg;
    Reg::RegTensor<float> oneFloatReg;
    Reg::Duplicate(zeroFloatReg, 0.0f);
    Reg::Duplicate(oneFloatReg, 1.0f);

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + batch * batchStride;
        __ubuf__ T* batchInputPtr = inputPtr + batch * elemPerBatch;
        __ubuf__ T* batchOutputPtr = outputPtr + batch * elemPerBatch;
        __ubuf__ float* batchRandomPtr = randomFloatPtr + batch * elemPerBatch;

        DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg, bufPtr, batchRandomPtr,
                       batchInputPtr, batchOutputPtr, pg, scale, prob);

        DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg, bufPtr + ctrStride,
                       batchRandomPtr + ctrStride, batchInputPtr + ctrStride, batchOutputPtr + ctrStride, pg, scale,
                       prob);

        if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           bufPtr + NUM_2 * ctrStride, batchRandomPtr + NUM_2 * ctrStride,
                           batchInputPtr + NUM_2 * ctrStride, batchOutputPtr + NUM_2 * ctrStride, pg, scale, prob);

            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           bufPtr + NUM_3 * ctrStride, batchRandomPtr + NUM_3 * ctrStride,
                           batchInputPtr + NUM_3 * ctrStride, batchOutputPtr + NUM_3 * ctrStride, pg, scale, prob);
        }
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchInputPtr = inputPtr + fullBatches * elemPerBatch;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * elemPerBatch;
        __ubuf__ float* batchRandomPtr = randomFloatPtr + fullBatches * elemPerBatch;

        uint32_t remaining = currElements - fullBatches * elemPerBatch;
        uint32_t currCount0 = (remaining < ctrStride) ? remaining : ctrStride;
        remaining -= currCount0;
        uint32_t currCount1 = (remaining < ctrStride) ? remaining : ctrStride;
        remaining -= currCount1;

        pg = Reg::UpdateMask<uint32_t>(currCount0);
        DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg, bufPtr, batchRandomPtr,
                       batchInputPtr, batchOutputPtr, pg, scale, prob);

        pg = Reg::UpdateMask<uint32_t>(currCount1);
        DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg, bufPtr + ctrStride,
                       batchRandomPtr + ctrStride, batchInputPtr + ctrStride, batchOutputPtr + ctrStride, pg, scale,
                       prob);

        if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
            uint32_t currCount2 = (remaining < ctrStride) ? remaining : ctrStride;
            remaining -= currCount2;
            uint32_t currCount3 = (remaining < ctrStride) ? remaining : ctrStride;

            pg = Reg::UpdateMask<uint32_t>(currCount2);
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           bufPtr + NUM_2 * ctrStride, batchRandomPtr + NUM_2 * ctrStride,
                           batchInputPtr + NUM_2 * ctrStride, batchOutputPtr + NUM_2 * ctrStride, pg, scale, prob);

            pg = Reg::UpdateMask<uint32_t>(currCount3);
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           bufPtr + NUM_3 * ctrStride, batchRandomPtr + NUM_3 * ctrStride,
                           batchInputPtr + NUM_3 * ctrStride, batchOutputPtr + NUM_3 * ctrStride, pg, scale, prob);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

/*
 * dropout consume VF 体（vec 非连续）：主循环 col 块外层 + 块内 batch 顺序流（换序——原
 * batch×cols 内层跨步 currRows 三流散布，换序后 rand 写/input 读/output 写块内顺序，长内层
 * 循环建立深软件流水）；rand 读后覆盖写回同址（float）；lastCol 行独立段逐批掩码；
 * 尾 batch 按尾行数掩码（单批顺序保留，换序收益可忽略）。
 */
template <typename T>
__simd_vf__ inline void DropoutConsumeVecDisContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   __ubuf__ T* inputPtr, uint32_t fullBatches, uint32_t batchStride,
                                                   uint32_t ctrStride, uint32_t currRows, uint32_t cols,
                                                   uint32_t lastColRows, float scale, float prob)
{
    __ubuf__ float* randomFloatPtr = (__ubuf__ float*)ctrBufPtr;

    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> mask16Reg;
    Reg::Duplicate(mask16Reg, MASK_16BIT_LOW);

    Reg::RegTensor<float> cHiReg;
    Reg::RegTensor<float> cInvReg;
    Reg::RegTensor<float> cInvHalfReg;
    Reg::Duplicate(cHiReg, HIFLOAT_MULS);
    Reg::Duplicate(cInvReg, RAND_2POW32_INV);
    Reg::Duplicate(cInvHalfReg, RAND_2POW32_INV_HALF);

    Reg::RegTensor<float> zeroFloatReg;
    Reg::RegTensor<float> oneFloatReg;
    Reg::Duplicate(zeroFloatReg, 0.0f);
    Reg::Duplicate(oneFloatReg, 1.0f);

    // 换序：col 块外层 + 块内 batch 512B 顺序流（原 batch×cols 内层跨步 currRows，rand 写/
    // input 读/output 写三流散布；换序后三流块内顺序，长内层循环建立深软件流水）
    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ uint32_t* colCtrPtr = ctrBufPtr + colIdx * ctrStride;
        __ubuf__ float* colRandomPtr = randomFloatPtr + colIdx * ctrStride;
        __ubuf__ T* colInputPtr = inputPtr + colIdx * ctrStride;
        __ubuf__ T* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           colCtrPtr + batch * batchStride, colRandomPtr + batch * batchStride,
                           colInputPtr + batch * batchStride, colOutputPtr + batch * batchStride, pg, scale, prob);
        }
    }
    { // lastCol 行独立段：仅在 lastColRows 覆盖的 batch 区间处理，逐批掩码
        __ubuf__ uint32_t* lastColCtrPtr = ctrBufPtr + cols * ctrStride;
        __ubuf__ float* lastColRandomPtr = randomFloatPtr + cols * ctrStride;
        __ubuf__ T* lastColInputPtr = inputPtr + cols * ctrStride;
        __ubuf__ T* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           lastColCtrPtr + batch * batchStride, lastColRandomPtr + batch * batchStride,
                           lastColInputPtr + batch * batchStride, lastColOutputPtr + batch * batchStride, mask, scale,
                           prob);
        }
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchInputPtr = inputPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * batchStride;
        __ubuf__ float* batchRandomPtr = randomFloatPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        pg = Reg::UpdateMask<uint32_t>(tailRows);

        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           bufPtr + colIdx * ctrStride, batchRandomPtr + colIdx * ctrStride,
                           batchInputPtr + colIdx * ctrStride, batchOutputPtr + colIdx * ctrStride, pg, scale, prob);
        }
        if (lastColRows > fullBatches * batchStride) {
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            DropoutSlot<T>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zeroFloatReg, oneFloatReg,
                           bufPtr + cols * ctrStride, batchRandomPtr + cols * ctrStride,
                           batchInputPtr + cols * ctrStride, batchOutputPtr + cols * ctrStride, mask, scale, prob);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

/*
 * dropout SIMD 实现：继承 RandomSimdImpl（基类承担 y GM 绑定、基础 buffer 分配、
 * 分片循环、philox 生成流水 PhiloxProduce 与 Compute 队列骨架：
 * Alloc output → Produce → GetDerived() consume → EnQue output）。
 * ComputeVec* 不重载，直接复用基类实现；子类只重载以下扩展点：
 *   Init                               ：RandomBase::Init + seed/offset 读取 + x/mask GM 绑定 +
 *                                        input/mask 位 buffer 分配
 *   Process                            ：prob=0 全零快速路径；否则 RandomBase::Process + mask 尾部清理
 *   CopyInVecContinuous/DisContinuous  ：x 的真实搬运
 *   PhiloxConsumeVecCont/DisCont       ：consume 全量重载（替代基础的 uniform Cast<T> 输出）：
 *                                        DeQue 输入 x，逐 batch/slot 将 rand 以 float 落 randomFloatUb
 *                                        （与 ctr 同布局、读后覆盖，供 mask 生成），并就地应用
 *                                        y = x * maskBit * scale，最后 CompareScalar 生成 mask 位并入队
 *   CopyOutVecContinuous/DisContinuous ：RandomBase::CopyOut 写 y + mask 写出
 * 行主序叙事：一行 = 一段连续内存 = 一个 philox 分量段的输出（代码 col 维度）；
 *   竖向为列，同列相邻元素相距 totalThreads（代码 row 维度）。
 */
template <typename T, typename U>
class DropOutV3SimdImpl : public RandomSimdImpl<DropOutV3SimdImpl<T, U>, T, DropOutV3SimdTilingData> {
public:
    using RandomBase = RandomSimdImpl<DropOutV3SimdImpl<T, U>, T, DropOutV3SimdTilingData>;

    __aicore__ inline DropOutV3SimdImpl(){};

    // Init：基础初始化（RandomBase::Init）+ seed/offset 读取 + x/mask GM 绑定 +
    //       input/mask 位 buffer 分配（尺寸与 tiling 侧 ubBuffers 描述表一致）
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR seed, GM_ADDR offset, GM_ADDR mask,
                                const DropOutV3SimdTilingData* tilingData, TPipe* pipe)
    {
        RandomBase::Init(y, tilingData, pipe);

        // seed/offset：seed 按模板 U 类型读 [0]，offset 读 int64 [1]
        seedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ U*>(seed));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offset));
        RandomBase::realSeed_ = static_cast<int64_t>(seedGm_.GetValue(0));
        RandomBase::realOffset_ = offsetGm_.GetValue(1);

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        maskGm_.SetGlobalBuffer((__gm__ uint8_t*)mask);
        prob_ = tilingData->prob;
        scale_ = IsProbEqual(prob_, 0.0f) ? 0.0f : (1.0f / prob_);

        // input/mask buffer（vec 非连续 randNum 行布局 / vec 连续一维，双 buffer）
        int64_t xSizeofT = static_cast<int64_t>(sizeof(T));
        int64_t colNum = (RandomBase::vec_ == 1) ? RandomBase::randNum_ : 1;
        int64_t ubFactor = (RandomBase::vec_ == 1) ? tilingData->ubFactorRows : tilingData->ubFactorElements;

        int64_t inputBufBytes = colNum * Ops::Base::CeilAlign(ubFactor * xSizeofT, RANDOM_ALIGN_32);
        int64_t maskBitBufBytes = colNum * Ops::Base::CeilAlign(Ops::Base::CeilDiv(ubFactor, NUM_8), RANDOM_ALIGN_32);
        outputBufElems_ = colNum * Ops::Base::CeilAlign(ubFactor, RANDOM_ALIGN_32 / xSizeofT);

        pipe->InitBuffer(inputQue_, NUM_2, inputBufBytes);
        pipe->InitBuffer(maskBitQue_, NUM_2, maskBitBufBytes);
    }

    // Process：prob=0 全零快速路径；否则基础流程（RandomBase::Process）；
    //         两条路径最后均做 mask 尾部对齐字节清理
    __aicore__ inline void Process(const DropOutV3SimdTilingData* tilingData)
    {
        if (RandomBase::blockIdx_ >= tilingData->usedCoreNum) {
            return;
        }
        if (IsProbEqual(prob_, 0.0f)) {
            ProcessProbZero(tilingData);
        } else {
            RandomBase::Process(tilingData);
        }
        CleanMaskTail(tilingData);
    }

    // CopyIn：x 的真实搬运
    __aicore__ inline void CopyInVecContinuous(int64_t gmOffset, int64_t currElements)
    {
        LocalTensor<T> inputUb = inputQue_.template AllocTensor<T>();
        DataCopyExtParams copyParams{static_cast<uint16_t>(1), static_cast<uint32_t>(currElements * sizeof(T)),
                                     static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPadExtParams<T> padParams{
            true, static_cast<uint8_t>(0),
            static_cast<uint8_t>(Ops::Base::CeilAlign(currElements, static_cast<int64_t>(NUM_8)) - currElements),
            static_cast<uint8_t>(0)};
        DataCopyPad(inputUb, xGm_[gmOffset], copyParams, padParams);
        inputQue_.EnQue(inputUb);
    }

    __aicore__ inline void CopyInVecDisContinuous(int64_t gmOffset, int64_t currRows, int64_t cols, int64_t lastColRows)
    {
        LocalTensor<T> inputUb = inputQue_.template AllocTensor<T>();

        if (cols != 0) {
            DataCopyExtParams copyParams{static_cast<uint16_t>(cols), static_cast<uint32_t>(currRows * sizeof(T)),
                                         static_cast<uint32_t>((RandomBase::totalThreads_ - currRows) * sizeof(T)),
                                         static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPadExtParams<T> padParams{
                true, static_cast<uint8_t>(0),
                static_cast<uint8_t>(Ops::Base::CeilAlign(currRows, static_cast<int64_t>(NUM_8)) - currRows),
                static_cast<uint8_t>(0)};
            DataCopyPad(inputUb, xGm_[gmOffset], copyParams, padParams);
        }

        if (lastColRows != 0) {
            DataCopyExtParams copy1Params{static_cast<uint16_t>(1), static_cast<uint32_t>(lastColRows * sizeof(T)),
                                          static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPadExtParams<T> pad1Params{
                true, static_cast<uint8_t>(0),
                static_cast<uint8_t>(Ops::Base::CeilAlign(lastColRows, static_cast<int64_t>(NUM_8)) - lastColRows),
                static_cast<uint8_t>(0)};
            DataCopyPad(inputUb[cols * GetRowElems(currRows)], xGm_[gmOffset + cols * RandomBase::totalThreads_],
                        copy1Params, pad1Params);
        }

        inputQue_.EnQue(inputUb);
    }

    /*
     * 基类 ComputeVecContinuousSimd 的 consume 钩子（vec 连续，dropout 全量重载）：
     * DeQue 输入 x，逐 batch/slot 做 uniform 转换，rand 以 float 落 randomFloatUb
     * （与 ctr 同布局、读后覆盖，供 mask 生成），并就地应用 y = x * maskBit * scale，
     * 最后 CompareScalar 生成 mask 位（rand < prob）并入队。
     * 布局：ctr 批步长 batchStride = 4*ctrStride（4 个计数器槽），
     * rand/输入/输出批步长 elemPerBatch = ctrStride * randNum，slot 步长 ctrStride。
     */
    template <int32_t VEC>
    __aicore__ inline void PhiloxConsumeVecCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                uint32_t elemPerBatch, uint32_t currElements)
    {
        LocalTensor<T> inputUb = inputQue_.template DeQue<T>();
        LocalTensor<uint8_t> maskBitUb = maskBitQue_.template AllocTensor<uint8_t>();
        LocalTensor<float> randomFloatUb = RandomBase::randomFloatBuf_.template Get<float>();

        __ubuf__ T* inputPtr = (__ubuf__ T*)inputUb.GetPhyAddr();
        asc_vf_call<DropoutConsumeVecContVF<VEC, T>>(ctrBufPtr, outputPtr, inputPtr, fullBatches, batchStride,
                                                     ctrStride, elemPerBatch, currElements, scale_, prob_);

        // mask 位生成（rand < prob，tensor API，读取本钩子落盘的 rand 一维布局）
        CompareScalar<float, uint8_t>(maskBitUb, randomFloatUb, prob_, CMPMODE::LT, currElements);

        maskBitQue_.EnQue(maskBitUb);
        inputQue_.FreeTensor(inputUb);
    }

    /*
     * 基类 ComputeVecDisContinuousSimd 的 consume 钩子（vec 非连续，dropout 全量重载）：
     * 布局：ctr 第 batch 轮第 colIdx 行计数器位于 batch*batchStride + colIdx*ctrStride，
     * rand 读后覆盖写回同一地址（float），input/output/rand 三者同偏移；
     * 尾 batch 按尾行数掩码，lastCol 尾行按 batchLens 掩码。
     */
    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        LocalTensor<T> inputUb = inputQue_.template DeQue<T>();
        LocalTensor<uint8_t> maskBitUb = maskBitQue_.template AllocTensor<uint8_t>();
        LocalTensor<float> randomFloatUb = RandomBase::randomFloatBuf_.template Get<float>();

        __ubuf__ T* inputPtr = (__ubuf__ T*)inputUb.GetPhyAddr();
        asc_vf_call<DropoutConsumeVecDisContVF<T>>(ctrBufPtr, outputPtr, inputPtr, fullBatches, batchStride, ctrStride,
                                                   currRows, cols, lastColRows, scale_, prob_);

        // mask 位生成（rand < prob，逐行 CompareScalar，尾行按实际长度）
        GenMaskVecDisContinuous(maskBitUb, randomFloatUb, static_cast<int64_t>(currRows), static_cast<int64_t>(cols),
                                static_cast<int64_t>(lastColRows));

        maskBitQue_.EnQue(maskBitUb);
        inputQue_.FreeTensor(inputUb);
    }

    // CopyOut：RandomBase 写 y + mask 写出
    __aicore__ inline void CopyOutVecContinuous(int64_t gmOffset, int64_t currElements)
    {
        RandomBase::CopyOutVecContinuous(gmOffset, currElements);

        LocalTensor<uint8_t> maskBitUb = maskBitQue_.template DeQue<uint8_t>();
        int64_t maskBytes = Ops::Base::CeilDiv(currElements, static_cast<int64_t>(NUM_8));
        DataCopyExtParams copyParamsMask{static_cast<uint16_t>(1), static_cast<uint32_t>(maskBytes * sizeof(uint8_t)),
                                         static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPad(maskGm_[gmOffset / NUM_8], maskBitUb, copyParamsMask);
        maskBitQue_.FreeTensor(maskBitUb);
    }

    __aicore__ inline void CopyOutVecDisContinuous(int64_t gmOffset, int64_t currRows, int64_t cols,
                                                   int64_t lastColRows)
    {
        RandomBase::CopyOutVecDisContinuous(gmOffset, currRows, cols, lastColRows);

        LocalTensor<uint8_t> maskBitUb = maskBitQue_.template DeQue<uint8_t>();
        int64_t rowMaskBytes = Ops::Base::CeilAlign(Ops::Base::CeilDiv(currRows, NUM_8), RANDOM_ALIGN_32);
        if (cols != 0) {
            int64_t maskBytes = Ops::Base::CeilDiv(currRows, static_cast<int64_t>(NUM_8));
            int64_t strideBytes = Ops::Base::CeilDiv(RandomBase::totalThreads_ - currRows, static_cast<int64_t>(NUM_8));
            DataCopyExtParams copyParamsMask{
                static_cast<uint16_t>(cols), static_cast<uint32_t>(maskBytes * sizeof(uint8_t)),
                static_cast<uint32_t>(0), static_cast<uint32_t>(strideBytes * sizeof(uint8_t)),
                static_cast<uint32_t>(0)};
            DataCopyPad(maskGm_[gmOffset / NUM_8], maskBitUb, copyParamsMask);
        }
        if (lastColRows != 0) {
            int64_t mask1Bytes = Ops::Base::CeilDiv(lastColRows, static_cast<int64_t>(NUM_8));
            DataCopyExtParams copy1ParamsMask{
                static_cast<uint16_t>(1), static_cast<uint32_t>(mask1Bytes * sizeof(uint8_t)), static_cast<uint32_t>(0),
                static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPad(maskGm_[(gmOffset + cols * RandomBase::totalThreads_) / NUM_8], maskBitUb[cols * rowMaskBytes],
                        copy1ParamsMask);
        }
        maskBitQue_.FreeTensor(maskBitUb);
    }

private:
    __aicore__ inline static bool IsProbEqual(float a, float b) { return std::abs(a - b) <= DOUBLE_EPSILON; }

    __aicore__ inline int64_t GetRowElems(int64_t currRows) const
    {
        return Ops::Base::CeilAlign(currRows * static_cast<int64_t>(sizeof(T)), RANDOM_ALIGN_32) /
               static_cast<int64_t>(sizeof(T));
    }

    // mask 位生成（vec 非连续：逐行 CompareScalar，尾行按实际长度）
    __aicore__ inline void GenMaskVecDisContinuous(LocalTensor<uint8_t>& maskBitUb, LocalTensor<float>& randomFloatUb,
                                                   int64_t currRows, int64_t cols, int64_t lastColRows)
    {
        int64_t rowMaskBytes = Ops::Base::CeilAlign(Ops::Base::CeilDiv(currRows, NUM_8), RANDOM_ALIGN_32);
        for (int64_t row = 0; row < cols; row++) {
            CompareScalar<float, uint8_t>(maskBitUb[row * rowMaskBytes], randomFloatUb[row * currRows], prob_,
                                          CMPMODE::LT, currRows);
        }
        if (lastColRows != 0) {
            CompareScalar<float, uint8_t>(maskBitUb[cols * rowMaskBytes], randomFloatUb[cols * currRows], prob_,
                                          CMPMODE::LT, lastColRows);
        }
    }

    /*
     * prob=0 全零路径：y 与 mask 置零（kernel 侧按 usedCoreNum 自算均分）。
     * 复用基类 outputQue_ 的 buffer 做零源（一次 Duplicate 置零，经 EnQue/DeQue 保证
     * vector 写与 MTE3 搬运的先后序），按零源 buffer 容量分块循环写出，
     * 不额外占用 tiling 未预留的 UB。
     */
    __aicore__ inline void ProcessProbZero(const DropOutV3SimdTilingData* tilingData)
    {
        int64_t perCoreElements = CalcPerCore(RandomBase::outputSize_, tilingData->usedCoreNum,
                                              tilingData->coreAlignSize);
        int64_t start = RandomBase::blockIdx_ * perCoreElements;
        int64_t end = start + perCoreElements;
        if (end > RandomBase::outputSize_) {
            end = RandomBase::outputSize_;
        }
        if (start >= end) {
            return;
        }

        LocalTensor<T> zeroUb = RandomBase::outputQue_.template AllocTensor<T>();
        int64_t zeroElems = outputBufElems_;
        Duplicate(zeroUb, static_cast<T>(0), zeroElems);
        RandomBase::outputQue_.EnQue(zeroUb);
        LocalTensor<T> zeroUbHeld = RandomBase::outputQue_.template DeQue<T>();
        LocalTensor<uint8_t> zeroUb8 = zeroUbHeld.template ReinterpretCast<uint8_t>();

        for (int64_t off = start; off < end; off += zeroElems) {
            int64_t cnt = (end - off < zeroElems) ? (end - off) : zeroElems;
            // y 置零
            DataCopyExtParams copyParamsY{static_cast<uint16_t>(1), static_cast<uint32_t>(cnt * sizeof(T)),
                                          static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPad(RandomBase::yGm_[off], zeroUbHeld, copyParamsY);
            // mask 置零
            int64_t maskBytes = Ops::Base::CeilDiv(cnt, static_cast<int64_t>(NUM_8));
            DataCopyExtParams copyParamsMask{static_cast<uint16_t>(1), static_cast<uint32_t>(maskBytes),
                                             static_cast<uint32_t>(0), static_cast<uint32_t>(0),
                                             static_cast<uint32_t>(0)};
            DataCopyPad(maskGm_[off / NUM_8], zeroUb8, copyParamsMask);
        }

        RandomBase::outputQue_.FreeTensor(zeroUbHeld);
    }

    // mask 尾部对齐字节清理（末核写 outputSize 之后的对齐区）
    __aicore__ inline void CleanMaskTail(const DropOutV3SimdTilingData* tilingData)
    {
        if (RandomBase::blockIdx_ != tilingData->usedCoreNum - 1) {
            return;
        }
        constexpr int64_t bitNumber = 128;
        constexpr int64_t uint8BitNumber = 8;
        int64_t maskWrittenBytes = Ops::Base::CeilDiv(tilingData->outputSize, uint8BitNumber);
        int64_t maskTotalBytes = Ops::Base::CeilAlign(tilingData->outputSize, bitNumber) / uint8BitNumber;
        int64_t padBytes = maskTotalBytes - maskWrittenBytes;
        if (padBytes > 0) {
            LocalTensor<uint8_t> padUb = maskBitQue_.template AllocTensor<uint8_t>();
            Duplicate(padUb, static_cast<uint8_t>(0), NUM_16);
            maskBitQue_.EnQue(padUb);
            LocalTensor<uint8_t> padUbOut = maskBitQue_.template DeQue<uint8_t>();
            DataCopyExtParams copyParamsPad{static_cast<uint16_t>(1), static_cast<uint32_t>(padBytes),
                                            static_cast<uint32_t>(0), static_cast<uint32_t>(0),
                                            static_cast<uint32_t>(0)};
            DataCopyPad(maskGm_[maskWrittenBytes], padUbOut, copyParamsPad);
            maskBitQue_.FreeTensor(padUbOut);
        }
    }

    GlobalTensor<T> xGm_;
    GlobalTensor<U> seedGm_;
    GlobalTensor<int64_t> offsetGm_;
    GlobalTensor<uint8_t> maskGm_;

    TQue<QuePosition::VECIN, NUM_2> inputQue_;
    TQue<QuePosition::VECOUT, NUM_2> maskBitQue_;

    float prob_ = 0.0f;
    float scale_ = 1.0f;
    int64_t outputBufElems_ = 0;
};
} // namespace DropOutV3
#endif // DROP_OUT_V3_SIMD_IMPL_H
