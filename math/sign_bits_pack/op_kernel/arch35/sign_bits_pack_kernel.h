/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "kernel_operator.h"
#include "sign_bits_pack_tiling_data.h"

constexpr int kDB = 2;
// GM 搬运块粒度（与 tiling 的 kAlignUnit 一致，256个元素对应单次 DataCopyPad 输入 1KiB@fp32 / 512B@fp16）
constexpr int kDmaElems = static_cast<int>(kAlignUnit);
// 向量计算子块粒度（Compare/VF 单次处理的元素数，保持已验证的 256 粒度）
constexpr int kSlotElems = 256;
constexpr int kOutSlotBytes = kSlotElems / static_cast<int>(kPackRate);
constexpr int kDmaOutBytes = kDmaElems / static_cast<int>(kPackRate);
constexpr uint32_t kVectorBytes = AscendC::GetVecLen();
constexpr uint32_t kOutSlotStrideBytes = kVectorBytes;
static_assert(kOutSlotStrideBytes >= static_cast<uint32_t>(kOutSlotBytes),
              "each output slot must cover the vector packing workspace");

template <typename T>
__simd_vf__ inline void SignBitsPackComputeVF(__ubuf__ T* inAddr, __ubuf__ uint8_t* outAddr, uint32_t elemCount)
{
    constexpr uint32_t elemsPerRepeat = AscendC::VECTOR_REG_WIDTH / sizeof(T);
    uint32_t remaining = elemCount;
    const uint16_t repeatTimes = static_cast<uint16_t>((elemCount + elemsPerRepeat - 1) / elemsPerRepeat);
    AscendC::Reg::RegTensor<T> xReg;
    AscendC::Reg::MaskReg cmpMask;
    AscendC::Reg::MaskReg pred;
    AscendC::Reg::UnalignReg uReg;
    __ubuf__ T* packAddr = reinterpret_cast<__ubuf__ T*>(outAddr);

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        pred = AscendC::Reg::UpdateMask<T>(remaining);
        AscendC::Reg::LoadAlign(xReg, inAddr + i * elemsPerRepeat);
        AscendC::Reg::Compares<T, AscendC::CMPMODE::GE>(cmpMask, xReg, static_cast<T>(0), pred);
        AscendC::Reg::StoreUnAlign(packAddr, cmpMask, uReg);
    }
    outAddr = reinterpret_cast<__ubuf__ uint8_t*>(packAddr);
    AscendC::Reg::StoreUnAlignPost<uint8_t, AscendC::Reg::PostLiteral::POST_MODE_NORMAL>(outAddr, uReg, 0);
}

template <typename T, int UB_AXES_IN_BLOCK>
class SignBitsPackKernel {
    AscendC::TPipe pipe_;
    const SignBitsPackTilingData* td_ = nullptr;
    AscendC::GlobalTensor<T> gmIn_;
    AscendC::GlobalTensor<uint8_t> gmOut_;

    AscendC::TBuf<AscendC::TPosition::VECCALC> inputTBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outTBuf_;

public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SignBitsPackTilingData* td)
    {
        td_ = td;
        gmIn_.SetGlobalBuffer((__gm__ T*)x, td->n);
        gmOut_.SetGlobalBuffer((__gm__ uint8_t*)y, td->packedLen);

        const uint32_t inSlotBytes = static_cast<uint32_t>(kDmaElems * sizeof(T));
        pipe_.InitBuffer(inputTBuf_, kDB * inSlotBytes);
        pipe_.InitBuffer(outTBuf_, kDB * kOutSlotStrideBytes);
    }

    __aicore__ inline void Process()
    {
        const uint64_t coreId = AscendC::GetBlockIdx();
        if (coreId >= td_->realCoreNum) {
            return;
        }

        const uint64_t coreStart = coreId * td_->perCoreCount;
        uint64_t coreEnd = coreStart + td_->perCoreCount;
        if (coreEnd > td_->totalCount) {
            coreEnd = td_->totalCount;
        }
        const uint64_t localCount = coreEnd - coreStart;

        for (uint64_t bi = coreStart; bi < coreEnd; ++bi) {
            const uint32_t ubSlot = static_cast<uint32_t>(bi % kDB);
            const uint64_t localIdx = bi - coreStart;
            const bool isTail = (bi == td_->totalCount - 1) && (td_->tailElemCount > 0);
            const uint32_t elemCount = isTail ? static_cast<uint32_t>(td_->tailElemCount) :
                                                static_cast<uint32_t>(kDmaElems);

            if (localIdx >= static_cast<uint64_t>(kDB)) {
                AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(ubSlot);
            }

            CopyIn(ubSlot, bi, isTail);

            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(ubSlot);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(ubSlot);

            Compute(ubSlot, elemCount);

            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(ubSlot);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(ubSlot);

            CopyOut(ubSlot, bi, isTail);

            if (localIdx + static_cast<uint64_t>(kDB) < localCount) {
                AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(ubSlot);
            }
        }

        AscendC::PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline AscendC::LocalTensor<T> GetInputSlot(uint32_t slot)
    {
        const uint32_t slotBytes = static_cast<uint32_t>(kDmaElems * sizeof(T));
        return inputTBuf_.template GetWithOffset<T>(kDmaElems, slot * slotBytes);
    }
    __aicore__ inline AscendC::LocalTensor<uint8_t> GetOutSlot(uint32_t slot)
    {
        return outTBuf_.template GetWithOffset<uint8_t>(kOutSlotStrideBytes, slot * kOutSlotStrideBytes);
    }

    __aicore__ inline void CopyIn(uint32_t slot, uint64_t blockId, bool isTail)
    {
        const uint64_t inElemBase = blockId * kDmaElems;
        const uint32_t realElemCount = isTail ? static_cast<uint32_t>(td_->tailElemCount) :
                                                static_cast<uint32_t>(kDmaElems);
        const uint32_t blockLen = realElemCount * static_cast<uint32_t>(sizeof(T));

        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen;
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        AscendC::DataCopyPadExtParams<T> padParams(true, 0, 0, static_cast<T>(-1.0));

        auto inLocal = GetInputSlot(slot);
        AscendC::DataCopyPad(inLocal, gmIn_[inElemBase], extParams, padParams);
    }

    // CMPMODE::GE: bit = (x >= 0). +0/-0/+Inf 均置1，负数/-Inf 置0；NaN 不在支持域。
    // StoreUnAlign 以输入元素顺序将有效谓词连续压为 LSB-first 位流，Post 将尾部高位清0。
    __aicore__ inline void Compute(uint32_t slot, uint32_t elemCount)
    {
        auto outLocal = GetOutSlot(slot);
        auto xLocal = GetInputSlot(slot);
        __ubuf__ T* inAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
        __ubuf__ uint8_t* outAddr = (__ubuf__ uint8_t*)outLocal.GetPhyAddr();
        asc_vf_call<SignBitsPackComputeVF<T>>(inAddr, outAddr, elemCount);
    }

    __aicore__ inline void CopyOut(uint32_t slot, uint64_t blockId, bool isTail)
    {
        const uint64_t outByteBase = blockId * kDmaOutBytes;
        const uint32_t byteCount = isTail ? static_cast<uint32_t>(td_->tailByteCount) :
                                            static_cast<uint32_t>(kDmaOutBytes);

        AscendC::DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = byteCount;
        extParams.srcStride = 0;
        extParams.dstStride = 0;

        auto outLocal = GetOutSlot(slot);
        AscendC::DataCopyPad(gmOut_[outByteBase], outLocal, extParams);
    }
};
