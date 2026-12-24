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
 * \file chunk_cat_arch35.h
 * \brief
 */

#ifndef _CHUNK_CAT_ARCH35_H_
#define _CHUNK_CAT_ARCH35_H_

#include "chunk_cat_common.h"
#include "op_kernel/platform_util.h"

using namespace AscendC;
using namespace Ops::Base;

template <typename T>
struct VciTypeGet;
template <>
struct VciTypeGet<uint32_t> {
    using T = int32_t;
};
template <>
struct VciTypeGet<uint16_t> {
    using T = int16_t;
};

static constexpr Reg::CastTrait castTraitZero = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait castTraitOne = {Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING,
                                                RoundMode::UNKNOWN};
static constexpr Reg::CastTrait castTraitbf2half = {Reg::RegLayout::UNKNOWN, Reg::SatMode::NO_SAT,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr Reg::CastTrait castTraithalf2bf = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr uint32_t
    PIPE_DEPTH = CHUNK_CAT_PIPE_DEPTH; // ping-pong buffers: the fetch of tile i + 1 overlaps V and MTE3 of tile i
// The flag pairing at the end of ProcessPipeline drains exactly the last two tiles, and the host gates the
// pipeline on the piece count at which the serial kernel flushes a tile.
static_assert(PIPE_DEPTH == 2, "ProcessPipeline drains exactly the last two tiles");
static_assert(NUM_THIRTY_ONE == CHUNK_CAT_MAX_PIECES_PER_TILE, "host and kernel must agree on the piece bound");

// One tensor piece of a tile: filled by the copy-in pass and consumed by the vector pass.
struct PipePiece {
    TensorInfo tensorInfo;
    int64_t totalCol{0};
    int64_t localOffset{0};
};

template <typename T1, typename T2, bool NEED_CAST = false>
class ChunkCatArch35 : public ChunkCatCommon<T1, T2> {
public:
    __aicore__ inline ChunkCatArch35(TPipe* pipe) : ChunkCatCommon<T1, T2>(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ChunkCatTilingData& tilingData)
    {
        usePipeline_ = tilingData.usePipeline;
        // The pipelined path allocates its own ping-pong buffers below.
        this->InitCommon(x, y, tilingData, !usePipeline_);
        if (usePipeline_) {
            // inUbSize and outUbSize are multiples of PIPE_DEPTH * 32B (host side), so every buffer
            // starts at a 32B aligned address.
            uint32_t inEach = static_cast<uint32_t>(tilingData.inUbSize / PIPE_DEPTH);
            uint32_t outEach = static_cast<uint32_t>(tilingData.outUbSize / PIPE_DEPTH);
            for (uint32_t k = 0; k < PIPE_DEPTH; k++) {
                this->pipe_->InitBuffer(pipeSrcBuf_[k], inEach);
                this->pipe_->InitBuffer(pipeDstBuf_[k], outEach);
                pipeSrcLocal_[k] = pipeSrcBuf_[k].Get<T1>();
                pipeDstLocal_[k] = pipeDstBuf_[k].Get<T2>();
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (usePipeline_) {
            ProcessPipeline();
        } else {
            ProcessSerial();
        }
    }

private:
    // Original single-buffer flow: every tile runs MTE2 -> V -> MTE3 with full drains in between.
    __aicore__ inline void ProcessSerial()
    {
        int64_t rowLoop = this->GetAlign(this->currentBlockRowFactor_, this->ubRowFactor_) / this->ubRowFactor_;
        int64_t colLoop = this->GetAlign(this->currentBlockColFactor_, this->ubColFactor_) / this->ubColFactor_;
        int64_t rowTail = this->currentBlockRowFactor_ % this->ubRowFactor_;
        int64_t colTail = this->currentBlockColFactor_ % this->ubColFactor_;

        uint64_t buf[SHAPE_ADDR_BUF_LEN];
        this->desc_.SetShapeAddr(buf); // 用于获取shape信息

        for (int64_t i = 0; i < rowLoop * colLoop; i++) {
            UbLoopInfo ubLoopInfo{};
            ubLoopInfo.ubRowGroup = i / colLoop;
            ubLoopInfo.ubColGroup = i % colLoop;
            ubLoopInfo.currentUbRowFactor = (rowTail != 0 && ubLoopInfo.ubRowGroup == rowLoop - 1) ? rowTail :
                                                                                                     this->ubRowFactor_;
            ubLoopInfo.currentUbColFactor = (colTail != 0 && ubLoopInfo.ubColGroup == colLoop - 1) ? colTail :
                                                                                                     this->ubColFactor_;
            // 搬入&&计算
            CopyInAndCompute(ubLoopInfo);
            SetFlag<HardEvent::V_MTE3>(this->event_);
            WaitFlag<HardEvent::V_MTE3>(this->event_);
            // 搬出
            CopyOut(ubLoopInfo);
        }
    }

    __aicore__ inline void CopyInAndCompute(UbLoopInfo& ubLoopInfo)
    {
        int64_t localOffset = 0;
        int64_t totalCol = 0;
        ubLoopInfo.colStart = this->blockColGroup_ * this->blockColFactor_ + ubLoopInfo.ubColGroup * this->ubColFactor_;
        ubLoopInfo.rowStart = this->blockRowGroup_ * this->blockRowFactor_ + ubLoopInfo.ubRowGroup * this->ubRowFactor_;
        for (uint32_t i = 0; i < this->inputNum_; i++) {
            if (ubLoopInfo.totalUbCol >= ubLoopInfo.currentUbColFactor) {
                break;
            }
            TensorInfo tensorInfo{};
            this->srcGlobal_.SetGlobalBuffer(this->inputList_.template GetDataPtr<T1>(i));
            this->GetChunkInfo(i, tensorInfo);
            if (!this->IsTensorInRange(totalCol, ubLoopInfo, tensorInfo)) {
                totalCol += tensorInfo.tensorCol;
            } else {
                tensorInfo.chunkRow = tensorInfo.chunkDimSize / tensorInfo.chunkCol;
                tensorInfo.chunkRowAlign = this->GetAlign(tensorInfo.chunkDimSize, tensorInfo.chunkCol) /
                                           tensorInfo.chunkCol;
                this->SplitTensorDim0(totalCol, ubLoopInfo, tensorInfo);
                if (ubLoopInfo.rowStart >= tensorInfo.chunkRowAlign) {
                    tensorInfo.isZero = true;
                } else {
                    this->CopyInChunk(totalCol, localOffset, ubLoopInfo, tensorInfo);
                }
                // 计算
                Compute(ubLoopInfo, tensorInfo, totalCol, localOffset);
                ubLoopInfo.count++;
                ubLoopInfo.totalUbCol += tensorInfo.splitCol;
                totalCol += tensorInfo.tensorCol;
                localOffset += this->GetAlign(ubLoopInfo.currentUbRowFactor * tensorInfo.splitCol,
                                              this->srcEleUbBlock_);
            }

            if (ubLoopInfo.count > NUM_THIRTY_ONE) {
                // 32个tensor处理一次
                CopyOut(ubLoopInfo);
                localOffset = 0;
                ubLoopInfo.preCatCol += ubLoopInfo.totalUbCol;
                ubLoopInfo.totalUbCol = 0;
            }
        }
    }

    __aicore__ inline void Compute(const UbLoopInfo& ubLoopInfo, const TensorInfo& tensorInfo, int64_t totalCol,
                                   int64_t localOffset)
    {
        if (!tensorInfo.isZero) {
            SetFlag<HardEvent::MTE2_V>(this->event_);
            WaitFlag<HardEvent::MTE2_V>(this->event_);
        }
        ConvertPiece(ubLoopInfo, tensorInfo, totalCol, localOffset);
        SetFlag<HardEvent::V_MTE3>(this->event_);
        WaitFlag<HardEvent::V_MTE3>(this->event_);
    }

    __aicore__ inline void CopyOut(const UbLoopInfo& ubLoopInfo)
    {
        uint16_t blockCount = ubLoopInfo.currentUbRowFactor;
        uint32_t blockLen = ubLoopInfo.totalUbCol * sizeof(T2);
        uint32_t dstStride = (this->outputCol_ - ubLoopInfo.totalUbCol) * sizeof(T2);
        uint32_t srcStride = (this->GetAlign(ubLoopInfo.currentUbColFactor, this->dstEleUbBlock_) -
                              this->GetAlign(ubLoopInfo.totalUbCol, this->dstEleUbBlock_)) /
                             this->dstEleUbBlock_;
        DataCopyExtParams copyParamsOut{blockCount, blockLen, srcStride, dstStride, 0};
        int64_t dstOffset = ubLoopInfo.ubRowGroup * this->ubRowFactor_ * this->outputCol_ +
                            ubLoopInfo.ubColGroup * this->ubColFactor_ + ubLoopInfo.preCatCol;

        DataCopyPad(this->dstGlobal_[dstOffset], this->dstLocal_, copyParamsOut);
        SetFlag<HardEvent::MTE3_MTE2>(this->event_);
        WaitFlag<HardEvent::MTE3_MTE2>(this->event_);
        SetFlag<HardEvent::MTE3_V>(this->event_);
        WaitFlag<HardEvent::MTE3_V>(this->event_);
    }
    // Compute
    __aicore__ inline void DoCopyCatVF(__ubuf__ T2* dstAddr, __ubuf__ T1* srcAddr, uint16_t rowLoop, uint16_t colLoop,
                                       uint32_t tail, uint32_t rowStride)
    {
        uint32_t main = GetVRegSize() / sizeof(T1);
        uint32_t mainFP32 = GetVRegSize() / sizeof(T2);
        uint32_t tailFP32Fir = tail > mainFP32 ? mainFP32 : tail;
        uint32_t tailFP32Sec = tail - tailFP32Fir;
        AscendC::Reg::UnalignReg u0;
        AscendC::Reg::UnalignReg uReg;
        AscendC::Reg::RegTensor<T1> srcReg0;
        AscendC::Reg::RegTensor<T2> dstReg0;
        AscendC::Reg::RegTensor<T2> dstReg1;
        AscendC::Reg::MaskReg mask = AscendC::Reg::CreateMask<T1, AscendC::Reg::MaskPattern::ALL>();

        AscendC::Reg::DataCopyUnAlignPre(u0, srcAddr);
        for (uint16_t i = 0; i < rowLoop; i++) {
            auto curDstAddr = dstAddr + i * rowStride;
            for (uint16_t j = 0; j < colLoop; j++) {
                AscendC::Reg::DataCopyUnAlign(srcReg0, u0, srcAddr, main);
                if constexpr (std::is_same_v<T1, T2>) {
                    AscendC::Reg::DataCopyUnAlign(curDstAddr, srcReg0, uReg, main);
                } else if constexpr (std::is_same_v<T1, half> && std::is_same_v<T2, bfloat16_t>) {
                    AscendC::Reg::Cast<T2, T1, castTraithalf2bf>(dstReg0, srcReg0, mask);
                    AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, main);
                } else if constexpr (std::is_same_v<T1, bfloat16_t> && std::is_same_v<T2, half>) {
                    AscendC::Reg::Cast<T2, T1, castTraitbf2half>(dstReg0, srcReg0, mask);
                    AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, main);
                } else {
                    AscendC::Reg::Cast<T2, T1, castTraitZero>(dstReg0, srcReg0, mask);
                    AscendC::Reg::Cast<T2, T1, castTraitOne>(dstReg1, srcReg0, mask);
                    AscendC::Reg::Interleave(dstReg0, dstReg1, dstReg0, dstReg1);
                    AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, mainFP32);
                    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_STORE>();
                    AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg1, uReg, mainFP32);
                }
            }
            AscendC::Reg::DataCopyUnAlign(srcReg0, u0, srcAddr, tail);
            if constexpr (std::is_same_v<T1, T2>) {
                AscendC::Reg::DataCopyUnAlign(curDstAddr, srcReg0, uReg, tail);
            } else if constexpr (std::is_same_v<T1, half> && std::is_same_v<T2, bfloat16_t>) {
                AscendC::Reg::Cast<T2, T1, castTraithalf2bf>(dstReg0, srcReg0, mask);
                AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, tail);
            } else if constexpr (std::is_same_v<T1, bfloat16_t> && std::is_same_v<T2, half>) {
                AscendC::Reg::Cast<T2, T1, castTraitbf2half>(dstReg0, srcReg0, mask);
                AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, tail);
            } else {
                AscendC::Reg::Cast<T2, T1, castTraitZero>(dstReg0, srcReg0, mask);
                AscendC::Reg::Cast<T2, T1, castTraitOne>(dstReg1, srcReg0, mask);
                AscendC::Reg::Interleave(dstReg0, dstReg1, dstReg0, dstReg1);
                AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, tailFP32Fir);
                AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_STORE>();
                AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg1, uReg, tailFP32Sec);
            }
            AscendC::Reg::DataCopyUnAlignPost(curDstAddr, uReg, 0);
        }
    }

    __aicore__ inline void DoPadCatVF(__ubuf__ T2* dstAddr, uint16_t rowLoop, uint16_t colLoop, uint32_t main,
                                      uint32_t tail, uint32_t rowStride)
    {
        AscendC::Reg::UnalignReg uReg;
        AscendC::Reg::RegTensor<T2> dstReg0;

        // // 纯pad
        T2 scalarValue = 0;
        AscendC::Reg::Duplicate(dstReg0, scalarValue);
        for (uint16_t i = 0; i < rowLoop; i++) {
            auto curDstAddr = dstAddr + i * rowStride;
            for (uint16_t j = 0; j < colLoop; j++) {
                AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, main);
            }
            AscendC::Reg::DataCopyUnAlign(curDstAddr, dstReg0, uReg, tail);
            AscendC::Reg::DataCopyUnAlignPost(curDstAddr, uReg, 0);
        }
    }

    template <typename U>
    __aicore__ inline void DoScatterCatVF(__ubuf__ T2* dstAddr, __ubuf__ T1* srcAddr, uint16_t rowLoop, uint32_t rowNum,
                                          uint32_t rowNumTail, uint32_t srcLen, uint32_t rowStride)
    {
        // genarator index
        AscendC::Reg::RegTensor<U> v0;
        AscendC::Reg::RegTensor<U> v1;
        AscendC::Reg::RegTensor<U> v2;
        AscendC::Reg::RegTensor<U> v3;
        AscendC::Reg::RegTensor<U> v4;
        AscendC::Reg::RegTensor<U> v5;
        AscendC::Reg::RegTensor<U> index;
        AscendC::Reg::MaskReg p0 = AscendC::Reg::CreateMask<U, AscendC::Reg::MaskPattern::ALL>();
        AscendC::Reg::MaskReg p1 = AscendC::Reg::CreateMask<T1, AscendC::Reg::MaskPattern::ALL>();

        using regType = typename VciTypeGet<U>::T;
        AscendC::Reg::RegTensor<regType> tmp;
        AscendC::Reg::Arange(tmp, 0);
        v0 = (AscendC::Reg::RegTensor<U>&)tmp;
        AscendC::Reg::Duplicate(v1, srcLen, p0);
        AscendC::Reg::Div(v2, v0, v1, p0);
        AscendC::Reg::Muls(v3, v2, srcLen, p0);
        AscendC::Reg::Sub(v4, v0, v3, p0);
        AscendC::Reg::Muls(v5, v2, rowStride, p0);
        AscendC::Reg::Add(index, v4, v5, p0);

        AscendC::Reg::UnalignReg u0;
        AscendC::Reg::RegTensor<T1> srcReg0;
        AscendC::Reg::RegTensor<T1> srcReg1;
        AscendC::Reg::RegTensor<T1> srcReg2;
        AscendC::Reg::RegTensor<T2> dstReg0;

        uint32_t main = rowNum * srcLen;
        p0 = AscendC::Reg::UpdateMask<U>(main);
        AscendC::Reg::DataCopyUnAlignPre(u0, srcAddr);
        for (uint16_t i = 0; i < rowLoop; i++) {
            auto curDstAddr = dstAddr + i * rowNum * rowStride;
            AscendC::Reg::DataCopyUnAlign(srcReg0, u0, srcAddr, rowNum * srcLen);
            if constexpr (std::is_same_v<T1, T2>) {
                AscendC::Reg::DataCopyScatter(curDstAddr, srcReg0, index, p0);
            } else if constexpr (std::is_same_v<T1, half> && std::is_same_v<T2, bfloat16_t>) {
                AscendC::Reg::Cast<T2, T1, castTraithalf2bf>(dstReg0, srcReg0, p0);
                AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
            } else if constexpr (std::is_same_v<T1, bfloat16_t> && std::is_same_v<T2, half>) {
                AscendC::Reg::Cast<T2, T1, castTraitbf2half>(dstReg0, srcReg0, p0);
                AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
            } else {
                AscendC::Reg::Interleave(srcReg1, srcReg2, srcReg0, srcReg0);
                AscendC::Reg::Cast<T2, T1, castTraitZero>(dstReg0, srcReg1, p1);
                AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
            }
        }
        uint32_t tail = rowNumTail * srcLen;
        p0 = AscendC::Reg::UpdateMask<U>(tail);
        auto curDstAddr = dstAddr + rowLoop * rowNum * rowStride;
        AscendC::Reg::DataCopyUnAlign(srcReg0, u0, srcAddr, rowNumTail * srcLen);
        if constexpr (std::is_same_v<T1, T2>) {
            AscendC::Reg::DataCopyScatter(curDstAddr, srcReg0, index, p0);
        } else if constexpr (std::is_same_v<T1, half> && std::is_same_v<T2, bfloat16_t>) {
            AscendC::Reg::Cast<T2, T1, castTraithalf2bf>(dstReg0, srcReg0, p0);
            AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
        } else if constexpr (std::is_same_v<T1, bfloat16_t> && std::is_same_v<T2, half>) {
            AscendC::Reg::Cast<T2, T1, castTraitbf2half>(dstReg0, srcReg0, p0);
            AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
        } else {
            AscendC::Reg::Interleave(srcReg1, srcReg2, srcReg0, srcReg0);
            AscendC::Reg::Cast<T2, T1, castTraitZero>(dstReg0, srcReg1, p1);
            AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
        }
    }

    template <typename U>
    __aicore__ inline void DoScatterPadCatVF(__ubuf__ T2* dstAddr, uint16_t rowLoop, uint32_t rowNum,
                                             uint32_t rowNumTail, uint32_t srcLen, uint32_t rowStride)
    {
        AscendC::Reg::RegTensor<T2> dstReg0;
        // genarator index
        AscendC::Reg::RegTensor<U> v0;
        AscendC::Reg::RegTensor<U> v1;
        AscendC::Reg::RegTensor<U> v2;
        AscendC::Reg::RegTensor<U> v3;
        AscendC::Reg::RegTensor<U> v4;
        AscendC::Reg::RegTensor<U> v5;
        AscendC::Reg::RegTensor<U> index;
        AscendC::Reg::MaskReg p0 = AscendC::Reg::CreateMask<U, AscendC::Reg::MaskPattern::ALL>();

        using regType = typename VciTypeGet<U>::T;
        AscendC::Reg::RegTensor<regType> tmp;
        AscendC::Reg::Arange(tmp, 0);
        v0 = (AscendC::Reg::RegTensor<U>&)tmp;
        AscendC::Reg::Duplicate(v1, srcLen, p0);
        AscendC::Reg::Div(v2, v0, v1, p0);
        AscendC::Reg::Muls(v3, v2, srcLen, p0);
        AscendC::Reg::Sub(v4, v0, v3, p0);
        AscendC::Reg::Muls(v5, v2, rowStride, p0);
        AscendC::Reg::Add(index, v4, v5, p0);

        // 纯pad
        uint32_t main = rowNum * srcLen;
        p0 = AscendC::Reg::UpdateMask<U>(main);
        T2 scalarValue = 0;
        AscendC::Reg::Duplicate(dstReg0, scalarValue);
        for (uint16_t i = 0; i < rowLoop; i++) {
            auto curDstAddr = dstAddr + i * rowNum * rowStride;
            AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
        }
        uint32_t tail = rowNumTail * srcLen;
        p0 = AscendC::Reg::UpdateMask<U>(tail);
        auto curDstAddr = dstAddr + rowLoop * rowNum * rowStride;
        AscendC::Reg::DataCopyScatter(curDstAddr, dstReg0, index, p0);
    }

    template <bool IS_SCATTER = true>
    __aicore__ inline void CopyCatVF(const UbLoopInfo& ubLoopInfo, const TensorInfo& tensorInfo, int64_t totalCol,
                                     int64_t localOffset)
    {
        uint32_t srcLen = tensorInfo.splitCol;
        bool isSplit = tensorInfo.isSplit;

        // 无搬运&&完整搬运阶段参数
        uint32_t main = GetVRegSize() / sizeof(T1);
        uint32_t mainFP32 = GetVRegSize() / sizeof(T2);
        uint16_t colLoop = srcLen / main; // 一行需要几次循环
        uint32_t tail = srcLen - colLoop * main;
        // fp16/bf16 -> fp32
        uint16_t colLoopFP32 = srcLen / mainFP32; // 一行需要几次循环
        uint32_t tailFP32 = srcLen - colLoopFP32 * mainFP32;
        uint32_t tailFP32Fir = tail > mainFP32 ? mainFP32 : tail;
        uint32_t tailFP32Sec = tail - tailFP32Fir;
        uint32_t rowStride = this->GetAlign(ubLoopInfo.currentUbColFactor, this->dstEleUbBlock_);

        // 三个部分的行数
        uint16_t rowLoop0 = 0;
        uint16_t rowLoop1 = 0;
        uint16_t rowLoop2 = 0;
        // 部分pad情况下pad部分
#if __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202
        uint32_t colLen0 = 0;
        uint32_t colLen1 = 0;
        uint16_t colLoop1 = 0;
        uint32_t tailPad = 0;
#else
        uint16_t colLen0 = 0;
        uint16_t colLen1 = 0;
        uint16_t colLoop1 = 0;
        uint32_t tailPad = 0;
#endif

        if (ubLoopInfo.rowStart >= tensorInfo.chunkRowAlign) {
            // 无搬运，纯pad
            rowLoop2 = ubLoopInfo.currentUbRowFactor;
        } else if (ubLoopInfo.rowStart + ubLoopInfo.currentUbRowFactor < tensorInfo.chunkRowAlign) {
            // 完整搬运，无需pad
            rowLoop0 = ubLoopInfo.currentUbRowFactor;
        } else {
            // 部分搬运，需要pad
            rowLoop0 = tensorInfo.chunkRow - ubLoopInfo.rowStart;
            rowLoop1 = tensorInfo.chunkRowAlign - tensorInfo.chunkRow;
            rowLoop2 = ubLoopInfo.rowStart + ubLoopInfo.currentUbRowFactor - tensorInfo.chunkRowAlign;
            if (rowLoop1 > 0) {
                uint32_t remainderCol = (tensorInfo.chunkDimSize % tensorInfo.chunkCol) * tensorInfo.originCol;
                uint32_t blockLen = remainderCol > tensorInfo.startOffset ? remainderCol - tensorInfo.startOffset : 0;
                colLen0 = blockLen > srcLen ? srcLen : blockLen;
                colLen1 = srcLen - colLen0;
                colLoop1 = colLen1 / mainFP32;
                tailPad = colLen1 - colLoop1 * mainFP32;
            }
        }
        uint32_t rowNum = GetVRegSize() / sizeof(T2) / srcLen;
#if __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202
        if constexpr (IS_SCATTER) {
            if constexpr (std::is_same_v<T2, bfloat16_t> || std::is_same_v<T2, half>) {
                uint32_t rowNumSafe = srcLen < UINT16_LIMIT ? (UINT16_LIMIT - srcLen) / rowStride + 1 : rowNum;
                rowNum = rowNumSafe < rowNum ? rowNumSafe : rowNum;
                if (rowNum == 0) {
                    rowNum = 1;
                }
            }
        }
#endif
        uint16_t rowLoop00 = rowLoop0 / rowNum;
        uint32_t rowNumTailLoop0 = rowLoop0 - rowNum * rowLoop00;
        uint16_t rowLoop20 = rowLoop2 / rowNum;
        uint32_t rowNumTailLoop2 = rowLoop2 - rowNum * rowLoop20;

        uint32_t padLen = isSplit ? this->GetAlign(srcLen * rowLoop0, this->srcEleUbBlock_) - srcLen * rowLoop0 : 0;
        uint32_t dstOffset = totalCol + tensorInfo.startOffset - ubLoopInfo.colStart - ubLoopInfo.preCatCol;

        auto dstAddr = (__ubuf__ T2*)this->dstLocal_.GetPhyAddr() + dstOffset;
        auto srcAddr = (__ubuf__ T1*)this->srcLocal_.GetPhyAddr() + localOffset;

        __VEC_SCOPE__
        {
            if constexpr (IS_SCATTER) {
                if constexpr (std::is_same_v<T2, bfloat16_t> || std::is_same_v<T2, half>) {
                    // rowLoop0
                    DoScatterCatVF<uint16_t>(dstAddr, srcAddr, rowLoop00, rowNum, rowNumTailLoop0, srcLen, rowStride);
                    // rowLoop2
                    DoScatterPadCatVF<uint16_t>(dstAddr + (rowLoop0 + rowLoop1) * rowStride, rowLoop20, rowNum,
                                                rowNumTailLoop2, srcLen, rowStride);
                } else {
                    // rowLoop0
                    DoScatterCatVF<uint32_t>(dstAddr, srcAddr, rowLoop00, rowNum, rowNumTailLoop0, srcLen, rowStride);
                    // rowLoop2
                    DoScatterPadCatVF<uint32_t>(dstAddr + (rowLoop0 + rowLoop1) * rowStride, rowLoop20, rowNum,
                                                rowNumTailLoop2, srcLen, rowStride);
                }
            } else {
                // rowLoop0
                DoCopyCatVF(dstAddr, srcAddr, rowLoop0, colLoop, tail, rowStride);
                // rowLoop2
                DoPadCatVF(dstAddr + (rowLoop0 + rowLoop1) * rowStride, rowLoop2, colLoopFP32, mainFP32, tailFP32,
                           rowStride);
            }
            // rowLoop1
            DoCopyCatVF(dstAddr + rowLoop0 * rowStride, srcAddr + rowLoop0 * srcLen + padLen, rowLoop1, colLoop, tail,
                        rowStride);
            AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_STORE>();
            DoPadCatVF(dstAddr + rowLoop0 * rowStride + colLen0, rowLoop1, colLoop1, mainFP32, tailPad, rowStride);
        }
    }

    // Convert one piece whose input is already in this->srcLocal_. A complete single row of an
    // upcast takes one vector Cast; everything else keeps the register-level path.
    __aicore__ inline void ConvertPiece(const UbLoopInfo& ubLoopInfo, const TensorInfo& tensorInfo, int64_t totalCol,
                                        int64_t localOffset)
    {
        if constexpr (std::is_same_v<T2, float> && !std::is_same_v<T1, float>) {
            bool completeRow = ubLoopInfo.rowStart < tensorInfo.chunkRow &&
                               (ubLoopInfo.rowStart + 1 < tensorInfo.chunkRowAlign ||
                                tensorInfo.chunkRow == tensorInfo.chunkRowAlign);
            int64_t dstOffset = totalCol + tensorInfo.startOffset - ubLoopInfo.colStart - ubLoopInfo.preCatCol;
            // the vector Cast needs 32B aligned source and destination
            bool aligned = dstOffset % (UB_BLOCK_SIZE / sizeof(T2)) == 0 &&
                           localOffset % (UB_BLOCK_SIZE / sizeof(T1)) == 0;
            if (ubLoopInfo.currentUbRowFactor == 1 && completeRow && aligned) {
                AscendC::Cast(this->dstLocal_[dstOffset], this->srcLocal_[localOffset], RoundMode::CAST_NONE,
                              static_cast<int32_t>(tensorInfo.splitCol));
                return;
            }
        }
        if (tensorInfo.splitCol > GetVRegSize() / sizeof(T2) / NUM_TWO || ubLoopInfo.currentUbRowFactor < HALF) {
            CopyCatVF<false>(ubLoopInfo, tensorInfo, totalCol, localOffset);
        } else {
            CopyCatVF<true>(ubLoopInfo, tensorInfo, totalCol, localOffset);
        }
    }

    __aicore__ inline void InitTileInfo(UbLoopInfo& ubLoopInfo, int64_t tileIdx, int64_t rowLoop, int64_t colLoop,
                                        int64_t rowTail, int64_t colTail)
    {
        ubLoopInfo = UbLoopInfo{};
        ubLoopInfo.ubRowGroup = tileIdx / colLoop;
        ubLoopInfo.ubColGroup = tileIdx % colLoop;
        ubLoopInfo.currentUbRowFactor = (rowTail != 0 && ubLoopInfo.ubRowGroup == rowLoop - 1) ? rowTail :
                                                                                                 this->ubRowFactor_;
        ubLoopInfo.currentUbColFactor = (colTail != 0 && ubLoopInfo.ubColGroup == colLoop - 1) ? colTail :
                                                                                                 this->ubColFactor_;
    }

    // Issue the input copies of one tile and record its tensor pieces for the vector pass.
    __aicore__ inline void CopyInPipe(UbLoopInfo& ubLoopInfo, PipePiece* pieces, int64_t& pieceNum)
    {
        int64_t localOffset = 0;
        int64_t totalCol = 0;
        pieceNum = 0;
        ubLoopInfo.colStart = this->blockColGroup_ * this->blockColFactor_ + ubLoopInfo.ubColGroup * this->ubColFactor_;
        ubLoopInfo.rowStart = this->blockRowGroup_ * this->blockRowFactor_ + ubLoopInfo.ubRowGroup * this->ubRowFactor_;

        for (uint32_t i = 0; i < this->inputNum_; i++) {
            if (ubLoopInfo.totalUbCol >= ubLoopInfo.currentUbColFactor) {
                break;
            }
            TensorInfo tensorInfo{};
            this->srcGlobal_.SetGlobalBuffer(this->inputList_.template GetDataPtr<T1>(i));
            this->GetChunkInfo(i, tensorInfo);
            if (!this->IsTensorInRange(totalCol, ubLoopInfo, tensorInfo)) {
                totalCol += tensorInfo.tensorCol;
            } else {
                tensorInfo.chunkRow = tensorInfo.chunkDimSize / tensorInfo.chunkCol;
                tensorInfo.chunkRowAlign = this->GetAlign(tensorInfo.chunkDimSize, tensorInfo.chunkCol) /
                                           tensorInfo.chunkCol;
                this->SplitTensorDim0(totalCol, ubLoopInfo, tensorInfo);
                if (ubLoopInfo.rowStart >= tensorInfo.chunkRowAlign) {
                    tensorInfo.isZero = true;
                } else {
                    this->CopyInChunk(totalCol, localOffset, ubLoopInfo, tensorInfo);
                }
                // The host only turns on the pipeline when a tile has at most NUM_THIRTY_ONE pieces.
                if (pieceNum <= NUM_THIRTY_ONE) {
                    pieces[pieceNum].tensorInfo = tensorInfo;
                    pieces[pieceNum].totalCol = totalCol;
                    pieces[pieceNum].localOffset = localOffset;
                    pieceNum++;
                }
                ubLoopInfo.count++;
                ubLoopInfo.totalUbCol += tensorInfo.splitCol;
                totalCol += tensorInfo.tensorCol;
                localOffset += this->GetAlign(ubLoopInfo.currentUbRowFactor * tensorInfo.splitCol,
                                              this->srcEleUbBlock_);
            }
        }
    }

    // Convert all recorded pieces of the tile whose input is already in this->srcLocal_.
    __aicore__ inline void ComputePipe(const UbLoopInfo& ubLoopInfo, const PipePiece* pieces, int64_t pieceNum)
    {
        for (int64_t j = 0; j < pieceNum; j++) {
            ConvertPiece(ubLoopInfo, pieces[j].tensorInfo, pieces[j].totalCol, pieces[j].localOffset);
        }
    }

    // Send one tile; the caller pairs the flags, no drain here.
    __aicore__ inline void CopyOutPipe(const UbLoopInfo& ubLoopInfo)
    {
        uint16_t blockCount = ubLoopInfo.currentUbRowFactor;
        uint32_t blockLen = ubLoopInfo.totalUbCol * sizeof(T2);
        uint32_t dstStride = (this->outputCol_ - ubLoopInfo.totalUbCol) * sizeof(T2);
        uint32_t srcStride = (this->GetAlign(ubLoopInfo.currentUbColFactor, this->dstEleUbBlock_) -
                              this->GetAlign(ubLoopInfo.totalUbCol, this->dstEleUbBlock_)) /
                             this->dstEleUbBlock_;
        DataCopyExtParams copyParamsOut{blockCount, blockLen, srcStride, dstStride, 0};
        int64_t dstOffset = ubLoopInfo.ubRowGroup * this->ubRowFactor_ * this->outputCol_ +
                            ubLoopInfo.ubColGroup * this->ubColFactor_ + ubLoopInfo.preCatCol;

        DataCopyPad(this->dstGlobal_[dstOffset], this->dstLocal_, copyParamsOut);
    }

    // Tiles alternate between PIPE_DEPTH UB buffer sets. For tile i (slot = i % PIPE_DEPTH) the scalar code
    // issues, in order:
    //   V    : wait for the input of tile i and for MTE3 having sent tile i - PIPE_DEPTH, then convert
    //   MTE3 : wait for V of tile i, then send tile i
    //   MTE2 : fetch tile i + 1 into the other slot, which only waits for V having read that slot
    // The three pipes overlap: MTE2 (tile i + 1), V (tile i) and MTE3 (tile i) may run concurrently.
    __aicore__ inline void ProcessPipeline()
    {
        int64_t rowLoop = this->GetAlign(this->currentBlockRowFactor_, this->ubRowFactor_) / this->ubRowFactor_;
        int64_t colLoop = this->GetAlign(this->currentBlockColFactor_, this->ubColFactor_) / this->ubColFactor_;
        int64_t rowTail = this->currentBlockRowFactor_ % this->ubRowFactor_;
        int64_t colTail = this->currentBlockColFactor_ % this->ubColFactor_;
        int64_t tileNum = rowLoop * colLoop;

        uint64_t buf[SHAPE_ADDR_BUF_LEN];
        this->desc_.SetShapeAddr(buf); // 用于获取shape信息

        UbLoopInfo tileInfo[PIPE_DEPTH];
        PipePiece pieces[NUM_THIRTY_ONE + 1];
        int64_t pieceNum = 0;
        if (tileNum > 0) {
            InitTileInfo(tileInfo[0], 0, rowLoop, colLoop, rowTail, colTail);
            this->srcLocal_ = pipeSrcLocal_[0];
            CopyInPipe(tileInfo[0], pieces, pieceNum);
        }
        for (int64_t i = 0; i < tileNum; i++) {
            int64_t slot = i % PIPE_DEPTH;
            int64_t nextSlot = (i + 1) % PIPE_DEPTH;
            bool hasNext = (i + 1 < tileNum);
            TEventID eventId = static_cast<TEventID>(slot);
            TEventID nextId = static_cast<TEventID>(nextSlot);
            this->srcLocal_ = pipeSrcLocal_[slot];
            this->dstLocal_ = pipeDstLocal_[slot];

            // V: convert tile i once its input has arrived and its output buffer is free
            SetFlag<HardEvent::MTE2_V>(eventId);
            WaitFlag<HardEvent::MTE2_V>(eventId);
            if (i >= PIPE_DEPTH) {
                // the output buffer of this slot was sent by MTE3 when it processed tile i - PIPE_DEPTH
                WaitFlag<HardEvent::MTE3_V>(eventId);
            }
            ComputePipe(tileInfo[slot], pieces, pieceNum);
            SetFlag<HardEvent::V_MTE3>(eventId);
            SetFlag<HardEvent::V_MTE2>(eventId);

            // MTE3: send tile i
            WaitFlag<HardEvent::V_MTE3>(eventId);
            CopyOutPipe(tileInfo[slot]);
            SetFlag<HardEvent::MTE3_V>(eventId);

            // MTE2: fetch tile i + 1; it only waits for V having read the buffers of that slot
            if (hasNext) {
                if (i + 1 >= PIPE_DEPTH) {
                    WaitFlag<HardEvent::V_MTE2>(nextId);
                }
                InitTileInfo(tileInfo[nextSlot], i + 1, rowLoop, colLoop, rowTail, colTail);
                this->srcLocal_ = pipeSrcLocal_[nextSlot];
                CopyInPipe(tileInfo[nextSlot], pieces, pieceNum);
            }
        }
        if (tileNum > 0) {
            // Pair the flags raised for the last tile: MTE3 has sent it and V has released its input.
            TEventID eventId = static_cast<TEventID>((tileNum - 1) % PIPE_DEPTH);
            WaitFlag<HardEvent::MTE3_V>(eventId);
            WaitFlag<HardEvent::V_MTE2>(eventId);
        }
        if (tileNum > 1) {
            // The second-to-last tile raised the same two flags for its slot. The iteration that
            // would have consumed them by reusing the slot never runs, so pair them here too;
            // a flag left set would be seen by the next kernel launched on this core.
            TEventID eventId = static_cast<TEventID>((tileNum - 2) % PIPE_DEPTH);
            WaitFlag<HardEvent::MTE3_V>(eventId);
            WaitFlag<HardEvent::V_MTE2>(eventId);
        }
    }

private:
    bool usePipeline_{false};
    TBuf<AscendC::TPosition::VECCALC> pipeSrcBuf_[PIPE_DEPTH];
    TBuf<AscendC::TPosition::VECCALC> pipeDstBuf_[PIPE_DEPTH];
    LocalTensor<T1> pipeSrcLocal_[PIPE_DEPTH];
    LocalTensor<T2> pipeDstLocal_[PIPE_DEPTH];
};
#endif // _CHUNK_CAT_ARCH35_H_
