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
 * \file transpose_n_last_small.h
 * \brief TK_N_LAST_SMALL(10014): 三/四维尾轴不变统一搬运（专为小 shape）
 *
 * 静态 Tensor + Mutex 双缓冲。本模板专为小 shape，shape 相关中间量一律用 int32/uint32，
 * 节省计算开销。保持"类定义 + 类外函数体定义"结构，便于对比差异。
 */
#ifndef TRANSPOSE_N_LAST_SMALL_H
#define TRANSPOSE_N_LAST_SMALL_H

#include "transpose_base.h"

namespace Transpose {
class TransposeNLastSmall {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, __tiling_data_ptr__ TransposeNLastSmallTilingData* data);
    __aicore__ inline void Process();

private:
    // 单块路径每核仅搬运 1 块，交换 a/tileB 维度会引入 UB srcStride 跳读；
    // Ascend 950 实测行宽 >= 256B 时单行突发已足够高效，仅在 < 256B 极短行场景合并连续写回。
    static constexpr uint32_t SINGLE_BLOCK_COALESCE_ROW_BYTES = 256U;
    // 多块路径跨多 tile 连续写回 GM，按 Ascend 950 512B 缓存行粒度，
    // 行宽 < 512B 易触发部分缓存行 RMW 放大，因此阈值取 512B。
    static constexpr uint32_t MULTI_BLOCK_COALESCE_ROW_BYTES = 512U;

    __aicore__ inline void CopySingleBlock(GM_ADDR x, GM_ADDR y,
                                           __tiling_data_ptr__ TransposeNLastSmallTilingData* data, uint32_t core,
                                           uint32_t srcLoopStride);
    __aicore__ inline void InitTiles(uint32_t core);
    template <bool SingleOuter>
    __aicore__ inline void ProcessTiles(uint32_t bufferOffset);
    template <AscendC::MutexID mutexId, bool SingleOuter>
    __aicore__ inline void CopyTile(uint32_t outerCount, uint32_t aTile, uint32_t bTile, uint32_t cTile,
                                    uint32_t srcBase, uint32_t dstBase, AscendC::LocalTensor<uint8_t>& local,
                                    AscendC::GlobalTensor<uint8_t>& input, AscendC::GlobalTensor<uint8_t>& output);

    GM_ADDR x_ = nullptr;
    GM_ADDR y_ = nullptr;
    __tiling_data_ptr__ TransposeNLastSmallTilingData* data_ = nullptr;
    uint32_t rowBytes_ = 0U;
    uint32_t srcTileStride_ = 0U;
    uint32_t dstTileStride_ = 0U;
    uint32_t aTiles_ = 0U;
    uint32_t srcOuterStride_ = 0U;
    uint32_t dstOuterStride_ = 0U;
    uint32_t outAStride_ = 0U;
    uint32_t outBStride_ = 0U;
    uint32_t tileA_ = 0U;
    uint32_t tailA_ = 0U;
    uint32_t tileB_ = 0U;
    uint32_t tailB_ = 0U;
    uint32_t bTiles_ = 0U;
    uint32_t cTiles_ = 0U;
    uint32_t tileBytes_ = 0U;
    uint32_t outerTiles_ = 0U;
    uint32_t tileOuter_ = 0U;
    uint32_t tailOuter_ = 0U;
    uint32_t start_ = 0U;
    uint32_t count_ = 0U;
};

__aicore__ inline void TransposeNLastSmall::Init(GM_ADDR x, GM_ADDR y,
                                                 __tiling_data_ptr__ TransposeNLastSmallTilingData* data)
{
    x_ = x;
    y_ = y;
    data_ = data;
}

__aicore__ inline void TransposeNLastSmall::Process()
{
    const uint32_t core = AscendC::GetBlockIdx();
    if (data_ == nullptr || core >= static_cast<uint32_t>(GetBlockNum())) {
        return;
    }
    const uint32_t srcLoopStride = data_->srcLoopStrideBytes;
    if (srcLoopStride != 0) {
        CopySingleBlock(x_, y_, data_, core, srcLoopStride);
    } else {
        InitTiles(core);
        if (tileOuter_ == 1) {
            ProcessTiles<true>(data_->bufferOffset);
        } else {
            ProcessTiles<false>(data_->bufferOffset);
        }
    }
}

__aicore__ inline void TransposeNLastSmall::CopySingleBlock(GM_ADDR x, GM_ADDR y,
                                                            __tiling_data_ptr__ TransposeNLastSmallTilingData* data,
                                                            uint32_t core, uint32_t srcLoopStride)
{
    using namespace AscendC;
    const bool tail = core + 1 == static_cast<uint32_t>(GetBlockNum());
    const uint32_t a = tail ? data->tailA : data->tileA;
    const uint32_t bytes = tail ? data->tailSrcBytes : data->srcTileStride;
    GlobalTensor<uint8_t> input;
    GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x) + core * data->srcTileStride);
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y) + core * data->dstTileStride);
    LocalTensor<uint8_t> local(TPosition::VECIN, 0, data->srcTileStride);
    DataCopyExtParams copyIn{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    Mutex::Lock<PIPE_MTE2>(0);
#if defined(__DAV_920R1__) || defined(__DAV_920R2__)
    DataCopyPad(local, input, copyIn, pad, true);
#else
    DataCopyPad(local, input, copyIn, pad);
#endif
    Mutex::Unlock<PIPE_MTE2>(0);
    Mutex::Lock<PIPE_MTE3>(0);
    if (a > 1 && data->rowBytes < SINGLE_BLOCK_COALESCE_ROW_BYTES &&
        a <= TransposeNLastSmallTilingData::MAX_BLOCK_COUNT) {
        // 单块极短行（< 256B）：将输出连续的 a 维换入 DataCopyPad 突发写出以合并 GM 写事务。
        LoopModeParams loop{data->tileB, 1, data->rowBytes, data->outDstStrideBytes + data->rowBytes, 0, 0};
        SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
        const uint32_t srcGapBlocks = (srcLoopStride > data->rowBytes) ?
                                          (srcLoopStride - data->rowBytes) / static_cast<uint32_t>(BLOCK_SIZE_BYTE) :
                                          0U;
        DataCopyExtParams copyOut{static_cast<uint16_t>(a), data->rowBytes, srcGapBlocks, 0, 0};
        DataCopyPad(output, local, copyOut);
    } else {
        LoopModeParams loop{a, 1, srcLoopStride, data->rowBytes, 0, 0};
        SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
        DataCopyExtParams copyOut{data->tileB, data->rowBytes, 0, data->outDstStrideBytes, 0};
        DataCopyPad(output, local, copyOut);
    }
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    Mutex::Unlock<PIPE_MTE3>(0);
}

__aicore__ inline void TransposeNLastSmall::InitTiles(uint32_t core)
{
    rowBytes_ = data_->rowBytes;
    srcTileStride_ = data_->srcTileStride;
    dstTileStride_ = data_->dstTileStride;
    outBStride_ = data_->outDstStrideBytes + rowBytes_;
    aTiles_ = data_->aTiles;
    srcOuterStride_ = data_->srcOuterStride;
    dstOuterStride_ = srcOuterStride_ != 0 ? data_->dstOuterStride : 0;
    outAStride_ = srcOuterStride_ != 0 ? data_->dstAStride : rowBytes_;
    tileA_ = data_->tileA;
    tailA_ = data_->tailA;
    tileB_ = data_->tileB;
    tailB_ = data_->tailB;
    bTiles_ = data_->bTiles;
    cTiles_ = data_->cTiles;
    tileBytes_ = data_->tileBytes;
    outerTiles_ = data_->outerTiles;
    tileOuter_ = data_->tileOuter;
    tailOuter_ = data_->tailOuter;
    const uint32_t blocks = data_->blocksPerCore;
    const uint32_t extra = data_->extraBlocks;
    start_ = core * blocks + (core < extra ? core : extra);
    count_ = blocks + (core < extra ? 1 : 0);
}

template <bool SingleOuter>
__aicore__ inline void TransposeNLastSmall::ProcessTiles(uint32_t bufferOffset)
{
    AscendC::GlobalTensor<uint8_t> input;
    AscendC::GlobalTensor<uint8_t> output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(x_));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(y_));
    AscendC::LocalTensor<uint8_t> local[BUFFER_NUM]{
        AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECIN, 0, bufferOffset),
        AscendC::LocalTensor<uint8_t>(AscendC::TPosition::VECIN, bufferOffset, bufferOffset)};
    if (aTiles_ == 0U || bTiles_ == 0U || cTiles_ == 0U) {
        return;
    }
    const uint32_t bcTiles = bTiles_ * cTiles_;
    const uint32_t innerTiles = aTiles_ * bcTiles;
    uint32_t o = start_ / innerTiles;
    const uint32_t rem = start_ % innerTiles;
    uint32_t a = rem / bcTiles;
    const uint32_t rowRem = rem % bcTiles;
    uint32_t b = rowRem / cTiles_;
    uint32_t c = rowRem % cTiles_;
    const uint32_t srcStep = SingleOuter ? srcOuterStride_ : tileOuter_ * srcOuterStride_;
    const uint32_t dstStep = SingleOuter ? dstOuterStride_ : tileOuter_ * dstOuterStride_;
    uint32_t srcBase = o * srcStep;
    uint32_t dstBase = o * dstStep;
    for (uint32_t index = 0; index < count_; ++index) {
        const uint32_t outerCount = SingleOuter ? 1 : ((o + 1 == outerTiles_) ? tailOuter_ : tileOuter_);
        if ((index & 1) == 0) {
            CopyTile<0, SingleOuter>(outerCount, a, b, c, srcBase, dstBase, local[0], input, output);
        } else {
            CopyTile<1, SingleOuter>(outerCount, a, b, c, srcBase, dstBase, local[1], input, output);
        }
        if (++c == cTiles_) {
            c = 0;
            if (++b == bTiles_) {
                b = 0;
                if (++a == aTiles_) {
                    a = 0;
                    ++o;
                    srcBase += srcStep;
                    dstBase += dstStep;
                }
            }
        }
    }
}

template <AscendC::MutexID mutexId, bool SingleOuter>
__aicore__ inline void TransposeNLastSmall::CopyTile(uint32_t outerCount, uint32_t aTile, uint32_t bTile,
                                                     uint32_t cTile, uint32_t srcBase, uint32_t dstBase,
                                                     AscendC::LocalTensor<uint8_t>& local,
                                                     AscendC::GlobalTensor<uint8_t>& input,
                                                     AscendC::GlobalTensor<uint8_t>& output)
{
    using namespace AscendC;
    const uint32_t dstA = aTile * dstTileStride_;
    const uint32_t bStart = bTile * tileB_;
    const uint32_t column = cTile * tileBytes_;
    const uint32_t aCount = aTile + 1 == aTiles_ ? tailA_ : tileA_;
    const uint32_t bCount = bTile + 1 == bTiles_ ? tailB_ : tileB_;
    const uint32_t remainBytes = (rowBytes_ > column) ? (rowBytes_ - column) : 0U;
    const uint32_t bytes = (tileBytes_ < remainBytes) ? tileBytes_ : remainBytes;
    const uint32_t blkBytes = static_cast<uint32_t>(BLOCK_SIZE_BYTE);
    const uint32_t alignedBytes = Ops::Base::CeilAlign(bytes, blkBytes);
    const uint32_t rows = outerCount * aCount * bCount;
    const uint32_t src = srcBase + aTile * srcTileStride_ + bStart * rowBytes_ + column;
    const uint32_t dst = dstBase + bStart * outBStride_ + dstA + column;
    DataCopyExtParams copyIn{static_cast<uint16_t>(bytes == alignedBytes ? 1 : rows),
                             bytes == alignedBytes ? rows * bytes : bytes, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    Mutex::Lock<PIPE_MTE2>(mutexId);
#if defined(__DAV_920R1__) || defined(__DAV_920R2__)
    DataCopyPad(local, input[src], copyIn, pad, true);
#else
    DataCopyPad(local, input[src], copyIn, pad);
#endif
    Mutex::Unlock<PIPE_MTE2>(mutexId);
    Mutex::Lock<PIPE_MTE3>(mutexId);
    const uint32_t bUbBytes = bCount * alignedBytes;
    const uint32_t planeUbBytes = aCount * bUbBytes;
    const uint32_t blkStride = alignedBytes / blkBytes;
    if (outAStride_ == bytes && aCount > 1 && bytes < MULTI_BLOCK_COALESCE_ROW_BYTES) {
        // 多块场景小于 512B 缓存行且输出 a 维连续：将 a 维合并为单次 DataCopyPad 突发写出，dstStride=0 合并 GM 写事务。
        LoopModeParams loop{bCount, outerCount, alignedBytes, outBStride_, planeUbBytes, dstOuterStride_};
        SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
        const uint32_t gapBlocks = (bCount > 0U) ? ((bCount - 1U) * blkStride) : 0U;
        DataCopyExtParams copyOut{static_cast<uint16_t>(aCount), bytes, gapBlocks, 0, 0};
        DataCopyPad(output[dst], local, copyOut);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    } else if (!SingleOuter && dstOuterStride_ == bytes && outerCount > 1) {
        // 四维 [2,1,0,3] 输出 outer 维连续：将 outer 维合并为单次 DataCopyPad 突发写出，dstStride=0。
        LoopModeParams loop{bCount, aCount, alignedBytes, outBStride_, bUbBytes, outAStride_};
        SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
        const uint32_t abCount = aCount * bCount;
        const uint32_t gapBlocks = (abCount > 0U) ? ((abCount - 1U) * blkStride) : 0U;
        DataCopyExtParams copyOut{static_cast<uint16_t>(outerCount), bytes, gapBlocks, 0, 0};
        DataCopyPad(output[dst], local, copyOut);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    } else if constexpr (SingleOuter) {
        DataCopyExtParams copyOut{1, bytes, 0, 0, 0};
        if (aCount == 1 && bCount == 1) {
            DataCopyPad(output[dst], local, copyOut);
        } else {
            LoopModeParams loop{bCount, aCount, alignedBytes, outBStride_, bUbBytes, outAStride_};
            SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
            DataCopyPad(output[dst], local, copyOut);
            ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        }
    } else {
        LoopModeParams loop{aCount, outerCount, bUbBytes, outAStride_, planeUbBytes, dstOuterStride_};
        SetLoopModePara(loop, DataCopyMVType::UB_TO_OUT);
        const uint32_t dstGapBytes = (bCount <= 1U || outBStride_ <= bytes) ? 0U : (outBStride_ - bytes);
        DataCopyExtParams copyOut{static_cast<uint16_t>(bCount), bytes, 0, dstGapBytes, 0};
        DataCopyPad(output[dst], local, copyOut);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }
    Mutex::Unlock<PIPE_MTE3>(mutexId);
}

} // namespace Transpose

#endif // TRANSPOSE_N_LAST_SMALL_H
