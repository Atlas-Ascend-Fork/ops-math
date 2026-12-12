/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#ifndef SLICE_LAST_DIM_H
#define SLICE_LAST_DIM_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "slice_last_dim_tiling_data.h"
#include "slice_last_dim_tiling_key.h"

namespace NsSliceLastDim {
using namespace AscendC;
using namespace Ops::Base;

constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t UB_BLOCK_BYTES = Ops::Base::GetUbBlockSize();

template <typename T, uint8_t CopyMode, uint8_t UbAxis>
class SliceLastDim {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const SliceLastDimTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void DoCopyIn(int64_t bufOff, int64_t idx);
    __aicore__ inline void DoCopyOut(int64_t bufOff, int64_t idx);

    TPipe pipe_;
    TBuf<TPosition::VECCALC> ubBuffer_;
    TBuf<TPosition::VECCALC> gatherOffBuf_;
    TBuf<TPosition::VECCALC> gatherOutBuf_;
    GlobalTensor<T> xGm_, yGm_;
    const SliceLastDimTilingData* td_{nullptr};

    int64_t alignedW_{0};
    int64_t pingpongOff_{0};

    // Rows covered by one Gather sub-chunk (b8 uses a 16-bit byte-offset window).
    int64_t gatherSubRows_{SLICE_LAST_DIM_GATHER_SUB_ROWS};
    // Offset-table rows actually allocated (128-entry granularity of Level-2 Gather).
    int64_t gatherOffRows_{SLICE_LAST_DIM_GATHER_SUB_ROWS};
    // Scalar-written offset table must be visible to the vector Gather once.
    event_t evtOffsetReady_{};
    bool offsetSynced_{false};
};

template <typename T, uint8_t CopyMode, uint8_t UbAxis>
__aicore__ inline void SliceLastDim<T, CopyMode, UbAxis>::Init(GM_ADDR x, GM_ADDR y,
                                                               const SliceLastDimTilingData* tilingData)
{
    td_ = tilingData;
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
    pingpongOff_ = td_->bufferSize / sizeof(T);
    pipe_.InitBuffer(ubBuffer_, td_->bufferSize * BUFFER_NUM);

    if constexpr (UbAxis == SLICE_LAST_DIM_UB_AXIS_0) {
        alignedW_ = CeilAlign(td_->lastDimOut * static_cast<int64_t>(sizeof(T)), UB_BLOCK_BYTES);
    } else {
        alignedW_ = 0;
    }

    if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
        // Gather-based extraction workspace: uint32 byte offsets + compacted output.
        // Size both buffers by the rows this kernel can actually gather at once:
        // min(GATHER_SUB_ROWS, ubFactor, outerSize). Tiling reserves the same worst
        // case in the UB budget, so 64-bit dtypes cannot overflow UB.
        int64_t maxChunkRows = td_->outerSize;
        if (maxChunkRows > static_cast<int64_t>(td_->ubFactor)) {
            maxChunkRows = static_cast<int64_t>(td_->ubFactor);
        }
        if (maxChunkRows > static_cast<int64_t>(SLICE_LAST_DIM_GATHER_SUB_ROWS)) {
            maxChunkRows = static_cast<int64_t>(SLICE_LAST_DIM_GATHER_SUB_ROWS);
        }
        if constexpr (sizeof(T) == 1) {
            // b8 Gather uses a 16-bit byte-offset window relative to the sub-chunk base.
            int64_t maxRowsByWindow = SLICE_LAST_DIM_GATHER_B8_WINDOW_BYTES / td_->lastDimIn;
            if (maxRowsByWindow < 1) {
                maxRowsByWindow = 1;
            }
            if (maxChunkRows > maxRowsByWindow) {
                maxChunkRows = maxRowsByWindow;
            }
        }
        gatherSubRows_ = (maxChunkRows > 0) ? maxChunkRows : 1;
        // Level-2 Gather loads the offset table in fixed vectors per repeat (b8/b16:
        // 2x64 = 128 entries, b32: 64, b64: 32). Cover whole 128-entry groups even when
        // the sub-chunk is shorter; pad with zero offsets (masked lanes).
        gatherOffRows_ = ((gatherSubRows_ + SLICE_LAST_DIM_GATHER_OFFSET_ALIGN_ROWS - 1) /
                          SLICE_LAST_DIM_GATHER_OFFSET_ALIGN_ROWS) *
                         SLICE_LAST_DIM_GATHER_OFFSET_ALIGN_ROWS;
        pipe_.InitBuffer(gatherOffBuf_, gatherOffRows_ * static_cast<int64_t>(sizeof(uint32_t)));
        pipe_.InitBuffer(gatherOutBuf_, gatherOffRows_ * static_cast<int64_t>(sizeof(T)));
        LocalTensor<uint32_t> offLocal = gatherOffBuf_.Get<uint32_t>();
        // Pattern per row r: (r * lastDimIn + start) * sizeof(T) — the Gather instruction
        // interprets the offset table as BYTE offsets (the hardware shifts right by the
        // element-size log2 to derive its element index). Byte offsets coincide with
        // element indices only for 8-bit types. Offsets are relative to each sub-chunk
        // base (passed through srcBaseOffset), keeping the b8 index inside 64 KiB.
        for (int64_t r = 0; r < gatherOffRows_; ++r) {
            uint32_t offset = 0U;
            if (r < gatherSubRows_) {
                offset = static_cast<uint32_t>((r * td_->lastDimIn + td_->start) * static_cast<int64_t>(sizeof(T)));
            }
            offLocal.SetValue(static_cast<uint32_t>(r), offset);
        }
    }
}

template <typename T, uint8_t CopyMode, uint8_t UbAxis>
__aicore__ inline void SliceLastDim<T, CopyMode, UbAxis>::DoCopyIn(int64_t bufOff, int64_t idx)
{
    LocalTensor<T> ubLocal = ubBuffer_.Get<T>();
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_MEMCPY) {
        // Memcpy fast path: contiguous 1D copy, no padding, no NdDma.
        // Tiling only selects this mode when lastDimIn == lastDimOut and either
        // stride == 1 or lastDimOut == 1, which forces start == 0; the explicit
        // td_->start term below is defensive only.
        int64_t rowStart = idx * td_->ubFactor;
        int64_t rowCount = td_->outerSize - rowStart;
        rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
        int64_t srcOff = td_->start + rowStart * td_->lastDimOut;
        int64_t len = rowCount * td_->lastDimOut * static_cast<int64_t>(sizeof(T));

        DataCopyExtParams copyParams;
        copyParams.blockLen = static_cast<uint32_t>(len);
        copyParams.blockCount = 1;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(ubLocal[bufOff], xGm_[srcOff], copyParams, padParams);
    } else if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
        // ReadFullRow path: read full lastDimIn bytes per row contiguously from GM,
        // then extract the needed elements in UB during copy-out.
        // This maximizes GM cache line utilization when lastDimOut << lastDimIn.
        int64_t rowStart = idx * td_->ubFactor;
        int64_t rowCount = td_->outerSize - rowStart;
        rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
        int64_t inOff = rowStart * td_->lastDimIn;
        int64_t len = rowCount * td_->lastDimIn * static_cast<int64_t>(sizeof(T));

        DataCopyExtParams copyParams;
        copyParams.blockLen = static_cast<uint32_t>(len);
        copyParams.blockCount = 1;
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(ubLocal[bufOff], xGm_[inOff], copyParams, padParams);
    } else if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_CONTINUOUS) {
        if constexpr (UbAxis == SLICE_LAST_DIM_UB_AXIS_0) {
            int64_t rowStart = idx * td_->ubFactor;
            int64_t rowCount = td_->outerSize - rowStart;
            rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
            int64_t inOff = rowStart * td_->lastDimIn + td_->start;
            int64_t blockLen = td_->lastDimOut * static_cast<int64_t>(sizeof(T));

            DataCopyExtParams copyParams;
            copyParams.blockLen = static_cast<uint32_t>(blockLen);
            copyParams.blockCount = static_cast<uint16_t>(rowCount);
            // GM rows can sit more than 4 GiB apart on large tensors; the srcStride field is 64-bit
            // on this arch, so hand the full int64 gap over instead of truncating to uint32.
            copyParams.srcStride = (td_->lastDimIn - td_->lastDimOut) * static_cast<int64_t>(sizeof(T));
            copyParams.dstStride = static_cast<uint32_t>((alignedW_ - blockLen) / UB_BLOCK_BYTES);
            DataCopyPad(ubLocal[bufOff], xGm_[inOff], copyParams, padParams);
        } else {
            int64_t outerIdx = idx / CeilDiv(td_->lastDimOut, static_cast<int64_t>(td_->ubFactor));
            int64_t sliceBlock = idx % CeilDiv(td_->lastDimOut, static_cast<int64_t>(td_->ubFactor));
            int64_t sliceStart = sliceBlock * td_->ubFactor;
            int64_t sliceCount = td_->lastDimOut - sliceStart;
            sliceCount = (sliceCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : sliceCount;
            int64_t inOff = outerIdx * td_->lastDimIn + td_->start + sliceStart;

            DataCopyExtParams copyParams;
            copyParams.blockLen = static_cast<uint32_t>(sliceCount * static_cast<int64_t>(sizeof(T)));
            copyParams.blockCount = 1;
            copyParams.srcStride = 0;
            copyParams.dstStride = 0;
            DataCopyPad(ubLocal[bufOff], xGm_[inOff], copyParams, padParams);
        }
    } else {
        if constexpr (UbAxis == SLICE_LAST_DIM_UB_AXIS_0) {
            int64_t rowStart = idx * td_->ubFactor;
            int64_t rowCount = td_->outerSize - rowStart;
            rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
            int64_t inOff = rowStart * td_->lastDimIn + td_->start;
            int64_t alignedOut = alignedW_ / static_cast<int64_t>(sizeof(T));

            NdDmaDci();
            NdDmaLoopInfo<2> loopInfo{};
            loopInfo.loopSrcStride[0] = static_cast<uint64_t>(td_->stride);
            loopInfo.loopDstStride[0] = 1;
            loopInfo.loopSize[0] = static_cast<uint32_t>(td_->lastDimOut);
            loopInfo.loopSrcStride[1] = static_cast<uint64_t>(td_->lastDimIn);
            loopInfo.loopDstStride[1] = static_cast<uint32_t>(alignedOut);
            loopInfo.loopSize[1] = static_cast<uint32_t>(rowCount);
            NdDmaParams<T, 2> params{loopInfo, 0};
            DataCopy<T, 2>(ubLocal[bufOff], xGm_[inOff], params);
        } else {
            int64_t outerIdx = idx / CeilDiv(td_->lastDimOut, static_cast<int64_t>(td_->ubFactor));
            int64_t sliceBlock = idx % CeilDiv(td_->lastDimOut, static_cast<int64_t>(td_->ubFactor));
            int64_t sliceStart = sliceBlock * td_->ubFactor;
            int64_t sliceCount = td_->lastDimOut - sliceStart;
            sliceCount = (sliceCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : sliceCount;
            int64_t inOff = outerIdx * td_->lastDimIn + td_->start + sliceStart * td_->stride;

            NdDmaDci();
            NdDmaLoopInfo<1> loopInfo{};
            loopInfo.loopSrcStride[0] = static_cast<uint64_t>(td_->stride);
            loopInfo.loopDstStride[0] = 1;
            loopInfo.loopSize[0] = static_cast<uint32_t>(sliceCount);
            NdDmaParams<T, 1> params{loopInfo, 0};
            DataCopy<T, 1>(ubLocal[bufOff], xGm_[inOff], params);
        }
    }
}

template <typename T, uint8_t CopyMode, uint8_t UbAxis>
__aicore__ inline void SliceLastDim<T, CopyMode, UbAxis>::DoCopyOut(int64_t bufOff, int64_t idx)
{
    LocalTensor<T> ubLocal = ubBuffer_.Get<T>();

    if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_MEMCPY) {
        // Memcpy fast path: contiguous 1D copy, no padding.
        int64_t rowStart = idx * td_->ubFactor;
        int64_t rowCount = td_->outerSize - rowStart;
        rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
        int64_t dstOff = rowStart * td_->lastDimOut;
        int64_t len = rowCount * td_->lastDimOut * static_cast<int64_t>(sizeof(T));

        DataCopyExtParams outParams;
        outParams.blockLen = static_cast<uint32_t>(len);
        outParams.blockCount = 1;
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(yGm_[dstOff], ubLocal[bufOff], outParams);
    } else if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
        // ReadFullRow copy-out: input rows (lastDimIn elements each) were copied
        // contiguously into UB. Extract the selected element of each row with a vector
        // Gather (register-level, no 32B UB-address alignment requirement), then write
        // the compacted run out with one contiguous DataCopyPad. Tiling guarantees
        // stride == 1 and lastDimOut == 1 for this mode.
        int64_t rowStart = idx * td_->ubFactor;
        int64_t rowCount = td_->outerSize - rowStart;
        rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
        int64_t dstOff = rowStart * td_->lastDimOut;
        int64_t outBytes = td_->lastDimOut * static_cast<int64_t>(sizeof(T));

        LocalTensor<T> outLocal = gatherOutBuf_.Get<T>();
        LocalTensor<uint32_t> offLocal = gatherOffBuf_.Get<uint32_t>();
        event_t evtVToMte3 = static_cast<event_t>(pipe_.AllocEventID<HardEvent::V_MTE3>());
        event_t evtMte3ToV = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_V>());

        // Offsets were written by the scalar pipe in Init; make them visible to Gather once.
        if (!offsetSynced_) {
            WaitFlag<HardEvent::S_V>(evtOffsetReady_);
            offsetSynced_ = true;
        }

        bool firstSub = true;
        for (int64_t base = 0; base < rowCount; base += gatherSubRows_) {
            int64_t n = rowCount - base;
            n = (n > gatherSubRows_) ? gatherSubRows_ : n;
            // outLocal is reused across sub-chunks: the previous MTE3 read of it must
            // complete before this sub-chunk's Gather overwrites it.
            if (!firstSub) {
                WaitFlag<HardEvent::MTE3_V>(evtMte3ToV);
            }
            firstSub = false;
            // srcBaseOffset is a BYTE offset: Level-2 Gather divides it by sizeof(T)
            // to derive the element base (b64 divides by 4, keeping uint32 addressing).
            Gather(outLocal, ubLocal[bufOff], offLocal,
                   static_cast<uint32_t>(base * td_->lastDimIn * static_cast<int64_t>(sizeof(T))),
                   static_cast<uint32_t>(n));
            SetFlag<HardEvent::V_MTE3>(evtVToMte3);
            WaitFlag<HardEvent::V_MTE3>(evtVToMte3);
            DataCopyExtParams outParams;
            outParams.blockLen = static_cast<uint32_t>(n * outBytes);
            outParams.blockCount = 1;
            outParams.srcStride = 0;
            outParams.dstStride = 0;
            DataCopyPad(yGm_[dstOff + base * td_->lastDimOut], outLocal, outParams);
            SetFlag<HardEvent::MTE3_V>(evtMte3ToV);
        }
        if (!firstSub) {
            WaitFlag<HardEvent::MTE3_V>(evtMte3ToV);
        }
        pipe_.ReleaseEventID<HardEvent::V_MTE3>(evtVToMte3);
        pipe_.ReleaseEventID<HardEvent::MTE3_V>(evtMte3ToV);
    } else if constexpr (UbAxis == SLICE_LAST_DIM_UB_AXIS_0) {
        int64_t rowStart = idx * td_->ubFactor;
        int64_t rowCount = td_->outerSize - rowStart;
        rowCount = (rowCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : rowCount;
        int64_t outOff = rowStart * td_->lastDimOut;
        int64_t blockLen = td_->lastDimOut * static_cast<int64_t>(sizeof(T));

        DataCopyExtParams outParams;
        outParams.blockLen = static_cast<uint32_t>(blockLen);
        outParams.blockCount = static_cast<uint16_t>(rowCount);
        outParams.srcStride = static_cast<uint32_t>((alignedW_ - blockLen) / UB_BLOCK_BYTES);
        outParams.dstStride = 0;
        DataCopyPad(yGm_[outOff], ubLocal[bufOff], outParams);
    } else {
        int64_t outerIdx = idx / CeilDiv(td_->lastDimOut, static_cast<int64_t>(td_->ubFactor));
        int64_t sliceBlock = idx % CeilDiv(td_->lastDimOut, static_cast<int64_t>(td_->ubFactor));
        int64_t sliceStart = sliceBlock * td_->ubFactor;
        int64_t sliceCount = td_->lastDimOut - sliceStart;
        sliceCount = (sliceCount > static_cast<int64_t>(td_->ubFactor)) ? td_->ubFactor : sliceCount;
        int64_t outOff = outerIdx * td_->lastDimOut + sliceStart;

        DataCopyExtParams outParams;
        outParams.blockLen = static_cast<uint32_t>(sliceCount * static_cast<int64_t>(sizeof(T)));
        outParams.blockCount = 1;
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(yGm_[outOff], ubLocal[bufOff], outParams);
    }
}

template <typename T, uint8_t CopyMode, uint8_t UbAxis>
__aicore__ inline void SliceLastDim<T, CopyMode, UbAxis>::Process()
{
    if (td_->outerSize == 0 || td_->lastDimOut == 0)
        return;

    uint64_t blockIdx = GetBlockIdx();
    uint64_t beginIdx = blockIdx * td_->perCoreCount;
    uint64_t endIdx = beginIdx + td_->perCoreCount;
    if (endIdx > td_->totalCount) {
        endIdx = td_->totalCount;
    }
    if (beginIdx >= td_->totalCount) {
        return;
    }

    if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
        // Offset table was written by the scalar pipe in Init; pair once here so the
        // event is only allocated by cores that actually execute the loop.
        evtOffsetReady_ = static_cast<event_t>(pipe_.AllocEventID<HardEvent::S_V>());
        SetFlag<HardEvent::S_V>(evtOffsetReady_);
    }

    event_t evtMte2ToConsumer[BUFFER_NUM];
    event_t evtMte3ToMte2[BUFFER_NUM];
    for (int32_t b = 0; b < BUFFER_NUM; ++b) {
        if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
            // The consumer of the copy-in data is the vector Gather, not MTE3.
            evtMte2ToConsumer[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_V>());
        } else {
            evtMte2ToConsumer[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE2_MTE3>());
        }
        evtMte3ToMte2[b] = static_cast<event_t>(pipe_.AllocEventID<HardEvent::MTE3_MTE2>());
    }

    int64_t bufOff0 = static_cast<int64_t>(beginIdx % BUFFER_NUM) * pingpongOff_;
    DoCopyIn(bufOff0, static_cast<int64_t>(beginIdx));
    if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
        SetFlag<HardEvent::MTE2_V>(evtMte2ToConsumer[beginIdx % BUFFER_NUM]);
    } else {
        SetFlag<HardEvent::MTE2_MTE3>(evtMte2ToConsumer[beginIdx % BUFFER_NUM]);
    }

    for (uint64_t i = beginIdx; i < endIdx; ++i) {
        int32_t cur = static_cast<int32_t>(i % BUFFER_NUM);
        int32_t nxt = static_cast<int32_t>((i + 1) % BUFFER_NUM);
        int64_t curOff = static_cast<int64_t>(cur) * pingpongOff_;

        if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
            WaitFlag<HardEvent::MTE2_V>(evtMte2ToConsumer[cur]);
        } else {
            WaitFlag<HardEvent::MTE2_MTE3>(evtMte2ToConsumer[cur]);
        }
        DoCopyOut(curOff, static_cast<int64_t>(i));
        SetFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[cur]);

        if (i + 1 < endIdx) {
            if (i >= beginIdx + BUFFER_NUM - 1) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[nxt]);
            }
            int64_t nxtOff = static_cast<int64_t>(nxt) * pingpongOff_;
            DoCopyIn(nxtOff, static_cast<int64_t>(i + 1));
            if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
                SetFlag<HardEvent::MTE2_V>(evtMte2ToConsumer[nxt]);
            } else {
                SetFlag<HardEvent::MTE2_MTE3>(evtMte2ToConsumer[nxt]);
            }
        }
    }

    // Drain trailing MTE3_MTE2 events to pair with the final SetFlag calls.
    // When N==1, only the last buffer (endIdx-1) has an unconsumed SetFlag.
    // When N>=2, the last two buffers (endIdx-1 and endIdx-2) each have one.
    {
        uint64_t n = endIdx - beginIdx;
        int32_t lastBuf = static_cast<int32_t>((endIdx - 1) % BUFFER_NUM);
        WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[lastBuf]);
        if (n >= 2) {
            int32_t prevBuf = static_cast<int32_t>((endIdx - 2) % BUFFER_NUM);
            WaitFlag<HardEvent::MTE3_MTE2>(evtMte3ToMte2[prevBuf]);
        }
    }

    for (int32_t b = 0; b < BUFFER_NUM; ++b) {
        if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
            pipe_.ReleaseEventID<HardEvent::MTE2_V>(evtMte2ToConsumer[b]);
        } else {
            pipe_.ReleaseEventID<HardEvent::MTE2_MTE3>(evtMte2ToConsumer[b]);
        }
        pipe_.ReleaseEventID<HardEvent::MTE3_MTE2>(evtMte3ToMte2[b]);
    }
    if constexpr (CopyMode == SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW) {
        pipe_.ReleaseEventID<HardEvent::S_V>(evtOffsetReady_);
    }
}

} // namespace NsSliceLastDim

#endif
