/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Ascend C kernel for SnakeBeta -- periodic audio-codec activation.
 *
 *   y[b, c, t] = x[b, c, t] + inv_beta[c] * sin(alpha[c] * x[b, c, t])^2
 *
 * Pure Vector (AIV_ONLY). The [B, C, T] input is viewed as totalRows = B*C
 * channel-rows of rowLen = T elements; each row shares one per-channel scalar
 * alpha[c] / inv_beta[c] (c = row % C), applied with a scalar `Muls`.
 *
 * Each row is laid out in UB with a 32B-aligned per-channel stride
 * (rowLenAlign) so per-channel segments stay aligned even when T is not a
 * multiple of 16 (real audio). All arithmetic is fp32; the result is rounded to
 * fp16 once.
 *
 * Two regimes (see op_host/arch22/snake_beta_tiling.cpp):
 *   - Small T (rowLen <= tileElems): a tile spans whole channels.
 *   - Large T (rowLen >  tileElems): a tile is one in-channel chunk.
 *
 * Synchronization uses the queue primitives only -- there is deliberately no
 * `PipeBarrier<PIPE_ALL>` (it stalls every pipeline and serializes exactly the MTE2 / V / MTE3
 * stages this kernel wants to overlap):
 *   inQueueX  GM -> UB, MTE2 producer, Vector consumer  -> EnQue sets MTE2_V, DeQue waits it
 *   outQueueY Vector -> UB, Vector producer, MTE3 consumer -> EnQue sets V_MTE3, DeQue waits it
 *   FreeTensor/AllocTensor pair the reverse direction (V_MTE2 / MTE3_V) on the same slot, which is
 *   what stops a re-used buffer from being overwritten while still in flight.
 * The resident per-channel coefficients are consumed by the *scalar* pipe via GetValue, so they need
 * one MTE2_S event after the Init copies instead of a Vector-wide barrier.
 *
 * The chunk loop is two-stage software pipelined (copy-in of chunk k+1 issued before the compute of
 * chunk k, copy-out of chunk k deferred to iteration k+1) so MTE2, V and MTE3 all run concurrently;
 * with kQueueDepth == 2 that keeps both queue slots live without any extra handshake.
 *
 * The Sin scratch size is `tmpBufferSize` from tiling (host computes it with
 * AscendC::GetSinMaxMinTmpSize). Sin silently returns wrong values when its scratch buffer is below
 * that maximum, so the size must never be a hand-written multiple of the tile length.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adv_api/math/sin.h"
#include "snake_beta_tiling_data.h"

using namespace AscendC;

using DataT = half;
using CoefT = float;

namespace {

// Two buffers per queue: lets the MTE2 copy-in of the next chunk overlap the Vector stage of the
// current one, and the MTE3 copy-out of the previous one overlap both.
constexpr int32_t kQueueDepth = 2;

// One unit of work: `rows` consecutive channel rows starting at `row`, each contributing `n`
// elements at stride `stride` (elements) inside the tile. Row indices are int32 (totalRows fits int32
// by tiling's range check); only flat element offsets need int64, so the hot `row % channels_` stays a
// cheap 32-bit modulo.
struct ChunkDesc {
    int32_t row;    // first channel row of the chunk
    int32_t rows;   // 1 for the large-T path, up to tileRows_ for the small-T path
    int32_t off;    // element offset inside the row (large-T path); 0 on the small-T path
    int32_t n;      // elements computed per row
    int32_t stride; // element stride between rows inside the tile
};

struct SnakeBetaKernel {
    __aicore__ inline SnakeBetaKernel(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR xRaw, GM_ADDR alphaRaw, GM_ADDR invBetaRaw, GM_ADDR yRaw,
                                const SnakeBetaTilingData* td)
    {
        channels_ = td->channels;
        rowLen_ = td->rowLen;
        totalRows_ = td->totalRows;
        blockDim_ = td->blockDim;
        tileElems_ = td->tileElems;
        rowLenAlign_ = td->rowLenAlign;
        smallTPath_ = td->smallTPath;
        totalNum_ = td->totalNum;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT*>(xRaw), totalNum_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ DataT*>(yRaw), totalNum_);
        alphaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CoefT*>(alphaRaw), channels_);
        invBetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ CoefT*>(invBetaRaw), channels_);

        // Row indices are int64: B*C can sit close to INT32_MAX and (blockDim-1)*rowsPerCore would
        // overflow int32 there.
        const int64_t rowsPerCore = (static_cast<int64_t>(totalRows_) + blockDim_ - 1) / blockDim_;
        coreStartRow_ = static_cast<int64_t>(GetBlockIdx()) * rowsPerCore;
        coreEndRow_ = coreStartRow_ + rowsPerCore;
        if (coreEndRow_ > static_cast<int64_t>(totalRows_)) {
            coreEndRow_ = totalRows_;
        }

        // If rowLen <= tileElems, a tile holds k whole channels (k*rowLenAlign). Otherwise a tile is a
        // single in-channel chunk of tileElems, and rowLenAlign is a place-holder the kernel never
        // reads on that path (the host does not compute it there either, which is what keeps
        // rowLen + kRowAlignElems from overflowing for T near INT32_MAX).
        if (rowLen_ <= tileElems_) {
            tileRows_ = tileElems_ / rowLenAlign_; // >= 1
            chunkStride_ = rowLenAlign_;
            chunksPerRow_ = 0;
        } else {
            tileRows_ = 0; // large T: chunk within a row
            chunkStride_ = 0;
            // int64: rowLen_ + tileElems_ - 1 overflows int32 when T is near INT32_MAX.
            chunksPerRow_ = (static_cast<int64_t>(rowLen_) + tileElems_ - 1) / tileElems_;
        }

        const int64_t tileCap64 = (tileRows_ >= 1) ? static_cast<int64_t>(tileRows_) * rowLenAlign_ :
                                                     static_cast<int64_t>(tileElems_);
        const uint32_t tileCap = static_cast<uint32_t>(tileCap64);

        pipe_->InitBuffer(alphaBuf_, channels_ * sizeof(CoefT));
        pipe_->InitBuffer(invBetaBuf_, channels_ * sizeof(CoefT));
        // Exactly one of the two copy paths is allocated, so the UB budget stays the same as the
        // tiling model: the small-T path needs one fp16 buffer (the result is written back in place),
        // the large-T path needs the two-slot double-buffered queues for its software pipeline.
        if (td->smallTPath != 0) {
            pipe_->InitBuffer(xHalfBuf_, tileCap * sizeof(DataT));
        } else {
            pipe_->InitBuffer(inQueueX_, kQueueDepth, tileCap * sizeof(DataT));
            pipe_->InitBuffer(outQueueY_, kQueueDepth, tileCap * sizeof(DataT));
        }
        pipe_->InitBuffer(xfBuf_, tileCap * sizeof(CoefT));
        pipe_->InitBuffer(tBuf_, tileCap * sizeof(CoefT));
        // Exact Sin scratch size from the host (GetSinMaxMinTmpSize); smaller makes Sin silently
        // compute wrong values.
        pipe_->InitBuffer(sinTmpBuf_, td->tmpBufferSize);

        LocalTensor<CoefT> a = alphaBuf_.template Get<CoefT>();
        LocalTensor<CoefT> b = invBetaBuf_.template Get<CoefT>();
        // blockLen is a byte count that scales with C, so it must not go through the uint16_t
        // DataCopyParams form; DataCopyExtParams keeps the full uint32_t range.
        DataCopyExtParams coefParams{1, static_cast<uint32_t>(channels_ * sizeof(CoefT)), 0, 0, 0};
        DataCopyPadExtParams<CoefT> coefPad{false, 0, 0, static_cast<CoefT>(0)};
        DataCopyPad(a, alphaGm_, coefParams, coefPad);
        DataCopyPad(b, invBetaGm_, coefParams, coefPad);
        // MTE2 -> S only: the coefficients are re-read as scalars by the per-row loop, so the Vector
        // pipe does not need to wait for them (they are only touched after this point anyway).
        const TEventID coefEvt = GetTPipePtr()->FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(coefEvt);
        WaitFlag<HardEvent::MTE2_S>(coefEvt);
    }

    __aicore__ inline void Process()
    {
        alpha_ = alphaBuf_.template Get<CoefT>();
        invBeta_ = invBetaBuf_.template Get<CoefT>();
        sinTmp_ = sinTmpBuf_.template Get<uint8_t>();
        xf_ = xfBuf_.template Get<CoefT>();
        t_ = tBuf_.template Get<CoefT>();

        const int64_t rowsThisCore = coreEndRow_ - coreStartRow_;
        if (rowsThisCore <= 0) {
            return;
        }
        if (smallTPath_ != 0) {
            ProcessSmallT();
            return;
        }
        const int64_t chunkCount = (chunksPerRow_ > 0) ? rowsThisCore * chunksPerRow_ :
                                                         (rowsThisCore + tileRows_ - 1) / tileRows_;
        // Two-stage pipeline: issue copy-in for k+1, compute k, drain copy-out for k-1. Each chunk's
        // descriptor is computed exactly once and carried in a small ring of three, so the hot loop does
        // no per-stage re-derivation (and no repeated 64-bit division/modulo).
        // Zero-initialised: `next` is only filled when a successor exists, and the final loop
        // iteration copies it into `cur` unconditionally. `cur` is never used afterwards (the drain
        // uses `pendingOut`), but initialising keeps the last iteration free of stale reads.
        ChunkDesc cur{};
        ChunkDesc next{};
        ChunkDesc pendingOut{};
        GetChunk(0, cur);
        CopyIn(cur);
        for (int64_t k = 0; k < chunkCount; ++k) {
            if (k + 1 < chunkCount) {
                GetChunk(k + 1, next);
                CopyIn(next);
            }
            Compute(cur);
            if (k > 0) {
                CopyOut(pendingOut);
            }
            pendingOut = cur;
            cur = next;
        }
        CopyOut(pendingOut);
    }

    // Small T (a tile spans whole channels). Measured: with one chunk per core the two-slot queue has
    // nothing to overlap, and its round-robin buffer rotation cost ~2.6% on 1x128x308 (7.00 -> 7.18us)
    // versus a single fixed buffer. So this path reuses one in/out buffer and relies on the same
    // fine-grained flags (MTE2_V / V_MTE3 / MTE3_MTE2) that replaced the old PIPE_ALL barriers, which is
    // exactly the structure the barriers were protecting but without stalling the other pipes.
    __aicore__ inline void ProcessSmallT()
    {
        // One fp16 buffer serves as both the copy-in destination and the copy-out source (the cast back
        // to fp16 overwrites the lanes it just read), which is what keeps this path's UB footprint at
        // one tile instead of two and matches the pre-review buffer layout.
        LocalTensor<DataT> xBuf = xHalfBuf_.template Get<DataT>();
        // Reused every iteration: the flag ids are fetched once so the loop carries no event churn.
        const TEventID inEvt = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
        const TEventID outEvt = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
        // The buffer is recycled by the *next iteration's MTE2 copy-in*, so the guard after the
        // copy-out has to be MTE3 -> MTE2 (not MTE3 -> V): without it the next DataCopyPad could
        // overwrite xBuf while this iteration's copy-out is still reading it. This matters whenever
        // the loop runs more than once, which happens when rowLen exceeds the pipelined tile but
        // still fits a whole-row tile (one row per tile, several rows per core).
        const TEventID freeEvt = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);

        for (int32_t row = coreStartRow_; row < coreEndRow_;) {
            int32_t thisRows = tileRows_;
            if (row + thisRows > coreEndRow_) {
                thisRows = static_cast<int32_t>(coreEndRow_ - row);
            }
            const int64_t flatStart = static_cast<int64_t>(row) * rowLen_;

            // GM -> UB. The pad fills [rowLen, rowLenAlign) so every per-row segment starts 32B-aligned;
            // those tail lanes are computed but never copied back out.
            DataCopyExtParams cpIn{static_cast<uint16_t>(thisRows), static_cast<uint32_t>(rowLen_ * sizeof(DataT)), 0,
                                   0, 0};
            DataCopyPadExtParams<DataT> ppIn{true, 0, 0, static_cast<DataT>(0)};
            DataCopyPad(xBuf, xGm_[flatStart], cpIn, ppIn);
            SetFlag<HardEvent::MTE2_V>(inEvt);
            WaitFlag<HardEvent::MTE2_V>(inEvt);

            const uint32_t n = static_cast<uint32_t>(rowLenAlign_);
            int32_t c = row % channels_;
            for (int32_t i = 0; i < thisRows; ++i) {
                const CoefT aScalar = alpha_.GetValue(c);
                const CoefT bScalar = invBeta_.GetValue(c);
                const int32_t seg = i * rowLenAlign_;
                Cast(xf_[seg], xBuf[seg], RoundMode::CAST_NONE, n);
                Muls(t_[seg], xf_[seg], aScalar, n);
                Sin(t_[seg], t_[seg], sinTmp_, n);
                Mul(t_[seg], t_[seg], t_[seg], n);
                Muls(t_[seg], t_[seg], bScalar, n);
                Add(t_[seg], xf_[seg], t_[seg], n);
                Cast(xBuf[seg], t_[seg], RoundMode::CAST_NONE, n);
                c = (c + 1 == channels_) ? 0 : c + 1;
            }

            // Vector -> MTE3, then UB -> GM, then MTE3 -> MTE2 so the next copy-in cannot start
            // overwriting xBuf before this copy-out has finished reading it.
            SetFlag<HardEvent::V_MTE3>(outEvt);
            WaitFlag<HardEvent::V_MTE3>(outEvt);
            DataCopyExtParams cpOut{static_cast<uint16_t>(thisRows), static_cast<uint32_t>(rowLen_ * sizeof(DataT)), 0,
                                    0, 0};
            DataCopyPad(yGm_[flatStart], xBuf, cpOut);
            SetFlag<HardEvent::MTE3_MTE2>(freeEvt);
            WaitFlag<HardEvent::MTE3_MTE2>(freeEvt);

            row += thisRows;
        }
    }

    __aicore__ inline void GetChunk(int64_t k, ChunkDesc& d) const
    {
        if (chunksPerRow_ > 0) {
            d.row = static_cast<int32_t>(coreStartRow_ + k / chunksPerRow_);
            d.rows = 1;
            const int64_t off64 = (k % chunksPerRow_) * static_cast<int64_t>(tileElems_);
            d.off = static_cast<int32_t>(off64);       // < rowLen_ <= INT32_MAX
            const int32_t remaining = rowLen_ - d.off; // off < rowLen_ => remaining in [1, rowLen_]
            d.n = (remaining < tileElems_) ? remaining : tileElems_;
            d.stride = 0;
        } else {
            const int64_t row64 = coreStartRow_ + k * tileRows_;
            int64_t rows = tileRows_;
            if (row64 + rows > coreEndRow_) {
                rows = coreEndRow_ - row64;
            }
            d.row = static_cast<int32_t>(row64); // < totalRows <= INT32_MAX
            d.rows = static_cast<int32_t>(rows);
            d.off = 0;
            // rowLenAlign, not rowLen: the Vector width must stay a multiple of 32 so Sin runs a whole
            // number of unmasked repeats. Measured: using rowLen (308 -> 10 masked repeats instead of
            // 5 clean ones) cost more than the 12 wasted padding lanes, raising the 1x128x308 vector
            // time from 1.261us to 1.554us. The padded lanes are computed but never copied out.
            d.n = rowLenAlign_;
            d.stride = chunkStride_;
        }
    }

    __aicore__ inline DataCopyExtParams CopyParams(const ChunkDesc& d) const
    {
        if (chunksPerRow_ > 0) {
            return DataCopyExtParams{1, static_cast<uint32_t>(d.n * sizeof(DataT)), 0, 0, 0};
        }
        return DataCopyExtParams{static_cast<uint16_t>(d.rows), static_cast<uint32_t>(rowLen_ * sizeof(DataT)), 0, 0,
                                 0};
    }

    __aicore__ inline void CopyIn(const ChunkDesc& d)
    {
        const int64_t flatStart = static_cast<int64_t>(d.row) * rowLen_ + d.off;
        DataCopyPadExtParams<DataT> pad{chunksPerRow_ == 0, 0, 0, static_cast<DataT>(0)};
        LocalTensor<DataT> xHalf = inQueueX_.template AllocTensor<DataT>();
        DataCopyPad(xHalf, xGm_[flatStart], CopyParams(d), pad);
        inQueueX_.EnQue(xHalf); // MTE2 -> V
    }

    __aicore__ inline void Compute(const ChunkDesc& d)
    {
        LocalTensor<DataT> xIn = inQueueX_.template DeQue<DataT>(); // waits MTE2 -> V
        LocalTensor<DataT> yHalf = outQueueY_.template AllocTensor<DataT>();

        const uint32_t n = static_cast<uint32_t>(d.n);
        int32_t c = d.row % channels_;
        for (int32_t r = 0; r < d.rows; ++r) {
            const CoefT aScalar = alpha_.GetValue(c);
            const CoefT bScalar = invBeta_.GetValue(c);
            const int32_t seg = r * d.stride;
            Cast(xf_[seg], xIn[seg], RoundMode::CAST_NONE, n);
            Muls(t_[seg], xf_[seg], aScalar, n);
            Sin(t_[seg], t_[seg], sinTmp_, n);
            Mul(t_[seg], t_[seg], t_[seg], n);
            Muls(t_[seg], t_[seg], bScalar, n);
            Add(t_[seg], xf_[seg], t_[seg], n);
            Cast(yHalf[seg], t_[seg], RoundMode::CAST_NONE, n);
            // Incremental channel index: rows are consecutive, so c wraps instead of re-dividing.
            c = (c + 1 == channels_) ? 0 : c + 1;
        }

        outQueueY_.EnQue(yHalf); // V -> MTE3
        inQueueX_.FreeTensor(xIn);
    }

    __aicore__ inline void CopyOut(const ChunkDesc& d)
    {
        const int64_t flatStart = static_cast<int64_t>(d.row) * rowLen_ + d.off;
        LocalTensor<DataT> yOut = outQueueY_.template DeQue<DataT>(); // waits V -> MTE3
        DataCopyPad(yGm_[flatStart], yOut, CopyParams(d));
        outQueueY_.FreeTensor(yOut);
    }

    TPipe* pipe_;
    int32_t channels_;
    int32_t rowLen_;
    int32_t totalRows_;
    int32_t blockDim_;
    int32_t tileElems_;
    int32_t rowLenAlign_;
    int32_t tileRows_;
    int32_t chunkStride_;
    int32_t chunksPerRow_;
    int32_t smallTPath_;
    int64_t coreStartRow_;
    int64_t coreEndRow_;
    int64_t totalNum_;

    GlobalTensor<DataT> xGm_;
    GlobalTensor<DataT> yGm_;
    GlobalTensor<CoefT> alphaGm_;
    GlobalTensor<CoefT> invBetaGm_;

    TBuf<TPosition::VECCALC> alphaBuf_;
    TBuf<TPosition::VECCALC> invBetaBuf_;
    TBuf<TPosition::VECCALC> xHalfBuf_;
    TQue<TPosition::VECIN, kQueueDepth> inQueueX_;
    TQue<TPosition::VECOUT, kQueueDepth> outQueueY_;
    TBuf<TPosition::VECCALC> xfBuf_;
    TBuf<TPosition::VECCALC> tBuf_;
    TBuf<TPosition::VECCALC> sinTmpBuf_;

    LocalTensor<CoefT> alpha_;
    LocalTensor<CoefT> invBeta_;
    LocalTensor<uint8_t> sinTmp_;
    LocalTensor<CoefT> xf_;
    LocalTensor<CoefT> t_;
};

} // namespace

extern "C" __global__ __aicore__ void snake_beta(GM_ADDR x, GM_ADDR alpha, GM_ADDR invBeta, GM_ADDR y,
                                                 GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(SnakeBetaTilingData);
    GET_TILING_DATA_WITH_STRUCT(SnakeBetaTilingData, tilingData, tiling);

    TPipe pipe;
    SnakeBetaKernel op(&pipe);
    op.Init(x, alpha, invBeta, y, &tilingData);
    op.Process();
}
