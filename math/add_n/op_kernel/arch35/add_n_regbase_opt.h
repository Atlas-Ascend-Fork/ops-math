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
 * \file add_n_regbase_opt.h
 * \brief AddN optimized streaming kernel.
 *
 *        The arithmetic order is intentionally identical to add_n_regbase.h:
 *          - first group has firstN inputs (normally 9),
 *          - following groups have GROUP_SIZE (8) inputs,
 *          - each group is accumulated left-to-right,
 *          - group sums are accumulated into y in order.
 *
 *        Only the DMA issue order changes: a group (or a chunk of a group)
 *        is issued before it is consumed.  When UB allows, a second stage
 *        prefetches the next group while the current group is accumulated.
 *        For very large blocks, where even one full group does not fit in UB,
 *        a group is split into chunks and the chunks are still consumed in the
 *        original left-to-right order.
 *
 *        Every group is summed left-to-right in registers (same adds, same
 *        order as add_n_regbase.h): one VF call per group instead of one per
 *        input, so the scalar pipe, which issues every VF instruction, does
 *        far less work per input.  Small tiles are bound by that pipe.
 *
 *        N < GROUP_SIZE (one group per tile) has nothing to prefetch inside a
 *        tile.  There the stream is continued across the tiles of a block
 *        instead: tile t+1 is issued while tile t is consumed, and the output
 *        is double buffered and written back in pairs.  The host tiling only
 *        selects this path when a block owns at least two tiles and sizes
 *        ubFormer for 2 stages x N inputs + 2 output buffers.
 */

#ifndef OP_KERNEL_V35_ADD_N_REGBASE_OPT_H
#define OP_KERNEL_V35_ADD_N_REGBASE_OPT_H

#include "kernel_operator_list_tensor_intf.h"

namespace AddNRegbaseOpt {
using namespace AscendC;

template <typename T>
class AddNRegbaseOpt {
public:
    __aicore__ inline AddNRegbaseOpt(const AddNTilingData& tilingData, TPipe* pipe)
        : tilingData_(tilingData), pPipe(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline __gm__ T* GetTensorAddr(int64_t index, int64_t offset);
    __aicore__ inline void InitParams();
    __aicore__ inline void InitAndSetBuffer(GM_ADDR x, GM_ADDR y);
    __aicore__ inline void InitEventPool();
    // Consumes the stage-free flags and releases every event ID at exit.
    __aicore__ inline void ReleaseEvents();
    __aicore__ inline void LoopProcess(int64_t index);
    __aicore__ inline void ProcessSmallN();
    __aicore__ inline void SetTileCalc(int64_t tile);
    __aicore__ inline void IssueSmallNTile(int64_t tile, int64_t offset);
    __aicore__ inline void ConsumeSmallNTile(int64_t tile, LocalTensor<T> yIn);
    // Register-resident left-to-right sum of COUNT input slots starting at
    // slotBase, accumulated into yIn: g = ((x0 + x1) + ...) + x(COUNT-1),
    // y += g.  Same binary adds in the same order as the baseline.
    __aicore__ inline void ChainAdd(LocalTensor<T> yIn, int64_t slotBase, int64_t count);
    template <int64_t COUNT>
    __aicore__ inline void ChainAddImpl(LocalTensor<T> yIn, int64_t slotBase);
    __aicore__ inline void CopyOutTile(int64_t offset, int64_t count, LocalTensor<T> yIn);
    __aicore__ inline int64_t GroupBase(int64_t group) const;
    __aicore__ inline int64_t GroupCount(int64_t group) const;
    __aicore__ inline void CopyIn(int64_t index, int64_t offset, LocalTensor<T> dst);
    __aicore__ inline void IssueGroup(int64_t group, int64_t offset);
    __aicore__ inline void ConsumeGroup(int64_t group, LocalTensor<T> yLocal);
    __aicore__ inline void IssueChunkFirst(int64_t group, int64_t chunkCount, int64_t offset);
    __aicore__ inline void IssueChunk(int64_t group, int64_t chunkStart, int64_t chunkCount, int64_t offset);
    __aicore__ inline void ProcessGroupChunked(int64_t group, LocalTensor<T> yLocal, int64_t offset);
    __aicore__ inline void CopyOut(int64_t offset);
    __aicore__ inline void AddVF(LocalTensor<T> x1Local, LocalTensor<T> x2Local);

    constexpr static int64_t GROUP_SIZE = 8;
    constexpr static int64_t MAX_GROUP = 9;
    constexpr static int64_t STAGES = 2;
    constexpr static int64_t OUT_BUFS = 2;
    // LoadAlign always reads a full vector register while the small-N tile
    // stride is only 32B aligned; one register of tail padding keeps that read
    // inside the arena.  The host keeps ADDN_OPT_UB_RESERVE (512B) free.
    constexpr static int64_t VL_PAD_BYTES = static_cast<int64_t>(AscendC::VECTOR_REG_WIDTH);

    const AddNTilingData& tilingData_;
    TPipe* pPipe;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    ListTensorDesc inputList_;

    TBuf<TPosition::VECCALC> inArena;
    TBuf<TPosition::VECCALC> outBuf;
    LocalTensor<T> inAll;
    LocalTensor<T> yLocal;
    LocalTensor<T> yLocal2;

    event_t mte2ToVEvent_[STAGES];
    event_t vToMte2Event_[STAGES];
    event_t vToMte3Event_{EVENT_ID0};
    event_t mte3ToVEvent_{EVENT_ID0};

    // N < GROUP_SIZE: one group per tile, stream continued across tiles.
    bool smallN_{false};

    uint32_t blockIdx_{0};
    int64_t blockNum_{0};
    int64_t gmOffset{0};
    int64_t ubLoopNum{0};
    int64_t ubTailNum{0};
    int64_t ubBaseNum{0};
    int64_t calcNum{0};
    int64_t rightPadding{0};

    int64_t maxGroup_{0};
    int64_t tileElems_{0};
    int64_t tileBytes_{0};
    int64_t stages_{STAGES};
    int64_t chunkSize_{1};
};

template <typename T>
__aicore__ inline __gm__ T* AddNRegbaseOpt<T>::GetTensorAddr(int64_t index, int64_t offset)
{
    return inputList_.GetDataPtr<T>(index) + offset;
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::Init(GM_ADDR x, GM_ADDR y)
{
    InitParams();
    InitAndSetBuffer(x, y);
    InitEventPool();
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    blockNum_ = (tilingData_.dim0 + tilingData_.blockFormer - 1) / tilingData_.blockFormer;
    gmOffset = static_cast<int64_t>(blockIdx_) * tilingData_.blockFormer;
    ubLoopNum = (static_cast<int64_t>(blockIdx_) == blockNum_ - 1) ? tilingData_.ubLoopOfTailBlock :
                                                                     tilingData_.ubLoopOfFormerBlock;
    ubTailNum = (static_cast<int64_t>(blockIdx_) == blockNum_ - 1) ? tilingData_.ubTailOfTailBlock :
                                                                     tilingData_.ubTailOfFormerBlock;
    ubBaseNum = tilingData_.ubFormer > tilingData_.blockFormer ? tilingData_.blockFormer : tilingData_.ubFormer;
    calcNum = ubBaseNum;
    rightPadding = (calcNum * static_cast<int64_t>(sizeof(T)) + 31) / 32 * 32 / static_cast<int64_t>(sizeof(T)) -
                   calcNum;
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::InitAndSetBuffer(GM_ADDR x, GM_ADDR y)
{
    inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(x));
    yGm.SetGlobalBuffer((__gm__ T*)y);

    maxGroup_ = tilingData_.firstN;
    if (tilingData_.loopN > 0 && maxGroup_ < GROUP_SIZE) {
        maxGroup_ = GROUP_SIZE;
    }
    if (maxGroup_ > MAX_GROUP) {
        maxGroup_ = MAX_GROUP;
    }

    tileElems_ = tilingData_.ubFormer > tilingData_.blockFormer ? tilingData_.blockFormer : tilingData_.ubFormer;
    tileBytes_ = tileElems_ * static_cast<int64_t>(sizeof(T));

    // N < GROUP_SIZE: the host tiling has sized ubFormer so that
    // 2 stages x N inputs + 2 output buffers fit, so no budget check is needed.
    smallN_ = tilingData_.loopN == 0 && tilingData_.firstN < GROUP_SIZE;

    int64_t arenaBytes = 0;
    int64_t outBytes = 0;
    if (smallN_) {
        stages_ = STAGES;
        chunkSize_ = maxGroup_;
        // LoadAlign reads a full vector register on the last iteration too:
        // one register of tail padding per buffer keeps that read inside the
        // TBuf although the tile stride is only 32B aligned.
        arenaBytes = maxGroup_ * STAGES * tileBytes_ + VL_PAD_BYTES;
        outBytes = OUT_BUFS * tileBytes_ + VL_PAD_BYTES;
    } else {
        // The baseline kernel uses 6 buffers of ubFormer (3 queues x 2).  Use the
        // same budget here; it is derived from the platform UB by the host tiling.
        const int64_t ubBudget = 6 * tilingData_.ubFormer * static_cast<int64_t>(sizeof(T));
        const int64_t twoStageBytes = maxGroup_ * STAGES * tileBytes_ + tileBytes_;
        if (twoStageBytes <= ubBudget) {
            stages_ = STAGES;
            chunkSize_ = maxGroup_;
            arenaBytes = maxGroup_ * STAGES * tileBytes_;
            outBytes = tileBytes_;
        } else {
            // One stage, and split the group if a full group does not fit.
            stages_ = 1;
            int64_t maxSlots = (ubBudget - tileBytes_) / tileBytes_;
            if (maxSlots < 2) {
                maxSlots = 2;
            }
            // If one whole group fits, issue it in one chunk.  Otherwise reserve
            // slot 0 for the group sum and split the group into smaller chunks.
            if (maxSlots >= maxGroup_) {
                chunkSize_ = maxGroup_;
                arenaBytes = maxGroup_ * tileBytes_;
            } else {
                chunkSize_ = maxSlots - 1; // slot 0 is reserved for the group sum
                if (chunkSize_ < 1) {
                    chunkSize_ = 1;
                }
                arenaBytes = (chunkSize_ + 1) * tileBytes_;
            }
            outBytes = tileBytes_;
        }
    }

    pPipe->InitBuffer(inArena, static_cast<uint32_t>(arenaBytes));
    pPipe->InitBuffer(outBuf, static_cast<uint32_t>(outBytes));
    inAll = inArena.template Get<T>();
    yLocal = outBuf.template Get<T>();
    if (smallN_) {
        yLocal2 = yLocal[tileElems_];
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::InitEventPool()
{
    mte2ToVEvent_[0] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE2_V>());
    mte2ToVEvent_[1] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE2_V>());
    vToMte2Event_[0] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::V_MTE2>());
    vToMte2Event_[1] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::V_MTE2>());
    vToMte3Event_ = static_cast<event_t>(pPipe->AllocEventID<HardEvent::V_MTE3>());
    mte3ToVEvent_ = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE3_V>());

    // Both stages start free; the output buffers start free as well.
    SetFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
    SetFlag<HardEvent::V_MTE2>(vToMte2Event_[1]);
    SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::ReleaseEvents()
{
    // Every path ends with the two stage-free flags and the output-free flag
    // set (by InitEventPool or by the last Consume).  Consume them and return
    // the event IDs so no SetFlag is left without a WaitFlag.
    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[1]);
    WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_);
    pPipe->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
    pPipe->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVEvent_[1]);
    pPipe->ReleaseEventID<HardEvent::V_MTE2>(vToMte2Event_[0]);
    pPipe->ReleaseEventID<HardEvent::V_MTE2>(vToMte2Event_[1]);
    pPipe->ReleaseEventID<HardEvent::V_MTE3>(vToMte3Event_);
    pPipe->ReleaseEventID<HardEvent::MTE3_V>(mte3ToVEvent_);
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseOpt<T>::GroupBase(int64_t group) const
{
    if (group == 0) {
        return 0;
    }
    return tilingData_.firstN + (group - 1) * GROUP_SIZE;
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseOpt<T>::GroupCount(int64_t group) const
{
    return (group == 0) ? tilingData_.firstN : GROUP_SIZE;
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::CopyIn(int64_t index, int64_t offset, LocalTensor<T> dst)
{
    xGm.SetGlobalBuffer(GetTensorAddr(index, offset));
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(calcNum * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(rightPadding), 0};
    DataCopyPad(dst, xGm, copyParams, padParams);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::IssueGroup(int64_t group, int64_t offset)
{
    const int64_t stage = group % stages_;
    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[stage]);

    const int64_t base = GroupBase(group);
    const int64_t count = GroupCount(group);
    const int64_t slotBase = stage * maxGroup_;
    for (int64_t i = 0; i < count; ++i) {
        CopyIn(base + i, offset, inAll[(slotBase + i) * tileElems_]);
    }
    // DataCopy commands on the same MTE2 pipe are ordered: the flag after the
    // last copy covers the whole group.
    SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[stage]);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::ConsumeGroup(int64_t group, LocalTensor<T> yLocalIn)
{
    const int64_t stage = group % stages_;
    WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[stage]);

    const int64_t count = GroupCount(group);
    const int64_t slotBase = stage * maxGroup_;
    // g = ((x0 + x1) + ...) + x(count-1), y += g: the baseline order with the
    // intermediates in registers (one VF call for the whole group).
    ChainAdd(yLocalIn, slotBase, count);
    // The whole stage has been consumed.
    SetFlag<HardEvent::V_MTE2>(vToMte2Event_[stage]);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::IssueChunkFirst(int64_t group, int64_t chunkCount, int64_t offset)
{
    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);

    const int64_t base = GroupBase(group);
    CopyIn(base, offset, inAll[0]);
    for (int64_t i = 1; i < chunkCount; ++i) {
        CopyIn(base + i, offset, inAll[i * tileElems_]);
    }
    SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::IssueChunk(int64_t group, int64_t chunkStart, int64_t chunkCount,
                                                     int64_t offset)
{
    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);

    const int64_t base = GroupBase(group) + chunkStart;
    for (int64_t i = 0; i < chunkCount; ++i) {
        CopyIn(base + i, offset, inAll[(1 + i) * tileElems_]);
    }
    SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::ProcessGroupChunked(int64_t group, LocalTensor<T> yLocalIn, int64_t offset)
{
    const int64_t count = GroupCount(group);
    const int64_t firstCount = chunkSize_ < count ? chunkSize_ : count;

    IssueChunkFirst(group, firstCount, offset);
    WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
    LocalTensor<T> x1 = inAll[0];
    for (int64_t i = 1; i < firstCount; ++i) {
        AddVF(x1, inAll[i * tileElems_]);
    }

    int64_t chunkStart = firstCount;
    if (chunkStart < count) {
        SetFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
    }
    while (chunkStart < count) {
        const int64_t chunkCount = (count - chunkStart) < chunkSize_ ? (count - chunkStart) : chunkSize_;
        IssueChunk(group, chunkStart, chunkCount, offset);
        WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[0]);
        for (int64_t i = 0; i < chunkCount; ++i) {
            AddVF(x1, inAll[(1 + i) * tileElems_]);
        }
        chunkStart += chunkCount;
        if (chunkStart < count) {
            SetFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
        }
    }

    AddVF(yLocalIn, x1);
    // Slot 0 (x1) is still read by the Add above; keep the stage busy until
    // the group sum has been consumed.
    SetFlag<HardEvent::V_MTE2>(vToMte2Event_[0]);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::LoopProcess(int64_t index)
{
    const int64_t offset = index * ubBaseNum + gmOffset;

    WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_);
    Duplicate(yLocal, static_cast<T>(0.0), calcNum);

    const int64_t groupNum = 1 + tilingData_.loopN;
    if (stages_ == STAGES) {
        IssueGroup(0, offset);
        for (int64_t group = 0; group < groupNum; ++group) {
            if (group + 1 < groupNum) {
                IssueGroup(group + 1, offset);
            }
            ConsumeGroup(group, yLocal);
        }
    } else {
        for (int64_t group = 0; group < groupNum; ++group) {
            ProcessGroupChunked(group, yLocal, offset);
        }
    }

    SetFlag<HardEvent::V_MTE3>(vToMte3Event_);
    WaitFlag<HardEvent::V_MTE3>(vToMte3Event_);
    CopyOut(offset);
    SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::SetTileCalc(int64_t tile)
{
    calcNum = (tile == ubLoopNum - 1) ? ubTailNum : ubBaseNum;
    rightPadding = (calcNum * static_cast<int64_t>(sizeof(T)) + 31) / 32 * 32 / static_cast<int64_t>(sizeof(T)) -
                   calcNum;
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::IssueSmallNTile(int64_t tile, int64_t offset)
{
    const int64_t stage = tile % stages_;
    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[stage]);

    // The single group holds inputs 0 .. firstN-1.
    const int64_t slotBase = stage * maxGroup_;
    for (int64_t i = 0; i < maxGroup_; ++i) {
        CopyIn(i, offset, inAll[(slotBase + i) * tileElems_]);
    }
    // DataCopy commands on the same MTE2 pipe are ordered: the flag after the
    // last copy covers the whole tile.
    SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[stage]);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::ConsumeSmallNTile(int64_t tile, LocalTensor<T> yIn)
{
    const int64_t stage = tile % stages_;
    WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[stage]);

    const int64_t slotBase = stage * maxGroup_;
    // The tile is accumulated in registers with exactly the baseline order:
    // g = ((x0 + x1) + ...) + x(N-1), y = 0 + g (y was zeroed above).
    ChainAdd(yIn, slotBase, maxGroup_);
    // The whole stage has been consumed.
    SetFlag<HardEvent::V_MTE2>(vToMte2Event_[stage]);
}

// Register-resident group sum.  Same binary adds in the same order as the
// baseline (x1 = x0; x1 += xi; y += x1), but the intermediates stay in
// registers and the whole group is one VF call instead of COUNT calls: the
// scalar pipe (which issues every VF instruction) does far less work per input.
// The VF scope holds loops only; anything conditional there must be decided at
// compile time (if constexpr), never by a runtime branch.
template <typename T>
template <int64_t COUNT>
__aicore__ inline void AddNRegbaseOpt<T>::ChainAddImpl(LocalTensor<T> yIn, int64_t slotBase)
{
    __ubuf__ T* yAddr = (__ubuf__ T*)yIn.GetPhyAddr();
    // The input slots of a group are contiguous in UB: slot slotBase + j starts
    // j * tileElems_ elements after slot slotBase.
    __ubuf__ T* xAddr = (__ubuf__ T*)inAll[slotBase * tileElems_].GetPhyAddr();
    const int64_t slotStride = tileElems_;
    uint32_t dtypeSize = sizeof(T);
    uint16_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoop = (calcNum + VL - 1) / VL;
    uint32_t sreg = static_cast<uint32_t>(calcNum);
    // Loops in the VF scope need a uint16_t induction variable.
    constexpr uint16_t count = static_cast<uint16_t>(COUNT);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> acc;
        AscendC::Reg::RegTensor<T> val;
        AscendC::Reg::RegTensor<T> y;
        AscendC::Reg::MaskReg mask;
        for (uint16_t i = 0; i < vfLoop; i++) {
            mask = AscendC::Reg::UpdateMask<T>(sreg);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(acc, xAddr + i * VL);
            // g = ((x0 + x1) + x2) + ... + x(COUNT-1), left to right.
            if constexpr (sizeof(T) < 8) {
                // 2B/4B: the group loop is unrolled by the compiler.  Kept as
                // a loop, the per-input loop control stays in the VF stream
                // and the vector pipe time triples.
#pragma unroll
                for (uint16_t j = 1; j < count; j++) {
                    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(val, xAddr + j * slotStride + i * VL);
                    AscendC::Reg::Add(acc, acc, val, mask);
                }
            } else {
                // 8B adds are bound by the vector pipe itself; the unrolled
                // form measured 3-6% slower there, so keep the plain loop.
                for (uint16_t j = 1; j < count; j++) {
                    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(val, xAddr + j * slotStride + i * VL);
                    AscendC::Reg::Add(acc, acc, val, mask);
                }
            }
            // y += g (for the N < GROUP_SIZE tiles y holds zeros, so this is
            // the baseline's y = 0 + g).
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(y, yAddr + i * VL);
            AscendC::Reg::Add(val, y, acc, mask);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(yAddr + i * VL, val, mask);
        }
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::ChainAdd(LocalTensor<T> yIn, int64_t slotBase, int64_t count)
{
    switch (count) {
        case 2:
            ChainAddImpl<2>(yIn, slotBase);
            break;
        case 3:
            ChainAddImpl<3>(yIn, slotBase);
            break;
        case 4:
            ChainAddImpl<4>(yIn, slotBase);
            break;
        case 5:
            ChainAddImpl<5>(yIn, slotBase);
            break;
        case 6:
            ChainAddImpl<6>(yIn, slotBase);
            break;
        case 7:
            ChainAddImpl<7>(yIn, slotBase);
            break;
        case 8:
            ChainAddImpl<8>(yIn, slotBase);
            break;
        case 9:
            ChainAddImpl<9>(yIn, slotBase);
            break;
        default:
            // Not produced by the host tiling; keep the baseline arithmetic.
            LocalTensor<T> x1 = inAll[slotBase * tileElems_];
            for (int64_t i = 1; i < count; ++i) {
                AddVF(x1, inAll[(slotBase + i) * tileElems_]);
            }
            AddVF(yIn, x1);
            break;
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::CopyOutTile(int64_t offset, int64_t count, LocalTensor<T> yIn)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGm[offset], yIn, copyParams);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::ProcessSmallN()
{
    // Flat stream over the tiles of this block.  Tile t+1 is issued (MTE2)
    // before tile t is consumed (V).  Two output buffers alternate per tile and
    // are written back together after an odd tile, so the write-back (MTE3)
    // overlaps the loads of the following tiles and one MTE3 command covers
    // two tiles.
    SetTileCalc(0);
    IssueSmallNTile(0, gmOffset);

    for (int64_t tile = 0; tile < ubLoopNum; ++tile) {
        const int64_t offset = tile * ubBaseNum + gmOffset;
        if (tile + 1 < ubLoopNum) {
            SetTileCalc(tile + 1);
            IssueSmallNTile(tile + 1, offset + ubBaseNum);
        }

        const bool even = (tile % OUT_BUFS) == 0;
        LocalTensor<T> yIn = even ? yLocal : yLocal2;
        SetTileCalc(tile);

        // Before an even tile both output buffers are free: the pair written
        // after the previous odd tile has landed.
        if (even) {
            WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_);
        }
        Duplicate(yIn, static_cast<T>(0.0), calcNum);

        ConsumeSmallNTile(tile, yIn);

        // Write back after an odd tile (the pair tile-1 / tile), or after a
        // single trailing even tile.
        if (!even || tile == ubLoopNum - 1) {
            SetFlag<HardEvent::V_MTE3>(vToMte3Event_);
            WaitFlag<HardEvent::V_MTE3>(vToMte3Event_);
            if (even) {
                CopyOutTile(offset, calcNum, yLocal);
            } else if (calcNum == ubBaseNum) {
                // Two full tiles are contiguous in UB and in GM.
                CopyOutTile(offset - ubBaseNum, OUT_BUFS * ubBaseNum, yLocal);
            } else {
                CopyOutTile(offset - ubBaseNum, ubBaseNum, yLocal);
                CopyOutTile(offset, calcNum, yLocal2);
            }
            SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_);
        }
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::CopyOut(int64_t offset)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(calcNum * sizeof(T)), 0, 0, 0};
    DataCopyPad(yGm[offset], yLocal, copyParams);
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::Process()
{
    if (static_cast<int64_t>(blockIdx_) >= blockNum_) {
        ReleaseEvents();
        return;
    }

    if (smallN_) {
        ProcessSmallN();
    } else {
        for (int64_t i = 0; i < ubLoopNum; ++i) {
            if (i == ubLoopNum - 1) {
                calcNum = ubTailNum;
                rightPadding = (calcNum * static_cast<int64_t>(sizeof(T)) + 31) / 32 * 32 /
                                   static_cast<int64_t>(sizeof(T)) -
                               calcNum;
            }
            LoopProcess(i);
        }
    }
    ReleaseEvents();
}

template <typename T>
__aicore__ inline void AddNRegbaseOpt<T>::AddVF(LocalTensor<T> x1Local, LocalTensor<T> x2Local)
{
    __ubuf__ T* x1Addr = (__ubuf__ T*)x1Local.GetPhyAddr();
    __ubuf__ T* x2Addr = (__ubuf__ T*)x2Local.GetPhyAddr();
    uint32_t dtypeSize = sizeof(T);
    uint16_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoop = (calcNum + VL - 1) / VL;
    uint32_t sreg = static_cast<uint32_t>(calcNum);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> vreg1;
        AscendC::Reg::RegTensor<T> vreg2;
        AscendC::Reg::RegTensor<T> vreg3;
        AscendC::Reg::MaskReg mask;
        for (uint16_t i = 0; i < vfLoop; i++) {
            mask = AscendC::Reg::UpdateMask<T>(sreg);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(vreg1, x1Addr + i * VL);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(vreg2, x2Addr + i * VL);
            AscendC::Reg::Add(vreg3, vreg1, vreg2, mask);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(x1Addr + i * VL, vreg3, mask);
        }
    }
}

} // namespace AddNRegbaseOpt

#endif
