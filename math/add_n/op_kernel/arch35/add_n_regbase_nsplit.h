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
 * \file add_n_regbase.h
 * \brief
 */

#ifndef OP_KERNEL_V35_ADD_N_REGBASE_NSPLIT_H
#define OP_KERNEL_V35_ADD_N_REGBASE_NSPLIT_H

#include "kernel_operator_list_tensor_intf.h"
#include "kernel_operator_block_sync_intf.h"

namespace AddNRegbaseNSplit {
using namespace AscendC;

constexpr int64_t ADDN_NSPLIT_GROUP_SIZE = 8;
constexpr int64_t ADDN_NSPLIT_MAX_GROUP = 9;
constexpr int64_t ADDN_NSPLIT_STAGES = 2;
constexpr int64_t ADDN_NSPLIT_ALIGN_BYTES = 32;
// DataCopyParams.blockCount is limited to UINT12_MAX (4095): the host
// admission caps the groups at this value and the reduce copies the rows in
// batches of at most this many.
constexpr int64_t ADDN_NSPLIT_MAX_GROUPS = 4095;
// LoadAlign always reads a full vector register while a reduce chunk row is
// only 32B aligned; one register of tail padding keeps that read inside redBuf.
constexpr int64_t ADDN_NSPLIT_VL_PAD_BYTES = static_cast<int64_t>(AscendC::VECTOR_REG_WIDTH);
// Kept free of the ElewiseTiling UB budget (6 * ubFormer * sizeof(T)).
constexpr int64_t ADDN_NSPLIT_UB_RESERVE_BYTES = 1024;
// Smallest M chunk of the reduce, so that a small M stays a single chunk.
constexpr int64_t ADDN_NSPLIT_MIN_CHUNK_BYTES = 1024;

template <typename T>
class AddNRegbaseNSplit {
public:
    __aicore__ inline AddNRegbaseNSplit(const AddNTilingData& tilingData, TPipe* pipe)
        : tilingData_(tilingData), pPipe(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void Process();

private:
    __aicore__ inline __gm__ T* GetTensorAddr(int64_t index);
    __aicore__ inline int64_t GroupBase(int64_t group) const;
    __aicore__ inline int64_t GroupCount(int64_t group) const;
    __aicore__ inline int64_t TileOffset(int64_t tile) const;
    __aicore__ inline int64_t TileCount(int64_t tile) const;
    static __aicore__ inline int64_t AlignElems(int64_t elems);
    __aicore__ inline void InitParams();
    __aicore__ inline void InitAndSetBuffer(GM_ADDR x, GM_ADDR y, GM_ADDR workspace);
    // Phase 1: group sums of the units of this block.
    __aicore__ inline void ComputeUnits();
    __aicore__ inline void IssueUnit(int64_t unit, int64_t stage);
    __aicore__ inline void ConsumeUnit(int64_t unit, int64_t stage);
    // g = ((x0 + x1) + ...) + x(inputs-1) over count elements, left to right
    // in registers.  Same adds, same order as the baseline.
    template <int64_t COUNT>
    __aicore__ inline void GroupSumImpl(LocalTensor<T> dst, LocalTensor<T> src, int64_t count, int64_t slotStride);
    __aicore__ inline void GroupSum(LocalTensor<T> dst, LocalTensor<T> src, int64_t inputs, int64_t count,
                                    int64_t slotStride);
    // Phase 2: y = 0 + g0; y += g1; ...; y += g(groups-1) on the chunks of M
    // owned by this block.
    __aicore__ inline void Reduce();
    __aicore__ inline void ReduceChunk(int64_t count);
    __aicore__ inline void AddVF(LocalTensor<T> x1Local, LocalTensor<T> x2Local, int64_t count);
    // Consumes the stage-free and reduce-free flags and releases every event ID.
    __aicore__ inline void ReleaseEvents();

    const AddNTilingData& tilingData_;
    TPipe* pPipe;

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<T> wsGm;
    ListTensorDesc inputList_;

    // Phase 1: STAGES x (MAX_GROUP input slots + 1 partial) of one M tile.
    TBuf<TPosition::VECCALC> inBuf;
    TBuf<TPosition::VECCALC> pBuf;
    LocalTensor<T> xLocal;
    LocalTensor<T> pLocal;
    // Phase 2: groups x chunk rows, one output chunk.
    TBuf<TPosition::VECCALC> redBuf;
    TBuf<TPosition::VECCALC> yBuf;
    LocalTensor<T> rLocal;
    LocalTensor<T> yLocal;

    event_t mte2ToVEvent_[ADDN_NSPLIT_STAGES];
    event_t vToMte2Event_[ADDN_NSPLIT_STAGES];
    event_t vToMte3Event_[ADDN_NSPLIT_STAGES];
    event_t mte3ToVEvent_[ADDN_NSPLIT_STAGES];
    event_t redMte2ToVEvent_{EVENT_ID0};
    event_t redVToMte3Event_{EVENT_ID0};
    event_t redMte3ToVEvent_{EVENT_ID0};
    event_t redMte3ToMte2Event_{EVENT_ID0};

    uint32_t blockIdx_{0};
    int64_t blockNum_{0};
    int64_t elemNum_{0};    // M
    int64_t groupNum_{0};   // groups = 1 + loopN
    int64_t tileNum_{0};    // M tiles = blockNum of the ElewiseTiling
    int64_t tileElems_{0};  // blockFormer
    int64_t rowElems_{0};   // align32(M * sizeof(T)) / sizeof(T), workspace row
    int64_t slotElems_{0};  // align32(blockFormer * sizeof(T)) / sizeof(T)
    int64_t unitNum_{0};    // tileNum_ * groupNum_
    int64_t unitCount_{0};  // units of this block
    int64_t chunkElems_{0}; // M chunk of the reduce
    int64_t chunkNum_{0};
};

template <typename T>
__aicore__ inline __gm__ T* AddNRegbaseNSplit<T>::GetTensorAddr(int64_t index)
{
    return inputList_.GetDataPtr<T>(index);
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseNSplit<T>::GroupBase(int64_t group) const
{
    if (group == 0) {
        return 0;
    }
    return tilingData_.firstN + (group - 1) * ADDN_NSPLIT_GROUP_SIZE;
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseNSplit<T>::GroupCount(int64_t group) const
{
    return (group == 0) ? tilingData_.firstN : ADDN_NSPLIT_GROUP_SIZE;
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseNSplit<T>::TileOffset(int64_t tile) const
{
    return tile * tileElems_;
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseNSplit<T>::TileCount(int64_t tile) const
{
    const int64_t rest = elemNum_ - TileOffset(tile);
    return rest < tileElems_ ? rest : tileElems_;
}

template <typename T>
__aicore__ inline int64_t AddNRegbaseNSplit<T>::AlignElems(int64_t elems)
{
    const int64_t alignElems = ADDN_NSPLIT_ALIGN_BYTES / static_cast<int64_t>(sizeof(T));
    return (elems + alignElems - 1) / alignElems * alignElems;
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR workspace)
{
    InitParams();
    InitAndSetBuffer(x, y, workspace);
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    blockNum_ = GetBlockNum();
    elemNum_ = tilingData_.dim0;
    groupNum_ = 1 + tilingData_.loopN;
    tileNum_ = tilingData_.blockNum;
    tileElems_ = tilingData_.blockFormer;
    rowElems_ = AlignElems(elemNum_);
    slotElems_ = AlignElems(tileElems_);

    // Units are handed out round robin, so every block owns the same number
    // of them, give or take one.
    unitNum_ = tileNum_ * groupNum_;
    if (static_cast<int64_t>(blockIdx_) < unitNum_) {
        unitCount_ = (unitNum_ - static_cast<int64_t>(blockIdx_) + blockNum_ - 1) / blockNum_;
    } else {
        unitCount_ = 0;
    }

    // Reduce chunk: all blocks share the M direction.  A chunk is one KB at
    // least (small M stays a single chunk), never larger than the block's
    // share, and groups x chunk must fit what is left of the UB budget.
    const int64_t dtypeSize = static_cast<int64_t>(sizeof(T));
    const int64_t ubBytes = 6 * tilingData_.ubFormer * dtypeSize;
    const int64_t stage1Bytes = ADDN_NSPLIT_STAGES * (ADDN_NSPLIT_MAX_GROUP + 1) * slotElems_ * dtypeSize;
    int64_t reduceBudget = ubBytes - stage1Bytes - ADDN_NSPLIT_UB_RESERVE_BYTES - ADDN_NSPLIT_VL_PAD_BYTES;
    if (reduceBudget < 0) {
        reduceBudget = 0;
    }
    int64_t maxChunk = reduceBudget / (groupNum_ * dtypeSize);
    const int64_t share = (elemNum_ + blockNum_ - 1) / blockNum_;
    int64_t chunk = share > (ADDN_NSPLIT_MIN_CHUNK_BYTES / dtypeSize) ? share :
                                                                        (ADDN_NSPLIT_MIN_CHUNK_BYTES / dtypeSize);
    chunk = AlignElems(chunk);
    if (chunk > maxChunk) {
        chunk = maxChunk / (ADDN_NSPLIT_ALIGN_BYTES / dtypeSize) * (ADDN_NSPLIT_ALIGN_BYTES / dtypeSize);
    }
    if (chunk > rowElems_) {
        chunk = rowElems_;
    }
    chunkElems_ = chunk;
    chunkNum_ = chunkElems_ > 0 ? (elemNum_ + chunkElems_ - 1) / chunkElems_ : 0;
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::InitAndSetBuffer(GM_ADDR x, GM_ADDR y, GM_ADDR workspace)
{
    inputList_ = ListTensorDesc(reinterpret_cast<__gm__ void*>(x));
    yGm.SetGlobalBuffer((__gm__ T*)y);
    wsGm.SetGlobalBuffer((__gm__ T*)workspace, groupNum_ * rowElems_);

    const int64_t dtypeSize = static_cast<int64_t>(sizeof(T));
    pPipe->InitBuffer(inBuf,
                      static_cast<uint32_t>(ADDN_NSPLIT_STAGES * ADDN_NSPLIT_MAX_GROUP * slotElems_ * dtypeSize));
    pPipe->InitBuffer(pBuf, static_cast<uint32_t>(ADDN_NSPLIT_STAGES * slotElems_ * dtypeSize));
    xLocal = inBuf.template Get<T>();
    pLocal = pBuf.template Get<T>();
    if (chunkElems_ > 0) {
        // One register of tail padding: ReduceChunk loads a full register on
        // the last row too.
        pPipe->InitBuffer(redBuf,
                          static_cast<uint32_t>(groupNum_ * chunkElems_ * dtypeSize + ADDN_NSPLIT_VL_PAD_BYTES));
        pPipe->InitBuffer(yBuf, static_cast<uint32_t>(chunkElems_ * dtypeSize));
        rLocal = redBuf.template Get<T>();
        yLocal = yBuf.template Get<T>();
    }

    for (int64_t s = 0; s < ADDN_NSPLIT_STAGES; ++s) {
        mte2ToVEvent_[s] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE2_V>());
        vToMte2Event_[s] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::V_MTE2>());
        vToMte3Event_[s] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::V_MTE3>());
        mte3ToVEvent_[s] = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE3_V>());
        // Both stages start free.
        SetFlag<HardEvent::V_MTE2>(vToMte2Event_[s]);
        SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[s]);
    }
    // Dedicated events for the reduce: the last unit leaves its stage flags
    // set, and those must not be consumed by the reduce.
    redMte2ToVEvent_ = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE2_V>());
    redVToMte3Event_ = static_cast<event_t>(pPipe->AllocEventID<HardEvent::V_MTE3>());
    redMte3ToVEvent_ = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE3_V>());
    redMte3ToMte2Event_ = static_cast<event_t>(pPipe->AllocEventID<HardEvent::MTE3_MTE2>());
    SetFlag<HardEvent::MTE3_V>(redMte3ToVEvent_);
    SetFlag<HardEvent::MTE3_MTE2>(redMte3ToMte2Event_);
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::ComputeUnits()
{
    if (unitCount_ <= 0) {
        return;
    }
    const int64_t stride = blockNum_;
    for (int64_t j = 0; j < unitCount_; ++j) {
        const int64_t unit = static_cast<int64_t>(blockIdx_) + j * stride;
        const int64_t stage = j % ADDN_NSPLIT_STAGES;
        IssueUnit(unit, stage);
        if (j > 0) {
            // The other stage holds unit j - 1, whose copies were issued one
            // iteration ago.
            ConsumeUnit(unit - stride, (stage == 0) ? ADDN_NSPLIT_STAGES - 1 : stage - 1);
        }
    }
    const int64_t lastJ = unitCount_ - 1;
    const int64_t lastStage = lastJ % ADDN_NSPLIT_STAGES;
    ConsumeUnit(static_cast<int64_t>(blockIdx_) + lastJ * stride, lastStage);
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::IssueUnit(int64_t unit, int64_t stage)
{
    const int64_t tile = unit / groupNum_;
    const int64_t group = unit % groupNum_;
    const int64_t offset = TileOffset(tile);
    const int64_t count = TileCount(tile);
    const int64_t inputs = GroupCount(group);
    const int64_t base = GroupBase(group);

    WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[stage]);
    // DataCopyPad pads in elements up to the next 32B boundary, like the
    // other add_n kernels (a tail tile is shorter than the slot).
    const uint8_t rightPadding = static_cast<uint8_t>(AlignElems(count) - count);
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, rightPadding, 0};
    const int64_t slotBase = stage * ADDN_NSPLIT_MAX_GROUP;
    for (int64_t i = 0; i < inputs; ++i) {
        xGm.SetGlobalBuffer(GetTensorAddr(base + i) + offset);
        DataCopyPad(xLocal[(slotBase + i) * slotElems_], xGm, copyParams, padParams);
    }
    // DataCopy commands on the same MTE2 pipe are ordered: the flag after the
    // last copy covers the whole unit.
    SetFlag<HardEvent::MTE2_V>(mte2ToVEvent_[stage]);
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::ConsumeUnit(int64_t unit, int64_t stage)
{
    const int64_t tile = unit / groupNum_;
    const int64_t group = unit % groupNum_;
    const int64_t offset = TileOffset(tile);
    const int64_t count = TileCount(tile);

    WaitFlag<HardEvent::MTE2_V>(mte2ToVEvent_[stage]);
    // The partial buffer of the stage is free again: its copy-out has landed.
    WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[stage]);

    GroupSum(pLocal[stage * slotElems_], xLocal[stage * ADDN_NSPLIT_MAX_GROUP * slotElems_], GroupCount(group), count,
             slotElems_);
    SetFlag<HardEvent::V_MTE2>(vToMte2Event_[stage]);

    // Row g of the workspace, this tile's segment.  The length is 32B aligned
    // and lies inside the row (align32(M)).
    SetFlag<HardEvent::V_MTE3>(vToMte3Event_[stage]);
    WaitFlag<HardEvent::V_MTE3>(vToMte3Event_[stage]);
    DataCopy(wsGm[group * rowElems_ + offset], pLocal[stage * slotElems_], AlignElems(count));
    SetFlag<HardEvent::MTE3_V>(mte3ToVEvent_[stage]);
}

template <typename T>
template <int64_t COUNT>
__aicore__ inline void AddNRegbaseNSplit<T>::GroupSumImpl(LocalTensor<T> dst, LocalTensor<T> src, int64_t count,
                                                          int64_t slotStride)
{
    __ubuf__ T* xAddr = (__ubuf__ T*)src.GetPhyAddr();
    __ubuf__ T* pAddr = (__ubuf__ T*)dst.GetPhyAddr();
    uint32_t dtypeSize = sizeof(T);
    uint16_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoop = (count + VL - 1) / VL;
    uint32_t sreg = static_cast<uint32_t>(count);
    // Loops in the VF scope need a uint16_t induction variable; anything
    // conditional there is decided at compile time.
    constexpr uint16_t inputs = static_cast<uint16_t>(COUNT);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> acc;
        AscendC::Reg::RegTensor<T> val;
        AscendC::Reg::MaskReg mask;
        for (uint16_t i = 0; i < vfLoop; i++) {
            mask = AscendC::Reg::UpdateMask<T>(sreg);
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(acc, xAddr + i * VL);
            // g = ((x0 + x1) + x2) + ... + x(inputs-1), left to right.
            if constexpr (sizeof(T) < 8) {
                // Same as add_n_regbase_opt.h: 2B/4B need the unrolled group
                // loop, 8B is bound by the vector pipe itself.
#pragma unroll
                for (uint16_t j = 1; j < inputs; j++) {
                    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(val, xAddr + j * slotStride + i * VL);
                    AscendC::Reg::Add(acc, acc, val, mask);
                }
            } else {
                for (uint16_t j = 1; j < inputs; j++) {
                    AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(val, xAddr + j * slotStride + i * VL);
                    AscendC::Reg::Add(acc, acc, val, mask);
                }
            }
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(pAddr + i * VL, acc, mask);
        }
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::GroupSum(LocalTensor<T> dst, LocalTensor<T> src, int64_t inputs,
                                                      int64_t count, int64_t slotStride)
{
    switch (inputs) {
        case 1:
            // g = x0: no add at all.
            GroupSumImpl<1>(dst, src, count, slotStride);
            break;
        case 2:
            GroupSumImpl<2>(dst, src, count, slotStride);
            break;
        case 3:
            GroupSumImpl<3>(dst, src, count, slotStride);
            break;
        case 4:
            GroupSumImpl<4>(dst, src, count, slotStride);
            break;
        case 5:
            GroupSumImpl<5>(dst, src, count, slotStride);
            break;
        case 6:
            GroupSumImpl<6>(dst, src, count, slotStride);
            break;
        case 7:
            GroupSumImpl<7>(dst, src, count, slotStride);
            break;
        case 8:
            GroupSumImpl<8>(dst, src, count, slotStride);
            break;
        case 9:
            GroupSumImpl<9>(dst, src, count, slotStride);
            break;
        default:
            // Not produced by the host tiling; keep the baseline arithmetic
            // with one VF call per input (p = x0; p += xi), in the first slot.
            Duplicate(dst, static_cast<T>(0.0), static_cast<int32_t>(slotStride));
            for (int64_t i = 1; i < inputs; ++i) {
                AddVF(src, src[i * slotStride], count);
            }
            AddVF(dst, src, count);
            break;
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::Reduce()
{
    for (int64_t chunk = static_cast<int64_t>(blockIdx_); chunk < chunkNum_; chunk += blockNum_) {
        const int64_t offset = chunk * chunkElems_;
        int64_t count = elemNum_ - offset;
        if (count > chunkElems_) {
            count = chunkElems_;
        }
        // Rows are 32B aligned and the offset is a multiple of the 32B aligned
        // chunk, so a plain 2D copy fetches every row of the chunk at once.
        // The copied length is the count rounded up to 32B: it stays inside
        // the row (align32(M)) and inside the chunk, and the padded elements
        // are never written to y.
        int64_t copyElems = AlignElems(count);
        if (copyElems > chunkElems_) {
            copyElems = chunkElems_;
        }
        const int64_t bytes = static_cast<int64_t>(sizeof(T));
        const uint16_t blockLen = static_cast<uint16_t>(copyElems * bytes / ADDN_NSPLIT_ALIGN_BYTES);
        const uint16_t srcStride = static_cast<uint16_t>((rowElems_ - copyElems) * bytes / ADDN_NSPLIT_ALIGN_BYTES);
        const uint16_t dstStride = static_cast<uint16_t>((chunkElems_ - copyElems) * bytes / ADDN_NSPLIT_ALIGN_BYTES);

        WaitFlag<HardEvent::MTE3_MTE2>(redMte3ToMte2Event_);
        // DataCopyParams.blockCount is limited to ADDN_NSPLIT_MAX_GROUPS: the
        // host caps the groups there, so this loop runs one batch for every
        // admitted shape.
        for (int64_t rowBase = 0; rowBase < groupNum_; rowBase += ADDN_NSPLIT_MAX_GROUPS) {
            const int64_t rest = groupNum_ - rowBase;
            const int64_t rows = rest < ADDN_NSPLIT_MAX_GROUPS ? rest : ADDN_NSPLIT_MAX_GROUPS;
            DataCopyParams copyParams = {static_cast<uint16_t>(rows), blockLen, srcStride, dstStride};
            DataCopy(rLocal[rowBase * chunkElems_], wsGm[rowBase * rowElems_ + offset], copyParams);
        }
        SetFlag<HardEvent::MTE2_V>(redMte2ToVEvent_);

        WaitFlag<HardEvent::MTE3_V>(redMte3ToVEvent_);
        WaitFlag<HardEvent::MTE2_V>(redMte2ToVEvent_);
        ReduceChunk(count);

        SetFlag<HardEvent::V_MTE3>(redVToMte3Event_);
        WaitFlag<HardEvent::V_MTE3>(redVToMte3Event_);
        DataCopyExtParams outParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(count * bytes), 0, 0, 0};
        DataCopyPad(yGm[offset], yLocal, outParams);
        SetFlag<HardEvent::MTE3_V>(redMte3ToVEvent_);
        SetFlag<HardEvent::MTE3_MTE2>(redMte3ToMte2Event_);
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::ReduceChunk(int64_t count)
{
    __ubuf__ T* rAddr = (__ubuf__ T*)rLocal.GetPhyAddr();
    __ubuf__ T* yAddr = (__ubuf__ T*)yLocal.GetPhyAddr();
    const int64_t rowStride = chunkElems_;
    uint32_t dtypeSize = sizeof(T);
    uint16_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoop = (count + VL - 1) / VL;
    uint32_t sreg = static_cast<uint32_t>(count);
    // The host admission caps the groups at ADDN_NSPLIT_MAX_GROUPS, so the
    // row count fits uint16 exactly.
    uint16_t rows = static_cast<uint16_t>(groupNum_);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<T> acc;
        AscendC::Reg::RegTensor<T> val;
        AscendC::Reg::MaskReg mask;
        for (uint16_t i = 0; i < vfLoop; i++) {
            mask = AscendC::Reg::UpdateMask<T>(sreg);
            // The baseline starts from y = 0.
            AscendC::Reg::Duplicate(acc, static_cast<T>(0), mask);
            // y += g0; y += g1; ... in the baseline order.
            for (uint16_t k = 0; k < rows; k++) {
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(val, rAddr + k * rowStride + i * VL);
                AscendC::Reg::Add(acc, acc, val, mask);
            }
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(yAddr + i * VL, acc, mask);
        }
    }
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::Process()
{
    ComputeUnits();
    // Every launched block has to join the barrier; SyncAll() starts with a
    // PipeBarrier<PIPE_ALL>, so the partial sums have landed in GM.
    SyncAll();
    Reduce();
    ReleaseEvents();
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::ReleaseEvents()
{
    // Every launched block reaches this point with the stage-free and
    // reduce-free flags set (by InitAndSetBuffer or by the last Consume /
    // Reduce chunk).  Consume them and return the event IDs so no SetFlag is
    // left without a WaitFlag.
    for (int64_t s = 0; s < ADDN_NSPLIT_STAGES; ++s) {
        WaitFlag<HardEvent::V_MTE2>(vToMte2Event_[s]);
        WaitFlag<HardEvent::MTE3_V>(mte3ToVEvent_[s]);
    }
    WaitFlag<HardEvent::MTE3_V>(redMte3ToVEvent_);
    WaitFlag<HardEvent::MTE3_MTE2>(redMte3ToMte2Event_);
    for (int64_t s = 0; s < ADDN_NSPLIT_STAGES; ++s) {
        pPipe->ReleaseEventID<HardEvent::MTE2_V>(mte2ToVEvent_[s]);
        pPipe->ReleaseEventID<HardEvent::V_MTE2>(vToMte2Event_[s]);
        pPipe->ReleaseEventID<HardEvent::V_MTE3>(vToMte3Event_[s]);
        pPipe->ReleaseEventID<HardEvent::MTE3_V>(mte3ToVEvent_[s]);
    }
    pPipe->ReleaseEventID<HardEvent::MTE2_V>(redMte2ToVEvent_);
    pPipe->ReleaseEventID<HardEvent::V_MTE3>(redVToMte3Event_);
    pPipe->ReleaseEventID<HardEvent::MTE3_V>(redMte3ToVEvent_);
    pPipe->ReleaseEventID<HardEvent::MTE3_MTE2>(redMte3ToMte2Event_);
}

template <typename T>
__aicore__ inline void AddNRegbaseNSplit<T>::AddVF(LocalTensor<T> x1Local, LocalTensor<T> x2Local, int64_t count)
{
    __ubuf__ T* x1Addr = (__ubuf__ T*)x1Local.GetPhyAddr();
    __ubuf__ T* x2Addr = (__ubuf__ T*)x2Local.GetPhyAddr();
    uint32_t dtypeSize = sizeof(T);
    uint16_t VL = AscendC::VECTOR_REG_WIDTH / dtypeSize;
    uint16_t vfLoop = (count + VL - 1) / VL;
    uint32_t sreg = static_cast<uint32_t>(count);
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

} // namespace AddNRegbaseNSplit

#endif // OP_KERNEL_V35_ADD_N_REGBASE_NSPLIT_H
