/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file one_hot_write_once.h
 * \brief UB Write-Once kernels for axis-last one-hot (keys 1003/1004).
 */

#ifndef ONE_HOT_WRITE_ONCE_IMPL_H
#define ONE_HOT_WRITE_ONCE_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"

using namespace AscendC;

namespace OneHot {

constexpr uint32_t kWriteOnceThreads = 1024;

template <HardEvent E>
__aicore__ inline event_t AllocEv()
{
    return static_cast<event_t>(GetTPipePtr()->AllocEventID<E>());
}
template <HardEvent E>
__aicore__ inline void ReleaseEv(event_t id)
{
    GetTPipePtr()->ReleaseEventID<E>(id);
}
template <HardEvent E>
__aicore__ inline void SyncEv(event_t id)
{
    SetFlag<E>(id);
    WaitFlag<E>(id);
}

// ------------------------- SIMT patch vector functions -------------------------
// 1003/1004: tile[row * depth + x[row]] = onValue.
// The input x chunk is staged into UB by MTE2 so the VF scans UB instead of GM.
template <typename T1, typename T3>
__simt_callee__ inline void WriteOncePatchOne(int64_t idx, int64_t depth, T3 onValue, __ubuf__ T1* inputData,
                                              __ubuf__ T3* tileData)
{
    int64_t index = static_cast<int64_t>(inputData[idx]);
    if (index < depth && index >= 0) {
        tileData[idx * depth + index] = onValue;
    }
}

template <int32_t LN, typename T1, typename T3>
__simt_vf__ __aicore__ LAUNCH_BOUND(LN) inline void SimtPatchUbN(int64_t rowCount, int64_t depth, T3 onValue,
                                                                 __ubuf__ T1* inputData, __ubuf__ T3* tileData)
{
    const int64_t stride = static_cast<int64_t>(blockDim.x);
    int64_t idx = static_cast<int64_t>(threadIdx.x);
    for (; idx + 3 * stride < rowCount; idx += 4 * stride) {
        WriteOncePatchOne(idx, depth, onValue, inputData, tileData);
        WriteOncePatchOne(idx + stride, depth, onValue, inputData, tileData);
        WriteOncePatchOne(idx + 2 * stride, depth, onValue, inputData, tileData);
        WriteOncePatchOne(idx + 3 * stride, depth, onValue, inputData, tileData);
    }
    for (; idx < rowCount; idx += stride) {
        WriteOncePatchOne(idx, depth, onValue, inputData, tileData);
    }
}

__aicore__ inline uint32_t WriteOnceThreads(int64_t rows)
{
    if (rows >= static_cast<int64_t>(kWriteOnceThreads)) {
        return kWriteOnceThreads;
    }
    return static_cast<uint32_t>((rows + 31) & ~31);
}

// ------------------------- shared tiling / buffer setup -------------------------
template <typename T1, typename T2, typename T3>
class WriteOnceBase {
protected:
    __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR depth, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                    TPipe* pipe, const __gm__ OneHotTilingData* t, int64_t depthHint)
    {
        pipe_ = pipe;
        tiling = t;
        blockIdx_ = GetBlockIdx();
        totalInputDim_ = t->prefixDim * t->suffixDim;
        depth_ = depthHint;
        inputGm.SetGlobalBuffer((__gm__ T1*)x, totalInputDim_);
        depthGm.SetGlobalBuffer((__gm__ T2*)depth, 1);
        if (depth_ <= 0) {
            depth_ = static_cast<int64_t>(depthGm.GetValue(0));
        }
        outputGm.SetGlobalBuffer((__gm__ T3*)y, totalInputDim_ * depth_);
        onValueGm.SetGlobalBuffer((__gm__ T3*)on_value, 1);
        offValueGm.SetGlobalBuffer((__gm__ T3*)off_value, 1);
        onValue_ = static_cast<T3>(onValueGm.GetValue(0));
        offValue_ = static_cast<T3>(offValueGm.GetValue(0));
    }
    const __gm__ OneHotTilingData* tiling;
    TPipe* pipe_ = nullptr;
    int32_t blockIdx_;
    int64_t totalInputDim_;
    int64_t depth_;
    T3 onValue_;
    T3 offValue_;
    GlobalTensor<T1> inputGm;
    GlobalTensor<T2> depthGm;
    GlobalTensor<T3> outputGm;
    GlobalTensor<T3> onValueGm;
    GlobalTensor<T3> offValueGm;
};

// ------------------------- 1003: single-buffer axis-last -------------------------
template <typename T1, typename T2, typename T3>
class OneHotWriteOnce : public WriteOnceBase<T1, T2, T3> {
public:
    __aicore__ inline OneHotWriteOnce(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR depth, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                GM_ADDR workspace, TPipe* pipe, const __gm__ OneHotTilingData* tilingData)
    {
        this->BaseInit(x, depth, on_value, off_value, y, pipe, tilingData, tilingData->tiledDepth);
        pipe->InitBuffer(tileUb, tilingData->tiledTileBytes);
        pipe->InitBuffer(inUb, tilingData->tiledInBytes);
    }
    __aicore__ inline void Process();

private:
    TBuf<> tileUb;
    TBuf<> inUb;
};

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotWriteOnce<T1, T2, T3>::Process()
{
    const __gm__ OneHotTilingData* tiling = this->tiling;
    int64_t depth = this->depth_;
    int64_t perCoreRows = tiling->tiledPerCoreRows;
    if (perCoreRows <= 0 || this->totalInputDim_ <= 0 || depth <= 0) {
        return;
    }
    int64_t rowStart = static_cast<int64_t>(this->blockIdx_) * perCoreRows;
    if (rowStart >= this->totalInputDim_) {
        return;
    }
    int64_t rowEnd = rowStart + perCoreRows;
    if (rowEnd > this->totalInputDim_) {
        rowEnd = this->totalInputDim_;
    }
    int64_t chunkRows = tiling->tiledChunkRows < 1 ? 1 : tiling->tiledChunkRows;
    LocalTensor<T3> tile = tileUb.Get<T3>();
    __ubuf__ T3* tileData = (__ubuf__ T3*)tile.GetPhyAddr();
    LocalTensor<T1> inTile = inUb.Get<T1>();
    __ubuf__ T1* inData = (__ubuf__ T1*)inTile.GetPhyAddr();
    event_t evVS = AllocEv<HardEvent::V_S>();
    event_t evV2M = AllocEv<HardEvent::V_MTE3>();
    event_t evM2V = AllocEv<HardEvent::MTE3_V>();
    event_t evM2S = AllocEv<HardEvent::MTE3_S>();
    event_t evIn = AllocEv<HardEvent::MTE2_V>();
    event_t evInFree = AllocEv<HardEvent::V_MTE2>();

    bool first = true;
    for (int64_t chunkStartRow = rowStart; chunkStartRow < rowEnd; chunkStartRow += chunkRows) {
        int64_t localRows = rowEnd - chunkStartRow < chunkRows ? rowEnd - chunkStartRow : chunkRows;
        int64_t elemStart = chunkStartRow * depth;
        int64_t elemCount = localRows * depth;
        if (!first) {
            WaitFlag<HardEvent::V_MTE2>(evInFree);
            SyncEv<HardEvent::MTE3_V>(evM2V);
        }
        DataCopyPad(inTile, this->inputGm[chunkStartRow],
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(localRows * sizeof(T1)), 0, 0, 0},
                    {false, 0, 0, static_cast<T1>(0)});
        SetFlag<HardEvent::MTE2_V>(evIn);
        Duplicate(tile, this->offValue_, static_cast<int32_t>(elemCount));
        SyncEv<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::MTE2_V>(evIn);
        uint32_t threads = WriteOnceThreads(localRows);
        asc_vf_call<SimtPatchUbN<kWriteOnceThreads, T1, T3>>(cce::dim3{threads}, localRows, depth, this->onValue_,
                                                             inData, tileData);
        SetFlag<HardEvent::V_MTE2>(evInFree);
        SyncEv<HardEvent::V_MTE3>(evV2M);
        DataCopyPad(this->outputGm[elemStart], tile,
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(elemCount * sizeof(T3)), 0, 0, 0});
        first = false;
    }
    WaitFlag<HardEvent::V_MTE2>(evInFree);
    SyncEv<HardEvent::MTE3_S>(evM2S);
    ReleaseEv<HardEvent::V_S>(evVS);
    ReleaseEv<HardEvent::V_MTE3>(evV2M);
    ReleaseEv<HardEvent::MTE3_V>(evM2V);
    ReleaseEv<HardEvent::MTE3_S>(evM2S);
    ReleaseEv<HardEvent::MTE2_V>(evIn);
    ReleaseEv<HardEvent::V_MTE2>(evInFree);
}

// ------------------------- 1004: double-buffer axis-last -------------------------
template <typename T1, typename T2, typename T3>
class OneHotWriteOnceDbuf : public WriteOnceBase<T1, T2, T3> {
public:
    __aicore__ inline OneHotWriteOnceDbuf(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR depth, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                GM_ADDR workspace, TPipe* pipe, const __gm__ OneHotTilingData* tilingData)
    {
        this->BaseInit(x, depth, on_value, off_value, y, pipe, tilingData, tilingData->tiledDepth);
        dbChunkRows_ = tilingData->tiledChunkRows;
        if (dbChunkRows_ < 1) {
            dbChunkRows_ = 1;
        }
        pipe->InitBuffer(tileUb0, tilingData->tiledTileBytes);
        pipe->InitBuffer(tileUb1, tilingData->tiledTileBytes);
        pipe->InitBuffer(inUb, tilingData->tiledInBytes);
    }
    __aicore__ inline void Process();

private:
    TBuf<> tileUb0;
    TBuf<> tileUb1;
    TBuf<> inUb;
    int64_t dbChunkRows_ = 0;
};

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotWriteOnceDbuf<T1, T2, T3>::Process()
{
    int64_t depth = this->depth_;
    int64_t perCoreRows = this->tiling->tiledPerCoreRows;
    if (perCoreRows <= 0 || this->totalInputDim_ <= 0 || depth <= 0 || dbChunkRows_ < 1) {
        return;
    }
    int64_t rowStart = static_cast<int64_t>(this->blockIdx_) * perCoreRows;
    if (rowStart >= this->totalInputDim_) {
        return;
    }
    int64_t rowEnd = rowStart + perCoreRows;
    if (rowEnd > this->totalInputDim_) {
        rowEnd = this->totalInputDim_;
    }
    LocalTensor<T3> tile0 = tileUb0.Get<T3>();
    LocalTensor<T3> tile1 = tileUb1.Get<T3>();
    __ubuf__ T3* tileData0 = (__ubuf__ T3*)tile0.GetPhyAddr();
    __ubuf__ T3* tileData1 = (__ubuf__ T3*)tile1.GetPhyAddr();
    LocalTensor<T1> inTile = inUb.Get<T1>();
    __ubuf__ T1* inData = (__ubuf__ T1*)inTile.GetPhyAddr();
    event_t evVS = AllocEv<HardEvent::V_S>();
    event_t evV2M[2] = {AllocEv<HardEvent::V_MTE3>(), AllocEv<HardEvent::V_MTE3>()};
    event_t evM2V[2] = {AllocEv<HardEvent::MTE3_V>(), AllocEv<HardEvent::MTE3_V>()};
    event_t evM2S = AllocEv<HardEvent::MTE3_S>();
    event_t evIn = AllocEv<HardEvent::MTE2_V>();
    event_t evInFree = AllocEv<HardEvent::V_MTE2>();

    int64_t chunkIdx = 0;
    for (int64_t chunkStartRow = rowStart; chunkStartRow < rowEnd; chunkStartRow += dbChunkRows_, ++chunkIdx) {
        int64_t localRows = rowEnd - chunkStartRow < dbChunkRows_ ? rowEnd - chunkStartRow : dbChunkRows_;
        int64_t elemStart = chunkStartRow * depth;
        int64_t elemCount = localRows * depth;
        int32_t b = static_cast<int32_t>(chunkIdx & 1);
        LocalTensor<T3>& cur = (b == 0) ? tile0 : tile1;
        __ubuf__ T3* curData = (b == 0) ? tileData0 : tileData1;
        // WAR: the DataCopyPad that read this buffer two chunks ago must finish first.
        if (chunkIdx >= 2) {
            WaitFlag<HardEvent::MTE3_V>(evM2V[b]);
        }
        if (chunkIdx >= 1) {
            WaitFlag<HardEvent::V_MTE2>(evInFree);
        }
        DataCopyPad(inTile, this->inputGm[chunkStartRow],
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(localRows * sizeof(T1)), 0, 0, 0},
                    {false, 0, 0, static_cast<T1>(0)});
        SetFlag<HardEvent::MTE2_V>(evIn);
        Duplicate(cur, this->offValue_, static_cast<int32_t>(elemCount));
        SyncEv<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::MTE2_V>(evIn);
        uint32_t threads = WriteOnceThreads(localRows);
        asc_vf_call<SimtPatchUbN<kWriteOnceThreads, T1, T3>>(cce::dim3{threads}, localRows, depth, this->onValue_,
                                                             inData, curData);
        SetFlag<HardEvent::V_MTE2>(evInFree);
        SyncEv<HardEvent::V_MTE3>(evV2M[b]);
        DataCopyPad(this->outputGm[elemStart], cur,
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(elemCount * sizeof(T3)), 0, 0, 0});
        SetFlag<HardEvent::MTE3_V>(evM2V[b]);
    }
    // Drain the MTE3_V sets of the buffers that were used (one per used buffer).
    if (chunkIdx >= 1) {
        WaitFlag<HardEvent::MTE3_V>(evM2V[(chunkIdx - 1) & 1]);
    }
    if (chunkIdx >= 2) {
        WaitFlag<HardEvent::MTE3_V>(evM2V[(chunkIdx - 2) & 1]);
    }
    WaitFlag<HardEvent::V_MTE2>(evInFree);
    SyncEv<HardEvent::MTE3_S>(evM2S);
    ReleaseEv<HardEvent::V_S>(evVS);
    ReleaseEv<HardEvent::V_MTE3>(evV2M[0]);
    ReleaseEv<HardEvent::V_MTE3>(evV2M[1]);
    ReleaseEv<HardEvent::MTE3_V>(evM2V[0]);
    ReleaseEv<HardEvent::MTE3_V>(evM2V[1]);
    ReleaseEv<HardEvent::MTE3_S>(evM2S);
    ReleaseEv<HardEvent::MTE2_V>(evIn);
    ReleaseEv<HardEvent::V_MTE2>(evInFree);
}

} // namespace OneHot
#endif
