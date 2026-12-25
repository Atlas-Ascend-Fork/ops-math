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
 * \brief UB Write-Once kernel for axis-last one-hot (key 1003).
 */

#ifndef ONE_HOT_WRITE_ONCE_IMPL_H
#define ONE_HOT_WRITE_ONCE_IMPL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"

using namespace AscendC;

namespace OneHot {

constexpr uint32_t WRITE_ONCE_THREADS = 1024;
constexpr int64_t WRITE_ONCE_THREAD_ALIGN = 32;
constexpr int64_t WRITE_ONCE_THREAD_ALIGN_MASK = WRITE_ONCE_THREAD_ALIGN - 1;
constexpr int64_t UNROLL_FACTOR = 4;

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

// 1003: tile[row * depth + x[row]] = onValue.
// The input x chunk is staged into UB by MTE2 so the VF scans UB instead of GM.
template <typename T1, typename T3>
__simt_callee__ inline void WriteOncePatchOne(int64_t idx, int64_t depth, T3 onValue, __ubuf__ const T1* inputData,
                                              __ubuf__ T3* tileData)
{
    int64_t index = static_cast<int64_t>(inputData[idx]);
    if (index < depth && index >= 0) {
        tileData[idx * depth + index] = onValue;
    }
}

template <int32_t LN, typename T1, typename T3>
__simt_vf__ __aicore__ LAUNCH_BOUND(LN) inline void SimtPatchUbN(int64_t rowCount, int64_t depth, T3 onValue,
                                                                 __ubuf__ const T1* inputData, __ubuf__ T3* tileData)
{
    const int64_t stride = static_cast<int64_t>(blockDim.x);
    int64_t idx = static_cast<int64_t>(threadIdx.x);
    for (; idx + (UNROLL_FACTOR - 1) * stride < rowCount; idx += UNROLL_FACTOR * stride) {
        WriteOncePatchOne(idx, depth, onValue, inputData, tileData);
        WriteOncePatchOne(idx + stride, depth, onValue, inputData, tileData);
        WriteOncePatchOne(idx + (UNROLL_FACTOR - 2) * stride, depth, onValue, inputData, tileData);
        WriteOncePatchOne(idx + (UNROLL_FACTOR - 1) * stride, depth, onValue, inputData, tileData);
    }
    for (; idx < rowCount; idx += stride) {
        WriteOncePatchOne(idx, depth, onValue, inputData, tileData);
    }
}

__aicore__ inline uint32_t WriteOnceThreads(int64_t rows)
{
    if (rows >= static_cast<int64_t>(WRITE_ONCE_THREADS)) {
        return WRITE_ONCE_THREADS;
    }
    return static_cast<uint32_t>((rows + WRITE_ONCE_THREAD_ALIGN_MASK) & ~WRITE_ONCE_THREAD_ALIGN_MASK);
}

template <typename T1, typename T2, typename T3>
class WriteOnceBase {
protected:
    __aicore__ inline void BaseInit(GM_ADDR x, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                    const OneHotTilingData* tilingData, int64_t depthHint)
    {
        tiling_ = tilingData;
        blockIdx_ = GetBlockIdx();
        depth_ = depthHint;
        totalInputDim_ = tilingData->prefixDim * tilingData->suffixDim;
        inputGm_.SetGlobalBuffer((__gm__ T1*)x, totalInputDim_);
        outputGm_.SetGlobalBuffer((__gm__ T3*)y, totalInputDim_ * depth_);
        onValueGm_.SetGlobalBuffer((__gm__ T3*)on_value, 1);
        offValueGm_.SetGlobalBuffer((__gm__ T3*)off_value, 1);
        onValue_ = static_cast<T3>(onValueGm_.GetValue(0));
        offValue_ = static_cast<T3>(offValueGm_.GetValue(0));
    }
    const OneHotTilingData* tiling_ = nullptr;
    int32_t blockIdx_ = 0;
    int64_t totalInputDim_ = 0;
    int64_t depth_ = 0;
    T3 onValue_{};
    T3 offValue_{};
    GlobalTensor<T1> inputGm_;
    GlobalTensor<T3> outputGm_;
    GlobalTensor<T3> onValueGm_;
    GlobalTensor<T3> offValueGm_;
};

template <typename T1, typename T2, typename T3>
class OneHotWriteOnce : public WriteOnceBase<T1, T2, T3> {
public:
    __aicore__ inline OneHotWriteOnce(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y, GM_ADDR workspace,
                                TPipe* pipe, const OneHotTilingData* tilingData)
    {
        this->BaseInit(x, on_value, off_value, y, tilingData, tilingData->runtimeDepth);
        pipe->InitBuffer(tileUb_, tilingData->tiledTileBytes);
        pipe->InitBuffer(inUb_, tilingData->tiledInBytes);
    }
    __aicore__ inline void Process();

private:
    TBuf<> tileUb_;
    TBuf<> inUb_;
};

template <typename T1, typename T2, typename T3>
__aicore__ inline void OneHotWriteOnce<T1, T2, T3>::Process()
{
    const OneHotTilingData* tilingData = this->tiling_;
    int64_t depth = this->depth_;
    int64_t perCoreRows = tilingData->tiledPerCoreRows;
    int64_t rowStart = static_cast<int64_t>(this->blockIdx_) * perCoreRows;
    if (rowStart >= this->totalInputDim_) {
        return;
    }
    int64_t rowEnd = rowStart + perCoreRows;
    if (rowEnd > this->totalInputDim_) {
        rowEnd = this->totalInputDim_;
    }
    int64_t chunkRows = tilingData->tiledChunkRows;
    LocalTensor<T3> tile = tileUb_.Get<T3>();
    __ubuf__ T3* tileData = (__ubuf__ T3*)tile.GetPhyAddr();
    LocalTensor<T1> inTile = inUb_.Get<T1>();
    __ubuf__ const T1* inData = (__ubuf__ const T1*)inTile.GetPhyAddr();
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
        DataCopyPad(inTile, this->inputGm_[chunkStartRow],
                    {static_cast<uint16_t>(1), static_cast<uint32_t>(localRows * sizeof(T1)), 0, 0, 0},
                    {false, 0, 0, static_cast<T1>(0)});
        SetFlag<HardEvent::MTE2_V>(evIn);
        Duplicate(tile, this->offValue_, static_cast<int32_t>(elemCount));
        SyncEv<HardEvent::V_S>(evVS);
        WaitFlag<HardEvent::MTE2_V>(evIn);
        uint32_t threads = WriteOnceThreads(localRows);
        asc_vf_call<SimtPatchUbN<WRITE_ONCE_THREADS, T1, T3>>(cce::dim3{threads}, localRows, depth, this->onValue_,
                                                              inData, tileData);
        SetFlag<HardEvent::V_MTE2>(evInFree);
        SyncEv<HardEvent::V_MTE3>(evV2M);
        DataCopyPad(this->outputGm_[elemStart], tile,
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

} // namespace OneHot
#endif
