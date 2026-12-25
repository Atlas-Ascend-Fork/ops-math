/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KLDIVV2_H
#define KLDIVV2_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kl_div_v2_tiling_data.h"
#include "kl_div_v2_tiling_key.h"

namespace NsKLDivV2 {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
constexpr float KLDIV_TINY = 1.18e-38f;
constexpr uint32_t WORK_GM_SIZE = 8;

template <typename T>
class KLDivV2 {
public:
    __aicore__ inline KLDivV2(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR workspace,
                                const KLDivV2TilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress, uint32_t num);
    __aicore__ inline void ComputePointwiseNoLogTarget(LocalTensor<T>& xLocal, LocalTensor<float>& tf,
                                                       LocalTensor<float>& res, uint32_t num);
    __aicore__ inline void StorePointwiseOutput(LocalTensor<float>& res, uint32_t num);
    __aicore__ inline void ComputePointwise(uint32_t num);
    __aicore__ inline void CopyOut(int32_t progress, uint32_t num);
    __aicore__ inline void WriteScalarOutput(float total);
    __aicore__ inline void ReduceAcrossCores(float coreSum);
    __aicore__ inline void ProcessReduction();

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueT;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> calcXBuf;
    TBuf<QuePosition::VECCALC> calcTBuf;
    TBuf<QuePosition::VECCALC> calcResBuf;
    TBuf<QuePosition::VECCALC> accumBuf;
    TBuf<QuePosition::VECCALC> reduceBuf;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMT;
    GlobalTensor<T> outputGMY;
    GlobalTensor<float> workGM;

    uint32_t coreDataNum_ = 0;
    uint32_t tileNum_ = 0;
    uint32_t tileDataNum_ = 0;
    uint32_t tailDataNum_ = 0;
    uint32_t reduction_ = 0;
    uint32_t logTarget_ = 0;
    float cof_ = 1.0f;
};

template <typename T>
__aicore__ inline void KLDivV2<T>::Init(GM_ADDR x, GM_ADDR target, GM_ADDR y, GM_ADDR workspace,
                                        const KLDivV2TilingData* tilingData)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t blockIdx = GetBlockIdx();
    uint64_t globalBufferIndex = static_cast<uint64_t>(tilingData->bigCoreDataNum) * blockIdx;
    this->tileDataNum_ = tilingData->tileDataNum;
    this->reduction_ = tilingData->reduction;
    this->logTarget_ = tilingData->logTarget;
    this->cof_ = tilingData->cof;
    if (blockIdx < tilingData->tailBlockNum) {
        this->coreDataNum_ = tilingData->bigCoreDataNum;
        this->tileNum_ = tilingData->finalBigTileNum;
        this->tailDataNum_ = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum_ = tilingData->smallCoreDataNum;
        this->tileNum_ = tilingData->finalSmallTileNum;
        this->tailDataNum_ = tilingData->smallTailDataNum;
        globalBufferIndex -= static_cast<uint64_t>(tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) *
                             (blockIdx - tilingData->tailBlockNum);
    }
    if (this->tileDataNum_ == 0U) {
        this->coreDataNum_ = 0U;
        this->tileNum_ = 0U;
        if (this->reduction_ != 0U && GetBlockIdx() == 0) {
            outputGMY.SetGlobalBuffer((__gm__ T*)y, 1);
            pipe.InitBuffer(outQueueY, 1, 32U);
            pipe.InitBuffer(reduceBuf, WORK_GM_SIZE * sizeof(float));
        }
        return;
    }
    inputGMX.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum_);
    inputGMT.SetGlobalBuffer((__gm__ T*)target + globalBufferIndex, this->coreDataNum_);
    if (this->reduction_ == 0) {
        outputGMY.SetGlobalBuffer((__gm__ T*)y + globalBufferIndex, this->coreDataNum_);
    } else {
        outputGMY.SetGlobalBuffer((__gm__ T*)y, 1);
        if (GetBlockNum() > 1 && workspace != nullptr) {
            workGM.SetGlobalBuffer((__gm__ float*)workspace, GetBlockNum());
        }
    }

    pipe.InitBuffer(inQueueX, BUFFER_NUM, this->tileDataNum_ * sizeof(T));
    pipe.InitBuffer(inQueueT, BUFFER_NUM, this->tileDataNum_ * sizeof(T));
    pipe.InitBuffer(outQueueY, BUFFER_NUM, this->tileDataNum_ * sizeof(T));
    pipe.InitBuffer(calcResBuf, this->tileDataNum_ * sizeof(float));
    pipe.InitBuffer(calcXBuf, this->tileDataNum_ * sizeof(float));
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(calcTBuf, this->tileDataNum_ * sizeof(float));
    }
    if (this->reduction_ != 0) {
        pipe.InitBuffer(accumBuf, this->tileDataNum_ * sizeof(float));
    }
    pipe.InitBuffer(reduceBuf, WORK_GM_SIZE * sizeof(float));
}

template <typename T>
__aicore__ inline void KLDivV2<T>::CopyIn(int32_t progress, uint32_t num)
{
    LocalTensor<T> xLocal = inQueueX.AllocTensor<T>();
    LocalTensor<T> tLocal = inQueueT.AllocTensor<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    const uint64_t tileOffset = static_cast<uint64_t>(progress) * this->tileDataNum_;
    DataCopyPad(xLocal, inputGMX[tileOffset], copyParams, padParams);
    DataCopyPad(tLocal, inputGMT[tileOffset], copyParams, padParams);
    inQueueX.EnQue(xLocal);
    inQueueT.EnQue(tLocal);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::ComputePointwiseNoLogTarget(LocalTensor<T>& xLocal, LocalTensor<float>& tf,
                                                               LocalTensor<float>& res, uint32_t num)
{
    LocalTensor<float> logIn = calcXBuf.Get<float>();
    Maxs(logIn, tf, KLDIV_TINY, num);
    PipeBarrier<PIPE_V>();
    Log(res, logIn, num);
    PipeBarrier<PIPE_V>();
    LocalTensor<float> xf;
    if constexpr (std::is_same_v<T, float>) {
        xf = xLocal;
    } else {
        xf = calcXBuf.Get<float>();
        Cast(xf, xLocal, RoundMode::CAST_NONE, num);
        PipeBarrier<PIPE_V>();
    }
    Sub(res, res, xf, num);
    PipeBarrier<PIPE_V>();
    Mul(res, tf, res, num);
    PipeBarrier<PIPE_V>();
    Maxs(xf, tf, 0.0f, num);
    PipeBarrier<PIPE_V>();
    Adds(tf, xf, KLDIV_TINY, num);
    PipeBarrier<PIPE_V>();
    Div(xf, xf, tf, num);
    PipeBarrier<PIPE_V>();
    Mul(res, res, xf, num);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::StorePointwiseOutput(LocalTensor<float>& res, uint32_t num)
{
    LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
    if constexpr (std::is_same_v<T, float>) {
        Adds(yLocal, res, 0.0f, num);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        Cast(yLocal, res, RoundMode::CAST_RINT, num);
    } else {
        Cast(yLocal, res, RoundMode::CAST_NONE, num);
    }
    outQueueY.EnQue<T>(yLocal);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::ComputePointwise(uint32_t num)
{
    LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    LocalTensor<T> tLocal = inQueueT.DeQue<T>();
    LocalTensor<float> res = calcResBuf.Get<float>();
    LocalTensor<float> tf;
    if constexpr (std::is_same_v<T, float>) {
        tf = tLocal;
    } else {
        tf = calcTBuf.Get<float>();
        Cast(tf, tLocal, RoundMode::CAST_NONE, num);
        PipeBarrier<PIPE_V>();
    }

    if (this->logTarget_ == 1) {
        LocalTensor<float> xf;
        if constexpr (std::is_same_v<T, float>) {
            xf = xLocal;
        } else {
            xf = calcXBuf.Get<float>();
            Cast(xf, xLocal, RoundMode::CAST_NONE, num);
            PipeBarrier<PIPE_V>();
        }
        Exp(res, tf, num);
        Sub(xf, tf, xf, num);
        PipeBarrier<PIPE_V>();
        Mul(res, res, xf, num);
    } else {
        ComputePointwiseNoLogTarget(xLocal, tf, res, num);
    }
    PipeBarrier<PIPE_V>();
    if (this->reduction_ == 0) {
        StorePointwiseOutput(res, num);
    }
    inQueueX.FreeTensor(xLocal);
    inQueueT.FreeTensor(tLocal);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::CopyOut(int32_t progress, uint32_t num)
{
    LocalTensor<T> yLocal = outQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(num * sizeof(T)), 0, 0, 0};
    const uint64_t tileOffset = static_cast<uint64_t>(progress) * this->tileDataNum_;
    DataCopyPad(outputGMY[tileOffset], yLocal, copyParams);
    outQueueY.FreeTensor(yLocal);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::WriteScalarOutput(float total)
{
    LocalTensor<float> resf = reduceBuf.Get<float>();
    resf.SetValue(0, total);
    LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
    event_t evSV = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(evSV);
    WaitFlag<HardEvent::S_V>(evSV);
    pipe.ReleaseEventID<HardEvent::S_V>(evSV);
    if constexpr (std::is_same_v<T, float>) {
        Adds(yLocal, resf, 0.0f, 1);
    } else if constexpr (std::is_same_v<T, bfloat16_t>) {
        Cast(yLocal, resf, RoundMode::CAST_RINT, 1);
    } else {
        Cast(yLocal, resf, RoundMode::CAST_NONE, 1);
    }
    outQueueY.EnQue<T>(yLocal);
    LocalTensor<T> outLocal = outQueueY.DeQue<T>();
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
    DataCopyPad(outputGMY, outLocal, copyParams);
    outQueueY.FreeTensor(outLocal);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::ReduceAcrossCores(float coreSum)
{
    uint32_t blockNum = GetBlockNum();
    LocalTensor<float> partial = reduceBuf.Get<float>();
    partial.SetValue(0, coreSum);
    event_t evSMte3 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(evSMte3);
    WaitFlag<HardEvent::S_MTE3>(evSMte3);
    pipe.ReleaseEventID<HardEvent::S_MTE3>(evSMte3);
    DataCopyExtParams wsWriteParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    DataCopyPad(workGM[GetBlockIdx()], partial, wsWriteParams);
    event_t evMte3S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(evMte3S);
    WaitFlag<HardEvent::MTE3_S>(evMte3S);
    pipe.ReleaseEventID<HardEvent::MTE3_S>(evMte3S);
    SyncAll();

    if (GetBlockIdx() != 0) {
        return;
    }
    float total = 0.0f;
    LocalTensor<float> chunkBuf = reduceBuf.Get<float>();
    event_t evMte2S = static_cast<event_t>(pipe.FetchEventID(HardEvent::MTE2_S));
    event_t evSMte2 = static_cast<event_t>(pipe.FetchEventID(HardEvent::S_MTE2));
    for (uint32_t offset = 0; offset < blockNum; offset += WORK_GM_SIZE) {
        uint32_t chunk = (blockNum - offset > WORK_GM_SIZE) ? WORK_GM_SIZE : (blockNum - offset);
        DataCopyExtParams wsReadParams{1, static_cast<uint32_t>(chunk * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> wsPadParams{false, 0, 0, 0};
        DataCopyPad(chunkBuf, workGM[offset], wsReadParams, wsPadParams);
        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);
        for (uint32_t j = 0; j < chunk; ++j) {
            total += chunkBuf.GetValue(j);
        }
        SetFlag<HardEvent::S_MTE2>(evSMte2);
        WaitFlag<HardEvent::S_MTE2>(evSMte2);
    }
    pipe.ReleaseEventID<HardEvent::MTE2_S>(evMte2S);
    pipe.ReleaseEventID<HardEvent::S_MTE2>(evSMte2);
    WriteScalarOutput(total * this->cof_);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::ProcessReduction()
{
    LocalTensor<float> accum = accumBuf.Get<float>();
    Duplicate(accum, 0.0f, this->tileDataNum_);
    PipeBarrier<PIPE_V>();

    int32_t loopCount = static_cast<int32_t>(this->tileNum_);
    if (this->coreDataNum_ > 0U && loopCount > 0) {
        uint32_t num = this->tileDataNum_;
        for (int32_t i = 0; i < loopCount; i++) {
            if (i == loopCount - 1) {
                num = this->tailDataNum_;
            }
            if (num == 0U) {
                continue;
            }
            CopyIn(i, num);
            ComputePointwise(num);
            LocalTensor<float> res = calcResBuf.Get<float>();
            Add(accum, accum, res, num);
            PipeBarrier<PIPE_V>();
        }
    }

    LocalTensor<float> work = calcXBuf.Get<float>();
    LocalTensor<float> reduceOut = reduceBuf.Get<float>();
    ReduceSum(reduceOut, accum, work, this->tileDataNum_);
    event_t evVS = static_cast<event_t>(pipe.FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(evVS);
    WaitFlag<HardEvent::V_S>(evVS);
    pipe.ReleaseEventID<HardEvent::V_S>(evVS);
    float coreSum = reduceOut.GetValue(0);

    if (GetBlockNum() == 1) {
        WriteScalarOutput(coreSum * this->cof_);
        return;
    }
    ReduceAcrossCores(coreSum);
}

template <typename T>
__aicore__ inline void KLDivV2<T>::Process()
{
    if (this->tileDataNum_ == 0U) {
        if (this->reduction_ != 0U && GetBlockIdx() == 0) {
            WriteScalarOutput(0.0f * this->cof_);
        }
        return;
    }
    if (this->reduction_ == 0) {
        int32_t loopCount = static_cast<int32_t>(this->tileNum_);
        if (this->coreDataNum_ == 0U || loopCount <= 0) {
            return;
        }
        uint32_t num = this->tileDataNum_;
        for (int32_t i = 0; i < loopCount; i++) {
            if (i == loopCount - 1) {
                num = this->tailDataNum_;
            }
            if (num == 0U) {
                continue;
            }
            CopyIn(i, num);
            ComputePointwise(num);
            CopyOut(i, num);
        }
        return;
    }
    ProcessReduction();
}

} // namespace NsKLDivV2
#endif // KLDIVV2_H
