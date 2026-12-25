/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file erf.h
 * \brief
 */
#ifndef ERF_H
#define ERF_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "erf_tiling_data.h"
#include "erf_tiling_key.h"

namespace MyErf {

using namespace AscendC;

constexpr uint8_t BUFFER_NUM = 2;
constexpr float SCALER_ONE = 1;
constexpr float SCALER_NEGATIVE_ONE = -1;
constexpr float SCALER_P = 0.47047;
constexpr float SCALER_A = 0.3480242;
constexpr float SCALER_B = -0.0958798;
constexpr float SCALER_C = 0.7478556;
constexpr float SCALER_FP16_MAX = 32768;
constexpr float SCALER_FP16_MIN = 1.0 / 32768.0;
constexpr uint32_t SHIFT_BITS = 31;
constexpr int32_t SIGN_FACTOR = -2;
constexpr int32_t SIGN_OFFSET = 1;
constexpr uint32_t UB_OFFSET = 6144;
constexpr uint32_t UB_OFFSET_SMALL = 6912;

template <typename TYPE_X, typename TYPE_Y>
class KernelErf {
public:
    __aicore__ inline KernelErf(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint64_t bigCoreDataNum, uint32_t finalBigTileNum,
                                uint32_t tileDataNum, uint32_t bigTailDataNum, uint64_t smallCoreDataNum,
                                uint32_t finalSmallTileNum, uint32_t smallTailDataNum, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(uint32_t progress);
    __aicore__ inline void CopyOut(uint32_t progress);
    __aicore__ inline void Compute(uint32_t progress);
    __aicore__ inline void Calculate(AscendC::LocalTensor<float>& y, AscendC::LocalTensor<float>& x, uint32_t length);

private:
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf, calcBuf;
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_Y> yGm;
    uint64_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf<TYPE_X, TYPE_Y>::Init(GM_ADDR x, GM_ADDR y, uint64_t bigCoreDataNum,
                                                       uint32_t finalBigTileNum, uint32_t tileDataNum,
                                                       uint32_t bigTailDataNum, uint64_t smallCoreDataNum,
                                                       uint32_t finalSmallTileNum, uint32_t smallTailDataNum,
                                                       TPipe* pipeIn)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint64_t coreId = AscendC::GetBlockIdx();
    uint64_t coreNum = AscendC::GetBlockNum();
    uint64_t globalBufferIndex = bigCoreDataNum * AscendC::GetBlockIdx();
    this->tileDataNum = tileDataNum;
    uint64_t coreDataNum;
    if (coreId != (coreNum - 1)) {
        this->tileNum = finalBigTileNum;
        this->tailDataNum = bigTailDataNum;
        coreDataNum = bigCoreDataNum;
    } else {
        this->tileNum = finalSmallTileNum;
        this->tailDataNum = smallTailDataNum;
        coreDataNum = smallCoreDataNum;
    }
    this->coreDataNum = coreDataNum;
    if (this->tileNum == 0U || this->tileDataNum == 0U || coreDataNum == 0ULL) {
        this->tileNum = 0U;
        return;
    }

    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, coreDataNum);
    yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + globalBufferIndex, coreDataNum);

    pipeIn->InitBuffer(inQueueX, BUFFER_NUM, (UB_OFFSET * sizeof(TYPE_X)));
    pipeIn->InitBuffer(outQueueY, BUFFER_NUM, (UB_OFFSET * sizeof(TYPE_X)));
    pipeIn->InitBuffer(calcBuf, 4 * (UB_OFFSET * sizeof(float)));

    if constexpr (!std::is_same_v<TYPE_X, float>) {
        pipeIn->InitBuffer(tmpBuf, 2 * (UB_OFFSET * sizeof(float)));
    }
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf<TYPE_X, TYPE_Y>::CopyIn(uint32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    const uint64_t tileOffset = static_cast<uint64_t>(progress) * this->tileDataNum;
    AscendC::DataCopy(xLocal, xGm[tileOffset], this->processDataNum);
    inQueueX.EnQue(xLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf<TYPE_X, TYPE_Y>::CopyOut(uint32_t progress)
{
    AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.DeQue<TYPE_Y>();
    const uint64_t tileOffset = static_cast<uint64_t>(progress) * this->tileDataNum;
    AscendC::DataCopy(yGm[tileOffset], yLocal, this->processDataNum);
    outQueueY.FreeTensor(yLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf<TYPE_X, TYPE_Y>::Compute(uint32_t progress)
{
    AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
    AscendC::LocalTensor<TYPE_Y> yLocal = outQueueY.AllocTensor<TYPE_Y>();
    if constexpr (!std::is_same_v<TYPE_X, float>) {
        AscendC::LocalTensor<float> p1 = tmpBuf.Get<float>();
        AscendC::LocalTensor<float> p2 = p1[UB_OFFSET];
        AscendC::Cast(p1, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        Calculate(p2, p1, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yLocal, p2, AscendC::RoundMode::CAST_RINT, this->processDataNum);
    } else {
        Calculate(yLocal, xLocal, this->processDataNum);
    }
    outQueueY.EnQue<TYPE_Y>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf<TYPE_X, TYPE_Y>::Calculate(AscendC::LocalTensor<float>& y,
                                                            AscendC::LocalTensor<float>& x, uint32_t length)
{
    AscendC::LocalTensor<float> tmp = calcBuf.Get<float>();
    AscendC::LocalTensor<float> tmp1 = tmp;
    AscendC::LocalTensor<float> tmp2 = tmp[UB_OFFSET];
    AscendC::LocalTensor<float> tmp3 = tmp[2 * UB_OFFSET];
    AscendC::LocalTensor<float> tmp4 = tmp[3 * UB_OFFSET];

    AscendC::ShiftRight(tmp1.ReinterpretCast<uint32_t>(), x.ReinterpretCast<uint32_t>(), (uint32_t)(SHIFT_BITS),
                        length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp1.ReinterpretCast<int32_t>(), tmp1.ReinterpretCast<int32_t>(), (int32_t)(SIGN_FACTOR), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp1.ReinterpretCast<int32_t>(), tmp1.ReinterpretCast<int32_t>(), (int32_t)(SIGN_OFFSET), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(tmp1, tmp1.ReinterpretCast<int32_t>(), AscendC::RoundMode::CAST_NONE, length);

    AscendC::Abs(tmp3, x, length);
    AscendC::Duplicate(y, float(SCALER_ONE), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(tmp3, tmp3, (float)(SCALER_P), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(tmp3, tmp3, (float)(SCALER_ONE), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Div(tmp3, y, tmp3, length);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Mul(x, x, x, length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(x, x, (float)(SCALER_NEGATIVE_ONE), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Exp(x, x, length);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Muls(tmp4, tmp3, (float)(SCALER_A), length);
    AscendC::Mul(tmp2, tmp3, tmp3, length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Axpy(tmp4, tmp2, (float)(SCALER_B), length);
    AscendC::Mul(tmp3, tmp2, tmp3, length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Axpy(tmp4, tmp3, (float)(SCALER_C), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(tmp3, tmp4, x, length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Axpy(y, tmp3, (float)(SCALER_NEGATIVE_ONE), length);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(y, y, tmp1, length);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf<TYPE_X, TYPE_Y>::Process()
{
    uint32_t loopCount = this->tileNum;
    if (loopCount == 0U) {
        return;
    }
    this->processDataNum = this->tileDataNum;
    for (uint32_t i = 0; i < loopCount - 1; i++) {
        CopyIn(i);
        Compute(i);
        CopyOut(i);
    }
    if (this->tailDataNum > 0U) {
        this->processDataNum = this->tailDataNum;
        CopyIn(loopCount - 1);
        Compute(loopCount - 1);
        CopyOut(loopCount - 1);
    }
}

template <typename TYPE_X, typename TYPE_Y>
class KernelErf_single_core {
public:
    __aicore__ inline KernelErf_single_core(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t tileDataNum, uint32_t bigTailDataNum, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ComputeErfVector(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> tmp1,
                                            LocalTensor<float> tmp2, LocalTensor<float> tmp3, LocalTensor<float> tmp4,
                                            LocalTensor<float> tmp5, uint32_t count);

private:
    TQue<QuePosition::VECIN, 1> inQueueX;
    TQue<QuePosition::VECOUT, 1> outQueueY;
    TBuf<QuePosition::VECCALC> tmpBuf, calcBuf;
    GlobalTensor<TYPE_X> xGm;
    GlobalTensor<TYPE_Y> yGm;
    uint32_t tileDataNum;
};

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf_single_core<TYPE_X, TYPE_Y>::ComputeErfVector(
    LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> tmp1, LocalTensor<float> tmp2,
    LocalTensor<float> tmp3, LocalTensor<float> tmp4, LocalTensor<float> tmp5, uint32_t count)
{
    ShiftRight(tmp1.ReinterpretCast<uint32_t>(), src.ReinterpretCast<uint32_t>(), (uint32_t)(SHIFT_BITS), count);
    PipeBarrier<PIPE_V>();
    Muls(tmp1.ReinterpretCast<int32_t>(), tmp1.ReinterpretCast<int32_t>(), (int32_t)(SIGN_FACTOR), count);
    PipeBarrier<PIPE_V>();
    Adds(tmp1.ReinterpretCast<int32_t>(), tmp1.ReinterpretCast<int32_t>(), (int32_t)(SIGN_OFFSET), count);
    PipeBarrier<PIPE_V>();
    Cast(tmp1, tmp1.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, count);

    Abs(tmp2, src, count);
    PipeBarrier<PIPE_V>();
    Muls(tmp2, tmp2, (float)(SCALER_P), count);
    PipeBarrier<PIPE_V>();
    Adds(tmp2, tmp2, (float)(SCALER_ONE), count);
    PipeBarrier<PIPE_V>();
    Div(tmp2, dst, tmp2, count);
    PipeBarrier<PIPE_V>();

    Mul(tmp5, src, src, count);
    PipeBarrier<PIPE_V>();
    Muls(tmp5, tmp5, (float)(SCALER_NEGATIVE_ONE), count);
    PipeBarrier<PIPE_V>();
    Exp(tmp5, tmp5, count);
    PipeBarrier<PIPE_V>();

    Muls(tmp4, tmp2, (float)(SCALER_A), count);
    Mul(tmp3, tmp2, tmp2, count);
    PipeBarrier<PIPE_V>();
    Axpy(tmp4, tmp3, (float)(SCALER_B), count);
    Mul(tmp2, tmp3, tmp2, count);
    PipeBarrier<PIPE_V>();
    Axpy(tmp4, tmp2, (float)(SCALER_C), count);
    PipeBarrier<PIPE_V>();
    Mul(tmp3, tmp5, tmp4, count);
    PipeBarrier<PIPE_V>();
    Axpy(dst, tmp3, (float)(SCALER_NEGATIVE_ONE), count);
    PipeBarrier<PIPE_V>();
    Mul(dst, dst, tmp1, count);
    PipeBarrier<PIPE_V>();
}

template <typename TYPE_X, typename TYPE_Y>
__aicore__ inline void KernelErf_single_core<TYPE_X, TYPE_Y>::Init(GM_ADDR x, GM_ADDR y, uint32_t tileDataNum,
                                                                   uint32_t bigTailDataNum, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreId = GetBlockIdx();
    uint32_t coreNum = GetBlockNum();
    uint32_t processDataNum = tileDataNum;
    if (coreId == coreNum - 1) {
        processDataNum = bigTailDataNum;
    }
    if (processDataNum == 0U) {
        return;
    }
    const uint64_t coreOffset = static_cast<uint64_t>(coreId) * tileDataNum;
    xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + coreOffset, processDataNum);
    pipeIn->InitBuffer(inQueueX, 1, UB_OFFSET_SMALL * sizeof(TYPE_X));
    LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
    DataCopy(xLocal, xGm, processDataNum);
    event_t eventID2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventID2);

    yGm.SetGlobalBuffer((__gm__ TYPE_Y*)y + coreOffset, processDataNum);
    pipeIn->InitBuffer(outQueueY, 1, UB_OFFSET_SMALL * sizeof(TYPE_Y));
    LocalTensor<TYPE_Y> yLocal = outQueueY.AllocTensor<TYPE_Y>();

    if constexpr (std::is_same_v<TYPE_X, float>) {
        pipeIn->InitBuffer(calcBuf, 5 * (UB_OFFSET_SMALL * sizeof(float)));
        LocalTensor<float> tmp = calcBuf.Get<float>();
        Duplicate(yLocal, float(SCALER_ONE), processDataNum);
        WaitFlag<HardEvent::MTE2_V>(eventID2);
        PipeBarrier<PIPE_V>();
        ComputeErfVector(yLocal, xLocal, tmp, tmp[UB_OFFSET_SMALL], tmp[2 * UB_OFFSET_SMALL], tmp[3 * UB_OFFSET_SMALL],
                         tmp[4 * UB_OFFSET_SMALL], processDataNum);
    } else {
        pipeIn->InitBuffer(calcBuf, 6 * (UB_OFFSET_SMALL * sizeof(float)));
        LocalTensor<float> tmp = calcBuf.Get<float>();
        LocalTensor<float> dstF = tmp[3 * UB_OFFSET_SMALL];
        LocalTensor<float> srcF = tmp[UB_OFFSET_SMALL];
        Duplicate(dstF, float(SCALER_ONE), processDataNum);
        WaitFlag<HardEvent::MTE2_V>(eventID2);
        Cast(srcF, xLocal, RoundMode::CAST_NONE, processDataNum);
        PipeBarrier<PIPE_V>();
        ComputeErfVector(dstF, srcF, tmp, tmp[2 * UB_OFFSET_SMALL], tmp[4 * UB_OFFSET_SMALL], tmp[5 * UB_OFFSET_SMALL],
                         srcF, processDataNum);
        Cast(yLocal, dstF, RoundMode::CAST_RINT, processDataNum);
        PipeBarrier<PIPE_V>();
    }

    event_t eventId1 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId1);
    WaitFlag<HardEvent::V_MTE3>(eventId1);

    DataCopy(yGm, yLocal, processDataNum);
    inQueueX.FreeTensor(xLocal);
    outQueueY.FreeTensor(yLocal);
}

} // namespace MyErf
#endif // ERF_H
