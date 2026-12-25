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
 * \file floor_div.h
 * \brief
 * */
#ifndef FLOOR_DIV_H
#define FLOOR_DIV_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "floor_div_tiling_data.h"
#include "floor_div_tiling_key.h"

namespace NsFloorDiv {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
template <typename T, typename V>
class FloorDiv {
public:
    __aicore__ inline FloorDiv(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const FloorDivTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int32_t progress);
    __aicore__ inline void CopyOut(int32_t progress);
    __aicore__ inline void Compute(int32_t progress);
    __aicore__ inline void ComputeInt8Path(const AscendC::LocalTensor<T>& xLocal, const AscendC::LocalTensor<T>& yLocal,
                                           AscendC::LocalTensor<T>& zLocal);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueY;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueZ;
    TBuf<QuePosition::VECCALC> tmp0, tmp1, tmp2, tmp3;
    GlobalTensor<T> inputGMX;
    GlobalTensor<T> inputGMY;
    GlobalTensor<T> outputGMZ;

    uint32_t coreDataNum;
    uint32_t tileNum;
    uint32_t tileDataNum;
    uint32_t tailDataNum;
    uint32_t processDataNum;
};

template <typename T, typename V>
__aicore__ inline void FloorDiv<T, V>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const FloorDivTilingData* tilingData)
{
    ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
    uint32_t coreNum = AscendC::GetBlockIdx();
    uint64_t globalBufferIndex = static_cast<uint64_t>(tilingData->bigCoreDataNum) * coreNum;
    this->tileDataNum = tilingData->tileDataNum;
    if (coreNum < tilingData->tailBlockNum) {
        this->coreDataNum = tilingData->bigCoreDataNum;
        this->tileNum = tilingData->finalBigTileNum;
        this->tailDataNum = tilingData->bigTailDataNum;
    } else {
        this->coreDataNum = tilingData->smallCoreDataNum;
        this->tileNum = tilingData->finalSmallTileNum;
        this->tailDataNum = tilingData->smallTailDataNum;
        globalBufferIndex -= static_cast<uint64_t>(tilingData->bigCoreDataNum - tilingData->smallCoreDataNum) *
                             (coreNum - tilingData->tailBlockNum);
    }
    if (this->coreDataNum == 0U || this->tileDataNum == 0U || this->tileNum == 0U) {
        this->tileNum = 0U;
        return;
    }
    inputGMX.SetGlobalBuffer((__gm__ T*)x + globalBufferIndex, this->coreDataNum);
    inputGMY.SetGlobalBuffer((__gm__ T*)y + globalBufferIndex, this->coreDataNum);
    outputGMZ.SetGlobalBuffer((__gm__ T*)z + globalBufferIndex, this->coreDataNum);
    pipe.InitBuffer(inputQueueX, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(inputQueueY, BUFFER_NUM, this->tileDataNum * sizeof(T));
    pipe.InitBuffer(outputQueueZ, BUFFER_NUM, this->tileDataNum * sizeof(T));
    if constexpr (!std::is_same_v<T, float>) {
        pipe.InitBuffer(tmp0, this->tileDataNum * sizeof(V));
        pipe.InitBuffer(tmp1, this->tileDataNum * sizeof(V));
        if constexpr (std::is_same_v<V, half>) {
            pipe.InitBuffer(tmp2, this->tileDataNum * sizeof(float));
            pipe.InitBuffer(tmp3, this->tileDataNum * sizeof(float));
        }
    }
}

template <typename T, typename V>
__aicore__ inline void FloorDiv<T, V>::CopyIn(int32_t progress)
{
    AscendC::LocalTensor<T> xLocal = inputQueueX.AllocTensor<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.AllocTensor<T>();
    const uint64_t tileOffset = static_cast<uint64_t>(progress) * this->tileDataNum;
    AscendC::DataCopy(xLocal, inputGMX[tileOffset], this->processDataNum);
    AscendC::DataCopy(yLocal, inputGMY[tileOffset], this->processDataNum);
    inputQueueX.EnQue(xLocal);
    inputQueueY.EnQue(yLocal);
}

template <typename T, typename V>
__aicore__ inline void FloorDiv<T, V>::CopyOut(int32_t progress)
{
    AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
    const uint64_t tileOffset = static_cast<uint64_t>(progress) * this->tileDataNum;
    AscendC::DataCopy(outputGMZ[tileOffset], zLocal, this->processDataNum);
    outputQueueZ.FreeTensor(zLocal);
}

template <typename T, typename V>
__aicore__ inline void FloorDiv<T, V>::ComputeInt8Path(const AscendC::LocalTensor<T>& xLocal,
                                                       const AscendC::LocalTensor<T>& yLocal,
                                                       AscendC::LocalTensor<T>& zLocal)
{
    AscendC::LocalTensor<V> xHalf = tmp0.Get<V>();
    AscendC::LocalTensor<V> yHalf = tmp1.Get<V>();
    AscendC::LocalTensor<float> xFloat = tmp2.Get<float>();
    AscendC::LocalTensor<float> yFloat = tmp3.Get<float>();

    AscendC::Cast(xHalf, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::Cast(yHalf, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();

    // Integer denominator y is 0 or |y| >= 1: build alignment-free nonZero/isZero masks in half
    // so y==0 lanes evaluate 0/1=0 without Inf/NaN UB before integer cast.
    AscendC::Cast(yFloat, yHalf, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Abs(yHalf, yHalf, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(yHalf, yHalf, static_cast<V>(1.0f), this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mul(xHalf, xHalf, yHalf, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Muls(yHalf, yHalf, static_cast<V>(-1.0f), this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Adds(yHalf, yHalf, static_cast<V>(1.0f), this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xFloat, yHalf, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Add(yFloat, yFloat, xFloat, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(xFloat, xHalf, AscendC::RoundMode::CAST_NONE, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Div(xFloat, xFloat, yFloat, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Floor(yFloat, xFloat, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();

    // Saturate to target int8/uint8 bounds (e.g. (-128) / (-1) = 128 -> 127) before Cast.
    constexpr float kMinVal = std::is_same_v<T, int8_t> ? -128.0f : 0.0f;
    constexpr float kMaxVal = std::is_same_v<T, int8_t> ? 127.0f : 255.0f;
    AscendC::Maxs(yFloat, yFloat, kMinVal, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Mins(yFloat, yFloat, kMaxVal, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();

    AscendC::Cast(yHalf, yFloat, AscendC::RoundMode::CAST_FLOOR, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::Cast(zLocal, yHalf, AscendC::RoundMode::CAST_FLOOR, this->processDataNum);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename T, typename V>
__aicore__ inline void FloorDiv<T, V>::Compute(int32_t progress)
{
    (void)progress;
    AscendC::LocalTensor<T> xLocal = inputQueueX.DeQue<T>();
    AscendC::LocalTensor<T> yLocal = inputQueueY.DeQue<T>();
    AscendC::LocalTensor<T> zLocal = outputQueueZ.AllocTensor<T>();
    if constexpr (std::is_same_v<T, float>) { // Float32
        AscendC::Div(xLocal, xLocal, yLocal, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Floor(zLocal, xLocal, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
    } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) { // 处理int8和uint8分支
        ComputeInt8Path(xLocal, yLocal, zLocal);
    } else {
        AscendC::LocalTensor<V> xFloat = tmp0.Get<V>(); // 转换为V类型，可能为half或float
        AscendC::LocalTensor<V> yFloat = tmp1.Get<V>();

        AscendC::Cast(xFloat, xLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::Cast(yFloat, yLocal, AscendC::RoundMode::CAST_NONE, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Div(xFloat, xFloat, yFloat, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Floor(yFloat, xFloat, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();

        AscendC::Cast(zLocal, yFloat, AscendC::RoundMode::CAST_FLOOR, this->processDataNum);
        AscendC::PipeBarrier<PIPE_V>();
    }
    inputQueueX.FreeTensor(xLocal);
    inputQueueY.FreeTensor(yLocal);
    outputQueueZ.EnQue(zLocal);
}

template <typename T, typename V>
__aicore__ inline void FloorDiv<T, V>::Process()
{
    if (this->tileNum == 0U) {
        return;
    }
    int32_t loopCount = static_cast<int32_t>(this->tileNum);
    this->processDataNum = this->tileDataNum;
    for (int32_t i = 0; i < loopCount - 1; i++) {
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
} // namespace NsFloorDiv
#endif // FloorDiv_H
