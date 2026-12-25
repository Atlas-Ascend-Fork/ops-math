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
 * \file bitwise_not.h
 * \brief
 */
#ifndef __BITWISE_NOT_H__
#define __BITWISE_NOT_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "bitwise_not_tiling_data.h"
#include "bitwise_not_tiling_key.h"

namespace NsBitwiseNot {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;
// 用 const（非 constexpr）：CPU 编译环境（tikicpulib）下 half(const float&) 构造非 constexpr，
// constexpr half 会阻塞 CPU 侧编译；const half 运行期初始化，数值/语义不变，设备构建同样有效。
const half BN_ONE = 1.0f;
const half BN_NEGATIVE_ONE = -1.0f;
constexpr uint32_t ALIGN_NUM_I16 = 16; // 16 个 int16 = 32B

template <typename TYPE_X, bool IsExistBigCore>
class BitwiseNot {
public:
    __aicore__ inline BitwiseNot() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, uint32_t smallCoreDataNum, uint32_t bigCoreDataNum,
                                uint32_t bigCoreLoopNum, uint32_t smallCoreLoopNum, uint32_t ubPartDataNum,
                                uint32_t smallCoreTailDataNum, uint32_t bigCoreTailDataNum, uint32_t tailBlockNum,
                                uint32_t isBool, uint32_t lastCoreId, uint32_t lastCoreTailDataNum)
    {
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        this->isBool = isBool;
        uint64_t blockIdx = AscendC::GetBlockIdx();
        uint64_t globalBufferIndex = static_cast<uint64_t>(bigCoreDataNum) * blockIdx;
        this->ubPartDataNum = ubPartDataNum;
        if constexpr (IsExistBigCore) {
            if (blockIdx < tailBlockNum) {
                this->coreDataNum = bigCoreDataNum;
                this->tileNum = bigCoreLoopNum;
                this->tailDataNum = bigCoreTailDataNum;
            } else {
                this->coreDataNum = smallCoreDataNum;
                this->tileNum = smallCoreLoopNum;
                this->tailDataNum = smallCoreTailDataNum;
                globalBufferIndex -= static_cast<uint64_t>(bigCoreDataNum - smallCoreDataNum) *
                                     (blockIdx - static_cast<uint64_t>(tailBlockNum));
            }
        } else {
            this->coreDataNum = smallCoreDataNum;
            this->tileNum = smallCoreLoopNum;
            this->tailDataNum = smallCoreTailDataNum;
            globalBufferIndex = static_cast<uint64_t>(smallCoreDataNum) * blockIdx;
        }

        this->isLastCore = (blockIdx == lastCoreId);
        this->lastTailDataNum = this->isLastCore ? lastCoreTailDataNum : this->tailDataNum;
        if (this->coreDataNum == 0 || this->tileNum == 0 || this->ubPartDataNum == 0) {
            return;
        }

        xGm.SetGlobalBuffer((__gm__ TYPE_X*)x + globalBufferIndex, this->coreDataNum);
        yGm.SetGlobalBuffer((__gm__ TYPE_X*)y + globalBufferIndex, this->coreDataNum);
        pipe.InitBuffer(inQueueX, BUFFER_NUM, this->ubPartDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(outQueueY, BUFFER_NUM, this->ubPartDataNum * sizeof(TYPE_X));
        pipe.InitBuffer(tmpBuffer, this->ubPartDataNum * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        if (this->coreDataNum == 0 || this->tileNum == 0 || this->ubPartDataNum == 0) {
            return;
        }
        uint64_t loopCount = this->tileNum;
        for (uint64_t i = 0; i < loopCount - 1; i++) {
            CopyIn(i, this->ubPartDataNum);
            Compute(this->ubPartDataNum);
            CopyOut(i, this->ubPartDataNum);
        }
        if (this->lastTailDataNum > 0) {
            CopyIn(loopCount - 1, this->lastTailDataNum);
            Compute(this->lastTailDataNum);
            CopyOut(loopCount - 1, this->lastTailDataNum);
        }
    }

private:
    __aicore__ inline uint32_t AlignUpI16(uint32_t n)
    {
        return (n + ALIGN_NUM_I16 - 1) / ALIGN_NUM_I16 * ALIGN_NUM_I16;
    }

    __aicore__ inline void CopyIn(uint64_t progress, uint32_t dataNum)
    {
        AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.AllocTensor<TYPE_X>();
        AscendC::DataCopyExtParams copyParams{1, dataNum * static_cast<uint32_t>(sizeof(TYPE_X)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<TYPE_X> padParams{false, 0, 0, 0};
        AscendC::DataCopyPad(xLocal, xGm[progress * this->ubPartDataNum], copyParams, padParams);
        inQueueX.EnQue(xLocal);
    }

    __aicore__ inline void ComputeBoolLogicalNot(const AscendC::LocalTensor<TYPE_X>& xLocal,
                                                 AscendC::LocalTensor<TYPE_X>& yLocal, uint32_t dataNum)
    {
        auto xI8 = xLocal.template ReinterpretCast<int8_t>();
        auto yI8 = yLocal.template ReinterpretCast<int8_t>();
        AscendC::LocalTensor<half> tmpLocal = tmpBuffer.Get<half>();
        AscendC::Cast(tmpLocal, xI8, AscendC::RoundMode::CAST_NONE, dataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(tmpLocal, tmpLocal, dataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Mins(tmpLocal, tmpLocal, BN_ONE, dataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Adds(tmpLocal, tmpLocal, BN_NEGATIVE_ONE, dataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Abs(tmpLocal, tmpLocal, dataNum);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Cast(yI8, tmpLocal, AscendC::RoundMode::CAST_NONE, dataNum);
    }

    __aicore__ inline void Compute(uint32_t dataNum)
    {
        AscendC::LocalTensor<TYPE_X> xLocal = inQueueX.DeQue<TYPE_X>();
        AscendC::LocalTensor<TYPE_X> yLocal = outQueueY.AllocTensor<TYPE_X>();

        if constexpr (std::is_same_v<TYPE_X, int16_t> || std::is_same_v<TYPE_X, uint16_t>) {
            AscendC::Not(yLocal, xLocal, (int32_t)AlignUpI16(dataNum));
        } else if constexpr (std::is_same_v<TYPE_X, int32_t>) {
            auto xI16 = xLocal.template ReinterpretCast<int16_t>();
            auto yI16 = yLocal.template ReinterpretCast<int16_t>();
            AscendC::Not(yI16, xI16, (int32_t)AlignUpI16(dataNum * 2));
        } else if constexpr (std::is_same_v<TYPE_X, int64_t>) {
            auto xI16 = xLocal.template ReinterpretCast<int16_t>();
            auto yI16 = yLocal.template ReinterpretCast<int16_t>();
            AscendC::Not(yI16, xI16, (int32_t)AlignUpI16(dataNum * 4));
        } else if constexpr (std::is_same_v<TYPE_X, uint8_t> || std::is_same_v<TYPE_X, int8_t>) {
            if constexpr (std::is_same_v<TYPE_X, int8_t>) {
                if (this->isBool != 0) {
                    ComputeBoolLogicalNot(xLocal, yLocal, dataNum);
                    outQueueY.EnQue<TYPE_X>(yLocal);
                    inQueueX.FreeTensor(xLocal);
                    return;
                }
            }
            auto xI16 = xLocal.template ReinterpretCast<int16_t>();
            auto yI16 = yLocal.template ReinterpretCast<int16_t>();
            AscendC::Not(yI16, xI16, (int32_t)AlignUpI16((dataNum + 1) / 2));
        } else {
            ComputeBoolLogicalNot(xLocal, yLocal, dataNum);
        }

        outQueueY.EnQue<TYPE_X>(yLocal);
        inQueueX.FreeTensor(xLocal);
    }

    __aicore__ inline void CopyOut(uint64_t progress, uint32_t dataNum)
    {
        AscendC::LocalTensor<TYPE_X> yLocal = outQueueY.DeQue<TYPE_X>();
        AscendC::DataCopyExtParams copyParams{1, dataNum * static_cast<uint32_t>(sizeof(TYPE_X)), 0, 0, 0};
        AscendC::DataCopyPad(yGm[progress * this->ubPartDataNum], yLocal, copyParams);
        outQueueY.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuffer;
    AscendC::GlobalTensor<TYPE_X> xGm;
    AscendC::GlobalTensor<TYPE_X> yGm;
    uint32_t coreDataNum = 0;
    uint32_t tileNum = 0;
    uint32_t ubPartDataNum = 0;
    uint32_t tailDataNum = 0;
    uint32_t isBool = 0;
    uint32_t lastTailDataNum = 0; // 末核最后一个 tile 的真实剩余元素数
    bool isLastCore = false;      // 当前核是否为 GM 序最后一个核
};
} // namespace NsBitwiseNot
#endif
