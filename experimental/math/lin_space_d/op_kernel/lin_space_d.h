/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Zhou Jiamin <@zhou-jiamin-666>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file lin_space_d.h
 * \brief
 */
#ifndef LIN_SPACE_D_H
#define LIN_SPACE_D_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lin_space_d_tiling_data.h"
#include "lin_space_d_tiling_key.h"

namespace NsLinSpaceD {
using namespace AscendC;

template <typename TStart, typename TEnd>
class LinSpaceD {
public:
    __aicore__ inline LinSpaceD(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const LinSpaceDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    static constexpr uint32_t TILE_ELEM_NUM = LIN_SPACE_D_TILE_ELEMENTS;
    static constexpr uint8_t BUFFER_NUM = 2;

    __aicore__ inline void Compute(int64_t offset);
    __aicore__ inline void CopyOut(int64_t offset);

    TPipe pipe;
    TBuf<QuePosition::VECCALC> tmpHalf, tmpFloat;
    TBuf<QuePosition::VECCALC> tmpStart, tmpEnd;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueueZ;
    GlobalTensor<float> zGm;
    GlobalTensor<TStart> startGm;
    GlobalTensor<TEnd> endGm;
    int64_t blockOffset;
    int64_t tileNum;
    int64_t origSize;
    float step, startF, endF;
    TStart start;
    TEnd end;
};

template <typename TStart, typename TEnd>
__aicore__ inline void LinSpaceD<TStart, TEnd>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                                     const LinSpaceDTilingData* tilingData)
{
    startGm.SetGlobalBuffer((__gm__ TStart*)x, 1);
    endGm.SetGlobalBuffer((__gm__ TEnd*)y, 1);
    this->start = startGm.GetValue(0);
    this->end = endGm.GetValue(0);

    const int64_t coreId = GetBlockIdx();
    const int64_t extra = tilingData->extraTiles;
    // Assign the remainder to the first cores, one tile per core.
    tileNum = tilingData->tilesPerCore + (coreId < extra);
    blockOffset = (coreId * tilingData->tilesPerCore + (coreId < extra ? coreId : extra)) * TILE_ELEM_NUM;
    origSize = tilingData->totalLength;
    if (origSize == 0) {
        return;
    }
    zGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(z), origSize);
    pipe.InitBuffer(outQueueZ, BUFFER_NUM, TILE_ELEM_NUM * sizeof(float));
    pipe.InitBuffer(tmpHalf, sizeof(half));
    pipe.InitBuffer(tmpFloat, sizeof(float));
    pipe.InitBuffer(tmpStart, sizeof(TStart));
    pipe.InitBuffer(tmpEnd, sizeof(TEnd));
}

template <typename TStart, typename TEnd>
__aicore__ inline void LinSpaceD<TStart, TEnd>::Process()
{
    if (tileNum == 0) {
        return;
    }
    if constexpr (Std::is_same<TStart, bfloat16_t>::value) {
        this->startF = ToFloat(this->start);
    } else if constexpr (Std::is_same<TStart, uint8_t>::value) {
        LocalTensor<TStart> uint8Local = tmpStart.Get<TStart>();
        LocalTensor<half> halfLocal = tmpHalf.Get<half>();
        LocalTensor<float> floatLocal = tmpFloat.Get<float>();
        uint8Local.SetValue(0, this->start);
        Cast(halfLocal, uint8Local, RoundMode::CAST_NONE, 1);
        Cast(floatLocal, halfLocal, RoundMode::CAST_NONE, 1);
        this->startF = floatLocal.GetValue(0);
    } else if constexpr (Std::is_same<TStart, float>::value) {
        this->startF = this->start;
    } else {
        this->startF = static_cast<float>(this->start);
    }
    if constexpr (Std::is_same<TEnd, bfloat16_t>::value) {
        this->endF = ToFloat(this->end);
    } else if constexpr (Std::is_same<TEnd, uint8_t>::value) {
        LocalTensor<half> halfLocal = tmpHalf.Get<half>();
        LocalTensor<float> floatLocal = tmpFloat.Get<float>();
        LocalTensor<TEnd> uint8Local = tmpEnd.Get<TEnd>();
        uint8Local.SetValue(0, this->end);
        Cast(halfLocal, uint8Local, RoundMode::CAST_NONE, 1);
        Cast(floatLocal, halfLocal, RoundMode::CAST_NONE, 1);
        this->endF = floatLocal.GetValue(0);
    } else if constexpr (Std::is_same<TEnd, float>::value) {
        this->endF = this->end;
    } else {
        this->endF = static_cast<float>(this->end);
    }
    step = origSize > 1 ? (endF - startF) / static_cast<float>(origSize - 1) : 0.0f;
    for (int64_t tileIdx = 0; tileIdx < tileNum; ++tileIdx) {
        const int64_t offset = blockOffset + tileIdx * TILE_ELEM_NUM;
        Compute(offset);
        CopyOut(offset);
    }
}

template <typename TStart, typename TEnd>
__aicore__ inline void LinSpaceD<TStart, TEnd>::Compute(int64_t offset)
{
    LocalTensor<float> tileOutput = outQueueZ.AllocTensor<float>();
    if (origSize == 1) {
        Duplicate<float>(tileOutput, startF, TILE_ELEM_NUM);
    } else {
        const float firstValue = startF + step * static_cast<float>(offset);
        AscendC::ArithProgression<float>(tileOutput, firstValue, step, TILE_ELEM_NUM);
    }
    outQueueZ.EnQue(tileOutput);
}

template <typename TStart, typename TEnd>
__aicore__ inline void LinSpaceD<TStart, TEnd>::CopyOut(int64_t offset)
{
    LocalTensor<float> zLocal = outQueueZ.DeQue<float>();
    const int64_t remaining = origSize - offset;
    if (remaining >= TILE_ELEM_NUM) {
        DataCopy(zGm[offset], zLocal, TILE_ELEM_NUM);
    } else {
#if __CCE_AICORE__ == 220 || __CCE_AICORE__ == 300
        DataCopyExtParams params{1, static_cast<uint32_t>(remaining * sizeof(float)), 0, 0, 0};
        DataCopyPad(zGm[offset], zLocal, params);
#else
        // On targets without DataCopyPad only the final partial tile needs scalar stores.
        const auto event = pipe.FetchEventID(HardEvent::V_S);
        SetFlag<HardEvent::V_S>(event);
        WaitFlag<HardEvent::V_S>(event);
        for (uint32_t i = 0; i < remaining; ++i) {
            zGm.SetValue(offset + i, zLocal.GetValue(i));
        }
#endif
    }
    outQueueZ.FreeTensor(zLocal);
}
} // namespace NsLinSpaceD
#endif // LIN_SPACE_D_H
