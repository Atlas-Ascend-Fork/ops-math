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
 * \file logical_or.h
 * \brief
 */
#ifndef __LOGICAL_OR_H__
#define __LOGICAL_OR_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "logical_or_tiling_data.h"
#include "logical_or_tiling_key.h"

namespace NsLogicalOr {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <bool Broadcast>
class LogicalOr {
public:
    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, const LogicalOrTilingData& tiling)
    {
        data = &tiling;
        x1Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1));
        x2Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x2));
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(y), tiling.totalLength);

        pipe.InitBuffer(inQueueX1, BUFFER_NUM, tiling.tileLength);
        pipe.InitBuffer(inQueueX2, BUFFER_NUM, tiling.tileLength);
        pipe.InitBuffer(outQueueY, BUFFER_NUM, tiling.tileLength);
        pipe.InitBuffer(tmp1, tiling.tileLength * sizeof(half));
        pipe.InitBuffer(tmp2, tiling.tileLength * sizeof(half));
    }

    __aicore__ inline void Process()
    {
        uint64_t offset = GetBlockIdx() * data->blockLength;
        const uint64_t end = Std::min(offset + data->blockLength, data->totalLength);
        while (offset < end) {
            uint32_t count = static_cast<uint32_t>(Std::min(end - offset, static_cast<uint64_t>(data->tileLength)));
            uint64_t offset1 = offset;
            uint64_t offset2 = offset;
            if constexpr (Broadcast) {
                // A contiguous copy must stop before the next broadcast row.
                const uint64_t remaining = data->shape[0] - offset % data->shape[0];
                if (remaining < count) {
                    count = static_cast<uint32_t>(remaining);
                }
                MapOffsets(offset, offset1, offset2);
            }
            CopyIn(x1Gm, inQueueX1, offset1, count, Broadcast && data->x1Stride[0] == 0);
            CopyIn(x2Gm, inQueueX2, offset2, count, Broadcast && data->x2Stride[0] == 0);
            Compute(count);
            CopyOut(offset, count);
            offset += count;
        }
    }

private:
    using InputQueue = TQue<QuePosition::VECIN, BUFFER_NUM>;

    __aicore__ inline void MapOffsets(uint64_t offset, uint64_t& offset1, uint64_t& offset2)
    {
        offset1 = 0;
        offset2 = 0;
        for (uint32_t i = 0; i < data->rank; ++i) {
            const uint64_t coord = offset % data->shape[i];
            offset /= data->shape[i];
            offset1 += coord * data->x1Stride[i];
            offset2 += coord * data->x2Stride[i];
        }
    }

    __aicore__ inline void CopyIn(const GlobalTensor<int8_t>& input, InputQueue& queue, uint64_t offset, uint32_t count,
                                  bool repeat)
    {
        LocalTensor<int8_t> local = queue.AllocTensor<int8_t>();
        if (repeat) {
            const uint16_t value = input.GetValue(offset) == 0 ? 0 : 0x0101;
            Duplicate(local.ReinterpretCast<uint16_t>(), value, (count + 1) / 2);
        } else {
            DataCopyExtParams params{1, count, 0, 0, 0};
            DataCopyPad(local, input[offset], params, DataCopyPadExtParams<int8_t>{false, 0, 0, 0});
        }
        queue.EnQue(local);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto x1Local = inQueueX1.DeQue<int8_t>();
        auto x2Local = inQueueX2.DeQue<int8_t>();
        auto yLocal = outQueueY.AllocTensor<int8_t>();
        auto p1 = tmp1.Get<half>();
        auto p2 = tmp2.Get<half>();
        Cast(p1, x1Local, RoundMode::CAST_NONE, count);
        Cast(p2, x2Local, RoundMode::CAST_NONE, count);
        Max(p1, p1, p2, count);
        Cast(yLocal, p1, RoundMode::CAST_NONE, count);
        outQueueY.EnQue(yLocal);
        inQueueX1.FreeTensor(x1Local);
        inQueueX2.FreeTensor(x2Local);
    }

    __aicore__ inline void CopyOut(uint64_t offset, uint32_t count)
    {
        auto yLocal = outQueueY.DeQue<int8_t>();
        DataCopyExtParams params{1, count, 0, 0, 0};
        DataCopyPad(yGm[offset], yLocal, params);
        outQueueY.FreeTensor(yLocal);
    }

    TPipe pipe;
    InputQueue inQueueX1, inQueueX2;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY;
    TBuf<QuePosition::VECCALC> tmp1, tmp2;
    GlobalTensor<int8_t> x1Gm, x2Gm, yGm;
    const LogicalOrTilingData* data = nullptr;
};
} // namespace NsLogicalOr
#endif // __LOGICAL_OR_H__
