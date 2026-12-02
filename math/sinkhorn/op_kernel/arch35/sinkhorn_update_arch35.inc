/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sinkhorn_update_arch35.inc
 * \brief 宽列（totalCol >= NARROW_COL_THRESHOLD）路径：tile 行主序驻留 UB，逐行走 Reg VF 寄存器链。
 */
#ifndef SINKHORN_KERNEL_ARCH35_UPDATE_INC_
#define SINKHORN_KERNEL_ARCH35_UPDATE_INC_

namespace AscendC {

// 从 workspace 搬入一个 tile 的 exp(cost)（FP32，行主序，UB 行步长 rowLengthAligned）
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::CopyInTile(uint32_t row, uint32_t tileIdx)
{
    LocalTensor<T> costLocal = costInQueue.AllocTensor<T>();
    DataCopyExtParams copyParams{static_cast<uint16_t>(row), static_cast<uint32_t>(totalCol * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyPad(costLocal, pFloatGlobal[tileIdx], copyParams, padParams);
    costInQueue.EnQue(costLocal);
}

// d0 = (1/totalRow) / (sum_c(d1*cost) + eps)，同时按 16 行组累加本核对 d1 的部分和（末尾 SyncAll）
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::UpdateD0()
{
    // d1 ← GM（block0 上一轮 UpdateD1 经 MTE3 写入；读前 DCCI 失效本核 DataCache）
    DataCacheClean(d1GlobalInWS);
    PipeBarrier<PIPE_ALL>();
    {
        LocalTensor<T> d1InLocal = d1InQueue.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(totalCol * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(d1InLocal, d1GlobalInWS, copyParams, padParams);
        d1InQueue.EnQue(d1InLocal);
    }
    LocalTensor<T> d1InLocal = d1InQueue.DeQue<T>();

    LocalTensor<T> lvl1 = lvl1Buf.Get<T>();
    LocalTensor<T> accCore = accCoreBuf.Get<T>();
    LocalTensor<T> d0Tile = d0TileBuf.Get<T>();
    __ubuf__ T* d1Addr = (__ubuf__ T*)d1InLocal.GetPhyAddr();
    __ubuf__ T* d0Addr = (__ubuf__ T*)d0Tile.GetPhyAddr();
    __ubuf__ T* lvl1Addr = (__ubuf__ T*)lvl1.GetPhyAddr();
    __ubuf__ T* accCoreAddr = (__ubuf__ T*)accCore.GetPhyAddr();
    const uint32_t cols = static_cast<uint32_t>(totalCol);

    const T epsScaled = static_cast<T>(EPS * D0_SCALE_INV);
    const T invRow = static_cast<T>(1.0f / totalRow);
    const T scale = static_cast<T>(D0_SCALE_INV);
    const T scaledMax = static_cast<T>(D0_SCALED_FP32_MAX);
    wideGroupCount = 0;
#if __NPU_ARCH__ == 3510
    SinkhornWideZeroVF<T>(lvl1Addr, cols);
    SinkhornWideZeroVF<T>(accCoreAddr, cols);
#endif

    for (uint32_t t = 0; t < tileNum; t++) {
        uint32_t tileIdx = t * this->tileLength;
        uint32_t row = tileRow;
        if (t == this->tileNum - 1) {
            row = lastTileRow;
        }
        CopyInTile(row, tileIdx);
        LocalTensor<T> costSrcLocal = costInQueue.DeQue<T>();
        __ubuf__ T* tileAddr = (__ubuf__ T*)costSrcLocal.GetPhyAddr();

        // 逐 16 行组：VF 计算组内每行 d0 并把贡献累加进 lvl1；每 16 组折叠进 accCore（与基线 16/256 级联同构）
        uint32_t done = 0;
        while (done < row) {
            uint32_t grp = row - done;
            if (grp > WIDE_GROUP_ROWS) {
                grp = WIDE_GROUP_ROWS;
            }
#if __NPU_ARCH__ == 3510
            SinkhornWideGroupVF<T>(
                tileAddr + done * rowLengthAligned, d1Addr, d0Addr + done, lvl1Addr, grp, cols, rowLengthAligned,
                epsScaled, invRow, scale, scaledMax);
#endif
            done += grp;
            wideGroupCount++;
            if ((wideGroupCount & (WIDE_LEVEL1_GROUPS - 1)) == 0) {
#if __NPU_ARCH__ == 3510
                SinkhornWideFoldVF<T>(accCoreAddr, lvl1Addr, cols);
#endif
            }
        }
        // 本 tile 的 d0 写回 workspace（ComputeResult 按 tile 回读）
        {
            event_t eventIdVMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVMte3);
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(row * sizeof(T)), 0, 0, 0};
            DataCopyPad(d0BlockInWS[tileRow * t], d0Tile, copyParams);
            event_t eventIdMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(eventIdMte3V);
            WaitFlag<HardEvent::MTE3_V>(eventIdMte3V);
        }
        costInQueue.FreeTensor(costSrcLocal);
    }

#if __NPU_ARCH__ == 3510
    // 尾组：lvl1（含最后一个不足 16 组的累加）→ accCore
    SinkhornWideFoldVF<T>(accCoreAddr, lvl1Addr, cols);
#endif
    // 每核部分和 → workspace 独立槽（64B 对齐），MTE3 写
    {
        event_t eventIdVMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVMte3);
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(totalCol * sizeof(T)), 0, 0, 0};
        DataCopyPad(d1BlockInWS[blockIdx * d1SlotElems], accCore, copyParams);
        event_t eventIdMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMte3V);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3V);
    }
    d1InQueue.FreeTensor(d1InLocal);

    SyncAll();
}

// block0：各核部分和级联求和（与基线 ReduceD1CpuPartials 同构的 16/256 级联，分组单位为本核部分和）
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::ReduceD1CorePartials()
{
    if (blockIdx != 0) {
        return;
    }

    uint32_t groupCount = numBlocks;
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(totalCol * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};

    LocalTensor<T> level0 = d1OutQueue.AllocTensor<T>();
    LocalTensor<T> level1 = d1OutQueue2.AllocTensor<T>();
    LocalTensor<T> level2 = d1OutQueue3.AllocTensor<T>();
    LocalTensor<T> level3 = d1InQueue.AllocTensor<T>();
    Duplicate(level0, static_cast<T>(0), totalCol);
    Duplicate(level1, static_cast<T>(0), totalCol);
    Duplicate(level2, static_cast<T>(0), totalCol);
    Duplicate(level3, static_cast<T>(0), totalCol);
    PipeBarrier<PIPE_V>();

    // 各核部分和由 MTE3 写入，读前 DCCI 失效本核 DataCache
    DataCacheCleanRange(d1BlockInWS, 0, numBlocks * d1SlotElems);
    PipeBarrier<PIPE_ALL>();

    for (uint32_t group = 0; group < groupCount; ++group) {
        LocalTensor<T> partial = d1OldInQueue.AllocTensor<T>();
        DataCopyPad(partial, d1BlockInWS[group * d1SlotElems], copyParams, padParams);
        d1OldInQueue.EnQue(partial);
        partial = d1OldInQueue.DeQue<T>();
        Add(level1, level1, partial, totalCol);
        PipeBarrier<PIPE_V>();
        d1OldInQueue.FreeTensor(partial);

        uint32_t count = group + 1;
        if ((count & 15) == 0) {
            Add(level2, level2, level1, totalCol);
            Duplicate(level1, static_cast<T>(0), totalCol);
            PipeBarrier<PIPE_V>();
            if ((count & 255) == 0) {
                Add(level3, level3, level2, totalCol);
                Duplicate(level2, static_cast<T>(0), totalCol);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    Add(level0, level0, level1, totalCol);
    PipeBarrier<PIPE_V>();
    Add(level0, level0, level2, totalCol);
    PipeBarrier<PIPE_V>();
    Add(level0, level0, level3, totalCol);
    d1OutQueue.EnQue(level0);

    d1InQueue.FreeTensor(level3);
    d1OutQueue3.FreeTensor(level2);
    d1OutQueue2.FreeTensor(level1);
}

#include "sinkhorn_update_d1.inc"

// p = d1 * cost * d0：逐行寄存器链，FP32 直接写回 tile 行缓冲，低精度在寄存器内 RINT 后打包写出到 16 位行缓冲
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::ComputeResult()
{
    // d1 ← GM
    DataCacheClean(d1GlobalInWS);
    PipeBarrier<PIPE_ALL>();
    {
        LocalTensor<T> d1InLocal = d1InQueue.AllocTensor<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(totalCol * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(d1InLocal, d1GlobalInWS, copyParams, padParams);
        d1InQueue.EnQue(d1InLocal);
    }
    LocalTensor<T> d1InLocal = d1InQueue.DeQue<T>();
    __ubuf__ T* d1Addr = (__ubuf__ T*)d1InLocal.GetPhyAddr();
    LocalTensor<T> d0Tile = d0TileBuf.Get<T>();
    __ubuf__ T* d0Addr = (__ubuf__ T*)d0Tile.GetPhyAddr();
    // 低精度输出的 16 位行缓冲行步长（32B 对齐）
    const uint32_t outStride = (static_cast<uint32_t>(totalCol) * sizeof(IT) + 31) / 32 * 32 / sizeof(IT);

    // d0Tile 上一 tile 被 VF 读（V）后，本 tile 由 MTE2 回写，需 V->MTE2 序；首 tile 前只需排空 UpdateD0 的读
    event_t eventIdVMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVMte2);

    for (uint32_t t = 0; t < tileNum; t++) {
        uint32_t tileIdx = t * this->tileLength;
        uint32_t row = tileRow;
        if (t == this->tileNum - 1) {
            row = lastTileRow;
        }
        CopyInTile(row, tileIdx);
        WaitFlag<HardEvent::V_MTE2>(eventIdVMte2);
        {
            DataCopyExtParams d0CopyParams{1, static_cast<uint32_t>(row * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> d0PadParams{false, 0, 0, 0};
            DataCopyPad(d0Tile, d0BlockInWS[t * tileRow], d0CopyParams, d0PadParams);
            // 输出 VF 以标量 UB 读消费 d0，需 MTE2->S 序
            event_t eventIdMte2S = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventIdMte2S);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2S);
        }
        LocalTensor<T> costSrcLocal = costInQueue.DeQue<T>();
        LocalTensor<T> costDstLocal = costOutQueue.AllocTensor<T>();
        __ubuf__ T* tileAddr = (__ubuf__ T*)costSrcLocal.GetPhyAddr();
        __ubuf__ T* outAddr = (__ubuf__ T*)costDstLocal.GetPhyAddr();
#if __NPU_ARCH__ == 3510
        SinkhornWideOutputVF<T, IT>(
            tileAddr, d0Addr, d1Addr, outAddr, row, static_cast<uint32_t>(totalCol), rowLengthAligned, outStride,
            static_cast<T>(D0_SCALE_INV));
#endif
        costInQueue.FreeTensor(costSrcLocal);
        SetFlag<HardEvent::V_MTE2>(eventIdVMte2);
        {
            event_t eventIdVMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVMte3);
            DataCopyExtParams copyParams{static_cast<uint16_t>(row), static_cast<uint32_t>(totalCol * sizeof(IT)), 0, 0, 0};
            DataCopyPad(pGlobal[tileIdx], costDstLocal.template ReinterpretCast<IT>(), copyParams);
            costOutQueue.FreeTensor(costDstLocal);
        }
    }
    WaitFlag<HardEvent::V_MTE2>(eventIdVMte2);

    d1InQueue.FreeTensor(d1InLocal);
}
} // namespace AscendC

#endif // SINKHORN_KERNEL_ARCH35_UPDATE_INC_
