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
 * \file sinkhorn_arch35.inc
 * \brief
 */
#ifndef SINKHORN_KERNEL_ARCH35_INC_
#define SINKHORN_KERNEL_ARCH35_INC_

namespace AscendC {
    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::Init(GM_ADDR cost, GM_ADDR p, GM_ADDR workspace, const SinkhornTilingData *tilingData)
    {
        // 全局信息
        this->numBlocks = GetBlockNum();
        this->blockIdx = GetBlockIdx();

        OP_LOGD_0_1("tol[in]:  " FLOAT_FMT, tol);

        uint64_t formerNum = tilingData->formerNum;
        uint64_t formerLength = tilingData->formerLength;
        uint64_t tailLength = tilingData->tailLength;

        if (blockIdx < formerNum) {
            tileNum = tilingData->formerTileNum;
            lastTileRow = tilingData->formerLastTileRow;
            lastTileLength = tilingData->formerLastTileLength;
        } else {
            tileNum = tilingData->tailTileNum;
            lastTileRow = tilingData->tailLastTileRow;
            lastTileLength = tilingData->tailLastTileLength;
        }

        this->tileRow = tilingData->tileRow;
        this->tileLength = tilingData->tileLength;

        this->totalRow = tilingData->totalRow;
        this->totalCol = tilingData->totalCol;
        this->totalColAligned = tilingData->totalColAligned;

        this->tol = tilingData->tol;

        if (totalRow == 0 || totalCol == 0) {
            return;
        }

        if (blockIdx < formerNum) {
            // former
            costGlobal.SetGlobalBuffer((__gm__ IT*)cost + blockIdx * formerLength, formerLength);
            pGlobal.SetGlobalBuffer((__gm__ IT*)p + blockIdx * formerLength, formerLength);
        } else {
            // tail
            costGlobal.SetGlobalBuffer((__gm__ IT*)cost + formerNum * formerLength
                + (blockIdx - formerNum) * tailLength, tailLength);
            pGlobal.SetGlobalBuffer((__gm__ IT*)p + formerNum * formerLength
                + (blockIdx - formerNum) * tailLength, tailLength);
        }

        InitWS(workspace, (blockIdx < formerNum), formerNum, tilingData->formerRow, tilingData->tailRow);
        InitUB();
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::InitWS(GM_ADDR workspace, bool isFormer, uint64_t formerNum, uint64_t formerRow, uint64_t tailRow) {
        // workspace 分区（均 64B 对齐，与 host 侧 InitWS 逐字对应）：
        // header | d0 | 各核 d1 部分和 | d1 | exp(cost)
        GM_ADDR newBegin = workspace;
        headerInWS.SetGlobalBuffer((__gm__ uint64_t*)newBegin, HEADER_SIZE_IN_INT64);
        newBegin += sizeof(uint64_t) * HEADER_SIZE_IN_INT64;

        d0GlobalInWS.SetGlobalBuffer((__gm__ T*)newBegin, this->totalRow);
        if (isFormer) {
            // former
            blockRow = formerRow;
            d0BlockInWS.SetGlobalBuffer((__gm__ T*)newBegin
                + blockIdx * formerRow, formerRow);
        } else {
            // tail
            blockRow = tailRow;
            d0BlockInWS.SetGlobalBuffer((__gm__ T*)newBegin
                + formerNum * formerRow + (blockIdx - formerNum) * tailRow, tailRow);
        }
        newBegin += (totalRow * sizeof(T) + 63) / 64 * 64;

        // 每核一个 64B 对齐的部分和槽：AlignUp(totalCol, 16) 个 fp32（窄列 totalCol<16 时为 16）
        d1SlotElems = (totalCol + D1_PARTIAL_SLOT_ELEMS - 1) / D1_PARTIAL_SLOT_ELEMS * D1_PARTIAL_SLOT_ELEMS;
        uint64_t d1PartialElems = static_cast<uint64_t>(numBlocks) * d1SlotElems;
        d1BlockInWS.SetGlobalBuffer((__gm__ T*)newBegin, d1PartialElems);
        newBegin += (d1PartialElems * sizeof(T) + 63) / 64 * 64;

        d1GlobalInWS.SetGlobalBuffer((__gm__ T*)newBegin, totalCol);
        newBegin += totalCol * sizeof(T);

        uint64_t blockOffset;
        uint64_t blockLength;
        if (isFormer) {
            blockOffset = blockIdx * formerRow * totalCol;
            blockLength = formerRow * totalCol;
        } else {
            blockOffset = (formerNum * formerRow + (blockIdx - formerNum) * tailRow) * totalCol;
            blockLength = tailRow * totalCol;
        }
        pFloatAllGlobal.SetGlobalBuffer((__gm__ T*)newBegin, totalRow * totalCol);
        pFloatGlobal.SetGlobalBuffer((__gm__ T*)newBegin + blockOffset, blockLength);
        OP_LOGD_0_3("workspace: %d", newBegin - workspace);
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::InitUB()
    {
        // 32B对齐
        uint16_t blockSize = 32;
        uint16_t blockLen = totalCol * sizeof(T);
        rowLengthAligned = (((blockLen + blockSize - 1) / blockSize) * blockSize) / sizeof(T);

        if (totalCol < NARROW_COL_THRESHOLD) {
            InitNarrow();
            return;
        }

        InitWideUB();
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::InitWideUB()
    {
        // 与 host 侧 CalculateUbBytes 逐字对应：
        //   costIn (tileRow*colAligned + 64) | costOut tileRow*colAligned | d0Tile (tileRow + 64)
        //   7 个 (colAligned + 64) fp32：5 个 d1 队列 + lvl1/accCore 部分和累加器
        // VF 整 64 lane 读入，末尾多留一个 repeat 的 padding
        uint32_t d1BufferBytes = static_cast<uint32_t>((totalColAligned + 64) * sizeof(T));
        pipe.InitBuffer(costInQueue, COST_BUFFER_NUM, static_cast<uint32_t>((tileRow * totalColAligned + 64) * sizeof(T)));
        pipe.InitBuffer(costOutQueue, COST_BUFFER_NUM, static_cast<uint32_t>(tileRow * totalColAligned * sizeof(T)));
        pipe.InitBuffer(d1InQueue, 1, d1BufferBytes);
        pipe.InitBuffer(d1OldInQueue, 1, d1BufferBytes);
        pipe.InitBuffer(d1OutQueue, 1, d1BufferBytes);
        pipe.InitBuffer(d1OutQueue2, 1, d1BufferBytes);
        pipe.InitBuffer(d1OutQueue3, 1, d1BufferBytes);
        pipe.InitBuffer(d0TileBuf, (static_cast<uint32_t>(tileRow) + 64) * sizeof(T));
        pipe.InitBuffer(lvl1Buf, d1BufferBytes);
        pipe.InitBuffer(accCoreBuf, d1BufferBytes);
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::Process()
    {
        if (totalRow == 0 || totalCol == 0) {
            return;
        }
        if (isNarrow) {
            ExpCostNarrow();
            if (numBlocks == 1) {
                InitD1Local();
                bool keepGoing = true;
                while (keepGoing && loopCount < MAX_SINKHORN_ITER) {
                    loopCount++;
                    UpdateD0Local();
                    keepGoing = UpdateD1Local();
                    DUMP_LT_0_2(narrowLocal[d1Off], totalCol, " d1[ub]");
                }
            } else {
                InitDNarrow();
                while (GetLoopFlag() != 0 && loopCount < MAX_SINKHORN_ITER) {
                    loopCount++;
                    UpdateD0Narrow();
                    UpdateD1Narrow();
                    DUMP_LT_0_2(d1GlobalInWS, totalCol, " d1[glb]");
                }
            }
            ComputeResultNarrow();
            return;
        }
        ExpCost();
        InitD();

        while (GetLoopFlag() != 0 && loopCount < MAX_SINKHORN_ITER) {
            loopCount++;
            UpdateD0();              // 含本核 d1 部分和，末尾 SyncAll
            ReduceD1CorePartials();  // 仅 block0，无同步
            UpdateD1();              // 仅 block0 计算，末尾 SyncAll
            DUMP_LT_0_2(d1GlobalInWS, totalCol, " d1[glb]");
        }

        ComputeResult();
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::InitD()
    {
        // d1 = 1；d0 每个 tile 在首轮 UpdateD0 即全部写出，无需初始化 workspace 中的 d0
        if (blockIdx == 0) {
            LocalTensor<T> tmpLocal = d1InQueue.AllocTensor<T>();
            Duplicate(tmpLocal, static_cast<T>(1.0), totalCol);
            // Duplicate(PIPE_V)写UB后，DataCopyPad(PIPE_MTE3)需读取同一UB，补V->MTE3同步
            event_t eventIdVMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(eventIdVMte3);
            WaitFlag<HardEvent::V_MTE3>(eventIdVMte3);
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(totalCol * sizeof(T)), 0, 0, 0};
            DataCopyPad(d1GlobalInWS, tmpLocal, copyParams);
            d1InQueue.FreeTensor(tmpLocal);
            PipeBarrier<PIPE_MTE3>();
            SetLoopFlag(1);
            DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(headerInWS);
        }

        SyncAll();

        if (blockIdx != 0) {
            DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(headerInWS);
        }
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::SetLoopFlag(uint64_t loop)
    {
        headerInWS.SetValue(LOOP_FLAG_INDEX, loop);
        DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(headerInWS);
    }

    template<typename T, typename IT>
    __aicore__ inline uint64_t KernelSinkhorn<T, IT>::GetLoopFlag()
    {
        DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(headerInWS);
        return headerInWS.GetValue(LOOP_FLAG_INDEX);
    }

    template<typename T, typename IT>
    __aicore__ inline void KernelSinkhorn<T, IT>::DataCacheClean(GlobalTensor<T> global)
    {
        constexpr uint32_t cacheLineBytes = 64;
        if (global.GetSize() == 0) {
            return;
        }
        GM_ADDR p = (GM_ADDR)(global.GetPhyAddr());
        uint32_t firstSpan = cacheLineBytes - (uint64_t)(p) % cacheLineBytes;
        uint64_t totalBytes = global.GetSize() * sizeof(T);
        DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(global[0]);
        for (uint64_t byteOffset = firstSpan; byteOffset < totalBytes; byteOffset += cacheLineBytes) {
            DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
                global[byteOffset / sizeof(T)]);
        }
    }
} // namespace AscendC

#endif // SINKHORN_KERNEL_ARCH35_INC_
