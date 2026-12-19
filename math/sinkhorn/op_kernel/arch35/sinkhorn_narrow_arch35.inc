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
 * \file sinkhorn_narrow_arch35.inc
 * \brief 窄列（totalCol < NARROW_COL_THRESHOLD）路径：p 以列主序常驻 UB，迭代全程走寄存器链。
 */
#ifndef SINKHORN_KERNEL_ARCH35_NARROW_INC_
#define SINKHORN_KERNEL_ARCH35_NARROW_INC_

namespace AscendC {

// block0 的 d1 更新工作区（narrowLocal[dwOff + i*VF_LANES]，无 TQue）
constexpr uint32_t NARROW_DW_SUM = 0;
constexpr uint32_t NARROW_DW_EPS = 1;
constexpr uint32_t NARROW_DW_ONE = 2;
constexpr uint32_t NARROW_DW_NEW = 3;
constexpr uint32_t NARROW_DW_OLD = 4;
constexpr uint32_t NARROW_DW_T1 = 5;
constexpr uint32_t NARROW_DW_T2 = 6;
constexpr uint32_t NARROW_DW_WORK_COUNT = 7;

// UB 布局（偏移单位 T 元素，子区起点均 256B 对齐）：
//   [ptOff,  ptOff  + C*colStride)  pT  列主序 exp(cost)，迭代期间常驻
//   [d0Off,  d0Off  + colStride)    d0  列主序，迭代期间常驻
//   [d1Off,  d1Off  + 64)           d1  前 C 个有效
//   [padOff, padOff + padElems)     行主序 32B 对齐 pad（IT 类型），输入转置与输出反转置复用
//   [scrOff, scrOff + 64*C)         每列部分和，结果在 scratch[c*64] 的 lane0
//   [dwOff,  dwOff  + 7*64)         block0 的 d1 更新工作区
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::InitNarrow()
{
    isNarrow = true;
    narrowRows = static_cast<uint32_t>(blockRow);
    narrowColStride = (narrowRows + VF_LANES - 1) / VF_LANES * VF_LANES;
    // 行主序 fp32 pad：每行 AlignUp(C*4, 32B) 个 fp32（C > 8 时 16 个 = 64B）；
    // 低精度输入经整块 Cast 进入 pad 后每行为 16 个 fp32（32B 的 16 位行 = 16 个元素）
    if constexpr (IsSameType<IT, T>::value) {
        narrowRowStride = (static_cast<uint32_t>(totalCol) * sizeof(T) + 31) / 32 * 32 / sizeof(T);
    } else {
        narrowRowStride = 16;
    }

    uint32_t padRows = (narrowRows + VF_LANES - 1) / VF_LANES * VF_LANES;
    uint32_t padBytes = (padRows * narrowRowStride * sizeof(T) + 255) / 256 * 256;
    ptOff = 0;
    d0Off = ptOff + static_cast<uint32_t>(totalCol) * narrowColStride;
    d1Off = d0Off + narrowColStride;
    padOff = d1Off + VF_LANES;
    scrOff = padOff + padBytes / sizeof(T);
    dwOff = scrOff + VF_LANES * static_cast<uint32_t>(totalCol);
    uint32_t totalElems = dwOff + NARROW_DW_WORK_COUNT * VF_LANES;
    if constexpr (!IsSameType<IT, T>::value) {
        // 低精度输入/输出的整块 Cast 中转区：padRows 行 × 32B，与 host 侧 NARROW_CAST_STAGE_ROW_BYTES 同源
        stgOff = totalElems;
        totalElems += padRows * 32 / sizeof(T);
    }

    pipe.InitBuffer(narrowBuf, totalElems * sizeof(T));
    narrowLocal = narrowBuf.Get<T>();
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::NarrowSyncAll()
{
    if (numBlocks > 1) {
        SyncAll();
    } else {
        PipeBarrier<PIPE_ALL>();
    }
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::DataCacheCleanRange(GlobalTensor<T> global, uint64_t offsetElems, uint64_t elems)
{
    // 与 DataCacheClean 相同的字节级 cache line 遍历，但按显式元素范围限定
    constexpr uint32_t cacheLineBytes = 64;
    if (elems == 0) {
        return;
    }
    GM_ADDR p = (GM_ADDR)(global.GetPhyAddr()) + offsetElems * sizeof(T);
    uint32_t firstSpan = cacheLineBytes - (uint64_t)(p) % cacheLineBytes;
    uint64_t totalBytes = elems * sizeof(T);
    DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(global[offsetElems]);
    for (uint64_t byteOffset = firstSpan; byteOffset < totalBytes; byteOffset += cacheLineBytes) {
        DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
            global[offsetElems + byteOffset / sizeof(T)]);
    }
}

// 跨核交换全部走标量 GM 读写 + DCCI：A5 上 MTE3 写与 MTE2 读对 DataCache 的行为与标量路径不一致，
// 多核实测会读到陈旧值；标量路径与 headerInWS 的 loopFlag 同一套机制，已验证可靠。
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::CopyD1ToUb()
{
    DataCacheClean(d1GlobalInWS);
    LocalTensor<T> d1Local = narrowLocal[d1Off];
    for (uint32_t c = 0; c < totalCol; ++c) {
        d1Local.SetValue(c, d1GlobalInWS.GetValue(c));
    }
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::ExpCostNarrow()
{
    LocalTensor<T> padLocal = narrowLocal[padOff];
    {
        // costGlobal 已指向本核分段起点；每行一个 32B block，不足 32B 的尾部补 0
        DataCopyExtParams copyParams{static_cast<uint16_t>(narrowRows), static_cast<uint32_t>(totalCol * sizeof(IT)), 0, 0, 0};
        DataCopyPadExtParams<IT> padParams{true, 0, 0, static_cast<IT>(0)};
        if constexpr (IsSameType<IT, T>::value) {
            DataCopyPad(padLocal.template ReinterpretCast<IT>(), costGlobal[0], copyParams, padParams);
        } else {
            // 低精度先落到 16 位中转区，再整块 Cast 到 fp32 pad（每行 16 个元素，含补 0 的尾部）
            DataCopyPad(narrowLocal[stgOff].template ReinterpretCast<IT>(), costGlobal[0], copyParams, padParams);
        }
        event_t eventIdMte2V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2V);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2V);
        if constexpr (!IsSameType<IT, T>::value) {
            Cast(padLocal, narrowLocal[stgOff].template ReinterpretCast<IT>(), RoundMode::CAST_NONE,
                 static_cast<uint32_t>(narrowRows) * narrowRowStride);
            PipeBarrier<PIPE_V>();
        }
    }
#if __NPU_ARCH__ == 3510
    SinkhornNarrowGatherExpVF<T>(
        (__ubuf__ T*)narrowLocal[ptOff].GetPhyAddr(), (__ubuf__ T*)padLocal.GetPhyAddr(), narrowRows,
        static_cast<uint16_t>(totalCol), narrowColStride, narrowRowStride);
#endif
    PipeBarrier<PIPE_V>();
}

// ===================== 单核（numBlocks == 1）快速路径 =====================
// 不经过 workspace：d1 与收敛标志留在 UB/标量，无 SyncAll、无 DCCI、无跨核标量 GM 访问。
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::InitD1Local()
{
    LocalTensor<T> d1Local = narrowLocal[d1Off];
    Duplicate(d1Local, static_cast<T>(1.0), totalCol);
    PipeBarrier<PIPE_V>();
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::UpdateD0Local()
{
    __ubuf__ T* ptAddr = (__ubuf__ T*)narrowLocal[ptOff].GetPhyAddr();
    __ubuf__ T* d0Addr = (__ubuf__ T*)narrowLocal[d0Off].GetPhyAddr();
    __ubuf__ T* d1Addr = (__ubuf__ T*)narrowLocal[d1Off].GetPhyAddr();
    __ubuf__ T* scrAddr = (__ubuf__ T*)narrowLocal[scrOff].GetPhyAddr();
#if __NPU_ARCH__ == 3510
    SinkhornNarrowUpdateD0VF<T>(
        ptAddr, d1Addr, d0Addr, narrowRows, static_cast<uint16_t>(totalCol), narrowColStride,
        static_cast<T>(EPS * D0_SCALE_INV), static_cast<T>(1.0f / totalRow), static_cast<T>(D0_SCALE_INV),
        static_cast<T>(D0_SCALED_FP32_MAX));
    SinkhornNarrowD1PartialsVF(
        ptAddr, d0Addr, scrAddr, narrowRows, static_cast<uint16_t>(totalCol), narrowColStride,
        static_cast<T>(D0_SCALE_INV));
#endif
}

// 返回 true 表示未收敛、需要继续迭代
template<typename T, typename IT>
__aicore__ inline bool KernelSinkhorn<T, IT>::UpdateD1Local()
{
    LocalTensor<T> d1Local = narrowLocal[d1Off];
    LocalTensor<T> scrLocal = narrowLocal[scrOff];
    LocalTensor<T> wEps = narrowLocal[dwOff + NARROW_DW_EPS * VF_LANES];
    LocalTensor<T> wOne = narrowLocal[dwOff + NARROW_DW_ONE * VF_LANES];
    LocalTensor<T> wNew = narrowLocal[dwOff + NARROW_DW_NEW * VF_LANES];
    LocalTensor<T> wOld = narrowLocal[dwOff + NARROW_DW_OLD * VF_LANES];
    LocalTensor<T> wT1 = narrowLocal[dwOff + NARROW_DW_T1 * VF_LANES];
    LocalTensor<T> wT2 = narrowLocal[dwOff + NARROW_DW_T2 * VF_LANES];

    // 与 UpdateD1 相同的运算序列：d1 = 1/(sum + EPS) * (1/C)，sum 即本核部分和
    event_t eventIdVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVS);
    WaitFlag<HardEvent::V_S>(eventIdVS);
    for (uint32_t c = 0; c < totalCol; ++c) {
        wEps.SetValue(c, scrLocal.GetValue(c * VF_LANES));
        wOld.SetValue(c, d1Local.GetValue(c));
    }
    event_t eventIdSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIdSV);
    WaitFlag<HardEvent::S_V>(eventIdSV);
    Adds(wEps, wEps, static_cast<T>(EPS), totalCol);
    Duplicate(wOne, static_cast<T>(1.0f), totalCol);
    PipeBarrier<PIPE_V>();
    Div(wNew, wOne, wEps, totalCol);
    PipeBarrier<PIPE_V>();
    Muls(wNew, wNew, static_cast<T>(1.0f / totalCol), totalCol);
    PipeBarrier<PIPE_V>();

    // 收敛判断：mean(|old - new|)
    Sub(wT1, wOld, wNew, totalCol);
    PipeBarrier<PIPE_V>();
    Abs(wT2, wT1, totalCol);
    PipeBarrier<PIPE_V>();
    ReduceSum(wEps, wT2, wT1, totalCol);
    SetFlag<HardEvent::V_S>(eventIdVS);
    WaitFlag<HardEvent::V_S>(eventIdVS);
    float tolerance = static_cast<float>(wEps.GetValue(0)) / totalCol;
    OP_LOGD_0_1("tol[%d]: " FLOAT_FMT, loopCount, tolerance);
    // 新 d1 写回 UB 槽（后续迭代与输出均从该槽标量读）
    for (uint32_t c = 0; c < totalCol; ++c) {
        d1Local.SetValue(c, wNew.GetValue(c));
    }
    return tolerance > tol;
}

// ===================== 多核路径：经 workspace 标量交换 + SyncAll =====================
template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::InitDNarrow()
{
    if (blockIdx == 0) {
        LocalTensor<T> tmpLocal = narrowLocal[dwOff + NARROW_DW_ONE * VF_LANES];
        Duplicate(tmpLocal, static_cast<T>(1.0), totalCol);
        event_t eventIdVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVS);
        WaitFlag<HardEvent::V_S>(eventIdVS);
        for (uint32_t c = 0; c < totalCol; ++c) {
            d1GlobalInWS.SetValue(c, tmpLocal.GetValue(c));
        }
        DataCacheClean(d1GlobalInWS);
        SetLoopFlag(1);
        DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(headerInWS);
    }

    NarrowSyncAll();

    if (blockIdx != 0) {
        DataCacheCleanAndInvalid<uint64_t, CacheLine::ENTIRE_DATA_CACHE, DcciDst::CACHELINE_OUT>(headerInWS);
    }
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::UpdateD0Narrow()
{
    // d1 ← GM：block0 在上一轮 UpdateD1 经标量写 + DCCI 落地，SyncAll 后对本核可见
    CopyD1ToUb();
    // CopyD1ToUb 的标量写在 VF 中以标量 UB 读消费，同属 PIPE_S，无需额外事件

    UpdateD0Local();
    // 部分和 → 本核在 workspace 的独立 64B 槽（标量写 + DCCI clean）
    {
        event_t eventIdVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVS);
        WaitFlag<HardEvent::V_S>(eventIdVS);
        LocalTensor<T> scrLocal = narrowLocal[scrOff];
        uint64_t slot = blockIdx * d1SlotElems;
        for (uint32_t c = 0; c < totalCol; ++c) {
            d1BlockInWS.SetValue(slot + c, scrLocal.GetValue(c * VF_LANES));
        }
        DataCacheCleanRange(d1BlockInWS, slot, totalCol);
    }

    NarrowSyncAll();
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::UpdateD1Narrow()
{
    if (blockIdx == 0) {
        LocalTensor<T> wSum = narrowLocal[dwOff + NARROW_DW_SUM * VF_LANES];
        LocalTensor<T> wEps = narrowLocal[dwOff + NARROW_DW_EPS * VF_LANES];
        LocalTensor<T> wOne = narrowLocal[dwOff + NARROW_DW_ONE * VF_LANES];
        LocalTensor<T> wNew = narrowLocal[dwOff + NARROW_DW_NEW * VF_LANES];
        LocalTensor<T> wOld = narrowLocal[dwOff + NARROW_DW_OLD * VF_LANES];
        LocalTensor<T> wT1 = narrowLocal[dwOff + NARROW_DW_T1 * VF_LANES];
        LocalTensor<T> wT2 = narrowLocal[dwOff + NARROW_DW_T2 * VF_LANES];

        // 旧 d1（标量读，本核上一轮写入的值仍在本核 DataCache）
        for (uint32_t c = 0; c < totalCol; ++c) {
            wOld.SetValue(c, d1GlobalInWS.GetValue(c));
        }

        // 各核部分和级联求和：与 ReduceD1CpuPartials 同构的 16 级联，分组单位为本核部分和
        Duplicate(wSum, static_cast<T>(0), totalCol);
        Duplicate(wT1, static_cast<T>(0), totalCol);
        Duplicate(wT2, static_cast<T>(0), totalCol);
        PipeBarrier<PIPE_V>();
        DataCacheCleanRange(d1BlockInWS, 0, numBlocks * d1SlotElems);
        for (uint32_t group = 0; group < numBlocks; ++group) {
            for (uint32_t c = 0; c < totalCol; ++c) {
                wNew.SetValue(c, d1BlockInWS.GetValue(group * d1SlotElems + c));
            }
            event_t eventIdSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
            SetFlag<HardEvent::S_V>(eventIdSV);
            WaitFlag<HardEvent::S_V>(eventIdSV);
            Add(wT1, wT1, wNew, totalCol);
            PipeBarrier<PIPE_V>();
            uint32_t count = group + 1;
            if ((count & 15) == 0) {
                Add(wT2, wT2, wT1, totalCol);
                Duplicate(wT1, static_cast<T>(0), totalCol);
                PipeBarrier<PIPE_V>();
            }
        }
        Add(wSum, wSum, wT1, totalCol);
        PipeBarrier<PIPE_V>();
        Add(wSum, wSum, wT2, totalCol);
        PipeBarrier<PIPE_V>();

        // 与 UpdateD1 相同的运算序列：d1 = 1/(sum + EPS) * (1/C)
        Adds(wEps, wSum, static_cast<T>(EPS), totalCol);
        Duplicate(wOne, static_cast<T>(1.0f), totalCol);
        PipeBarrier<PIPE_V>();
        Div(wNew, wOne, wEps, totalCol);
        PipeBarrier<PIPE_V>();
        Muls(wNew, wNew, static_cast<T>(1.0f / totalCol), totalCol);
        PipeBarrier<PIPE_V>();

        // 收敛判断：mean(|old - new|)
        Sub(wT1, wOld, wNew, totalCol);
        PipeBarrier<PIPE_V>();
        Abs(wT2, wT1, totalCol);
        PipeBarrier<PIPE_V>();
        ReduceSum(wEps, wT2, wT1, totalCol);
        event_t eventIdVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVS);
        WaitFlag<HardEvent::V_S>(eventIdVS);
        float tolerance = static_cast<float>(wEps.GetValue(0)) / totalCol;
        OP_LOGD_0_1("tol[%d]: " FLOAT_FMT, loopCount, tolerance);

        // 新 d1 标量写入 + DCCI clean，再发布退出标志
        for (uint32_t c = 0; c < totalCol; ++c) {
            d1GlobalInWS.SetValue(c, wNew.GetValue(c));
        }
        DataCacheClean(d1GlobalInWS);
        if (!(tolerance > tol)) {
            SetLoopFlag(0);
        }
    }

    NarrowSyncAll();
}

template<typename T, typename IT>
__aicore__ inline void KernelSinkhorn<T, IT>::ComputeResultNarrow()
{
    if (numBlocks > 1) {
        CopyD1ToUb();
    }

    LocalTensor<T> padLocal = narrowLocal[padOff];
#if __NPU_ARCH__ == 3510
    SinkhornNarrowOutputVF<T>(
        (__ubuf__ T*)narrowLocal[ptOff].GetPhyAddr(), (__ubuf__ T*)narrowLocal[d0Off].GetPhyAddr(),
        (__ubuf__ T*)narrowLocal[d1Off].GetPhyAddr(), (__ubuf__ T*)padLocal.GetPhyAddr(), narrowRows,
        static_cast<uint16_t>(totalCol), narrowColStride, narrowRowStride, static_cast<T>(D0_SCALE_INV));
#endif
    {
        PipeBarrier<PIPE_V>();
        if constexpr (!IsSameType<IT, T>::value) {
            // 整块 Cast 回低精度（RINT）到 16 位中转区，再按行搬出
            Cast(narrowLocal[stgOff].template ReinterpretCast<IT>(), padLocal, RoundMode::CAST_RINT,
                 static_cast<uint32_t>(narrowRows) * narrowRowStride);
            PipeBarrier<PIPE_V>();
        }
        event_t eventIdVMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVMte3);
        DataCopyExtParams copyParams{static_cast<uint16_t>(narrowRows), static_cast<uint32_t>(totalCol * sizeof(IT)), 0, 0, 0};
        if constexpr (IsSameType<IT, T>::value) {
            DataCopyPad(pGlobal[0], padLocal.template ReinterpretCast<IT>(), copyParams);
        } else {
            DataCopyPad(pGlobal[0], narrowLocal[stgOff].template ReinterpretCast<IT>(), copyParams);
        }
        event_t eventIdMte3V = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMte3V);
        WaitFlag<HardEvent::MTE3_V>(eventIdMte3V);
    }
}
} // namespace AscendC

#endif // SINKHORN_KERNEL_ARCH35_NARROW_INC_
