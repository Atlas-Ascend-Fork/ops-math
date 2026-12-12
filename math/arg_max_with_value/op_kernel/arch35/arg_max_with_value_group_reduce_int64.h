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
 * \file arg_max_with_value_group_reduce_int64.h
 * \brief arg_max_with_value_group_reduce_int64
 */

#ifndef ARG_MAX_WITH_VALUE_GROUP_REDUCE_INT64_H
#define ARG_MAX_WITH_VALUE_GROUP_REDUCE_INT64_H

#include "arg_max_with_value_base.h"
#include "op_kernel/platform_util.h"

namespace ArgMaxWithValue {
using namespace AscendC;

// R 超过 INT32_MAX 时 int32 下标放不下，走这个分支（由 tiling 选中，要求 indice 输出为 int64、A * nextA 不超过核数）。
// 仿照 ArgMaxWithValueGroupReduce 的 AR 分支：全核按 R 切分，每个核算出全部 A * nextA 行在自己 R 范围内的 (max, idx)
// 写到 workspace，SyncAll 后由 0 号核合并。
// 区别是绝对下标全程用 int64：VF 只输出块内相对下标（startR 传 0），再 Cast 成 int64 并加上 int64 的块起点，
// 之后 UpdateResult 的下标也按 int64 比较、挑选
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
class ArgMaxWithValueGroupReduceInt64 : public ArgMaxWithValueBase<T1, T2, T3, isMin> {
public:
    __aicore__ inline ArgMaxWithValueGroupReduceInt64(){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indice, GM_ADDR values, GM_ADDR workspace,
                                const ArgMaxWithValueTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    template <typename T4>
    __aicore__ inline void ProcessWith(LocalTensor<T4>& valuesUb, LocalTensor<int64_t>& idx64Ub);
    __aicore__ inline void CopyInX(uint64_t copyNum);
    template <typename T4>
    __aicore__ inline void ComputeBlock(uint64_t dimR, uint64_t valueOffset, uint64_t idx64Offset, uint64_t startR,
                                        LocalTensor<T4>& valuesUb, LocalTensor<int64_t>& idx64Ub);
    template <bool isAra, typename T4>
    __aicore__ inline void Compute(uint64_t dimR, uint64_t valueOffset, uint64_t idx64Offset, uint64_t startR,
                                   LocalTensor<T4>& valuesUb, LocalTensor<int64_t>& idx64Ub);
    __aicore__ inline void AddInt64Scalar(LocalTensor<int64_t>& dst, LocalTensor<int64_t>& src, int64_t scalarValue,
                                          uint64_t num);
    // 下标固定为 int64 的 UpdateResult：原函数的下标类型取自模板参数 T2，调用方无法指定，故单独新增；比较逻辑相同
    template <typename T4>
    __aicore__ inline void UpdateResultIdx64(__ubuf__ int64_t* srcIndice, __ubuf__ T4* srcValue,
                                             __ubuf__ int64_t* dstIndice, __ubuf__ T4* dstValue, uint64_t num);
    template <typename T4>
    __aicore__ inline void MergeResult(LocalTensor<int64_t>& idxBuf, uint64_t srcIdxOff, uint64_t dstIdxOff,
                                       LocalTensor<T4>& valBuf, uint64_t srcValOff, uint64_t dstValOff, uint64_t num);
    template <typename T4>
    __aicore__ inline void MergeBlockToResult(LocalTensor<T4>& valuesUb, LocalTensor<int64_t>& idx64Ub);
    // 0 号核把其余各核的局部结果合并到 0 号核的结果上，结果写入 dstValues / dstIdx（同 GROUP_REDUCE 的
    // ComputeResult）： 逐组合并行，累加结果一直放在寄存器里与其余各核比较，全部比较完才写回。 下标始终按 int64
    // 处理，所以下标寄存器两个一组；每轮处理的行数取一组 int64 寄存器的容量（64）。 float16 的值一个寄存器有 128
    // 个，只用前 64 个，比较结果需取出对应这 64 行的一段才能用于 int64 下标的挑选
    template <typename T4>
    __aicore__ inline void MergeAllCores(LocalTensor<T4>& dstValues, LocalTensor<int64_t>& dstIdx,
                                         LocalTensor<T4>& srcValues, LocalTensor<int64_t>& srcIdx);
    __aicore__ inline void CopyOutWorkSpace();
    __aicore__ inline void ProcessMultiCoreResult();
    __aicore__ inline void CopyOut();
    static constexpr bool IsBf16() { return IsSameType<T1, bfloat16_t>::value; }
    static constexpr uint64_t ValueBytes() { return IsBf16() ? sizeof(float) : sizeof(T1); }

    constexpr static uint32_t BUFFER_NUM = 2;
    constexpr static uint16_t ELEMENT_PER_BLOCK = 32 / sizeof(T1);
    constexpr static uint16_t INT64_PER_BLOCK = 32 / sizeof(int64_t);
    constexpr static uint64_t VEC_MARGIN_BYTES = 512; // 向量整寄存器读写时允许越过有效数据的余量

private:
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TBuf<QuePosition::VECCALC> xBuf32;    // 仅 bf16：输入转成 float
    TBuf<QuePosition::VECCALC> idxRelBuf; // VF 输出的块内相对下标，类型 T2
    // 每个核的局部结果，用法同 GROUP_REDUCE：[0, outAAlign_) 存累加结果，[outAAlign_, 2 * outAAlign_) 存本块结果
    // （下标队列按 outAAlign64_ 分区）；bf16 的值在其中按 float 存放
    TQue<QuePosition::VECOUT, 1> outQueueIndice_; // int64 绝对下标
    TQue<QuePosition::VECOUT, 1> outQueueValues_; // 结果值
    TQue<QuePosition::VECIN, 1> inQueueIndice_;   // 合并阶段：所有核的 int64 下标

    GlobalTensor<T1> xGm_;
    GlobalTensor<int64_t>
        indiceGm_; // 下标输出固定为 int64（入口按 int64_t 实例化，tiling 只在 indice 为 int64 时选中本分支）
    GlobalTensor<T1> valuesGm_;
    GlobalTensor<T1> valueWorkspace_;
    GlobalTensor<float> valueWorkspace32_;
    GlobalTensor<int64_t> indiceWorkspace_;

    uint32_t blockIdx_ = 0;
    uint64_t blockOffset_ = 0;
    uint64_t loopOffset_ = 0;
    uint64_t blkProcessNum_ = 0;
    uint64_t loopR_ = 0;
    uint64_t tailR_ = 0;
    uint64_t outASize_ = 1;
    uint64_t outAAlign_ = 1;
    uint64_t outAAlign64_ = 1;
    uint64_t indiceWsOffset_ = 0;
    // tiling params
    const ArgMaxWithValueTilingData* tiling_;
    // datacopy params
    DataCopyPadExtParams<T1> padParams_{false, 0, 0, 0};
    DataCopyExtParams copyInParams_{1, 0, 0, 0, 0};
};

template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::Init(
    GM_ADDR x, GM_ADDR indice, GM_ADDR values, GM_ADDR workspace, const ArgMaxWithValueTilingData* tilingData,
    TPipe* pipe)
{
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    indiceGm_.SetGlobalBuffer((__gm__ int64_t*)indice);
    valuesGm_.SetGlobalBuffer((__gm__ T1*)values);
    tiling_ = tilingData;
    valueWorkspace_.SetGlobalBuffer((__gm__ T1*)workspace, tiling_->workSpaceSize);
    valueWorkspace32_.SetGlobalBuffer((__gm__ float*)workspace, tiling_->workSpaceSize);
    indiceWorkspace_.SetGlobalBuffer((__gm__ int64_t*)workspace, tiling_->workSpaceSize);

    blkProcessNum_ = tiling_->blkFactor;
    blockOffset_ = blockIdx_ * tiling_->blkFactor;
    if (blockIdx_ < tiling_->blkTailFactor) {
        blkProcessNum_ += 1;
        blockOffset_ += blockIdx_;
    } else {
        blockOffset_ += tiling_->blkTailFactor;
    }

    outASize_ = tiling_->aSize * tiling_->nextASize;
    outAAlign_ = CeilDivision(outASize_, ELEMENT_PER_BLOCK) * ELEMENT_PER_BLOCK;
    outAAlign64_ = CeilDivision(outASize_, INT64_PER_BLOCK) * INT64_PER_BLOCK;
    uint64_t valueBytes = ValueBytes();
    // workspace 里先放所有核的值，再放所有核的 int64 下标
    indiceWsOffset_ = tiling_->realCoreNum * outAAlign_ * valueBytes / sizeof(int64_t);

    uint64_t raSize = CeilDivision(tiling_->cutRSize * tiling_->nextASize, ELEMENT_PER_BLOCK) * ELEMENT_PER_BLOCK;
    // 输入队列每个 buf：主循环放 aSize 行的一块 R；合并阶段放所有核的值，取两者较大
    uint64_t xElems = tiling_->aSize * raSize;
    uint64_t mergeElems = tiling_->realCoreNum * outAAlign_;
    xElems = xElems >= mergeElems ? xElems : mergeElems;
    pipe->InitBuffer(inQueueX_, BUFFER_NUM, xElems * sizeof(T1) + VEC_MARGIN_BYTES);
    if constexpr (IsBf16()) {
        pipe->InitBuffer(xBuf32, xElems * sizeof(float) + VEC_MARGIN_BYTES);
    }
    pipe->InitBuffer(outQueueValues_, 1, outAAlign_ * BUFFER_NUM * valueBytes + VEC_MARGIN_BYTES);
    pipe->InitBuffer(idxRelBuf, outAAlign_ * sizeof(T2) + VEC_MARGIN_BYTES);
    pipe->InitBuffer(outQueueIndice_, 1, outAAlign64_ * BUFFER_NUM * sizeof(int64_t) + VEC_MARGIN_BYTES);
    pipe->InitBuffer(inQueueIndice_, 1, tiling_->realCoreNum * outAAlign64_ * sizeof(int64_t) + VEC_MARGIN_BYTES);
}

template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::Process()
{
    if (blockIdx_ >= tiling_->realCoreNum) {
        return;
    }
    loopR_ = blkProcessNum_ / tiling_->cutRSize;
    tailR_ = blkProcessNum_ % tiling_->cutRSize;

    // 局部结果放在输出队列的缓冲里（同 GROUP_REDUCE）；bf16 的值按 float 存放
    if constexpr (IsBf16()) {
        LocalTensor<float> valuesUb = outQueueValues_.AllocTensor<float>();
        LocalTensor<int64_t> idx64Ub = outQueueIndice_.AllocTensor<int64_t>();
        ProcessWith<float>(valuesUb, idx64Ub);
    } else {
        LocalTensor<T1> valuesUb = outQueueValues_.AllocTensor<T1>();
        LocalTensor<int64_t> idx64Ub = outQueueIndice_.AllocTensor<int64_t>();
        ProcessWith<T1>(valuesUb, idx64Ub);
    }
    CopyOutWorkSpace();
    SyncAll();
    ProcessMultiCoreResult();
}

template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::ProcessWith(
    LocalTensor<T4>& valuesUb, LocalTensor<int64_t>& idx64Ub)
{
    // 第一块的结果直接作为累加结果
    if (loopR_ > 0) {
        CopyInX(tiling_->cutRSize);
        ComputeBlock(tiling_->cutRSize, 0, 0, blockOffset_, valuesUb, idx64Ub);
    }
    // 中间块：结果写到本块区，再合并到累加结果
    for (uint64_t index = 1; index < loopR_; index++) {
        loopOffset_ = index * tiling_->cutRSize;
        CopyInX(tiling_->cutRSize);
        ComputeBlock(tiling_->cutRSize, outAAlign_, outAAlign64_, blockOffset_ + loopOffset_, valuesUb, idx64Ub);
        MergeBlockToResult(valuesUb, idx64Ub);
    }
    // 尾块
    if (tailR_ > 0) {
        loopOffset_ = loopR_ * tiling_->cutRSize;
        CopyInX(tailR_);
        if (loopR_ > 0) {
            ComputeBlock(tailR_, outAAlign_, outAAlign64_, blockOffset_ + loopOffset_, valuesUb, idx64Ub);
            MergeBlockToResult(valuesUb, idx64Ub);
        } else {
            ComputeBlock(tailR_, 0, 0, blockOffset_, valuesUb, idx64Ub);
        }
    }
    outQueueIndice_.EnQue(idx64Ub);
    outQueueValues_.EnQue(valuesUb);
}

// 同 GROUP_REDUCE 的 CopyInX：一条指令搬入所有 A 行在当前 R 块上的数据。
// 每个块是某个 A 行的 cutRSize * nextASize 个连续元素，块与块之间跳过该行剩余的部分。
// 每个块在 UB 里从 32B 对齐的位置开始（不足 32B 的尾块由硬件补齐），和 VF / Cast 按对齐后的行跨度读取的约定一致
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::CopyInX(uint64_t copyNum)
{
    LocalTensor<T1> xUb = inQueueX_.AllocTensor<T1>();
    copyInParams_.blockCount = tiling_->aSize;
    copyInParams_.blockLen = copyNum * tiling_->nextASize * sizeof(T1);
    copyInParams_.srcStride = (tiling_->rSize - copyNum) * tiling_->nextASize * sizeof(T1);
    copyInParams_.dstStride = 0;
    DataCopyPad(xUb, xGm_[(blockOffset_ + loopOffset_) * tiling_->nextASize], copyInParams_, padParams_);
    inQueueX_.EnQue(xUb);
}

template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::ComputeBlock(
    uint64_t dimR, uint64_t valueOffset, uint64_t idx64Offset, uint64_t startR, LocalTensor<T4>& valuesUb,
    LocalTensor<int64_t>& idx64Ub)
{
    if (tiling_->nextASize > 1) {
        Compute<true, T4>(dimR, valueOffset, idx64Offset, startR, valuesUb, idx64Ub);
    } else {
        Compute<false, T4>(dimR, valueOffset, idx64Offset, startR, valuesUb, idx64Ub);
    }
}

// VF 的 startR 传 0：先把块内相对下标写到 idxRelBuf，再转成 int64 绝对下标写到 idx64Ub
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <bool isAra, typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::Compute(
    uint64_t dimR, uint64_t valueOffset, uint64_t idx64Offset, uint64_t startR, LocalTensor<T4>& valuesUb,
    LocalTensor<int64_t>& idx64Ub)
{
    LocalTensor<T1> srcUb = inQueueX_.DeQue<T1>();
    LocalTensor<T2> idxRelUb = idxRelBuf.Get<T2>();
    if constexpr (IsBf16()) {
        LocalTensor<float> xUb32 = xBuf32.Get<float>();
        // 和 GROUP_REDUCE 相同：一条 Cast 转换整个输入缓冲。float 缓冲里每行的间隔和输入队列相同（按 T1 的 32B 对齐），
        // VF 读每一行时按同样的步长取数
        uint64_t rowAlign = CeilDivision(dimR * tiling_->nextASize, ELEMENT_PER_BLOCK) * ELEMENT_PER_BLOCK;
        Cast(xUb32, srcUb, RoundMode::CAST_NONE, tiling_->aSize * rowAlign);
        inQueueX_.FreeTensor(srcUb);
        if constexpr (isAra) {
            this->template ArgMaxGatherV1<float, uint32_t, int32_t, true>(
                (__ubuf__ float*)valuesUb[valueOffset].GetPhyAddr(), (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                (__ubuf__ float*)xUb32.GetPhyAddr(), tiling_->aSize, dimR, tiling_->nextASize, 0);
        } else {
            this->template ArgMaxV1<float, uint32_t, true>((__ubuf__ float*)valuesUb[valueOffset].GetPhyAddr(),
                                                           (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                                                           (__ubuf__ float*)xUb32.GetPhyAddr(), outASize_, dimR, 0);
        }
    } else {
        if constexpr (isAra) {
            if constexpr (IsSameType<T1, half>::value) {
                this->template ArgMaxGatherV1<T1, uint16_t, int16_t, true>(
                    (__ubuf__ T1*)valuesUb[valueOffset].GetPhyAddr(), (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                    (__ubuf__ T1*)srcUb.GetPhyAddr(), tiling_->aSize, dimR, tiling_->nextASize, 0);
            } else if constexpr (IsSameType<T1, int64_t>::value) {
                this->template ArgMaxGatherV1Int64<T1, uint64_t, int64_t, true>(
                    (__ubuf__ T1*)valuesUb[valueOffset].GetPhyAddr(), (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                    (__ubuf__ T1*)srcUb.GetPhyAddr(), tiling_->aSize, dimR, tiling_->nextASize, 0);
            } else {
                this->template ArgMaxGatherV1<T1, uint32_t, int32_t, true>(
                    (__ubuf__ T1*)valuesUb[valueOffset].GetPhyAddr(), (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                    (__ubuf__ T1*)srcUb.GetPhyAddr(), tiling_->aSize, dimR, tiling_->nextASize, 0);
            }
        } else {
            if constexpr (IsSameType<T1, half>::value) {
                this->template ArgMaxV1<T1, uint16_t, true>((__ubuf__ T1*)valuesUb[valueOffset].GetPhyAddr(),
                                                            (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                                                            (__ubuf__ T1*)srcUb.GetPhyAddr(), outASize_, dimR, 0);
            } else if constexpr (IsSameType<T1, int64_t>::value) {
                this->template ArgMaxV1Int64<true>((__ubuf__ T1*)valuesUb[valueOffset].GetPhyAddr(),
                                                   (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                                                   (__ubuf__ T1*)srcUb.GetPhyAddr(), outASize_, dimR, 0);
            } else {
                this->template ArgMaxV1<T1, uint32_t, true>((__ubuf__ T1*)valuesUb[valueOffset].GetPhyAddr(),
                                                            (__ubuf__ T2*)idxRelUb.GetPhyAddr(),
                                                            (__ubuf__ T1*)srcUb.GetPhyAddr(), outASize_, dimR, 0);
            }
        }
        inQueueX_.FreeTensor(srcUb);
    }

    // 相对下标 -> int64 绝对下标。startR 用 int64 计算，不受 uint32 限制
    LocalTensor<int64_t> idx64Dst = idx64Ub[idx64Offset];
    if constexpr (IsSameType<T2, int64_t>::value) {
        AddInt64Scalar(idx64Dst, idxRelUb, static_cast<int64_t>(startR), outASize_);
    } else {
        Cast(idx64Dst, idxRelUb, RoundMode::CAST_NONE, outASize_);
        AddInt64Scalar(idx64Dst, idx64Dst, static_cast<int64_t>(startR), outASize_);
    }
}

// dst[i] = src[i] + scalarValue（int64）
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::AddInt64Scalar(
    LocalTensor<int64_t>& dst, LocalTensor<int64_t>& src, int64_t scalarValue, uint64_t num)
{
    // 每次处理一个带 RegTraitNumTwo 的寄存器能放下的 int64 元素
    uint32_t chunk = Ops::Base::GetVRegSize() / sizeof(int64_t) * VALUE_TWO;
    uint16_t repeatTimes = CeilDivision(num, chunk);
    __VEC_SCOPE__
    {
        AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> vregSrc, vregScalar;
        AscendC::Reg::MaskReg preg;
        for (uint16_t i = 0; i < repeatTimes; i++) {
            uint32_t sreg = static_cast<uint32_t>(num) - i * chunk;
            preg = AscendC::Reg::UpdateMask<uint32_t>(sreg);
            AscendC::Reg::Duplicate(vregScalar, scalarValue, preg);
            MicroAPI::LoadAlign(vregSrc, (__ubuf__ int64_t*)src.GetPhyAddr() + i * chunk);
            AscendC::Reg::Add(vregSrc, vregSrc, vregScalar, preg);
            MicroAPI::StoreAlign((__ubuf__ int64_t*)dst.GetPhyAddr() + i * chunk, vregSrc, preg);
        }
    }
}

template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::UpdateResultIdx64(
    __ubuf__ int64_t* srcIndice, __ubuf__ T4* srcValue, __ubuf__ int64_t* dstIndice, __ubuf__ T4* dstValue,
    uint64_t num)
{
    // 每次处理的元素数和一个 int64（RegTraitNumTwo）寄存器的容量一致，值的向量按同样的元素数取
    uint32_t chunk = Ops::Base::GetVRegSize() / sizeof(int64_t) * VALUE_TWO;
    uint16_t repeatTimes = CeilDivision(num, chunk);
    if constexpr (IsSameType<T4, int64_t>::value) {
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> vregValue0, vregValue1, vregIdx0, vregIdx1;
            AscendC::Reg::MaskReg preg, cmpMask;
            for (uint16_t i = 0; i < repeatTimes; i++) {
                uint32_t sreg = static_cast<uint32_t>(num) - i * chunk;
                preg = AscendC::Reg::UpdateMask<uint32_t>(sreg);
                MicroAPI::LoadAlign(vregValue0, dstValue + i * chunk);
                MicroAPI::LoadAlign(vregValue1, srcValue + i * chunk);
                if constexpr (isMin) {
                    AscendC::Reg::Compare<int64_t, CMPMODE::LE>(cmpMask, vregValue0, vregValue1, preg);
                } else {
                    AscendC::Reg::Compare<int64_t, CMPMODE::GE>(cmpMask, vregValue0, vregValue1, preg);
                }
                AscendC::Reg::Select(vregValue0, vregValue0, vregValue1, cmpMask);
                MicroAPI::StoreAlign(dstValue + i * chunk, vregValue0, preg);
                MicroAPI::LoadAlign(vregIdx0, dstIndice + i * chunk);
                MicroAPI::LoadAlign(vregIdx1, srcIndice + i * chunk);
                AscendC::Reg::Select(vregIdx0, vregIdx0, vregIdx1, cmpMask);
                MicroAPI::StoreAlign(dstIndice + i * chunk, vregIdx0, preg);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<T4> vregValue0, vregValue1;
            AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> vregIdx0, vregIdx1;
            AscendC::Reg::MaskReg preg, pregIdx, cmpMask, nanMask;
            for (uint16_t i = 0; i < repeatTimes; i++) {
                uint32_t sreg = static_cast<uint32_t>(num) - i * chunk;
                uint32_t sregIdx = sreg; // UpdateMask 会修改传入的计数，两个掩码各用一个变量
                preg = AscendC::Reg::UpdateMask<T4>(sreg);
                pregIdx = AscendC::Reg::UpdateMask<uint32_t>(sregIdx);
                MicroAPI::LoadAlign(vregValue0, dstValue + i * chunk);
                MicroAPI::LoadAlign(vregValue1, srcValue + i * chunk);
                if constexpr (isMin) {
                    AscendC::Reg::Compare<T4, CMPMODE::LE>(cmpMask, vregValue0, vregValue1, preg);
                } else {
                    AscendC::Reg::Compare<T4, CMPMODE::GE>(cmpMask, vregValue0, vregValue1, preg);
                }
                // NAN：dst 为 NaN 时保留 dst，与 UpdateResult 一致
                AscendC::Reg::Compare<T4, CMPMODE::NE>(nanMask, vregValue0, vregValue0, preg);
                AscendC::Reg::Or(cmpMask, cmpMask, nanMask, preg);
                AscendC::Reg::Select(vregValue0, vregValue0, vregValue1, cmpMask);
                MicroAPI::StoreAlign(dstValue + i * chunk, vregValue0, preg);
                MicroAPI::LoadAlign(vregIdx0, dstIndice + i * chunk);
                MicroAPI::LoadAlign(vregIdx1, srcIndice + i * chunk);
                if constexpr (IsSameType<T4, half>::value) {
                    // float16 每轮载入 128 个值，只使用前 64 个；比较结果需取出对应这 64 行的一段才能用于 int64
                    // 下标的挑选
                    AscendC::Reg::MaskReg cmpMaskIdx;
                    AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::LOWEST>(cmpMaskIdx, cmpMask);
                    AscendC::Reg::Select(vregIdx0, vregIdx0, vregIdx1, cmpMaskIdx);
                } else {
                    AscendC::Reg::Select(vregIdx0, vregIdx0, vregIdx1, cmpMask);
                }
                MicroAPI::StoreAlign(dstIndice + i * chunk, vregIdx0, pregIdx);
            }
        }
    }
}

// 把 src（本块或其他核的结果）合并到 dst（累加结果）：比较值的大小，挑选对应的值和 int64 下标
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::MergeResult(
    LocalTensor<int64_t>& idxBuf, uint64_t srcIdxOff, uint64_t dstIdxOff, LocalTensor<T4>& valBuf, uint64_t srcValOff,
    uint64_t dstValOff, uint64_t num)
{
    __ubuf__ int64_t* srcIdx = (__ubuf__ int64_t*)idxBuf[srcIdxOff].GetPhyAddr();
    __ubuf__ int64_t* dstIdx = (__ubuf__ int64_t*)idxBuf[dstIdxOff].GetPhyAddr();
    UpdateResultIdx64<T4>(srcIdx, (__ubuf__ T4*)valBuf[srcValOff].GetPhyAddr(), dstIdx,
                          (__ubuf__ T4*)valBuf[dstValOff].GetPhyAddr(), num);
}

// 本块结果区（上半）合并到累加结果区（下半）
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::MergeBlockToResult(
    LocalTensor<T4>& valuesUb, LocalTensor<int64_t>& idx64Ub)
{
    MergeResult(idx64Ub, outAAlign64_, 0, valuesUb, outAAlign_, 0, outASize_);
}

template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
template <typename T4>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::MergeAllCores(
    LocalTensor<T4>& dstValues, LocalTensor<int64_t>& dstIdx, LocalTensor<T4>& srcValues, LocalTensor<int64_t>& srcIdx)
{
    // 各核的值和下标在读回的缓冲（src）里分别按 outAAlign_、outAAlign64_ 为步长依次排列；合并结果写到 dst
    auto valuePtr = (__ubuf__ T4*)dstValues.GetPhyAddr();
    auto idxPtr = (__ubuf__ int64_t*)dstIdx.GetPhyAddr();
    auto srcValuePtr = (__ubuf__ T4*)srcValues.GetPhyAddr();
    auto srcIdxPtr = (__ubuf__ int64_t*)srcIdx.GetPhyAddr();
    uint32_t chunk = Ops::Base::GetVRegSize() / sizeof(int64_t) * VALUE_TWO;
    uint16_t repeatTimes = CeilDivision(outASize_, chunk);
    uint16_t loopR = tiling_->realCoreNum > 1 ? static_cast<uint16_t>(tiling_->realCoreNum - 1) : 0;
    if constexpr (IsSameType<T4, int64_t>::value) {
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> vregValue0, vregValue1;
            AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> vregIdx0, vregIdx1;
            AscendC::Reg::MaskReg preg, cmpMask;
            for (uint16_t i = 0; i < repeatTimes; i++) {
                uint32_t sreg = static_cast<uint32_t>(outASize_) - i * chunk;
                preg = AscendC::Reg::UpdateMask<uint32_t>(sreg);
                MicroAPI::LoadAlign(vregValue0, srcValuePtr + i * chunk);
                MicroAPI::LoadAlign(vregIdx0, srcIdxPtr + i * chunk);
                for (uint16_t core = 0; core < loopR; core++) {
                    MicroAPI::LoadAlign(vregValue1, srcValuePtr + (core + 1) * outAAlign_ + i * chunk);
                    MicroAPI::LoadAlign(vregIdx1, srcIdxPtr + (core + 1) * outAAlign64_ + i * chunk);
                    if constexpr (isMin) {
                        AscendC::Reg::Compare<int64_t, CMPMODE::LE>(cmpMask, vregValue0, vregValue1, preg);
                    } else {
                        AscendC::Reg::Compare<int64_t, CMPMODE::GE>(cmpMask, vregValue0, vregValue1, preg);
                    }
                    AscendC::Reg::Select(vregValue0, vregValue0, vregValue1, cmpMask);
                    AscendC::Reg::Select(vregIdx0, vregIdx0, vregIdx1, cmpMask);
                }
                MicroAPI::StoreAlign(valuePtr + i * chunk, vregValue0, preg);
                MicroAPI::StoreAlign(idxPtr + i * chunk, vregIdx0, preg);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            AscendC::Reg::RegTensor<T4> vregValue0, vregValue1;
            AscendC::Reg::RegTensor<int64_t, AscendC::Reg::RegTraitNumTwo> vregIdx0, vregIdx1;
            AscendC::Reg::MaskReg preg, pregIdx, cmpMask, nanMask;
            for (uint16_t i = 0; i < repeatTimes; i++) {
                uint32_t sreg = static_cast<uint32_t>(outASize_) - i * chunk;
                uint32_t sregIdx = sreg; // UpdateMask 会修改传入的计数，两个掩码各用一个变量
                preg = AscendC::Reg::UpdateMask<T4>(sreg);
                pregIdx = AscendC::Reg::UpdateMask<uint32_t>(sregIdx);
                MicroAPI::LoadAlign(vregValue0, srcValuePtr + i * chunk);
                MicroAPI::LoadAlign(vregIdx0, srcIdxPtr + i * chunk);
                for (uint16_t core = 0; core < loopR; core++) {
                    MicroAPI::LoadAlign(vregValue1, srcValuePtr + (core + 1) * outAAlign_ + i * chunk);
                    MicroAPI::LoadAlign(vregIdx1, srcIdxPtr + (core + 1) * outAAlign64_ + i * chunk);
                    if constexpr (isMin) {
                        AscendC::Reg::Compare<T4, CMPMODE::LE>(cmpMask, vregValue0, vregValue1, preg);
                    } else {
                        AscendC::Reg::Compare<T4, CMPMODE::GE>(cmpMask, vregValue0, vregValue1, preg);
                    }
                    // NAN：dst 为 NaN 时保留 dst，与 UpdateResult 一致
                    AscendC::Reg::Compare<T4, CMPMODE::NE>(nanMask, vregValue0, vregValue0, preg);
                    AscendC::Reg::Or(cmpMask, cmpMask, nanMask, preg);
                    AscendC::Reg::Select(vregValue0, vregValue0, vregValue1, cmpMask);
                    if constexpr (IsSameType<T4, half>::value) {
                        AscendC::Reg::MaskReg cmpMaskIdx;
                        AscendC::Reg::UnPack<AscendC::Reg::HighLowPart::LOWEST>(cmpMaskIdx, cmpMask);
                        AscendC::Reg::Select(vregIdx0, vregIdx0, vregIdx1, cmpMaskIdx);
                    } else {
                        AscendC::Reg::Select(vregIdx0, vregIdx0, vregIdx1, cmpMask);
                    }
                }
                MicroAPI::StoreAlign(valuePtr + i * chunk, vregValue0, preg);
                MicroAPI::StoreAlign(idxPtr + i * chunk, vregIdx0, pregIdx);
            }
        }
    }
}

// 每个核的局部结果写到 workspace（同 GROUP_REDUCE 的 CopyOutWorkSpace）。
// DeQue 会等到 V 写完（V -> MTE3 的同步由队列完成），搬完归还
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::CopyOutWorkSpace()
{
    DataCopyExtParams copyParams{1, 0, 0, 0, 0};
    copyParams.blockCount = 1;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    if constexpr (IsBf16()) {
        LocalTensor<float> outValues = outQueueValues_.DeQue<float>();
        copyParams.blockLen = outASize_ * sizeof(float);
        DataCopyPad(valueWorkspace32_[blockIdx_ * outAAlign_], outValues, copyParams);
        outQueueValues_.FreeTensor(outValues);
    } else {
        LocalTensor<T1> outValues = outQueueValues_.DeQue<T1>();
        copyParams.blockLen = outASize_ * sizeof(T1);
        DataCopyPad(valueWorkspace_[blockIdx_ * outAAlign_], outValues, copyParams);
        outQueueValues_.FreeTensor(outValues);
    }
    LocalTensor<int64_t> outIndice = outQueueIndice_.DeQue<int64_t>();
    copyParams.blockLen = outASize_ * sizeof(int64_t);
    DataCopyPad(indiceWorkspace_[indiceWsOffset_ + blockIdx_ * outAAlign64_], outIndice, copyParams);
    outQueueIndice_.FreeTensor(outIndice);
}

// 0 号核：读回所有核的局部结果，合并后搬出到 GM（同 GROUP_REDUCE 的 ProcessMultiCoreResult）
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::ProcessMultiCoreResult()
{
    if (blockIdx_ != 0) {
        return;
    }
    // 所有核的值读进输入队列（bf16 读进 xBuf32，按 float 存），int64 下标读进 inQueueIndice_
    DataCopyExtParams copyInParams{1, 0, 0, 0, 0};
    copyInParams.blockCount = 1;
    copyInParams.srcStride = 0;
    copyInParams.dstStride = 0;
    LocalTensor<T1> allValues;
    if constexpr (IsBf16()) {
        DataCopyPadExtParams<float> padParams32{false, 0, 0, 0};
        copyInParams.blockLen = tiling_->realCoreNum * outAAlign_ * sizeof(float);
        DataCopyPad(xBuf32.Get<float>(), valueWorkspace32_, copyInParams, padParams32);
        // xBuf32 不经过队列，手动等 MTE2 搬完（同 GROUP_REDUCE）
        event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    } else {
        allValues = inQueueX_.AllocTensor<T1>();
        copyInParams.blockLen = tiling_->realCoreNum * outAAlign_ * sizeof(T1);
        DataCopyPad(allValues, valueWorkspace_, copyInParams, padParams_);
        inQueueX_.EnQue(allValues);
        allValues = inQueueX_.DeQue<T1>();
    }
    LocalTensor<int64_t> allIdx = inQueueIndice_.AllocTensor<int64_t>();
    DataCopyPadExtParams<int64_t> padParams64{false, 0, 0, 0};
    copyInParams.blockLen = tiling_->realCoreNum * outAAlign64_ * sizeof(int64_t);
    DataCopyPad(allIdx, indiceWorkspace_[indiceWsOffset_], copyInParams, padParams64);
    inQueueIndice_.EnQue(allIdx);
    allIdx = inQueueIndice_.DeQue<int64_t>();

    // 合并结果写进输出队列的缓冲，再由 CopyOut 搬出
    if constexpr (IsBf16()) {
        LocalTensor<float> dstValues = outQueueValues_.AllocTensor<float>();
        LocalTensor<int64_t> dstIdx = outQueueIndice_.AllocTensor<int64_t>();
        LocalTensor<float> srcValues = xBuf32.Get<float>();
        MergeAllCores<float>(dstValues, dstIdx, srcValues, allIdx);
        outQueueIndice_.EnQue(dstIdx);
        outQueueValues_.EnQue(dstValues);
    } else {
        LocalTensor<T1> dstValues = outQueueValues_.AllocTensor<T1>();
        LocalTensor<int64_t> dstIdx = outQueueIndice_.AllocTensor<int64_t>();
        MergeAllCores<T1>(dstValues, dstIdx, allValues, allIdx);
        outQueueIndice_.EnQue(dstIdx);
        outQueueValues_.EnQue(dstValues);
    }
    inQueueIndice_.FreeTensor(allIdx);
    if constexpr (!IsBf16()) {
        inQueueX_.FreeTensor(allValues);
    }
    CopyOut();
}

// 合并结果从输出队列取出并搬到 GM（同 GROUP_REDUCE 的 CopyOut）
template <typename T1, typename T2, typename T3, bool withValue, bool isMin>
__aicore__ inline void ArgMaxWithValueGroupReduceInt64<T1, T2, T3, withValue, isMin>::CopyOut()
{
    DataCopyExtParams copyParams{1, 0, 0, 0, 0};
    copyParams.blockCount = 1;
    copyParams.srcStride = 0;
    copyParams.dstStride = 0;
    LocalTensor<T1> outValues = outQueueValues_.DeQue<T1>();
    if constexpr (withValue) {
        if constexpr (IsBf16()) {
            // CastToBF16 内部带 V -> MTE3 同步
            LocalTensor<float> outValuesFloat = outValues.template ReinterpretCast<float>();
            this->CastToBF16(outValues, outValuesFloat, outASize_);
        }
        this->CopyOutValues(valuesGm_, outValues, 0, outASize_);
    }
    outQueueValues_.FreeTensor(outValues);

    LocalTensor<int64_t> outIndice = outQueueIndice_.DeQue<int64_t>();
    copyParams.blockLen = outASize_ * sizeof(int64_t);
    DataCopyPad(indiceGm_[0], outIndice, copyParams);
    outQueueIndice_.FreeTensor(outIndice);
}
} // namespace ArgMaxWithValue

#endif // ARG_MAX_WITH_VALUE_GROUP_REDUCE_INT64_H
