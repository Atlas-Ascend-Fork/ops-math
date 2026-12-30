/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef STATELESS_BERNOULLI_SIMD_IMPL_H
#define STATELESS_BERNOULLI_SIMD_IMPL_H

#include "../../random_common/arch35/random_kernel_simd_base.h"
#include "stateless_bernoulli_tiling_data_arch35.h"

// StatelessBernoulli SIMD 实现：继承 RandomSimdImpl（基类承担 y GM 绑定、基础 buffer 分配、
// 分片循环、philox 生成流水 PhiloxProduce 与 Compute 队列骨架），按 tilingKey 场景以
// MODE 标签实例化三个模板形态（与 tiling 侧 CalcTilingKey 一一对应）：
//   BernoulliScalarMode      (key 100)：vec 非连续交织映射，u < p 严格小于，
//                             totalThreads 保持 config 默认 159744（随机序列对齐基准）
//   BernoulliTensorDenseMode (key 101)：vec=4 连续映射，u <= p，prob 与输出同 shape 直接索引
//   BernoulliTensorBcastMode (key 102)：vec=4 连续映射，u <= p，prob 按广播段表寻址，
//                             CopyIn 行走物化为与输出分片对齐的连续 prob 数组
// 张量语义 totalThreads 由 BuildOpConfig 传入 counter 字宽上限 2^32-1（vthread 永不回绕，
// ctr0（call 分量）恒 0）。
//
// 输出 0/1 值的 12 dtype 写出矩阵（BernoulliStore，值域 {0,1} 位级安全）：
//   float               ：StoreAlign 直存
//   half/bfloat16       ：Cast<T,float> + DIST_PACK_B32
//   int32/uint32        ：Cast<int32_t,float,RINT> 直存
//   int16/uint16        ：Cast<int16_t,float> 单跳 + DIST_PACK_B32（b32 槽低半压缩）
//   int8/uint8          ：Cast<int32_t,float> → Cast<uint8_t,int32_t> + DIST_PACK4_B32（低 8bit 压缩）
//   int64/uint64        ：Cast<int32_t,float> + Interleave + NORM 按计数掩码分两段存储
//                        （高 32 位补零；写量 = 槽内有效元素数，与槽宽/分 UB 粒度无关）
//
// 子类重载点：
//   Init                               ：RandomBase::Init + seed/offset GM 读 +
//                                        prob GM 绑定（标量读 prob[0]；张量分配 probQue；
//                                        广播缓存段表）
//   CopyInVecContinuous                ：张量语义 prob 搬运（dense 连续 / bcast 行走物化）
//   PhiloxConsumeVecCont<VEC>          ：张量语义消费（ctr→uniform→prob 比较 LE→0/1 写出）
//   PhiloxConsumeVecDisCont            ：标量语义消费（ctr→uniform→标量比较 LT→0/1 写出）
//   CopyOut*                           ：复用基类默认（写 y）
//
// 行主序叙事（vec 非连续的 UB/计数器布局）：横向连续内存为行（一行 = 一个 philox 分量段的
// 输出，代码 col 维度）；竖向为列（代码 row 维度），同列相邻元素在 GM 中相距 totalThreads。

namespace StatelessBernoulli {
using namespace AscendC;
using namespace RandomSimdBase;

static constexpr Reg::CastTrait castTraitB16ToB32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                     Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

// b64 单寄存器元素数（256B/8B），int64 分段存储的掩码拆分粒度
static constexpr uint32_t B64_STORE_LANES = 32;

// 语义模式标签（与 tilingKey 一一对应）
struct BernoulliScalarMode {};      // 100：交织映射 + 严格小于
struct BernoulliTensorDenseMode {}; // 101：连续映射 + 小于等于，直接索引
struct BernoulliTensorBcastMode {}; // 102：连续映射 + 小于等于，广播段表寻址

// 0/1 值写出（12 dtype，值域 {0,1} 下所有窄化路径位级安全）。
// 接收比较结果掩码，内部按 T 的表示域创建 0/1 常量并 Select 后存储——0/1 经广播
// 填满槽内全部子 lane，槽级 0/1 一致，PACK 存储取任意 lane 均位级正确。
// 窄化链规则：经 b16 中间的链式窄化必断（b32→b16 cast 结果只填偶数 lane，第二跳按全 lane
// 读一半为垃圾）；仅等宽中转安全。
template <typename T>
__simd_callee__ inline void BernoulliStore(Reg::RegTensor<T>& zero01Reg, Reg::RegTensor<T>& one01Reg,
                                           __ubuf__ T* outputPtr, Reg::MaskReg& cmpMask, Reg::MaskReg& pg,
                                           uint32_t count)
{
    if constexpr (IsSameType<T, int64_t>::value || IsSameType<T, uint64_t>::value) {
        // i64 特例：i32 域选择后与零交织为 [v,0] 两路 b64 布局，按计数掩码直接分两段
        // 存储——写量 = 槽内有效元素数，与槽宽/分 UB 粒度无关（传入的 To 型 0/1 不参与：
        // b64 寄存器为双 u32 trait 布局，不可重解释为 i32 域使用）
        Reg::RegTensor<int32_t> zeroI32Reg;
        Reg::RegTensor<int32_t> oneI32Reg;
        Reg::Duplicate(zeroI32Reg, 0);
        Reg::Duplicate(oneI32Reg, 1);
        Reg::RegTensor<int32_t> valI32Reg;
        Reg::Select<int32_t>(valI32Reg, oneI32Reg, zeroI32Reg, cmpMask);
        Reg::RegTensor<int32_t> inter1;
        Reg::RegTensor<int32_t> inter2;
        Reg::Interleave<int32_t>(inter1, inter2, valI32Reg, zeroI32Reg);
        uint32_t countFirst = (count > B64_STORE_LANES) ? B64_STORE_LANES : count;
        uint32_t countSecond = (count > B64_STORE_LANES) ? (count - B64_STORE_LANES) : 0;
        // StoreAlign 的 mask 入参为左值引用，掩码需先落具名寄存器
        Reg::MaskReg maskFirst = Reg::UpdateMask<int64_t>(countFirst);
        Reg::MaskReg maskSecond = Reg::UpdateMask<int64_t>(countSecond);
        Reg::StoreAlign<int64_t>(reinterpret_cast<__ubuf__ int64_t*>(outputPtr), (Reg::RegTensor<int64_t>&)inter1,
                                 maskFirst);
        Reg::StoreAlign<int64_t>(reinterpret_cast<__ubuf__ int64_t*>(outputPtr) + B64_STORE_LANES,
                                 (Reg::RegTensor<int64_t>&)inter2, maskSecond);
    } else {
        // T 域直选：0/1 广播填满 b32 槽内全部子 lane，槽级 0/1 一致，
        // PACK 存储取任意 lane 均位级正确
        Reg::RegTensor<T> val01Reg;
        Reg::Select<T>(val01Reg, one01Reg, zero01Reg, cmpMask);
        if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value) {
            // PACK4_B32 低 8bit 压缩存储；int8 位级复用
            Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_PACK4_B32>(reinterpret_cast<__ubuf__ uint8_t*>(outputPtr),
                                                                     (Reg::RegTensor<uint8_t>&)val01Reg, pg);
        } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value ||
                             IsSameType<T, int16_t>::value || IsSameType<T, uint16_t>::value) {
            // PACK_B32 压缩存储
            Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputPtr, val01Reg, pg);
        } else {
            // float / i32 / u32
            Reg::StoreAlign<T>(outputPtr, val01Reg, pg);
        }
    }
}

// 张量语义单 slot 消费（常量寄存器组由 VF 顶部一次构建、经引用传入）：ctr → uniform →
// prob 逐 lane 加载比较（u <= p，小于等于）→ BernoulliStore 按 To 域选 0/1 写出。
template <typename Tp, typename To>
__simd_callee__ inline void BernoulliTensorSlot(Reg::RegTensor<uint32_t>& mask16Reg, Reg::RegTensor<float>& cHiReg,
                                                Reg::RegTensor<float>& cInvReg, Reg::RegTensor<float>& cInvHalfReg,
                                                Reg::RegTensor<To>& zero01Reg, Reg::RegTensor<To>& one01Reg,
                                                __ubuf__ uint32_t* ctrPtr, __ubuf__ Tp* probSlotPtr,
                                                __ubuf__ To* outputSlotPtr, Reg::MaskReg& pg, uint32_t count)
{
    Reg::RegTensor<uint32_t> ctr;
    Reg::RegTensor<float> rand;
    rand = cInvHalfReg;
    Reg::LoadAlign<uint32_t>(ctr, ctrPtr);
    PhiloxCtrConvertUniform(ctr, mask16Reg, cHiReg, cInvReg, pg, rand);

    // prob 逐 lane 加载（fp32 直载；f16/bf16 经 UNPACK_B16 + Cast）
    Reg::RegTensor<float> prob;
    if constexpr (IsSameType<Tp, float>::value) {
        Reg::LoadAlign<float>(prob, probSlotPtr);
    } else {
        Reg::RegTensor<Tp> probB16Reg;
        Reg::LoadAlign<Tp, Reg::LoadDist::DIST_UNPACK_B16>(probB16Reg, probSlotPtr);
        Reg::Cast<float, Tp, castTraitB16ToB32>(prob, probB16Reg, pg);
    }

    Reg::MaskReg leMask;
    MicroAPI::Compare<float, CMPMODE::LE>(leMask, rand, prob, pg);

    BernoulliStore<To>(zero01Reg, one01Reg, outputSlotPtr, leMask, pg, count);
}

// 标量语义单行消费（常量寄存器组由 VF 顶部一次构建、经引用传入）：ctr → uniform →
// 标量比较（u < p 严格小于）→ BernoulliStore 按 To 域选 0/1 写出
template <typename To>
__simd_callee__ inline void BernoulliScalarSlot(Reg::RegTensor<uint32_t>& mask16Reg, Reg::RegTensor<float>& cHiReg,
                                                Reg::RegTensor<float>& cInvReg, Reg::RegTensor<float>& cInvHalfReg,
                                                Reg::RegTensor<To>& zero01Reg, Reg::RegTensor<To>& one01Reg,
                                                __ubuf__ uint32_t* ctrPtr, __ubuf__ To* outputSlotPtr, Reg::MaskReg& pg,
                                                uint32_t count, float prob)
{
    Reg::RegTensor<uint32_t> ctr;
    Reg::RegTensor<float> rand;
    rand = cInvHalfReg;
    Reg::LoadAlign<uint32_t>(ctr, ctrPtr);
    PhiloxCtrConvertUniform(ctr, mask16Reg, cHiReg, cInvReg, pg, rand);

    Reg::MaskReg ltMask;
    Reg::CompareScalar<float, CMPMODE::LT>(ltMask, rand, prob, pg);

    BernoulliStore<To>(zero01Reg, one01Reg, outputSlotPtr, ltMask, pg, count);
}

// bernoulli consume VF 体（vec 连续，张量语义）：逐 batch/slot BernoulliTensorSlot；
// 尾 batch 按剩余量逐 slot 掩码（VEC==2 仅前 2 个 slot）。
template <int32_t VEC, typename Tp, typename To>
__simd_vf__ inline void BernoulliConsumeVecContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ To* outputPtr,
                                                  __ubuf__ Tp* probPtr, uint32_t fullBatches, uint32_t batchStride,
                                                  uint32_t ctrStride, uint32_t elemPerBatch, uint32_t currElements)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> mask16Reg;
    Reg::Duplicate(mask16Reg, MASK_16BIT_LOW);

    Reg::RegTensor<float> cHiReg;
    Reg::RegTensor<float> cInvReg;
    Reg::RegTensor<float> cInvHalfReg;
    Reg::Duplicate(cHiReg, HIFLOAT_MULS);
    Reg::Duplicate(cInvReg, RAND_2POW32_INV);
    Reg::Duplicate(cInvHalfReg, RAND_2POW32_INV_HALF);

    Reg::RegTensor<To> zero01Reg;
    Reg::RegTensor<To> one01Reg;
    Reg::Duplicate(zero01Reg, 0);
    Reg::Duplicate(one01Reg, 1);

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + batch * batchStride;
        __ubuf__ Tp* batchProbPtr = probPtr + batch * elemPerBatch;
        __ubuf__ To* batchOutputPtr = outputPtr + batch * elemPerBatch;

        BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg, bufPtr, batchProbPtr,
                                    batchOutputPtr, pg, ctrStride);
        BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg, bufPtr + ctrStride,
                                    batchProbPtr + ctrStride, batchOutputPtr + ctrStride, pg, ctrStride);

        if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
            BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                        bufPtr + NUM_2 * ctrStride, batchProbPtr + NUM_2 * ctrStride,
                                        batchOutputPtr + NUM_2 * ctrStride, pg, ctrStride);
            BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                        bufPtr + NUM_3 * ctrStride, batchProbPtr + NUM_3 * ctrStride,
                                        batchOutputPtr + NUM_3 * ctrStride, pg, ctrStride);
        }
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ Tp* batchProbPtr = probPtr + fullBatches * elemPerBatch;
        __ubuf__ To* batchOutputPtr = outputPtr + fullBatches * elemPerBatch;

        uint32_t remaining = currElements - fullBatches * elemPerBatch;
        uint32_t currCount0 = (remaining < ctrStride) ? remaining : ctrStride;
        remaining -= currCount0;
        uint32_t currCount1 = (remaining < ctrStride) ? remaining : ctrStride;
        remaining -= currCount1;

        uint32_t maskCount = currCount0; // UpdateMask 引用传参会清零入参，先拷贝再构建掩码
        pg = Reg::UpdateMask<uint32_t>(maskCount);
        BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg, bufPtr, batchProbPtr,
                                    batchOutputPtr, pg, currCount0);
        maskCount = currCount1;
        pg = Reg::UpdateMask<uint32_t>(maskCount);
        BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg, bufPtr + ctrStride,
                                    batchProbPtr + ctrStride, batchOutputPtr + ctrStride, pg, currCount1);

        if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
            uint32_t currCount2 = (remaining < ctrStride) ? remaining : ctrStride;
            remaining -= currCount2;
            uint32_t currCount3 = (remaining < ctrStride) ? remaining : ctrStride;

            maskCount = currCount2;
            pg = Reg::UpdateMask<uint32_t>(maskCount);
            BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                        bufPtr + NUM_2 * ctrStride, batchProbPtr + NUM_2 * ctrStride,
                                        batchOutputPtr + NUM_2 * ctrStride, pg, currCount2);
            maskCount = currCount3;
            pg = Reg::UpdateMask<uint32_t>(maskCount);
            BernoulliTensorSlot<Tp, To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                        bufPtr + NUM_3 * ctrStride, batchProbPtr + NUM_3 * ctrStride,
                                        batchOutputPtr + NUM_3 * ctrStride, pg, currCount3);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// bernoulli consume VF 体（vec 非连续，标量语义）：主循环 col 块外层 + 块内 batch 顺序流
// （换序——原 batch×cols 内层跨步 currRows 访存散布，换序后块内顺序流 + 长内层软件流水）；
// 尾 batch 按尾行数共掩码，尾行（lastCol）独立段按 batchLens 掩码。
template <typename To>
__simd_vf__ inline void BernoulliConsumeVecDisContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ To* outputPtr,
                                                     uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                     uint32_t currRows, uint32_t cols, uint32_t lastColRows, float prob)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> mask16Reg;
    Reg::Duplicate(mask16Reg, MASK_16BIT_LOW);

    Reg::RegTensor<float> cHiReg;
    Reg::RegTensor<float> cInvReg;
    Reg::RegTensor<float> cInvHalfReg;
    Reg::Duplicate(cHiReg, HIFLOAT_MULS);
    Reg::Duplicate(cInvReg, RAND_2POW32_INV);
    Reg::Duplicate(cInvHalfReg, RAND_2POW32_INV_HALF);

    Reg::RegTensor<To> zero01Reg;
    Reg::RegTensor<To> one01Reg;
    Reg::Duplicate(zero01Reg, 0);
    Reg::Duplicate(one01Reg, 1);

    // 换序：col 块外层 + 块内 batch 512B 顺序流（原 batch×cols 内层跨步 currRows 访存散布；
    // 换序后块内顺序流 + 长内层循环建立深软件流水）
    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ uint32_t* colCtrPtr = ctrBufPtr + colIdx * ctrStride;
        __ubuf__ To* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            BernoulliScalarSlot<To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                    colCtrPtr + batch * batchStride, colOutputPtr + batch * batchStride, pg,
                                    batchStride, prob);
        }
    }
    { // lastCol 行独立段：仅在 lastColRows 覆盖的 batch 区间处理，逐批掩码
        __ubuf__ uint32_t* lastColCtrPtr = ctrBufPtr + cols * ctrStride;
        __ubuf__ To* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            uint32_t lastColMaskCount = batchLens; // UpdateMask 引用传参会清零入参，先拷贝
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(lastColMaskCount);
            BernoulliScalarSlot<To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                    lastColCtrPtr + batch * batchStride, lastColOutputPtr + batch * batchStride, mask,
                                    batchLens, prob);
        }
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ To* batchOutputPtr = outputPtr + fullBatches * batchStride;

        uint32_t tailRows = currRows - fullBatches * batchStride;
        uint32_t tailMaskCount = tailRows; // UpdateMask 引用传参会清零入参，先拷贝
        pg = Reg::UpdateMask<uint32_t>(tailMaskCount);

        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            BernoulliScalarSlot<To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                    bufPtr + colIdx * ctrStride, batchOutputPtr + colIdx * ctrStride, pg, tailRows,
                                    prob);
        }
        if (lastColRows > fullBatches * batchStride) {
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            uint32_t lastColMaskCount = batchLens; // UpdateMask 引用传参会清零入参，先拷贝
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(lastColMaskCount);
            BernoulliScalarSlot<To>(mask16Reg, cHiReg, cInvReg, cInvHalfReg, zero01Reg, one01Reg,
                                    bufPtr + cols * ctrStride, batchOutputPtr + cols * ctrStride, mask, batchLens,
                                    prob);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename Tp, typename To, typename MODE>
class StatelessBernoulliSimdImpl
    : public RandomSimdImpl<StatelessBernoulliSimdImpl<Tp, To, MODE>, To, StatelessBernoulliSimdTilingData> {
public:
    using RandomBase = RandomSimdImpl<StatelessBernoulliSimdImpl<Tp, To, MODE>, To, StatelessBernoulliSimdTilingData>;
    static constexpr int32_t MAX_BCAST_DIMS = StatelessBernoulliSimdTilingData::MAX_BROADCAST_DIMS;

    __aicore__ inline StatelessBernoulliSimdImpl(){};

    // Init：基础初始化 + seed/offset 读取（GM 读 int64 [0]）+ prob 绑定。
    // 标量语义读 prob[0] 为标量；张量语义分配 prob 双 buffer；广播语义缓存段表。
    // 空输出顺流：buffer 正常分配、seed/offset 必填单元素读安全、标量 prob 必为单元素
    // （tiling 已校验），Process 侧 coreEnd=0 循环体不执行，天然空转。
    __aicore__ inline void Init(GM_ADDR prob, GM_ADDR seed, GM_ADDR offset, GM_ADDR y,
                                const StatelessBernoulliSimdTilingData* tilingData, TPipe* pipe)
    {
        RandomBase::Init(y, tilingData, pipe);

        seedGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(seed));
        offsetGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(offset));
        RandomBase::realSeed_ = seedGm_.GetValue(0);
        RandomBase::realOffset_ = offsetGm_.GetValue(0);
        probGm_.SetGlobalBuffer((__gm__ Tp*)prob);

        if constexpr (IsSameType<MODE, BernoulliScalarMode>::value) {
            probF32_ = ReadProbScalar();
        } else {
            int64_t ubFactor = tilingData->ubFactorElements;
            int64_t probBufBytes = Ops::Base::CeilAlign(ubFactor * static_cast<int64_t>(sizeof(Tp)), RANDOM_ALIGN_32);
            pipe->InitBuffer(probQue_, NUM_2, probBufBytes);

            if constexpr (IsSameType<MODE, BernoulliTensorBcastMode>::value) {
                // 段表缓存 + prob 元素数（= 非广播段 size 之积；空段表 rank0 输出时为 1）
                probDims_ = static_cast<int32_t>(tilingData->probDims);
                int64_t numel = 1;
                for (int32_t i = 0; i < probDims_; ++i) {
                    probSizes_[i] = tilingData->probSizes[i];
                    probStrides_[i] = tilingData->probStrides[i];
                    if (probStrides_[i] != 0) {
                        numel *= probSizes_[i];
                    }
                }
                probNumel_ = numel;
            }
        }
    }

    // CopyIn：张量语义 prob 搬运（dense 连续 / bcast 行走物化）；标量语义无搬运
    __aicore__ inline void CopyInVecContinuous(int64_t gmOffset, int64_t currElements)
    {
        if constexpr (IsSameType<MODE, BernoulliTensorDenseMode>::value) {
            LocalTensor<Tp> probUb = probQue_.template AllocTensor<Tp>();
            DataCopyExtParams copyParams{static_cast<uint16_t>(1),
                                         static_cast<uint32_t>(currElements * static_cast<int64_t>(sizeof(Tp))),
                                         static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
            DataCopyPadExtParams<Tp> padParams{
                true, static_cast<uint8_t>(0),
                static_cast<uint8_t>(Ops::Base::CeilAlign(currElements, static_cast<int64_t>(NUM_8)) - currElements),
                static_cast<uint8_t>(0)};
            DataCopyPad(probUb, probGm_[gmOffset], copyParams, padParams);
            probQue_.EnQue(probUb);
        } else if constexpr (IsSameType<MODE, BernoulliTensorBcastMode>::value) {
            CopyInBcast(gmOffset, currElements);
        }
    }

    // 基类 ComputeVecContinuousSimd 的 consume 钩子（vec 连续，张量语义全量重载）：
    // 逐 batch/slot load ctr 转均匀分布，与 prob 逐 lane 比较（u <= p），
    // 0/1 值经 BernoulliStore 写 outputUb；probUb 与 ctr/output 同 batch/slot 布局。
    // 布局：ctr 批步长 batchStride = 4*ctrStride，prob/output 批步长 elemPerBatch = ctrStride*randNum。
    template <int32_t VEC>
    __aicore__ inline void PhiloxConsumeVecCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ To* outputPtr,
                                                uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                uint32_t elemPerBatch, uint32_t currElements)
    {
        LocalTensor<Tp> probUb = probQue_.template DeQue<Tp>();
        __ubuf__ Tp* probPtr = (__ubuf__ Tp*)probUb.GetPhyAddr();

        asc_vf_call<BernoulliConsumeVecContVF<VEC, Tp, To>>(ctrBufPtr, outputPtr, probPtr, fullBatches, batchStride,
                                                            ctrStride, elemPerBatch, currElements);

        probQue_.FreeTensor(probUb);
    }

    // 基类 ComputeVecDisContinuousSimd 的 consume 钩子（vec 非连续，标量语义全量重载）：
    // 按 batch × 行（行 = 一个分量段，代码 col 维度）load ctr 转均匀分布，
    // 与标量 prob 比较（u < p 严格小于），0/1 值经 BernoulliStore 写 outputUb；
    // 尾 batch 按尾行数共掩码，尾行（lastCol）按 batchLens 掩码。
    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ To* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        asc_vf_call<BernoulliConsumeVecDisContVF<To>>(ctrBufPtr, outputPtr, fullBatches, batchStride, ctrStride,
                                                      currRows, cols, lastColRows, probF32_);
    }

private:
    // 标量 prob 读取（GM 读 [0] 转 float）
    __aicore__ inline float ReadProbScalar()
    {
        Tp currProb = probGm_.GetValue(0);
        if constexpr (IsSameType<Tp, float>::value) {
            return currProb;
        } else if constexpr (IsSameType<Tp, half>::value) {
            return static_cast<float>(currProb);
        } else {
            return AscendC::ToFloat(currProb);
        }
    }

    // 广播语义的 prob 行走物化：将 [gmOffset, gmOffset+currElements) 区间的 prob 值
    // 按广播段表展开为与输出分片对齐的连续数组（probUb 与 outputUb 同一维布局）。
    // 行 = 末段的一次推进（段表合并规则保证末段 stride ∈ {0,1}）：
    //   probNumel==1      → 全广播，单值填充（对齐粒度，不越界）
    //   末段 stride==1    → 行内 prob 源连续；行首未对齐前缀（< 32B）遍2 标量逐元素补齐，
    //                       其余自 32B 对齐处起整段一次 DataCopyPad
    //   末段 stride==0    → 行内恒值；未对齐前缀遍2 标量补齐，对齐段 Duplicate 填充
    // 行尾跨段时全量重算 probOffset（每行 O(dims) 除法，行数 = tile/末段宽度）。
    // 对齐约束：MTE 的 UB 目的地址须 32B 对齐；每行 MTE 尾部 dummy 恰落下一行前缀区，
    // 存在前缀时经 MTE2 管道互斥排空后由遍2 标量写覆盖（标量写不受 32B 约束），再经
    // S→V 管道互斥链保证对消费侧向量读可见；末行 dummy 落 tile 尾 padding（消费侧掩码不读）。
    __aicore__ inline void CopyInBcast(int64_t gmOffset, int64_t currElements)
    {
        LocalTensor<Tp> probUb = probQue_.template AllocTensor<Tp>();

        if (probNumel_ == 1) {
            int64_t fillCount = Ops::Base::CeilAlign(currElements, RANDOM_ALIGN_32 / static_cast<int64_t>(sizeof(Tp)));
            Duplicate(probUb, probGm_.GetValue(0), fillCount);
        } else {
            const int64_t alignElems = RANDOM_ALIGN_32 / static_cast<int64_t>(sizeof(Tp));
            // 遍1：对齐中段写入（MTE/Duplicate），未对齐前缀延迟到遍2
            int64_t prefixTotal = BcastMaterialize<false>(probUb, gmOffset, currElements, alignElems);
            if (prefixTotal > 0) {
                // 遍2 前提：MTE2 队列排空（含各中段尾部 dummy），标量前缀写才能落为终值；
                // 同 id 跨管道链式分段（MTE2→S→V），V 消费侧等待 S 释放保证标量写可见
                uint8_t mutexId = AllocMutexID();
                Mutex::Lock<PIPE_MTE2>(mutexId);
                Mutex::Unlock<PIPE_MTE2>(mutexId);
                Mutex::Lock<PIPE_S>(mutexId);
                (void)BcastMaterialize<true>(probUb, gmOffset, currElements, alignElems);
                Mutex::Unlock<PIPE_S>(mutexId);
                Mutex::Lock<PIPE_V>(mutexId);
                Mutex::Unlock<PIPE_V>(mutexId);
                ReleaseMutexID(mutexId);
            }
        }

        probQue_.EnQue(probUb);
    }

    // 线性索引按段表分解（内→外），返回 prob 偏移：offset = Σ idx[i]*strides[i]
    __aicore__ inline int64_t DecomposeProbIndex(int64_t li, int64_t (&idx)[MAX_BCAST_DIMS]) const
    {
        int64_t offset = 0;
        for (int32_t i = probDims_ - 1; i >= 0; --i) {
            idx[i] = li % probSizes_[i];
            li = li / probSizes_[i];
            offset += idx[i] * probStrides_[i];
        }
        return offset;
    }

    // 行走单趟：kPrefixOnly=false 自 32B 对齐处执行中段写入（末段 stride==1 走
    // DataCopyPad、stride==0 走 Duplicate 常值填充，区域互不重叠），返回未对齐
    // 前缀总元素数；kPrefixOnly=true 仅对未对齐前缀标量逐元素补齐（MTE2_S 屏障
    // 后调用，标量写不受 32B 对齐约束）。
    template <bool kPrefixOnly>
    __aicore__ inline int64_t BcastMaterialize(LocalTensor<Tp>& probUb, int64_t gmOffset, int64_t currElements,
                                               int64_t alignElems)
    {
        int64_t idx[MAX_BCAST_DIMS] = {0};
        int64_t li = gmOffset;
        int64_t remaining = currElements;
        int64_t dstOff = 0;
        int64_t probOffset = DecomposeProbIndex(li, idx);
        int64_t prefixTotal = 0;
        const int32_t lastSeg = probDims_ - 1;
        DataCopyPadExtParams<Tp> padParams{false, 0, 0, 0};

        while (remaining > 0) {
            int64_t rowLen = probSizes_[lastSeg] - idx[lastSeg];
            if (rowLen > remaining) {
                rowLen = remaining;
            }
            int64_t alignUpOff = Ops::Base::CeilAlign(dstOff, alignElems);
            int64_t prefixLen = (alignUpOff - dstOff < rowLen) ? (alignUpOff - dstOff) : rowLen;
            int64_t midLen = rowLen - prefixLen;
            if constexpr (kPrefixOnly) {
                if (probStrides_[lastSeg] == 1) {
                    for (int64_t e = 0; e < prefixLen; ++e) {
                        probUb.SetValue(static_cast<int32_t>(dstOff + e), probGm_.GetValue(probOffset + e));
                    }
                } else {
                    Tp probVal = probGm_.GetValue(probOffset);
                    for (int64_t e = 0; e < prefixLen; ++e) {
                        probUb.SetValue(static_cast<int32_t>(dstOff + e), probVal);
                    }
                }
            } else {
                prefixTotal += prefixLen;
                if (probStrides_[lastSeg] == 1) {
                    if (midLen > 0) {
                        DataCopyExtParams copyParams{
                            static_cast<uint16_t>(1), static_cast<uint32_t>(midLen * static_cast<int64_t>(sizeof(Tp))),
                            static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
                        DataCopyPad(probUb[alignUpOff], probGm_[probOffset + prefixLen], copyParams, padParams);
                    }
                } else if (midLen > 0) {
                    Duplicate(probUb[alignUpOff], probGm_.GetValue(probOffset), static_cast<int32_t>(midLen));
                }
            }
            li += rowLen;
            dstOff += rowLen;
            remaining -= rowLen;
            if (remaining > 0) {
                probOffset = DecomposeProbIndex(li, idx);
            }
        }
        return prefixTotal;
    }

    GlobalTensor<Tp> probGm_;
    GlobalTensor<int64_t> seedGm_;
    GlobalTensor<int64_t> offsetGm_;
    TQue<QuePosition::VECIN, NUM_2> probQue_; // 张量语义 prob 双 buffer（标量语义不初始化）

    float probF32_ = 0.0f; // 标量语义 prob（Init 读 GM）
    int32_t probDims_ = 0; // 广播语义段表缓存（Init 拷贝）
    int64_t probSizes_[MAX_BCAST_DIMS] = {0};
    int64_t probStrides_[MAX_BCAST_DIMS] = {0};
    int64_t probNumel_ = 0; // 广播语义 prob 元素数（全广播快路判定）
};

} // namespace StatelessBernoulli

#endif // STATELESS_BERNOULLI_SIMD_IMPL_H
