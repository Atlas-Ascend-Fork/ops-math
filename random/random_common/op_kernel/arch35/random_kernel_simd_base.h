/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RANDOM_KERNEL_SIMD_BASE_H
#define RANDOM_KERNEL_SIMD_BASE_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "adv_api/math/philox.h"
// 共享纯函数按 aicore 函数编译（供 __aicore__ 代码调用；宿主侧编译见共享头缺省定义）
#define RANDOM_KERNEL_FN __aicore__ inline
#include "random_simd_tiling_data_arch35.h"
#undef RANDOM_KERNEL_FN

/*
 * 随机算子 SIMD 公共库。提供 Philox 计数器批量生成（PhiloxProduceVF）、计数器到均匀分布
 * 浮点的 SIMD 转换（PhiloxCtrConvertUniform，元素级钩子）、结果存储（PhiloxCtrCastStore，元素级钩子）与
 * SIMD 计数器线程映射（VectorThreadMapping），供随机类算子的 SIMD kernel 复用。
 *
 * CRTP 基类 RandomSimdImpl 实现两条基础生成流水（vec 非连续 / vec 连续）：
 *   Init     ：y GM 绑定、vec/randNum/totalThreads/outputSize 解析、
 *              output 双 buffer 与 ctr 中转 buffer 分配；split 时按
 *              splitBlockCount 重算块表落 UB
 *   Process  ：split 分派——单块 = 核守卫 + vec 分派；多块 = 逐块改写差异字段
 *              （outputSize/totalRows/perCoreRows/usedCoreNum）+ y 增量推进 +
 *              realOffset_ 跳号累加后走单块流水
 *   CopyIn*  ：空实现（基础功能无输入）
 *   Compute* ：Alloc outputUb → PhiloxProduce（ctr 落 UB 中转）→
 *              Derived 的 PhiloxConsumeVecCont/DisCont（逐槽 load ctr、经
 *              Derived 元素级钩子 PhiloxCtrComputeStore 计算并存储）→
 *              EnQue outputUb
 *   CopyOut* ：outputUb 经 DataCopyPad 写 y
 *
 * 子类重载点（基类内一律经 GetDerived() 调用）：
 *   Init                               ：先 RandomBase::Init(y, tilingData, pipe)，再做算子初始化
 *                                        （读取 seed/offset、绑定额外 GM、分配额外 buffer）
 *   CopyInVecContinuous/DisContinuous  ：默认空；有输入的算子重载为真实搬运
 *   PhiloxConsumeVecCont/DisCont       ：consume 全量钩子，默认为均匀分布转换 + 存储；
 *                                        算子重载实现自己的变换与额外输出
 *   PhiloxCtrComputeStore             ：元素级计算+存储钩子（public static __simd_callee__ 成员，子类可重载为
 *                                        同名 public static 函数——public 供基线 consume VF（命名空间级自由
 *                                        函数）经 Derived:: 访问，默认 = 均匀转换 + 按 T 存储；基线
 *                                        PhiloxCtrConvertUniform/PhiloxCtrCastStore 为命名空间级自由函数，
 *                                        供钩子默认体与子类自有 VF 复用）
 *   CopyOutVecContinuous/DisContinuous ：默认写 y；追加输出的算子重载（先基类后追加）
 *   Process                            ：默认 split 分派（单块核守卫 + vec 分派 / 多块分块循环）；
 *                                        有快速路径的算子重载（先自有路径后 RandomBase::Process）
 *
 * 行主序叙事（vec 非连续的 UB/计数器布局）：横向连续内存为行（一行 = 一个 philox 分量段的
 * 输出，代码 col 维度）；竖向为列（代码 row 维度），同列相邻元素在 GM 中相距 totalThreads。
 *
 * 调用纪律：子类经 RandomBase:: 访问基类成员与实现（子类内 using RandomBase = 基类
 * 实例化类型）；子类自身成员直接使用裸名。
 */

namespace RandomSimdBase {
using namespace AscendC;

static constexpr uint16_t ALG_KEY_SIZE = 2;
static constexpr uint16_t ALG_COUNTER_SIZE = 4;
static constexpr uint32_t RIGHT_SHIFT = 32;
static constexpr float RAND_2POW32_INV = 2.3283064e-10f;              // 2^-32
static constexpr float RAND_2POW32_INV_HALF = RAND_2POW32_INV / 2.0f; // 2^-33
static constexpr float HIFLOAT_MULS = 65536.0f;                       // 高16位转float的缩放系数
static constexpr float DOUBLE_EPSILON = 2.22045e-16f;                 // std::numeric_limits<double>::epsilon()

static constexpr int64_t VEC_2 = 2;
static constexpr int64_t VEC_4 = 4;
static constexpr int64_t VEC_8 = 8;

static constexpr int64_t NUM_2 = 2;
static constexpr int64_t NUM_3 = 3;
static constexpr int64_t NUM_4 = 4;
static constexpr int64_t NUM_8 = 8;
static constexpr int64_t NUM_16 = 16;
static constexpr uint32_t MASK_16BIT_LOW = 0xFFFF; // 低 16bit 掩码（ctr 高低半拆分）

// philox 计数器交织模式：PAIR/QUAD 仅 vec 连续模式使用，NONE 用于 vec 非连续模式
enum class PhiloxInterleaveMode : uint8_t { NONE, PAIR, QUAD };

static constexpr Reg::CastTrait castTraitI32ToF32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                     Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr Reg::CastTrait castTraitB32ToB16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                     Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// —— 命名空间级 VF 函数（__simd_vf__ 声明，asc_vf_call 无参重载启动）——
// 约定：VF 体为单次向量执行语义，体内不得使用 per-thread 索引

// SIMD 计数器线程映射：ctr0 += repeat*VEC 对应分量，ctr2 += lane 偏移
template <int32_t VEC>
__simd_callee__ inline void VectorThreadMapping(uint32_t baseRepeat, Reg::RegTensor<uint32_t>& zeroReg,
                                                Reg::RegTensor<uint32_t>& ctr0, Reg::RegTensor<uint32_t>& ctr1,
                                                Reg::RegTensor<uint32_t>& ctr2, Reg::MaskReg& pg)
{
    Reg::RegTensor<uint32_t> localVec;
    Reg::RegTensor<uint32_t> repeatVec;
    Reg::Arange((Reg::RegTensor<int32_t>&)localVec, 0);

    if constexpr (VEC == VEC_8) {
        Reg::RegTensor<uint32_t> idxModVec;
        Reg::RegTensor<uint32_t> maskModReg;
        Reg::Duplicate(maskModReg, 1);
        Reg::And(idxModVec, localVec, maskModReg, pg);
        Reg::ShiftRights(localVec, localVec, static_cast<int16_t>(1), pg);

        Reg::Duplicate(repeatVec, baseRepeat * NUM_2);
        Reg::Add(repeatVec, repeatVec, idxModVec, pg);
    } else {
        Reg::Duplicate(repeatVec, baseRepeat);
    }

    Reg::MaskReg carry;
    Reg::AddCarryOut(carry, ctr0, ctr0, repeatVec, pg);
    Reg::AddCarryOuts(carry, ctr1, ctr1, zeroReg, carry, pg);
    Reg::Add(ctr2, ctr2, localVec, pg);
}

// philox 32bit 计数器 → float 均匀分布 (n + 0.5) / 2^32
__simd_callee__ inline void PhiloxCtrConvertUniform(Reg::RegTensor<uint32_t>& currCtr,
                                                    Reg::RegTensor<uint32_t>& mask16Reg, Reg::RegTensor<float>& cHiReg,
                                                    Reg::RegTensor<float>& cInvReg, Reg::MaskReg& pg,
                                                    Reg::RegTensor<float>& randReg)
{
    Reg::RegTensor<uint32_t> highReg;
    Reg::RegTensor<uint32_t> lowReg;
    Reg::ShiftRights(highReg, currCtr, static_cast<int16_t>(NUM_16), pg);
    Reg::And(lowReg, currCtr, mask16Reg, pg);

    Reg::RegTensor<float> highFloat;
    Reg::RegTensor<float> lowFloat;
    Reg::Cast<float, int32_t, castTraitI32ToF32>(highFloat, (Reg::RegTensor<int32_t>&)highReg, pg);
    Reg::Cast<float, int32_t, castTraitI32ToF32>(lowFloat, (Reg::RegTensor<int32_t>&)lowReg, pg);

    Reg::MulAddDst<float>(lowFloat, highFloat, cHiReg, pg);
    Reg::MulAddDst<float>(randReg, lowFloat, cInvReg, pg);
}

// float 结果按 T 存储（b16 经 Cast 打包）
template <typename T>
__simd_callee__ inline void PhiloxCtrCastStore(__ubuf__ T* outputPtr, Reg::RegTensor<float>& randReg, Reg::MaskReg& pg)
{
    if constexpr (IsSameType<T, float>::value) {
        Reg::StoreAlign<float>(outputPtr, randReg, pg);
    } else {
        Reg::RegTensor<T> outputReg;
        Reg::Cast<T, float, castTraitB32ToB16>(outputReg, randReg, pg);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputPtr, outputReg, pg);
    }
}

/*
 * philox 三轮混淆（SpNetworkKernel<4>/<4>/<2>，key 逐轮递增 CONST_KEY_ADD），ctr 经 ctrBufPtr 中转，
 * 布局为 batch × 4 slot：第 batch 轮第 slot 个计数器位于 batch * batchStride + slot * ctrStride。
 * currLens 为本次处理总量（vec 连续 = currElements，vec 非连续 = currRows），尾 batch 按总量掩码
 * store：vec 非连续（VEC==1）按尾行数共掩 4 个 slot（该模式要求 randNum==4）；
 * vec 连续按剩余量逐 slot 计数掩码（VEC==2 仅前 2 个 slot）。
 * INTERLEAVE：vec 连续在 phase4 后寄存器内交错（PAIR 交错两组 / QUAD 交错四组），
 * vec 非连续直接存储（NONE）。
 * 调用后自带 LocalMemBar，保证后续对 ctrBufPtr 的读取顺序。
 */
template <int32_t VEC, PhiloxInterleaveMode INTERLEAVE>
__simd_vf__ inline void PhiloxProduceVF(uint32_t key0Val, uint32_t key1Val, uint32_t counter0, uint32_t counter1,
                                        __ubuf__ uint32_t* ctrBufPtr, uint32_t fullBatches, uint32_t batchStride,
                                        uint32_t ctrStride, uint32_t threadStride, uint32_t baseThread,
                                        uint32_t baseRepeat, uint32_t currLens, uint32_t randNum)
{
    Reg::MaskReg pg = Reg::CreateMask<uint32_t>();

    Reg::RegTensor<uint32_t> cMul0;
    Reg::RegTensor<uint32_t> cMul1;
    Reg::Duplicate(cMul0, PhiloxInternal::CONST_MUL_0);
    Reg::Duplicate(cMul1, PhiloxInternal::CONST_MUL_1);

    Reg::RegTensor<uint32_t> zeroReg;
    Reg::RegTensor<uint32_t> initCtr0;
    Reg::RegTensor<uint32_t> initCtr1;
    Reg::RegTensor<uint32_t> initCtr2;
    Reg::Duplicate(zeroReg, 0);
    Reg::Duplicate(initCtr0, counter0);
    Reg::Duplicate(initCtr1, counter1);
    Reg::Duplicate(initCtr2, baseThread);
    VectorThreadMapping<VEC>(baseRepeat, zeroReg, initCtr0, initCtr1, initCtr2, pg);

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + batch * batchStride;

        Reg::RegTensor<uint32_t> ctr0;
        Reg::RegTensor<uint32_t> ctr1;
        Reg::RegTensor<uint32_t> ctr2;
        Reg::RegTensor<uint32_t> ctr3;
        ctr0 = initCtr0;
        ctr1 = initCtr1;
        Reg::Adds(ctr2, initCtr2, batch * threadStride, pg);
        ctr3 = zeroReg;

        Reg::RegTensor<uint32_t> key0;
        Reg::RegTensor<uint32_t> key1;
        Reg::Duplicate(key0, key0Val);
        Reg::Duplicate(key1, key1Val);

        Reg::RegTensor<uint32_t> tmpL0;
        Reg::RegTensor<uint32_t> tmpH0;
        Reg::RegTensor<uint32_t> tmpL1;
        Reg::RegTensor<uint32_t> tmpH1;
        SpNetworkKernel<4>(tmpL0, tmpH0, tmpL1, tmpH1, ctr0, ctr1, ctr2, ctr3, key0, key1, cMul0, cMul1, pg);

        Reg::StoreAlign<uint32_t>(bufPtr, ctr0, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + ctrStride, ctr1, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + NUM_2 * ctrStride, ctr2, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + NUM_3 * ctrStride, ctr3, pg);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + batch * batchStride;

        Reg::RegTensor<uint32_t> ctr0;
        Reg::RegTensor<uint32_t> ctr1;
        Reg::RegTensor<uint32_t> ctr2;
        Reg::RegTensor<uint32_t> ctr3;
        Reg::LoadAlign<uint32_t>(ctr0, bufPtr);
        Reg::LoadAlign<uint32_t>(ctr1, bufPtr + ctrStride);
        Reg::LoadAlign<uint32_t>(ctr2, bufPtr + NUM_2 * ctrStride);
        Reg::LoadAlign<uint32_t>(ctr3, bufPtr + NUM_3 * ctrStride);

        Reg::RegTensor<uint32_t> key0;
        Reg::RegTensor<uint32_t> key1;
        Reg::Duplicate(key0, key0Val + NUM_4 * PhiloxInternal::CONST_KEY_ADD_0);
        Reg::Duplicate(key1, key1Val + NUM_4 * PhiloxInternal::CONST_KEY_ADD_1);

        Reg::RegTensor<uint32_t> tmpL0;
        Reg::RegTensor<uint32_t> tmpH0;
        Reg::RegTensor<uint32_t> tmpL1;
        Reg::RegTensor<uint32_t> tmpH1;
        SpNetworkKernel<4>(tmpL0, tmpH0, tmpL1, tmpH1, ctr0, ctr1, ctr2, ctr3, key0, key1, cMul0, cMul1, pg);

        Reg::StoreAlign<uint32_t>(bufPtr, ctr0, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + ctrStride, ctr1, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + NUM_2 * ctrStride, ctr2, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + NUM_3 * ctrStride, ctr3, pg);
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + batch * batchStride;

        Reg::RegTensor<uint32_t> ctr0;
        Reg::RegTensor<uint32_t> ctr1;
        Reg::RegTensor<uint32_t> ctr2;
        Reg::RegTensor<uint32_t> ctr3;
        Reg::LoadAlign<uint32_t>(ctr0, bufPtr);
        Reg::LoadAlign<uint32_t>(ctr1, bufPtr + ctrStride);
        Reg::LoadAlign<uint32_t>(ctr2, bufPtr + NUM_2 * ctrStride);
        Reg::LoadAlign<uint32_t>(ctr3, bufPtr + NUM_3 * ctrStride);

        Reg::RegTensor<uint32_t> key0;
        Reg::RegTensor<uint32_t> key1;
        Reg::Duplicate(key0, key0Val + NUM_8 * PhiloxInternal::CONST_KEY_ADD_0);
        Reg::Duplicate(key1, key1Val + NUM_8 * PhiloxInternal::CONST_KEY_ADD_1);

        Reg::RegTensor<uint32_t> tmpL0;
        Reg::RegTensor<uint32_t> tmpH0;
        Reg::RegTensor<uint32_t> tmpL1;
        Reg::RegTensor<uint32_t> tmpH1;
        SpNetworkKernel<2>(tmpL0, tmpH0, tmpL1, tmpH1, ctr0, ctr1, ctr2, ctr3, key0, key1, cMul0, cMul1, pg);

        if constexpr (INTERLEAVE == PhiloxInterleaveMode::QUAD) {
            Interleave(ctr0, ctr2, ctr0, ctr2);
            Interleave(ctr1, ctr3, ctr1, ctr3);
            Interleave(ctr0, ctr1, ctr0, ctr1);
            Interleave(ctr2, ctr3, ctr2, ctr3);
        } else if constexpr (INTERLEAVE == PhiloxInterleaveMode::PAIR) {
            Interleave(ctr0, ctr1, ctr0, ctr1);
            Interleave(ctr2, ctr3, ctr2, ctr3);
        }

        Reg::StoreAlign<uint32_t>(bufPtr, ctr0, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + ctrStride, ctr1, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + NUM_2 * ctrStride, ctr2, pg);
        Reg::StoreAlign<uint32_t>(bufPtr + NUM_3 * ctrStride, ctr3, pg);
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;

        Reg::RegTensor<uint32_t> ctr0;
        Reg::RegTensor<uint32_t> ctr1;
        Reg::RegTensor<uint32_t> ctr2;
        Reg::RegTensor<uint32_t> ctr3;
        ctr0 = initCtr0;
        ctr1 = initCtr1;
        Reg::Adds(ctr2, initCtr2, fullBatches * threadStride, pg);
        ctr3 = zeroReg;

        Reg::RegTensor<uint32_t> key0;
        Reg::RegTensor<uint32_t> key1;
        Reg::Duplicate(key0, key0Val);
        Reg::Duplicate(key1, key1Val);

        Reg::RegTensor<uint32_t> tmpL0;
        Reg::RegTensor<uint32_t> tmpH0;
        Reg::RegTensor<uint32_t> tmpL1;
        Reg::RegTensor<uint32_t> tmpH1;
        SpNetworkKernel<10>(tmpL0, tmpH0, tmpL1, tmpH1, ctr0, ctr1, ctr2, ctr3, key0, key1, cMul0, cMul1, pg);

        if constexpr (INTERLEAVE == PhiloxInterleaveMode::QUAD) {
            Interleave(ctr0, ctr2, ctr0, ctr2);
            Interleave(ctr1, ctr3, ctr1, ctr3);
            Interleave(ctr0, ctr1, ctr0, ctr1);
            Interleave(ctr2, ctr3, ctr2, ctr3);
        } else if constexpr (INTERLEAVE == PhiloxInterleaveMode::PAIR) {
            Interleave(ctr0, ctr1, ctr0, ctr1);
            Interleave(ctr2, ctr3, ctr2, ctr3);
        }

        // 尾 batch store 掩码与消费侧 load 掩码一致（规则见 PhiloxProduceVF 注释）
        if constexpr (VEC == 1) {
            uint32_t tailRows = currLens - fullBatches * batchStride;
            pg = Reg::UpdateMask<uint32_t>(tailRows);

            Reg::StoreAlign<uint32_t>(bufPtr, ctr0, pg);
            Reg::StoreAlign<uint32_t>(bufPtr + ctrStride, ctr1, pg);
            Reg::StoreAlign<uint32_t>(bufPtr + NUM_2 * ctrStride, ctr2, pg);
            Reg::StoreAlign<uint32_t>(bufPtr + NUM_3 * ctrStride, ctr3, pg);
        } else {
            uint32_t remaining = currLens - fullBatches * ctrStride * randNum;
            uint32_t currCount0 = (remaining < ctrStride) ? remaining : ctrStride;
            remaining -= currCount0;
            uint32_t currCount1 = (remaining < ctrStride) ? remaining : ctrStride;
            remaining -= currCount1;

            pg = Reg::UpdateMask<uint32_t>(currCount0);
            Reg::StoreAlign<uint32_t>(bufPtr, ctr0, pg);
            pg = Reg::UpdateMask<uint32_t>(currCount1);
            Reg::StoreAlign<uint32_t>(bufPtr + ctrStride, ctr1, pg);

            if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
                uint32_t currCount2 = (remaining < ctrStride) ? remaining : ctrStride;
                remaining -= currCount2;
                uint32_t currCount3 = (remaining < ctrStride) ? remaining : ctrStride;

                pg = Reg::UpdateMask<uint32_t>(currCount2);
                Reg::StoreAlign<uint32_t>(bufPtr + NUM_2 * ctrStride, ctr2, pg);
                pg = Reg::UpdateMask<uint32_t>(currCount3);
                Reg::StoreAlign<uint32_t>(bufPtr + NUM_3 * ctrStride, ctr3, pg);
            }
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// consume 基线（vec 连续）：逐 batch/slot load ctr → 均匀分布转换 → 按 T 存储；
// 尾 batch 按剩余量逐 slot 掩码（VEC==2 仅前 2 个 slot）；
// 元素级转换/存储经 Derived 的 static 钩子分派（子类可重载为同名 static __simd_callee__ 函数）
template <int32_t VEC, typename T, typename Derived>
__simd_vf__ inline void PhiloxConsumeVecContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                               uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                               uint32_t elemPerBatch, uint32_t currElements)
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

    for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + batch * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + batch * elemPerBatch;

        Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr, pg, batchOutputPtr);
        Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + ctrStride, pg,
                                       batchOutputPtr + ctrStride);

        if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + NUM_2 * ctrStride, pg,
                                           batchOutputPtr + NUM_2 * ctrStride);
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + NUM_3 * ctrStride, pg,
                                           batchOutputPtr + NUM_3 * ctrStride);
        }
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * elemPerBatch;

        uint32_t remaining = currElements - fullBatches * elemPerBatch;
        uint32_t currCount0 = (remaining < ctrStride) ? remaining : ctrStride;
        remaining -= currCount0;
        uint32_t currCount1 = (remaining < ctrStride) ? remaining : ctrStride;
        remaining -= currCount1;

        pg = Reg::UpdateMask<uint32_t>(currCount0);
        Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr, pg, batchOutputPtr);

        pg = Reg::UpdateMask<uint32_t>(currCount1);
        Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + ctrStride, pg,
                                       batchOutputPtr + ctrStride);

        if constexpr ((VEC == VEC_4) || (VEC == VEC_8)) {
            uint32_t currCount2 = (remaining < ctrStride) ? remaining : ctrStride;
            remaining -= currCount2;
            uint32_t currCount3 = (remaining < ctrStride) ? remaining : ctrStride;

            pg = Reg::UpdateMask<uint32_t>(currCount2);
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + NUM_2 * ctrStride, pg,
                                           batchOutputPtr + NUM_2 * ctrStride);

            pg = Reg::UpdateMask<uint32_t>(currCount3);
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + NUM_3 * ctrStride, pg,
                                           batchOutputPtr + NUM_3 * ctrStride);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// consume 基线（vec 非连续）：主循环 col 块外层 + 块内 batch 顺序流（换序——原 batch×cols
// 内层跨步 currRows 访存散布，换序后块内顺序流 + 长内层软件流水）；
// （行 = 一个分量段，代码 col 维度）；尾 batch 按尾列数共掩码，尾行（lastCol）独立段按 batchLens 掩码；
// 元素级转换/存储经 Derived 的 static 钩子分派（子类可重载为同名 static __simd_callee__ 函数）
template <typename T, typename Derived>
__simd_vf__ inline void PhiloxConsumeVecDisContVF(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                  uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                  uint32_t currRows, uint32_t cols, uint32_t lastColRows)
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

    // 换序：col 块外层 + 块内 batch 512B 顺序流（原 batch×cols 内层跨步 currRows 访存散布；
    // 换序后块内顺序流 + 长内层循环建立深软件流水）
    for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
        __ubuf__ uint32_t* colCtrPtr = ctrBufPtr + colIdx * ctrStride;
        __ubuf__ T* colOutputPtr = outputPtr + colIdx * ctrStride;

        for (uint16_t batch = 0; batch < static_cast<uint16_t>(fullBatches); batch++) {
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, colCtrPtr + batch * batchStride, pg,
                                           colOutputPtr + batch * batchStride);
        }
    }
    { // lastCol 行独立段：仅在 lastColRows 覆盖的 batch 区间处理，逐批掩码
        __ubuf__ uint32_t* lastColCtrPtr = ctrBufPtr + cols * ctrStride;
        __ubuf__ T* lastColOutputPtr = outputPtr + cols * ctrStride;
        for (uint16_t batch = 0; (batch < static_cast<uint16_t>(fullBatches)) && (lastColRows > batch * batchStride);
             batch++) {
            uint32_t batchLens = lastColRows - batch * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, lastColCtrPtr + batch * batchStride,
                                           mask, lastColOutputPtr + batch * batchStride);
        }
    }

    { // 尾 batch 计算
        __ubuf__ uint32_t* bufPtr = ctrBufPtr + fullBatches * batchStride;
        __ubuf__ T* batchOutputPtr = outputPtr + fullBatches * batchStride;

        uint32_t tailRows = static_cast<uint32_t>(currRows) - fullBatches * batchStride;
        pg = Reg::UpdateMask<uint32_t>(tailRows);

        for (uint16_t colIdx = 0; colIdx < static_cast<uint16_t>(cols); colIdx++) {
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + colIdx * ctrStride, pg,
                                           batchOutputPtr + colIdx * ctrStride);
        }
        if (lastColRows > fullBatches * batchStride) {
            uint32_t batchLens = lastColRows - fullBatches * batchStride;
            batchLens = (batchLens > batchStride) ? batchStride : batchLens;
            Reg::MaskReg mask = Reg::UpdateMask<uint32_t>(batchLens);
            Derived::PhiloxCtrComputeStore(mask16Reg, cHiReg, cInvReg, cInvHalfReg, bufPtr + cols * ctrStride, mask,
                                           batchOutputPtr + cols * ctrStride);
        }
    }

    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

/*
 * 随机算子 SIMD 公共实现基类（CRTP 静态多态）。两条基础生成流水与子类重载点见文件头注释。
 * 派生方式：class MyOp : public RandomSimdImpl<MyOp, T, TILING_DATA> {}
 * 注意：子类内经 RandomBase:: 访问基类成员（子类内 using RandomBase = 基类实例化类型，
 * 模板子类的依赖名必须显式限定）；子类自身成员直接使用裸名。
 * TILING_DATA 约定字段（RandomSimdTilingDataBase，四组严格区分、分支互斥）：
 *   公共：usedCoreNum / outputSize / totalThreads / vec / randNum
 *   vec 非连续分片（vec==1）：totalRows（总列数）/ perCoreRows / ubFactorRows
 *   vec 连续分片（vec>1）：perCoreElements / ubFactorElements
 *   split 分块（enableSplitBlocks 的非连续算子大 tensor）：splitBlockCount /
 *   usedCoreNum(=totalCoreNum) / coreAlignSize（块表不随 tiling data 下发，
 *   Init 按块数重算落 UB；块数无上限，UB 空间由 host 预留）
 */
template <typename Derived, typename T, typename TILING_DATA>
class RandomSimdImpl {
public:
    __aicore__ inline RandomSimdImpl(){};

    // 基础初始化：y GM 绑定、vec/randNum/totalThreads/outputSize 解析、
    // output 双 buffer 与 ctr 中转 buffer 分配（randNum==2 时中转容量加倍）。
    // seed/offset 读取、额外 GM 绑定与额外 buffer 分配由子类 Init 重载处理。
    __aicore__ inline void Init(GM_ADDR y, const TILING_DATA* tilingData, TPipe* pipe)
    {
        yGm_.SetGlobalBuffer((__gm__ T*)y);
        yBasePtr_ = (__gm__ T*)y;
        pipe_ = pipe;

        randNum_ = tilingData->randNum;
        vec_ = tilingData->vec;
        totalThreads_ = tilingData->totalThreads;
        outputSize_ = tilingData->outputSize;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());

        int64_t ySizeofT = static_cast<int64_t>(sizeof(T));
        int64_t colNum = (vec_ == 1) ? randNum_ : 1;
        int64_t randBufNum = (randNum_ == NUM_2) ? NUM_2 : 1;
        int64_t ubFactor = (vec_ == 1) ? tilingData->ubFactorRows : tilingData->ubFactorElements;

        int64_t outputBufBytes = colNum * Ops::Base::CeilAlign(ubFactor * ySizeofT, RANDOM_ALIGN_32);
        int64_t randomFloatBufBytes = colNum *
                                      Ops::Base::CeilAlign(ubFactor * static_cast<int64_t>(sizeof(float)) * randBufNum,
                                                           RANDOM_ALIGN_32);

        pipe_->InitBuffer(outputQue_, NUM_2, outputBufBytes);
        pipe_->InitBuffer(randomFloatBuf_, randomFloatBufBytes);

        // split 块表：按 splitBlockCount 申请 UB（空间已由 host 预留）并重算各块参数填入
        if (tilingData->splitBlockCount > 1) {
            pipe_->InitBuffer(splitTableBuf_, SplitTableBytes(tilingData->splitBlockCount));
            BuildSplitBlockTable(tilingData);
        }
    }

    /*
     * 按 tiling data 公共字段逐块计算块参数落 UB；布局：RandomSimdSplitBlock 数组。
     */
    __aicore__ inline void BuildSplitBlockTable(const TILING_DATA* tilingData)
    {
        __ubuf__ RandomSimdSplitBlock* table = reinterpret_cast<__ubuf__ RandomSimdSplitBlock*>(
            splitTableBuf_.template Get<int64_t>().GetPhyAddr());
        const int64_t elemSize = static_cast<int64_t>(sizeof(T));
        const int64_t outputSize = tilingData->outputSize;
        const int64_t totalThreads = tilingData->totalThreads;
        const int64_t randNum = tilingData->randNum;
        const int64_t totalCoreNum = tilingData->usedCoreNum; // split 时 = totalCoreNum

        // 块间跳号（增量语义）：delta[0] = 整块预推进；delta[b>=1] = 前块消耗
        int64_t blockDelta = CalcOffsetDelta(outputSize, totalThreads, randNum);
        int32_t tableIdx = 0;
        int64_t lo = 0;
        while (lo < outputSize) {
            int64_t b = SplitBlockBoundary(lo, outputSize, elemSize);
            int64_t blkOutputSize = b - lo;
            lo = b;

            int64_t totalRows = CalcTotalRows(blkOutputSize, totalThreads, randNum);
            int64_t perCoreRows = CalcPerCore(totalRows, totalCoreNum, tilingData->coreAlignSize);
            auto& dst = table[tableIdx];
            dst.usedCoreNum = CalcUsedCoreNum(totalRows, perCoreRows, totalCoreNum);
            dst.outputSize = blkOutputSize;
            dst.offsetDelta = blockDelta;
            dst.totalRows = totalRows;
            dst.perCoreRows = perCoreRows;
            blockDelta = CalcOffsetDelta(blkOutputSize, totalThreads, randNum);
            tableIdx++;
        }
    }

    // 主骨架：split 分派（单块 = 核守卫 + vec 分派；多块 = 逐块改写差异字段后走单块流水）
    __aicore__ inline void Process(const TILING_DATA* tilingData)
    {
        if (tilingData->splitBlockCount <= 1) {
            ProcessSingle(tilingData);
            return;
        }

        // 块参数读自 UB 块表；tilingData 只读，差异字段走栈上副本改写
        __ubuf__ const RandomSimdSplitBlock* table = reinterpret_cast<__ubuf__ const RandomSimdSplitBlock*>(
            splitTableBuf_.template Get<int64_t>().GetPhyAddr());
        TILING_DATA blockData = *tilingData;
        int64_t yElemOffset = 0; // 已完成块的元素累计（y 块间基址推进）
        for (int32_t b = 0; b < tilingData->splitBlockCount; b++) {
            const auto& blk = table[b];
            if (b > 0) {
                yElemOffset += table[b - 1].outputSize;
            }
            yGm_.SetGlobalBuffer(yBasePtr_ + yElemOffset);
            realOffset_ += blk.offsetDelta; // 首块为整块预推进
            blockData.usedCoreNum = blk.usedCoreNum;
            blockData.outputSize = blk.outputSize;
            blockData.totalRows = blk.totalRows;
            blockData.perCoreRows = blk.perCoreRows;
            outputSize_ = blk.outputSize; // 基类循环读成员，须同步
            ProcessSingle(&blockData);
        }
    }

    /*
     * 元素级计算+存储钩子（子类可重载为同名 public static __simd_callee__ 函数，经 Derived:: 限定分派；
     * 基线 consume VF 逐槽调用）。ctr load + 均匀转换 + 按 T 存储一体。
     * 访问性说明：public 是基线 consume VF（命名空间级自由函数）经 Derived:: 调用的前提——
     * 子类未全量重载 consume 钩子时，基类默认钩子会实例化基线 VF 并调用本钩子，protected
     * 版本从自由函数不可访问；子类重载本钩子同样须声明为 public。
     */
    static __simd_callee__ inline void PhiloxCtrComputeStore(
        Reg::RegTensor<uint32_t>& mask16Reg, Reg::RegTensor<float>& cHiReg, Reg::RegTensor<float>& cInvReg,
        Reg::RegTensor<float>& cInvHalfReg, __ubuf__ uint32_t* ctrPtr, Reg::MaskReg& pg, __ubuf__ T* outputPtr)
    {
        Reg::RegTensor<uint32_t> currCtr;
        Reg::RegTensor<float> randReg;
        randReg = cInvHalfReg;
        Reg::LoadAlign<uint32_t>(currCtr, ctrPtr);
        PhiloxCtrConvertUniform(currCtr, mask16Reg, cHiReg, cInvReg, pg, randReg);
        PhiloxCtrCastStore<T>(outputPtr, randReg, pg);
    }

protected:
    // 单块主骨架：核守卫 + vec 分派（vec 非连续 / vec 连续）
    __aicore__ inline void ProcessSingle(const TILING_DATA* tilingData)
    {
        if (blockIdx_ >= tilingData->usedCoreNum) {
            return;
        }

        if (vec_ == 1) {
            ProcessVecDisContinuous(tilingData);
        } else {
            ProcessVecContinuous(tilingData);
        }
    }

    __aicore__ inline Derived& GetDerived() { return static_cast<Derived&>(*this); }

    // philox key/counter 标量初始化（seed/offset 拆分，各计算模式公共前置）
    __aicore__ inline void PhiloxInitKeyCounter(uint32_t (&key)[ALG_KEY_SIZE], uint32_t (&counter)[ALG_COUNTER_SIZE])
    {
        key[0] = static_cast<uint32_t>(realSeed_);
        key[1] = static_cast<uint32_t>(static_cast<uint64_t>(realSeed_) >> RIGHT_SHIFT);
        int64_t skipOffset = Ops::Base::CeilDiv(realOffset_, static_cast<int64_t>(NUM_4));
        counter[0] = static_cast<uint32_t>(skipOffset);
        counter[1] = static_cast<uint32_t>(static_cast<uint64_t>(skipOffset) >> RIGHT_SHIFT);
    }

    // consume 基线钩子（vec 连续，子类可全量重载）：PhiloxConsumeVecContVF 基线转换 + 存储（元素级经 Derived static
    // 钩子）
    template <int32_t VEC>
    __aicore__ inline void PhiloxConsumeVecCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                uint32_t elemPerBatch, uint32_t currElements)
    {
        asc_vf_call<PhiloxConsumeVecContVF<VEC, T, Derived>>(ctrBufPtr, outputPtr, fullBatches, batchStride, ctrStride,
                                                             elemPerBatch, currElements);
    }

    // consume 基线钩子（vec 非连续，子类可全量重载）：PhiloxConsumeVecDisContVF 基线转换 + 存储（元素级经 Derived
    // static 钩子）
    __aicore__ inline void PhiloxConsumeVecDisCont(__ubuf__ uint32_t* ctrBufPtr, __ubuf__ T* outputPtr,
                                                   uint32_t fullBatches, uint32_t batchStride, uint32_t ctrStride,
                                                   uint32_t currRows, uint32_t cols, uint32_t lastColRows)
    {
        asc_vf_call<PhiloxConsumeVecDisContVF<T, Derived>>(ctrBufPtr, outputPtr, fullBatches, batchStride, ctrStride,
                                                           currRows, cols, lastColRows);
    }

    // vec 连续基础计算：PhiloxProduce（ctr 落 UB 中转）+ PhiloxConsumeVecCont（均匀分布转换 + 存储）
    template <int32_t VEC>
    __aicore__ inline void ComputeVecContinuousSimd(int64_t gmOffset, int64_t currElements, LocalTensor<T>& outputUb,
                                                    LocalTensor<float>& randomFloatUb)
    {
        constexpr uint32_t counterPerBatch = static_cast<uint32_t>(PhiloxInternal::ELE_CNT_B32_ONCE);
        constexpr uint32_t batchStride = counterPerBatch * NUM_4;
        uint32_t elemPerBatch = counterPerBatch * randNum_;

        uint32_t key[ALG_KEY_SIZE] = {0, 0};
        uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
        PhiloxInitKeyCounter(key, counter);

        uint32_t totalBatches = Ops::Base::CeilDiv(static_cast<uint32_t>(currElements), elemPerBatch);
        uint32_t fullBatches = (totalBatches > 0) ? (totalBatches - 1) : 0;

        uint32_t threadStride = elemPerBatch / VEC;
        uint64_t baseVecIdx = static_cast<uint64_t>(gmOffset / static_cast<int64_t>(VEC));
        uint32_t baseThread = static_cast<uint32_t>(baseVecIdx % totalThreads_);
        uint32_t baseRepeat = static_cast<uint32_t>(baseVecIdx / totalThreads_);

        __ubuf__ T* outputPtr = (__ubuf__ T*)outputUb.GetPhyAddr();
        __ubuf__ uint32_t* ctrBufPtr = (__ubuf__ uint32_t*)randomFloatUb.GetPhyAddr();

        asc_vf_call<PhiloxProduceVF<VEC, VEC == VEC_2 ? PhiloxInterleaveMode::PAIR : PhiloxInterleaveMode::QUAD>>(
            key[0], key[1], counter[0], counter[1], ctrBufPtr, fullBatches, batchStride, counterPerBatch, threadStride,
            baseThread, baseRepeat, currElements, static_cast<uint32_t>(randNum_));

        GetDerived().template PhiloxConsumeVecCont<VEC>(ctrBufPtr, outputPtr, fullBatches, batchStride, counterPerBatch,
                                                        elemPerBatch, currElements);
    }

    /*
     * vec 非连续基础计算：PhiloxProduce（ctr 落 UB 中转）+ PhiloxConsumeVecDisCont。
     * 行主序：行 = 一个分量段的输出（行宽 currRows），行数 = cols，尾行长度 lastColRows；
     * ctr 布局：第 batch 轮第 colIdx 行位于 batch * batchStride + colIdx * ctrStride（ctrStride = currRows）。
     */
    __aicore__ inline void ComputeVecDisContinuousSimd(int64_t gmOffset, int64_t currRows, int64_t cols,
                                                       int64_t lastColRows, LocalTensor<T>& outputUb,
                                                       LocalTensor<float>& randomFloatUb)
    {
        constexpr uint32_t counterPerBatch = static_cast<uint32_t>(PhiloxInternal::ELE_CNT_B32_ONCE);

        uint32_t key[ALG_KEY_SIZE] = {0, 0};
        uint32_t counter[ALG_COUNTER_SIZE] = {0, 0, 0, 0};
        PhiloxInitKeyCounter(key, counter);

        uint32_t totalBatches = Ops::Base::CeilDiv(static_cast<uint32_t>(currRows), counterPerBatch);
        uint32_t fullBatches = (totalBatches > 0) ? (totalBatches - 1) : 0;

        uint32_t baseThread = static_cast<uint32_t>(gmOffset % totalThreads_);
        uint32_t baseRepeat = static_cast<uint32_t>(gmOffset / totalThreads_ / randNum_);

        __ubuf__ T* outputPtr = (__ubuf__ T*)outputUb.GetPhyAddr();
        __ubuf__ uint32_t* ctrBufPtr = (__ubuf__ uint32_t*)randomFloatUb.GetPhyAddr();

        asc_vf_call<PhiloxProduceVF<1, PhiloxInterleaveMode::NONE>>(
            key[0], key[1], counter[0], counter[1], ctrBufPtr, fullBatches, counterPerBatch, currRows, counterPerBatch,
            baseThread, baseRepeat, currRows, static_cast<uint32_t>(randNum_));

        GetDerived().PhiloxConsumeVecDisCont(ctrBufPtr, outputPtr, fullBatches, counterPerBatch, currRows, currRows,
                                             cols, lastColRows);
    }

    // CopyIn：基础功能无输入，空实现；有输入的算子重载为真实搬运
    __aicore__ inline void CopyInVecContinuous(int64_t gmOffset, int64_t currElements)
    {
        (void)(gmOffset);
        (void)(currElements);
    };

    __aicore__ inline void CopyInVecDisContinuous(int64_t gmOffset, int64_t currRows, int64_t cols, int64_t lastColRows)
    {
        (void)(gmOffset);
        (void)(currRows);
        (void)(cols);
        (void)(lastColRows);
    };

    // 基础计算：Alloc outputUb → Produce → Consume → EnQue（均匀分布结果 Cast<T> 写 outputUb）
    __aicore__ inline void ComputeVecContinuous(int64_t gmOffset, int64_t currElements)
    {
        LocalTensor<T> outputUb = outputQue_.template AllocTensor<T>();
        LocalTensor<float> randomFloatUb = randomFloatBuf_.template Get<float>();
        switch (vec_) {
            case VEC_8:
                ComputeVecContinuousSimd<static_cast<int32_t>(VEC_8)>(gmOffset, currElements, outputUb, randomFloatUb);
                break;
            case VEC_4:
                ComputeVecContinuousSimd<static_cast<int32_t>(VEC_4)>(gmOffset, currElements, outputUb, randomFloatUb);
                break;
            case VEC_2:
                ComputeVecContinuousSimd<static_cast<int32_t>(VEC_2)>(gmOffset, currElements, outputUb, randomFloatUb);
                break;
            default:
                Duplicate(outputUb, static_cast<T>(0), currElements);
                break;
        }
        outputQue_.EnQue(outputUb);
    }

    __aicore__ inline void ComputeVecDisContinuous(int64_t gmOffset, int64_t currRows, int64_t cols,
                                                   int64_t lastColRows)
    {
        LocalTensor<T> outputUb = outputQue_.template AllocTensor<T>();
        LocalTensor<float> randomFloatUb = randomFloatBuf_.template Get<float>();

        ComputeVecDisContinuousSimd(gmOffset, currRows, cols, lastColRows, outputUb, randomFloatUb);

        outputQue_.EnQue(outputUb);
    }

    __aicore__ inline void CopyOutVecContinuous(int64_t gmOffset, int64_t currElements)
    {
        LocalTensor<T> outputUb = outputQue_.template DeQue<T>();

        DataCopyExtParams copyParamsY{static_cast<uint16_t>(1), static_cast<uint32_t>(currElements * sizeof(T)),
                                      static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
        DataCopyPad(yGm_[gmOffset], outputUb, copyParamsY);

        outputQue_.FreeTensor(outputUb);
    }

    __aicore__ inline void CopyOutVecDisContinuous(int64_t gmOffset, int64_t currRows, int64_t cols,
                                                   int64_t lastColRows)
    {
        LocalTensor<T> outputUb = outputQue_.template DeQue<T>();

        if (cols != 0) {
            DataCopyExtParams copyParamsY{
                static_cast<uint16_t>(cols), static_cast<uint32_t>(currRows * sizeof(T)), static_cast<uint32_t>(0),
                static_cast<uint32_t>((totalThreads_ - currRows) * sizeof(T)), static_cast<uint32_t>(0)};
            DataCopyPad(yGm_[gmOffset], outputUb, copyParamsY);
        }

        if (lastColRows != 0) {
            DataCopyExtParams copy1ParamsY{static_cast<uint16_t>(1), static_cast<uint32_t>(lastColRows * sizeof(T)),
                                           static_cast<uint32_t>(0), static_cast<uint32_t>(0),
                                           static_cast<uint32_t>(0)};
            DataCopyPad(yGm_[gmOffset + cols * totalThreads_], outputUb[cols * currRows], copy1ParamsY);
        }

        outputQue_.FreeTensor(outputUb);
    }

    // 基础分片循环：vec 连续（clamp 形式，尾核/尾片收窄）
    __aicore__ inline void ProcessVecContinuous(const TILING_DATA* tilingData)
    {
        int64_t gmOffset = blockIdx_ * tilingData->perCoreElements;
        int64_t coreEnd = gmOffset + tilingData->perCoreElements;
        if (coreEnd > outputSize_) {
            coreEnd = outputSize_;
        }

        int64_t ttPeriod = totalThreads_ * vec_;
        int64_t ttRemain = ttPeriod - (gmOffset % ttPeriod);

        while (gmOffset < coreEnd) {
            int64_t currElements = tilingData->ubFactorElements;
            if (coreEnd - gmOffset < currElements) {
                currElements = coreEnd - gmOffset;
            }
            if (ttRemain < currElements) {
                currElements = ttRemain;
            }

            GetDerived().CopyInVecContinuous(gmOffset, currElements);
            ComputeVecContinuous(gmOffset, currElements);
            GetDerived().CopyOutVecContinuous(gmOffset, currElements);

            gmOffset += currElements;
            ttRemain -= currElements;
            if (ttRemain == 0) {
                ttRemain = ttPeriod;
            }
        }
    }

    // 基础分片循环：vec 非连续（行主序叙事：一行 = 一段连续内存 = 一个 philox 分量段的输出，
    //   行数 = randNum，尾轮行数收窄；竖向为列，同列相邻元素在内存中相距 totalThreads，总列数 = 完整行的长度）。
    //   循环内：cols = 本次处理的行数（分量段数）；currRows = 本次处理的列数（每行元素数）；
    //   lastColRows = 最后一行的长度（本次窗口内）。
    // rowOffset：列索引（计数器域）；gmOffset：当前分片首元素的 GM 偏移（数据域），
    //   gmOffset = roundIdx*T*randNum_ + rowOffset%T，roundIdx = rowOffset/T
    __aicore__ inline void ProcessVecDisContinuous(const TILING_DATA* tilingData)
    {
        int64_t rowOffset = blockIdx_ * tilingData->perCoreRows;
        int64_t coreEnd = rowOffset + tilingData->perCoreRows;
        if (coreEnd > tilingData->totalRows) {
            coreEnd = tilingData->totalRows;
        }
        int64_t ttRemain = totalThreads_ - (rowOffset % totalThreads_);
        int64_t gmOffset = (rowOffset / totalThreads_) * totalThreads_ * randNum_ + (rowOffset % totalThreads_);

        while (rowOffset < coreEnd) {
            int64_t currRows = tilingData->ubFactorRows;
            if (coreEnd - rowOffset < currRows) {
                currRows = coreEnd - rowOffset;
            }
            if (ttRemain < currRows) {
                currRows = ttRemain;
            }
            int64_t ySizeofT = static_cast<int64_t>(sizeof(T));
            // 行对齐元素数须同时满足两类行的 32B 对齐：输出行（ySizeofT 字节/元素）与
            // ctr/rand 行（1 个 uint32 随机字/元素）；该粒度须整除 tiling 分 UB 粒度，
            // 保证 ceil 后 currRows 不越出按 ubFactor 预算的 buffer 容量
            int64_t rowAlignElems = (RANDOM_ALIGN_32 / ySizeofT > NUM_8) ? (RANDOM_ALIGN_32 / ySizeofT) : NUM_8;
            currRows = Ops::Base::CeilAlign(currRows, rowAlignElems);
            int64_t cols = (outputSize_ - gmOffset) / totalThreads_;
            int64_t lastColRows = (outputSize_ - gmOffset) % totalThreads_;
            if (cols >= randNum_) {
                cols = randNum_;
                lastColRows = 0;
            } else {
                if (lastColRows >= currRows) {
                    cols++;
                    lastColRows = 0;
                }
            }
            GetDerived().CopyInVecDisContinuous(gmOffset, currRows, cols, lastColRows);
            ComputeVecDisContinuous(gmOffset, currRows, cols, lastColRows);
            GetDerived().CopyOutVecDisContinuous(gmOffset, currRows, cols, lastColRows);

            rowOffset += currRows;
            gmOffset += currRows;
            ttRemain -= currRows;
            if (ttRemain == 0) {
                ttRemain = totalThreads_;
                gmOffset += totalThreads_ * (randNum_ - 1);
            }
        }
    }

    TPipe* pipe_ = nullptr;
    GlobalTensor<T> yGm_;
    __gm__ T* yBasePtr_ = nullptr; // y 原始基址（split 块间基址推进用）

    TQue<QuePosition::VECOUT, NUM_2> outputQue_;
    TBuf<TPosition::VECCALC> randomFloatBuf_;
    TBuf<TPosition::VECCALC> splitTableBuf_; // split 块表（RandomSimdSplitBlock 数组）

    int64_t blockIdx_ = 0;
    int64_t outputSize_ = 0;
    int64_t totalThreads_ = 0;
    int64_t vec_ = 0;
    int64_t randNum_ = 0;
    int64_t realSeed_ = 0;
    int64_t realOffset_ = 0;
};

} // namespace RandomSimdBase

#endif // RANDOM_KERNEL_SIMD_BASE_H
