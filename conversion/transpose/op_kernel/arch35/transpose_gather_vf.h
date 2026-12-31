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
 * \file transpose_gather_vf.h
 * \brief gather Kernel 向量函数（VF）集合：索引相位判断、索引生成与 gather 执行
 *
 * 包含两部分：
 *   - 索引相位判断与索引生成：按输出轴尺寸做混合进制展开，计算输入 UB 中的线性元素偏移；
 *     4 相位（主块 / 输入尾 / 输出尾 / 双尾）各自使用独立、互不重叠的索引槽，
 *     Process 在进入主循环前按可达相位预生成，避免运行中重算或切换槽位；
 *   - gather 执行单元：在 UB 内按预生成索引从输入槽收集元素并写入输出槽，
 *     索引按输出视图展开（最多 4 维），基址偏移由 Host 轴布局推导出的输入步长给出；
 *     每个 VF 调用按 VREG 容量分 burst，尾部元素由 Mask 精确掩码；
 *     根据输出切分轴数量选择 0~3 层轴展开，轴展开只改变索引偏移，不改变搬运计划。
 */
#ifndef KERNEL_TRANSPOSE_GATHER_VF_H_
#define KERNEL_TRANSPOSE_GATHER_VF_H_

#include <cstdint>
#include "op_kernel/platform_util.h"
#include "transpose_base.h"
#include "transpose_gather_traits.h"

namespace Transpose {
namespace NsTransposeGather {
using namespace AscendC;

// 判断给定相位在当前 block 轴布局下是否可达：
// 主块相位始终可达；输入尾相位要求存在输入尾块；输出尾相位要求存在输出尾块；
// 双尾相位要求输入/输出尾块同时存在（通常发生在同一轴同时切分输入/输出时）。
__aicore__ inline bool IsTailPhaseReachable(int8_t phaseId, bool hasInTail, bool hasOutTail)
{
    if (phaseId == GATHER_PHASE_IN_TAIL) {
        return hasInTail;
    }
    if (phaseId == GATHER_PHASE_OUT_TAIL) {
        return hasOutTail;
    }
    if (phaseId == GATHER_PHASE_BOTH_TAIL) {
        return hasInTail && hasOutTail;
    }
    return phaseId == GATHER_PHASE_MAIN;
}

template <typename T>
struct GatherIndexVf {
    using DATraits = DiscreteAccessTraits<T, (sizeof(T) == sizeof(int64_t))>;
    using RangeType_ = typename DATraits::RangeType;

    // 1D 索引生成：输出只有一个切分维度，线性索引 = lane 序号 * 该轴输入步长。
    // loopCnt 覆盖最后一个不足/等于 VREG 宽度的 burst，末尾由 mask 精确控制有效 lane。
    static __simd_vf__ inline void GenIndex4Dim1VF(__ubuf__ RangeType_* idxAddr, uint16_t loopCnt, uint32_t lastDimSize,
                                                   RangeType_ lastDimInOffset)
    {
        Reg::RegTensor<RangeType_> srcReg;
        Reg::RegTensor<RangeType_> dstReg;
        Reg::MaskReg mask;
        Reg::Arange(srcReg, 0);
        for (uint16_t burstIndex = 0; burstIndex < loopCnt; ++burstIndex) {
            mask = Reg::UpdateMask<RangeType_>(lastDimSize);
            Reg::Muls(dstReg, srcReg, lastDimInOffset, mask);
            Reg::StoreAlign(idxAddr + burstIndex * DATraits::IDX_VREG_ELEMS, dstReg, mask);
            Reg::Adds(srcReg, srcReg, DATraits::IDX_VREG_ELEMS, mask);
        }
    }

    // 2D 索引生成：输出切分轴为 2，轴序为 [last2nd, last]。
    // 首 VREG 用线性序号除以末轴尺寸得到各 lane 的轴坐标，再点乘输入步长得到索引；
    // 后续 VREG 以 lastDimInc/last2ndDimInc 表示线性序号增加一个 VREG 宽度时
    // 各轴坐标的增量，处理末轴回绕并把进位累加到第二维，避免循环内做除法。
    static __simd_vf__ inline void GenIndex4Dim2VF(__ubuf__ RangeType_* idxAddr, uint16_t loopCnt,
                                                   uint32_t tailElemCount, uint32_t lastDimSize,
                                                   RangeType_ lastDimInOffset, uint32_t last2ndDimSize,
                                                   RangeType_ last2ndDimInOffset, RangeType_ lastDimInc,
                                                   RangeType_ last2ndDimInc)
    {
        Reg::RegTensor<RangeType_> linearIndexReg;
        Reg::RegTensor<RangeType_> lastAxisCoordReg;
        Reg::RegTensor<RangeType_> scratchReg;
        Reg::RegTensor<RangeType_> last2ndAxisCoordReg;
        Reg::RegTensor<RangeType_> indexOutReg;
        Reg::MaskReg allLanesMask = Reg::CreateMask<RangeType_, Reg::MaskPattern::ALL>();
        // 首 VREG：把 0..VL-1 的线性序号拆成末轴/倒数第二轴坐标。
        Reg::Arange(linearIndexReg, 0);
        Reg::Duplicate(lastAxisCoordReg, lastDimSize);
        Reg::Div(scratchReg, linearIndexReg, lastAxisCoordReg, allLanesMask);
        Reg::Move(last2ndAxisCoordReg, scratchReg);
        Reg::Mul(scratchReg, scratchReg, lastAxisCoordReg, allLanesMask);
        Reg::Sub(lastAxisCoordReg, linearIndexReg, scratchReg, allLanesMask);
        Reg::Muls(scratchReg, lastAxisCoordReg, lastDimInOffset, allLanesMask);
        Reg::Muls(indexOutReg, last2ndAxisCoordReg, last2ndDimInOffset, allLanesMask);
        Reg::Add(indexOutReg, indexOutReg, scratchReg, allLanesMask);
        Reg::StoreAlign(idxAddr, indexOutReg, allLanesMask);

        // 后续 VREG：按增量推进坐标并处理各轴回绕/进位。
        Reg::MaskReg tailLanesMask;
        Reg::MaskReg wrapMask;
        Reg::RegTensor<RangeType_> zeroConstReg;
        Reg::RegTensor<RangeType_> oneConstReg;
        Reg::RegTensor<RangeType_> carryReg;
        Reg::Duplicate(zeroConstReg, 0);
        Reg::Duplicate(oneConstReg, 1);
        for (uint16_t burstIndex = 0; burstIndex < loopCnt; ++burstIndex) {
            tailLanesMask = Reg::UpdateMask<RangeType_>(tailElemCount);
            Reg::Adds(lastAxisCoordReg, lastAxisCoordReg, lastDimInc, tailLanesMask);
            Reg::Compares<RangeType_, CMPMODE::GE>(wrapMask, lastAxisCoordReg, lastDimSize, tailLanesMask);
            Reg::Select(carryReg, oneConstReg, zeroConstReg, wrapMask);
            Reg::Muls(scratchReg, carryReg, lastDimSize, tailLanesMask);
            Reg::Sub(lastAxisCoordReg, lastAxisCoordReg, scratchReg, tailLanesMask);
            Reg::Adds(last2ndAxisCoordReg, last2ndAxisCoordReg, last2ndDimInc, tailLanesMask);
            Reg::Add(last2ndAxisCoordReg, last2ndAxisCoordReg, carryReg, tailLanesMask);
            Reg::Muls(scratchReg, lastAxisCoordReg, lastDimInOffset, tailLanesMask);
            Reg::Muls(indexOutReg, last2ndAxisCoordReg, last2ndDimInOffset, tailLanesMask);
            Reg::Add(indexOutReg, indexOutReg, scratchReg, tailLanesMask);
            Reg::StoreAlign(idxAddr + (burstIndex + 1) * DATraits::IDX_VREG_ELEMS, indexOutReg, tailLanesMask);
        }
    }

    // 3D 索引生成：输出切分轴为 3，轴序为 [last3rd, last2nd, last]。
    // 首 VREG 逐级除法/取模得到三个轴坐标并加权求和；后续 VREG 按各轴增量推进，
    // 末轴回绕进位到第二维，第二维回绕再进位到第三维，保持与首 VREG 一致。
    static __simd_vf__ inline void GenIndex4Dim3VF(__ubuf__ RangeType_* idxAddr, uint16_t loopCnt,
                                                   uint32_t tailElemCount, uint32_t lastDimSize,
                                                   RangeType_ lastDimInOffset, uint32_t last2ndDimSize,
                                                   RangeType_ last2ndDimInOffset, uint32_t last3rdDimSize,
                                                   RangeType_ last3rdDimInOffset, RangeType_ lastDimInc,
                                                   RangeType_ last2ndDimInc, RangeType_ last3rdDimInc)
    {
        Reg::RegTensor<RangeType_> linearIndexReg;
        Reg::RegTensor<RangeType_> lastAxisCoordReg;
        Reg::RegTensor<RangeType_> scratchReg;
        Reg::RegTensor<RangeType_> last2ndAxisCoordReg;
        Reg::RegTensor<RangeType_> scratch2Reg;
        Reg::RegTensor<RangeType_> last3rdAxisCoordReg;
        Reg::RegTensor<RangeType_> indexOutReg;
        Reg::MaskReg allLanesMask = Reg::CreateMask<RangeType_, Reg::MaskPattern::ALL>();
        // 首 VREG：从线性序号依次解出 last / last2nd / last3rd 轴坐标。
        Reg::Arange(linearIndexReg, 0);
        Reg::Duplicate(lastAxisCoordReg, lastDimSize);
        Reg::Move(last3rdAxisCoordReg, lastAxisCoordReg);
        Reg::Div(scratchReg, linearIndexReg, lastAxisCoordReg, allLanesMask);
        Reg::Move(last2ndAxisCoordReg, scratchReg);
        Reg::Mul(scratchReg, scratchReg, lastAxisCoordReg, allLanesMask);
        Reg::Sub(lastAxisCoordReg, linearIndexReg, scratchReg, allLanesMask);
        Reg::Duplicate(scratch2Reg, last2ndDimSize);
        Reg::Mul(last3rdAxisCoordReg, last3rdAxisCoordReg, scratch2Reg, allLanesMask);
        Reg::Div(scratchReg, last2ndAxisCoordReg, scratch2Reg, allLanesMask);
        Reg::Mul(scratchReg, scratchReg, scratch2Reg, allLanesMask);
        Reg::Sub(last2ndAxisCoordReg, last2ndAxisCoordReg, scratchReg, allLanesMask);
        Reg::Div(last3rdAxisCoordReg, linearIndexReg, last3rdAxisCoordReg, allLanesMask);
        Reg::Muls(scratchReg, lastAxisCoordReg, lastDimInOffset, allLanesMask);
        Reg::Muls(scratch2Reg, last2ndAxisCoordReg, last2ndDimInOffset, allLanesMask);
        Reg::Muls(indexOutReg, last3rdAxisCoordReg, last3rdDimInOffset, allLanesMask);
        Reg::Add(indexOutReg, indexOutReg, scratchReg, allLanesMask);
        Reg::Add(indexOutReg, indexOutReg, scratch2Reg, allLanesMask);
        Reg::StoreAlign(idxAddr, indexOutReg, allLanesMask);

        // 后续 VREG：按轴增量迭代更新坐标并处理逐级回绕进位。
        Reg::MaskReg tailLanesMask;
        Reg::MaskReg wrapMask;
        Reg::RegTensor<RangeType_> zeroConstReg;
        Reg::RegTensor<RangeType_> oneConstReg;
        Reg::RegTensor<RangeType_> carryReg;
        Reg::Duplicate(zeroConstReg, 0);
        Reg::Duplicate(oneConstReg, 1);
        for (uint16_t burstIndex = 0; burstIndex < loopCnt; ++burstIndex) {
            tailLanesMask = Reg::UpdateMask<RangeType_>(tailElemCount);
            Reg::Adds(lastAxisCoordReg, lastAxisCoordReg, lastDimInc, tailLanesMask);
            Reg::Compares<RangeType_, CMPMODE::GE>(wrapMask, lastAxisCoordReg, lastDimSize, tailLanesMask);
            Reg::Select(carryReg, oneConstReg, zeroConstReg, wrapMask);
            Reg::Muls(scratchReg, carryReg, lastDimSize, tailLanesMask);
            Reg::Sub(lastAxisCoordReg, lastAxisCoordReg, scratchReg, tailLanesMask);
            Reg::Adds(carryReg, carryReg, last2ndDimInc, tailLanesMask);
            Reg::Add(last2ndAxisCoordReg, last2ndAxisCoordReg, carryReg, tailLanesMask);
            Reg::Compares<RangeType_, CMPMODE::GE>(wrapMask, last2ndAxisCoordReg, last2ndDimSize, tailLanesMask);
            Reg::Select(carryReg, oneConstReg, zeroConstReg, wrapMask);
            Reg::Muls(scratchReg, carryReg, last2ndDimSize, tailLanesMask);
            Reg::Sub(last2ndAxisCoordReg, last2ndAxisCoordReg, scratchReg, tailLanesMask);
            Reg::Adds(last3rdAxisCoordReg, last3rdAxisCoordReg, last3rdDimInc, tailLanesMask);
            Reg::Add(last3rdAxisCoordReg, last3rdAxisCoordReg, carryReg, tailLanesMask);
            Reg::Muls(scratchReg, lastAxisCoordReg, lastDimInOffset, tailLanesMask);
            Reg::Muls(scratch2Reg, last2ndAxisCoordReg, last2ndDimInOffset, tailLanesMask);
            Reg::Muls(indexOutReg, last3rdAxisCoordReg, last3rdDimInOffset, tailLanesMask);
            Reg::Add(indexOutReg, indexOutReg, scratchReg, tailLanesMask);
            Reg::Add(indexOutReg, indexOutReg, scratch2Reg, tailLanesMask);
            Reg::StoreAlign(idxAddr + (burstIndex + 1) * DATraits::IDX_VREG_ELEMS, indexOutReg, tailLanesMask);
        }
    }

    // 4D 索引生成：输出切分轴为 4，轴序为 [last4th, last3rd, last2nd, last]。
    // 首 VREG 逐级取模解出四维坐标；后续 VREG 以各轴增量推进并逐级回绕进位，
    // 最后按各轴输入步长加权求和得到 gather 所需的 UB 线性索引。
    static __simd_vf__ inline void GenIndex4Dim4VF(__ubuf__ RangeType_* idxAddr, uint16_t loopCnt,
                                                   uint32_t tailElemCount, uint32_t lastDimSize,
                                                   RangeType_ lastDimInOffset, uint32_t last2ndDimSize,
                                                   RangeType_ last2ndDimInOffset, uint32_t last3rdDimSize,
                                                   RangeType_ last3rdDimInOffset, RangeType_ last4thDimInOffset,
                                                   RangeType_ lastDimInc, RangeType_ last2ndDimInc,
                                                   RangeType_ last3rdDimInc, RangeType_ last4thDimInc)
    {
        Reg::RegTensor<RangeType_> linearIndexReg;
        Reg::RegTensor<RangeType_> lastAxisCoordReg;
        Reg::RegTensor<RangeType_> scratchReg;
        Reg::RegTensor<RangeType_> last2ndAxisCoordReg;
        Reg::RegTensor<RangeType_> scratch2Reg;
        Reg::RegTensor<RangeType_> last3rdAxisCoordReg;
        Reg::RegTensor<RangeType_> last4thAxisCoordReg;
        Reg::RegTensor<RangeType_> indexOutReg;
        Reg::MaskReg allLanesMask = Reg::CreateMask<RangeType_, Reg::MaskPattern::ALL>();
        // 首 VREG：从线性序号逐级解出 last / last2nd / last3rd / last4th 坐标。
        Reg::Arange(linearIndexReg, 0);
        Reg::Duplicate(lastAxisCoordReg, lastDimSize);
        Reg::Div(scratchReg, linearIndexReg, lastAxisCoordReg, allLanesMask);
        Reg::Move(last2ndAxisCoordReg, scratchReg);
        Reg::Mul(scratchReg, scratchReg, lastAxisCoordReg, allLanesMask);
        Reg::Sub(lastAxisCoordReg, linearIndexReg, scratchReg, allLanesMask);
        Reg::Duplicate(scratch2Reg, last2ndDimSize);
        Reg::Div(scratchReg, last2ndAxisCoordReg, scratch2Reg, allLanesMask);
        Reg::Move(last3rdAxisCoordReg, scratchReg);
        Reg::Mul(scratchReg, scratchReg, scratch2Reg, allLanesMask);
        Reg::Sub(last2ndAxisCoordReg, last2ndAxisCoordReg, scratchReg, allLanesMask);
        Reg::Duplicate(scratch2Reg, last3rdDimSize);
        Reg::Div(scratchReg, last3rdAxisCoordReg, scratch2Reg, allLanesMask);
        Reg::Move(last4thAxisCoordReg, scratchReg);
        Reg::Mul(scratchReg, scratchReg, scratch2Reg, allLanesMask);
        Reg::Sub(last3rdAxisCoordReg, last3rdAxisCoordReg, scratchReg, allLanesMask);
        // 各轴坐标加权到输入 UB 线性索引（各轴偏移为输入视角下的步长）。
        Reg::Muls(scratchReg, lastAxisCoordReg, lastDimInOffset, allLanesMask);
        Reg::Muls(scratch2Reg, last2ndAxisCoordReg, last2ndDimInOffset, allLanesMask);
        Reg::Muls(indexOutReg, last3rdAxisCoordReg, last3rdDimInOffset, allLanesMask);
        Reg::Add(indexOutReg, indexOutReg, scratchReg, allLanesMask);
        Reg::Add(indexOutReg, indexOutReg, scratch2Reg, allLanesMask);
        Reg::Muls(scratchReg, last4thAxisCoordReg, last4thDimInOffset, allLanesMask);
        Reg::Add(indexOutReg, indexOutReg, scratchReg, allLanesMask);
        Reg::StoreAlign(idxAddr, indexOutReg, allLanesMask);

        // 后续 VREG：四维坐标按增量推进，任一维回绕即向高维进位。
        Reg::MaskReg tailLanesMask;
        Reg::MaskReg wrapMask;
        Reg::RegTensor<RangeType_> zeroConstReg;
        Reg::RegTensor<RangeType_> oneConstReg;
        Reg::RegTensor<RangeType_> carryReg;
        Reg::Duplicate(zeroConstReg, 0);
        Reg::Duplicate(oneConstReg, 1);
        for (uint16_t burstIndex = 0; burstIndex < loopCnt; ++burstIndex) {
            tailLanesMask = Reg::UpdateMask<RangeType_>(tailElemCount);
            Reg::Adds(lastAxisCoordReg, lastAxisCoordReg, lastDimInc, tailLanesMask);
            Reg::Compares<RangeType_, CMPMODE::GE>(wrapMask, lastAxisCoordReg, lastDimSize, tailLanesMask);
            Reg::Select(carryReg, oneConstReg, zeroConstReg, wrapMask);
            Reg::Muls(scratchReg, carryReg, lastDimSize, tailLanesMask);
            Reg::Sub(lastAxisCoordReg, lastAxisCoordReg, scratchReg, tailLanesMask);
            Reg::Adds(carryReg, carryReg, last2ndDimInc, tailLanesMask);
            Reg::Add(last2ndAxisCoordReg, last2ndAxisCoordReg, carryReg, tailLanesMask);
            Reg::Compares<RangeType_, CMPMODE::GE>(wrapMask, last2ndAxisCoordReg, last2ndDimSize, tailLanesMask);
            Reg::Select(carryReg, oneConstReg, zeroConstReg, wrapMask);
            Reg::Muls(scratchReg, carryReg, last2ndDimSize, tailLanesMask);
            Reg::Sub(last2ndAxisCoordReg, last2ndAxisCoordReg, scratchReg, tailLanesMask);
            Reg::Adds(carryReg, carryReg, last3rdDimInc, tailLanesMask);
            Reg::Add(last3rdAxisCoordReg, last3rdAxisCoordReg, carryReg, tailLanesMask);
            Reg::Compares<RangeType_, CMPMODE::GE>(wrapMask, last3rdAxisCoordReg, last3rdDimSize, tailLanesMask);
            Reg::Select(carryReg, oneConstReg, zeroConstReg, wrapMask);
            Reg::Muls(scratchReg, carryReg, last3rdDimSize, tailLanesMask);
            Reg::Sub(last3rdAxisCoordReg, last3rdAxisCoordReg, scratchReg, tailLanesMask);
            Reg::Adds(carryReg, carryReg, last4thDimInc, tailLanesMask);
            Reg::Add(last4thAxisCoordReg, last4thAxisCoordReg, carryReg, tailLanesMask);
            Reg::Muls(scratchReg, lastAxisCoordReg, lastDimInOffset, tailLanesMask);
            Reg::Muls(scratch2Reg, last2ndAxisCoordReg, last2ndDimInOffset, tailLanesMask);
            Reg::Muls(indexOutReg, last3rdAxisCoordReg, last3rdDimInOffset, tailLanesMask);
            Reg::Add(indexOutReg, indexOutReg, scratchReg, tailLanesMask);
            Reg::Add(indexOutReg, indexOutReg, scratch2Reg, tailLanesMask);
            Reg::Muls(scratchReg, last4thAxisCoordReg, last4thDimInOffset, tailLanesMask);
            Reg::Add(indexOutReg, indexOutReg, scratchReg, tailLanesMask);
            Reg::StoreAlign(idxAddr + (burstIndex + 1) * DATraits::IDX_VREG_ELEMS, indexOutReg, tailLanesMask);
        }
    }
};

template <typename T>
struct GatherDataVf {
    using DATraits = DiscreteAccessTraits<T, (sizeof(T) == sizeof(int64_t))>;
    using RangeType_ = typename DATraits::RangeType;
    using IdxType_ = typename DATraits::IdxType;
    using CastType_ = typename DATraits::CastType;
    using MaskType_ = typename DATraits::MaskType;

    // 单 burst 场景（输出切分轴为 0）：索引寄存器已包含完整 UB 内偏移，
    // 直接按掩码执行一次 gather 并按 pack 分布写回输出 UB。
    static __simd_callee__ inline void GatherStoreBurst(__ubuf__ T* xInUbAddr, __ubuf__ CastType_* xOutCastUbAddr,
                                                        Reg::RegTensor<RangeType_>& baseIndexReg,
                                                        Reg::RegTensor<CastType_, DATraits::REG_TRAIT>& gatherValueReg,
                                                        Reg::MaskReg& storeMask)
    {
        Reg::Gather(gatherValueReg, xInUbAddr, (Reg::RegTensor<IdxType_>&)baseIndexReg, storeMask);
        Reg::StoreAlign<CastType_, DATraits::STORE_DIST>(xOutCastUbAddr, gatherValueReg, storeMask);
    }

    // 带轴偏移的 gather：在同一条索引基值上叠加本输出行/轴块的输入步长偏移，
    // 再按有效元素掩码 gather 到目标输出切片；索引寄存器可在循环中复用。
    static __simd_callee__ inline void GatherStoreVF(__ubuf__ T* xInUbAddr, __ubuf__ CastType_* xOutCastUbAddr,
                                                     Reg::RegTensor<RangeType_>& baseIndexReg,
                                                     Reg::RegTensor<RangeType_>& shiftedIndexReg,
                                                     Reg::RegTensor<CastType_, DATraits::REG_TRAIT>& gatherValueReg,
                                                     Reg::MaskReg& indexMask, Reg::MaskReg& storeMask,
                                                     RangeType_ indexAxisOffset)
    {
        Reg::Adds(shiftedIndexReg, baseIndexReg, indexAxisOffset, indexMask);
        Reg::Gather(gatherValueReg, xInUbAddr, (Reg::RegTensor<IdxType_>&)shiftedIndexReg, storeMask);
        Reg::StoreAlign<CastType_, DATraits::STORE_DIST>(xOutCastUbAddr, gatherValueReg, storeMask);
    }

    // 主 gather VF：
    //   LOOP_LEVEL=0：输出切分轴为 0，仅按 burst 连续 gather；
    //   LOOP_LEVEL=1/2/3：展开输出轴 0 / 轴 1+0 / 轴 2+1+0，按各轴 UB 输出尺寸
    //   逐行（或逐平面）叠加输入步长偏移，使同一份基础索引适配不同输出行位置。
    // 输入输出：
    //   idxAddr 指向本相位预生成索引槽（元素数按 VREG 对齐存储）；
    //   xInUbAddr 为本 block 输入 UB 槽，xOutUbAddr 为本 block 输出 UB 槽；
    //   maskValue 为本次 burst 有效元素数（尾块可能小于 VREG 宽度）；
    //   outLenAlign 为输出相邻行在 UB 内的元素步长（Host 下发/对齐后的行距）。
    template <int32_t LOOP_LEVEL>
    static __simd_vf__ inline void GatherDataVF(__ubuf__ T* xInUbAddr, __ubuf__ T* xOutUbAddr,
                                                __ubuf__ RangeType_* idxAddr, uint16_t burstLoopCount,
                                                uint32_t maskValue, uint32_t outLenAlign, uint16_t outAxis0Count,
                                                uint16_t outAxis1Count, uint16_t outAxis2Count,
                                                uint32_t outAxis0InputOffset, uint32_t outAxis1InputOffset,
                                                uint32_t outAxis2InputOffset)
    {
        Reg::RegTensor<CastType_, DATraits::REG_TRAIT> gatherValueReg;
        Reg::RegTensor<RangeType_> shiftedIndexReg;
        Reg::RegTensor<RangeType_> baseIndexReg;
        Reg::MaskReg indexMask;
        Reg::MaskReg storeMask;
        // 需要做轴偏移时，索引参与 Add 运算的通道全部有效（偏移本身按元素广播），
        // 存储掩码仍由 maskValue 控制，以便处理尾块。
        if constexpr (LOOP_LEVEL != GATHER_LOOP_LEVEL_0) {
            indexMask = Reg::CreateMask<RangeType_, Reg::MaskPattern::ALL>();
        }
        for (uint16_t burstIndex = 0; burstIndex < burstLoopCount; ++burstIndex) {
            storeMask = Reg::UpdateMask<MaskType_>(maskValue);
            Reg::LoadAlign(baseIndexReg, idxAddr + burstIndex * DATraits::CAST_VREG_ELEMS);
            if constexpr (LOOP_LEVEL == GATHER_LOOP_LEVEL_0) {
                __ubuf__ CastType_* xOutCastUbAddr = reinterpret_cast<__ubuf__ CastType_*>(
                    xOutUbAddr + burstIndex * DATraits::CAST_VREG_ELEMS);
                GatherStoreBurst(xInUbAddr, xOutCastUbAddr, baseIndexReg, gatherValueReg, storeMask);
            } else if constexpr (LOOP_LEVEL == GATHER_LOOP_LEVEL_1) {
                uint32_t outBlockIndex = 0;
                for (uint16_t axis0Index = 0; axis0Index < outAxis0Count; ++axis0Index) {
                    RangeType_ axis0Offset = static_cast<RangeType_>(axis0Index * outAxis0InputOffset);
                    __ubuf__ CastType_* xOutCastUbAddr = reinterpret_cast<__ubuf__ CastType_*>(
                        xOutUbAddr + outBlockIndex * outLenAlign + burstIndex * DATraits::CAST_VREG_ELEMS);
                    GatherStoreVF(xInUbAddr, xOutCastUbAddr, baseIndexReg, shiftedIndexReg, gatherValueReg, indexMask,
                                  storeMask, axis0Offset);
                    ++outBlockIndex;
                }
            } else if constexpr (LOOP_LEVEL == GATHER_LOOP_LEVEL_2) {
                uint32_t outBlockIndex = 0;
                for (uint16_t axis1Index = 0; axis1Index < outAxis1Count; ++axis1Index) {
                    RangeType_ axis1Offset = static_cast<RangeType_>(axis1Index * outAxis1InputOffset);
                    for (uint16_t axis0Index = 0; axis0Index < outAxis0Count; ++axis0Index) {
                        RangeType_ axis0Offset = static_cast<RangeType_>(axis0Index * outAxis0InputOffset);
                        __ubuf__ CastType_* xOutCastUbAddr = reinterpret_cast<__ubuf__ CastType_*>(
                            xOutUbAddr + outBlockIndex * outLenAlign + burstIndex * DATraits::CAST_VREG_ELEMS);
                        GatherStoreVF(xInUbAddr, xOutCastUbAddr, baseIndexReg, shiftedIndexReg, gatherValueReg,
                                      indexMask, storeMask, axis1Offset + axis0Offset);
                        ++outBlockIndex;
                    }
                }
            } else {
                uint32_t outBlockIndex = 0;
                for (uint16_t axis2Index = 0; axis2Index < outAxis2Count; ++axis2Index) {
                    RangeType_ axis2Offset = static_cast<RangeType_>(axis2Index * outAxis2InputOffset);
                    for (uint16_t axis1Index = 0; axis1Index < outAxis1Count; ++axis1Index) {
                        RangeType_ axis1Offset = static_cast<RangeType_>(axis1Index * outAxis1InputOffset);
                        for (uint16_t axis0Index = 0; axis0Index < outAxis0Count; ++axis0Index) {
                            RangeType_ axis0Offset = static_cast<RangeType_>(axis0Index * outAxis0InputOffset);
                            __ubuf__ CastType_* xOutCastUbAddr = reinterpret_cast<__ubuf__ CastType_*>(
                                xOutUbAddr + outBlockIndex * outLenAlign + burstIndex * DATraits::CAST_VREG_ELEMS);
                            GatherStoreVF(xInUbAddr, xOutCastUbAddr, baseIndexReg, shiftedIndexReg, gatherValueReg,
                                          indexMask, storeMask, axis2Offset + axis1Offset + axis0Offset);
                            ++outBlockIndex;
                        }
                    }
                }
            }
        }
    }
};

} // namespace NsTransposeGather
} // namespace Transpose

#endif // KERNEL_TRANSPOSE_GATHER_VF_H_
