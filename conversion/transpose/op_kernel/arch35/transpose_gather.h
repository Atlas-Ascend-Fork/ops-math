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
 * \file transpose_gather.h
 * \brief gather 模板 Kernel 主流程
 *
 * 设计要点：
 *   - 按核商余均衡分核（前 blkTailFactor 个核各多处理 1 个 block），核内用块游标
 *     按混合进制增量推进坐标与输入/输出 GM 地址，避免每块重新做除法取模；
 *   - UB 静态划分 2 份输入槽 + 2 份输出槽 + 1 段索引区，输入/输出槽各自通过
 *     Mutex 与 PIPE_MTE2/PIPE_V/PIPE_MTE3 形成双缓冲流水；
 *   - 4 个尾块相位（主块 / 输入尾 / 输出尾 / 双尾）的搬运计划和 UB 轴尺寸
 *     在首次进入相位时计算并缓存，同相位后续 block 直接复用；
 *   - 主循环前按可达相位一次性预生成索引槽（各槽 256B 对齐、互不重叠），
 *     运行中只切换相位槽偏移，不再重生成索引；
 *   - LoopMode 仅包裹单次 DataCopyPad，在 Mutex 保护区内按需 Set/Reset；
 *   - 输出行距、索引槽偏移、尾块尺寸等布局量全部由 Host 下发，Kernel 不做平台常数硬编码；
 *   - 搬入/搬出/LoopMode 计划由 Host 下发的轴布局/步长在 PreparePhase 中按相位构造一次并缓存，
 *     后续同相位 block 直接复用，避免热循环内重复拼装 DataCopyPad 参数。
 */
#ifndef KERNEL_TRANSPOSE_GATHER_H_
#define KERNEL_TRANSPOSE_GATHER_H_

#include "op_kernel/platform_util.h"
#include "transpose_base.h"
#include "transpose_gather_constants.h"
#include "transpose_gather_traits.h"
#include "transpose_gather_vf.h"

namespace Transpose {
namespace NsTransposeGather {

// 输入搬入计划：params 描述单个 UB 块内连续拷贝的 blockLen/stride，
// loop 描述外层轴通过硬件 LoopMode 完成的重复搬入；useRowPad 表示输入最内轴
// 是否需要行尾 pad（Normal 非紧凑搬入）。
struct CopyInPlan {
    DataCopyExtParams params{}; ///< 基础 DataCopyPad 参数（blockCount/blockLen/srcStride/dstStride）
    LoopModeParams loop{};      ///< 外层 loop1/loop2 的重复次数与源/目的步长
    bool useRowPad = false;     ///< 是否启用输入行尾 pad 布局
};

// 输出搬出计划：params 描述 UB->GM 的基础块拷贝，loop 描述输出外层轴重复搬出；
// 源步长按 Host 下发的 outRowPitchElems 对齐，避免多行写回时的 bank 冲突。
struct CopyOutPlan {
    DataCopyExtParams params{}; ///< 基础 DataCopyPad 参数（blockCount/blockLen/srcStride/dstStride）
    LoopModeParams loop{};      ///< 输出外层 loop1/loop2 的重复次数与源/目的步长
};

} // namespace NsTransposeGather

using namespace AscendC;
using namespace NsTransposeGather;

template <typename T>
class TransposeGather {
public:
    __aicore__ inline TransposeGather() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TransposeGatherTilingData* tilingData);
    __aicore__ inline void Process();

private:
    using DATraits = DiscreteAccessTraits<T, (sizeof(T) == sizeof(int64_t))>;
    using RangeType_ = typename DATraits::RangeType;

    // 单个尾块相位的可复用参数集：轴尺寸变化会导致搬入/搬出计划、输出轴循环
    // 和索引槽偏移不同，因此在首次进入该相位时构造并缓存，后续同相位 block 复用。
    struct PhaseParams {
        bool valid = false;               ///< 该相位参数是否已构造
        int32_t indexOffsetElems = 0;     ///< 本相位索引槽在索引区的起始元素偏移
        uint32_t outLen = 0;              ///< 输出块有效元素数
        uint32_t outLenAlign = 0;         ///< 输出相邻行 UB 内元素步长（行距）
        uint16_t outUbAxis0 = 1;          ///< 输出展开轴0的 UB 长度（Host 门禁 ≤65535）
        uint16_t outUbAxis1 = 1;          ///< 输出展开轴1的 UB 长度（Host 门禁 ≤65535）
        uint16_t outUbAxis2 = 1;          ///< 输出展开轴2的 UB 长度（Host 门禁 ≤65535）
        uint32_t outUbAxis0InROffset = 0; ///< 输出轴0相邻元素在输入 UB 的步长
        uint32_t outUbAxis1InROffset = 0; ///< 输出轴1相邻元素在输入 UB 的步长
        uint32_t outUbAxis2InROffset = 0; ///< 输出轴2相邻元素在输入 UB 的步长
        int32_t loop1StrideElems = 0;     ///< 输入 loop1 在 UB 内的元素步长
        CopyInPlan inPlan{};              ///< 本相位输入搬入计划
        CopyOutPlan outPlan{};            ///< 本相位输出搬出计划
    };

    // block 级多维游标：把本核起始 block 线性序号解码成各 block 轴坐标与
    // 输入/输出 GM 元素偏移；每次前进按混合进制进位，只更新发生变化的轴地址。
    struct BlkCursor {
        int8_t axisCount = 0;
        int64_t axisCoord[Transpose::TP_GATHER_MAX_AXIS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
        int64_t inAddr = 0;
        int64_t outAddr = 0;

        // 从 Host 下发的 block 轴尺寸与偏移表初始化游标：
        // 从内层轴（高下标）向外层轴逐级除/取模，得到各轴坐标与 in/out 起始偏移。
        __aicore__ inline void Init(const TransposeGatherTilingData* td, int64_t begIdx)
        {
            axisCount = td->blkAxesCnt;
            if (axisCount < 0) {
                axisCount = 0;
            }
            if (axisCount > Transpose::TP_GATHER_MAX_AXIS_NUM) {
                axisCount = Transpose::TP_GATHER_MAX_AXIS_NUM;
            }
            inAddr = 0;
            outAddr = 0;
            int64_t remainingIndex = begIdx;
            for (int8_t axisIndex = static_cast<int8_t>(axisCount - 1); axisIndex >= 0; --axisIndex) {
                const int64_t axisSize = td->blkAxes[axisIndex];
                if (axisSize <= 0) {
                    axisCoord[axisIndex] = 0;
                    continue;
                }
                const int64_t outerIndex = remainingIndex / axisSize;
                const int64_t axisValue = remainingIndex - outerIndex * axisSize;
                remainingIndex = outerIndex;
                axisCoord[axisIndex] = axisValue;
                inAddr += axisValue * td->blkAxesInAOffset[axisIndex];
                outAddr += axisValue * td->blkAxesOutAOffset[axisIndex];
            }
        }

        // 游标前进 1 个 block：从最内轴开始 +1，若未越界则累加该轴偏移并结束；
        // 若越界则回绕到 0 并减去该轴已累计的 (size-1) 步偏移，向更外层的轴进位。
        __aicore__ inline void Advance(const TransposeGatherTilingData* td)
        {
            for (int8_t axisIndex = static_cast<int8_t>(axisCount - 1); axisIndex >= 0; --axisIndex) {
                const int64_t axisSize = td->blkAxes[axisIndex];
                if (axisSize <= 0) {
                    continue;
                }
                ++axisCoord[axisIndex];
                if (axisCoord[axisIndex] < axisSize) {
                    inAddr += td->blkAxesInAOffset[axisIndex];
                    outAddr += td->blkAxesOutAOffset[axisIndex];
                    return;
                }
                axisCoord[axisIndex] = 0;
                inAddr -= (axisSize - 1) * td->blkAxesInAOffset[axisIndex];
                outAddr -= (axisSize - 1) * td->blkAxesOutAOffset[axisIndex];
            }
        }

        // 根据当前坐标刷新本次 block 是否落在输入/输出尾块轴上：
        // 当 Host 下发的 block 轴位置位于 UB 切分轴时，坐标到达该轴最后一个元素
        // 即表示该维度是尾块（尺寸被 Host 收缩后的 inTailFactor/outTailFactor）。
        __aicore__ inline void TailFlags(const TransposeGatherTilingData* td, bool& inTail, bool& outTail) const
        {
            inTail = false;
            outTail = false;
            const int8_t inCutAxisPos = td->blkInUbCutPos;
            if (inCutAxisPos >= 0 && inCutAxisPos < axisCount && inCutAxisPos < Transpose::TP_GATHER_MAX_AXIS_NUM) {
                inTail = (axisCoord[inCutAxisPos] == td->blkAxes[inCutAxisPos] - 1);
            }
            const int8_t outCutAxisPos = td->blkOutUbCutPos;
            if (outCutAxisPos >= 0 && outCutAxisPos < axisCount && outCutAxisPos < Transpose::TP_GATHER_MAX_AXIS_NUM) {
                outTail = (axisCoord[outCutAxisPos] == td->blkAxes[outCutAxisPos] - 1);
            }
        }
    };

    __aicore__ inline void GetCoreLoopRange();
    __aicore__ inline void ResetBaseUbAxes();
    __aicore__ inline void InitAxes();
    __aicore__ inline void ApplyPhaseTailAxes(int8_t phaseId);
    __aicore__ inline void BuildPhaseParams(int8_t phaseId);
    __aicore__ inline void PreparePhase(int8_t phaseId);
    __aicore__ inline void BuildCopyInPlan(PhaseParams& phaseParams);
    __aicore__ inline void BuildRowPadCopyInPlan(PhaseParams& phaseParams, uint32_t ubBlockBytes) const;
    __aicore__ inline void BuildCompactCopyInPlan(PhaseParams& phaseParams, uint32_t ubBlockBytes);
    __aicore__ inline void BuildCopyOutPlan(PhaseParams& phaseParams) const;
    __aicore__ inline void GetOutLoopAxes(PhaseParams& phaseParams) const;
    __aicore__ inline int32_t CalcUbAxesInOffset(int8_t axisIndex) const;
    __aicore__ inline int32_t CalcUbAxesOutOffset(int8_t axisIndex) const;
    __aicore__ inline void GetIndexDimParams(int8_t offsetFromLastAxis, uint32_t& axisSize,
                                             RangeType_& inputAxisOffset) const;
    __aicore__ inline void CalcIndexBurstPlan(uint32_t totalIndexCount, uint16_t& burstLoopCount,
                                              uint32_t& tailElemCount) const;
    __aicore__ inline void GenIndex4Dim1(int32_t globalIndexOffset);
    __aicore__ inline void GenIndex4Dim2(int32_t globalIndexOffset);
    __aicore__ inline void GenIndex4Dim3(int32_t globalIndexOffset);
    __aicore__ inline void GenIndex4Dim4(int32_t globalIndexOffset);
    __aicore__ inline void GenGatherIndex(int32_t globalIndexOffset);
    __aicore__ inline bool NeedsLoopMode(const LoopModeParams& params) const;
    __aicore__ inline void CopyIn(uint32_t bufferSlot, const PhaseParams& phaseParams);
    __aicore__ inline void CopyOut(uint32_t bufferSlot, const PhaseParams& phaseParams);
    __aicore__ inline void Compute(uint32_t bufferSlot, const PhaseParams& phaseParams);
    __aicore__ inline void PreGeneratePhaseIndexes();
    static __aicore__ inline int8_t PhaseIdFromTailFlags(bool inTail, bool outTail)
    {
        return static_cast<int8_t>((inTail ? GATHER_PHASE_BIT_IN_TAIL : 0) | (outTail ? GATHER_PHASE_BIT_OUT_TAIL : 0));
    }

private:
    static constexpr uint32_t GATHER_DATA_BLOCK_ELEMS = static_cast<uint32_t>(Ops::Base::GetUbBlockSize() / sizeof(T));

    uint32_t blockIdx_ = 0; ///< 当前核在 blockDim 中的序号（Host coreNum ≤4096）
    const TransposeGatherTilingData* tiling_ = nullptr; ///< Host 下发的 tiling 参数
    GlobalTensor<T> xGm_;                               ///< 输入 GM 张量
    GlobalTensor<T> yGm_;                               ///< 输出 GM 张量
    LocalTensor<T> xInSlot_[GATHER_BUFFER_COUNT];       ///< 输入双缓冲槽（2 份，按 slot 奇偶切换）
    LocalTensor<T> xOutSlot_[GATHER_BUFFER_COUNT];      ///< 输出双缓冲槽（2 份）
    LocalTensor<RangeType_> indexUbTensor_;             ///< 全相位预生成索引区（按相位槽偏移复用）

    int64_t blockBegin_ = 0;   ///< 本核 block 循环起始线性序号
    int64_t blockEnd_ = 0;     ///< 本核 block 循环结束线性序号（不含）
    int64_t blockInAddr_ = 0;  ///< 当前 block 输入 GM 起始元素偏移
    int64_t blockOutAddr_ = 0; ///< 当前 block 输出 GM 起始元素偏移
    int32_t inUbAxes_[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};  ///< 当前相位输入 UB 各轴长度
    int32_t outUbAxes_[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1}; ///< 当前相位输出 UB 各轴长度
    PhaseParams phaseParams_[GATHER_PHASE_COUNT]{};                  ///< 4 相位缓存参数
    bool hasInTail_ = false;                                         ///< 是否存在输入尾块相位
    bool hasOutTail_ = false;                                        ///< 是否存在输出尾块相位
    int32_t currentLoop1StrideElems_ = 0;                            ///< 当前相位输入 loop1 的 UB 元素步长
};

// 初始化：记录本核编号，按 Host 下发的槽大小静态切分 UB 的 2 个输入槽、
// 2 个输出槽与索引区，并绑定输入/输出 GM 地址。
// 槽位地址约定（均以元素计）：
//   xInSlot[0/1]  ：槽 0/1，起始偏移 0/1 * dataTensorSize；
//   xOutSlot[0/1] ：槽 2/3，起始偏移 (2+i) * dataTensorSize；
//   indexUbTensor ：槽 4 起，长度 indexTensorSize。
template <typename T>
__aicore__ inline void TransposeGather<T>::Init(GM_ADDR x, GM_ADDR y, const TransposeGatherTilingData* tilingData)
{
    AscendC::InitSocState();
    blockIdx_ = static_cast<uint32_t>(GetBlockIdx());
    tiling_ = tilingData;
    const uint32_t dataSize = tiling_->dataTensorSize;
    for (uint32_t slotIndex = 0; slotIndex < GATHER_BUFFER_COUNT; ++slotIndex) {
        xInSlot_[slotIndex] = LocalTensor<T>(TPosition::VECIN, slotIndex * dataSize, dataSize / sizeof(T));
        xOutSlot_[slotIndex] = LocalTensor<T>(TPosition::VECOUT, (GATHER_OUTPUT_BUFFER_BASE + slotIndex) * dataSize,
                                              dataSize / sizeof(T));
    }
    indexUbTensor_ = LocalTensor<RangeType_>(TPosition::VECCALC, GATHER_INDEX_BUFFER_BASE * dataSize,
                                             tiling_->indexTensorSize / sizeof(RangeType_));
    xGm_.SetGlobalBuffer((__gm__ T*)x);
    yGm_.SetGlobalBuffer((__gm__ T*)y);
}

// 商余均衡分核：Host 把总会话 block 数拆成 blkFactor（商）与 blkTailFactor（余数）。
// 前 blkTailFactor 个核各分 (商+1) 个连续 block，其余核各分商个 block；
// 本核由 blockIdx_ 映射为 [blockBegin_, blockEnd_) 的线性 block 区间。
template <typename T>
__aicore__ inline void TransposeGather<T>::GetCoreLoopRange()
{
    const int64_t baseBlocksPerCore = tiling_->blkFactor;
    const int64_t extraBlockCoreCount = tiling_->blkTailFactor;
    if (blockIdx_ < extraBlockCoreCount) {
        blockBegin_ = blockIdx_ * (baseBlocksPerCore + 1);
        blockEnd_ = blockBegin_ + baseBlocksPerCore + 1;
    } else {
        blockBegin_ = extraBlockCoreCount * (baseBlocksPerCore + 1) +
                      (blockIdx_ - extraBlockCoreCount) * baseBlocksPerCore;
        blockEnd_ = blockBegin_ + baseBlocksPerCore;
    }
}

// 从 Host 下发的基准轴状态恢复当前输入/输出 UB 轴数组：
// 有效 ubAxesCnt 个轴取 Host 值，其余轴补 1 以保持乘法/循环安全。
template <typename T>
__aicore__ inline void TransposeGather<T>::ResetBaseUbAxes()
{
    const int8_t ubAxisCount = (tiling_->ubAxesCnt > GATHER_MAX_UB_AXIS_NUM) ? GATHER_MAX_UB_AXIS_NUM :
                                                                               tiling_->ubAxesCnt;
    for (int8_t axisIndex = 0; axisIndex < GATHER_MAX_UB_AXIS_NUM; ++axisIndex) {
        inUbAxes_[axisIndex] = (axisIndex < ubAxisCount) ? tiling_->inUbAxes[axisIndex] : 1;
        outUbAxes_[axisIndex] = (axisIndex < ubAxisCount) ? tiling_->outUbAxes[axisIndex] : 1;
    }
}

// 初始化当前轴状态与相位缓存：
//   - 是否存在输入/输出尾块由切分轴位置与尾块尺寸共同决定；
//   - 清空所有相位缓存，后续按相位懒构造 PhaseParams。
template <typename T>
__aicore__ inline void TransposeGather<T>::InitAxes()
{
    ResetBaseUbAxes();
    hasInTail_ = (tiling_->blkInUbCutPos != GATHER_INVALID_CUT_POS) && (tiling_->inTailFactor > 0);
    hasOutTail_ = (tiling_->blkOutUbCutPos != GATHER_INVALID_CUT_POS) && (tiling_->outTailFactor > 0);
    for (int8_t phaseId = 0; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        phaseParams_[phaseId] = PhaseParams{};
    }
    currentLoop1StrideElems_ = 0;
}

// 计算输入 UB 中某轴（axisIndex）的相邻元素步长（元素数）：
// 该轴之后的更高维轴长度累乘；若该轴位于输入切分轴之前，说明搬运通过
// loop1（外层轴）展开，此时以对齐后的 loop1 行步长（或紧凑累乘值按 UB block 对齐）
// 作为基准，再乘入切分轴之前的中间轴长度。
template <typename T>
__aicore__ inline int32_t TransposeGather<T>::CalcUbAxesInOffset(int8_t axisIndex) const
{
    int32_t offsetElems = 1;
    const int8_t lastAxisIndex = static_cast<int8_t>(tiling_->ubAxesCnt - 1);
    if (axisIndex + 1 >= tiling_->inUbInCutPos) {
        for (int8_t innerAxis = axisIndex + 1; innerAxis < tiling_->ubAxesCnt; ++innerAxis) {
            offsetElems *= inUbAxes_[innerAxis] +
                           ((innerAxis == lastAxisIndex) ? static_cast<int32_t>(tiling_->inRowPadElems) : 0);
        }
    } else {
        for (int8_t innerAxis = tiling_->inUbInCutPos - 1; innerAxis < tiling_->ubAxesCnt; ++innerAxis) {
            offsetElems *= inUbAxes_[innerAxis] +
                           ((innerAxis == lastAxisIndex) ? static_cast<int32_t>(tiling_->inRowPadElems) : 0);
        }
        offsetElems = (currentLoop1StrideElems_ > 0) ?
                          currentLoop1StrideElems_ :
                          Ops::Base::CeilAlign(offsetElems, static_cast<int32_t>(GATHER_DATA_BLOCK_ELEMS));
        for (int8_t middleAxis = axisIndex + 1; middleAxis < tiling_->inUbInCutPos - 1; ++middleAxis) {
            offsetElems *= inUbAxes_[middleAxis];
        }
    }
    return offsetElems;
}

// 计算输出 UB 中某轴相邻元素的步长：输出 UB 按紧凑布局排列，直接累乘
// 该轴之后的所有输出 UB 轴长度即可（不涉及输入 rowPad/loopMode 步长）。
template <typename T>
__aicore__ inline int32_t TransposeGather<T>::CalcUbAxesOutOffset(int8_t axisIndex) const
{
    int32_t offsetElems = 1;
    for (int8_t innerAxis = axisIndex + 1; innerAxis < tiling_->ubAxesCnt; ++innerAxis) {
        offsetElems *= outUbAxes_[innerAxis];
    }
    return offsetElems;
}

// 按输出切分轴位置（outUbOutCutPos = 0/1/2/3）配置 gather VF 的轴展开参数：
// 切分轴数量为 1 时展开轴0；为 2 时展开轴1+轴0；为 3 时展开轴2+轴1+轴0。
// 各展开轴长度取自输出 UB 轴数组，输入步长由对应输入轴在 UB 内的布局算出。
template <typename T>
__aicore__ inline void TransposeGather<T>::GetOutLoopAxes(PhaseParams& phaseParams) const
{
    const int8_t cutAxisCount = tiling_->outUbOutCutPos;
    phaseParams.outUbAxis0 = 1;
    phaseParams.outUbAxis1 = 1;
    phaseParams.outUbAxis2 = 1;
    phaseParams.outUbAxis0InROffset = 0;
    phaseParams.outUbAxis1InROffset = 0;
    phaseParams.outUbAxis2InROffset = 0;
    if (cutAxisCount >= GATHER_DIM_COUNT_1 && cutAxisCount <= GATHER_DIM_COUNT_3) {
        phaseParams.outUbAxis0 = static_cast<uint16_t>(outUbAxes_[cutAxisCount - GATHER_DIM_COUNT_1]);
        phaseParams.outUbAxis0InROffset = CalcUbAxesInOffset(tiling_->ubPerm[cutAxisCount - GATHER_DIM_COUNT_1]);
    }
    if (cutAxisCount >= GATHER_DIM_COUNT_2 && cutAxisCount <= GATHER_DIM_COUNT_3) {
        phaseParams.outUbAxis1 = static_cast<uint16_t>(outUbAxes_[cutAxisCount - GATHER_DIM_COUNT_2]);
        phaseParams.outUbAxis1InROffset = CalcUbAxesInOffset(tiling_->ubPerm[cutAxisCount - GATHER_DIM_COUNT_2]);
    }
    if (cutAxisCount == GATHER_DIM_COUNT_3) {
        phaseParams.outUbAxis2 = static_cast<uint16_t>(outUbAxes_[GATHER_AXIS_INDEX_0]);
        phaseParams.outUbAxis2InROffset = CalcUbAxesInOffset(tiling_->ubPerm[GATHER_AXIS_INDEX_0]);
    }
}

// 构造本相位的输入搬入计划：按是否启用输入 rowPad 分派到对应布局构建器。
template <typename T>
__aicore__ inline void TransposeGather<T>::BuildCopyInPlan(PhaseParams& phaseParams)
{
    phaseParams.inPlan = CopyInPlan{};
    currentLoop1StrideElems_ = 0;
    const uint32_t ubBlockBytes = static_cast<uint32_t>(Ops::Base::GetUbBlockSize());
    if (tiling_->inRowPadElems > 0 && tiling_->ubAxesCnt >= GATHER_DIM_COUNT_2) {
        BuildRowPadCopyInPlan(phaseParams, ubBlockBytes);
        return;
    }
    BuildCompactCopyInPlan(phaseParams, ubBlockBytes);
}

// 行距 pad 路径（最内轴行尾补元素，使用 Normal 非紧凑搬入）：
// 以 [rows, cols] 为单块，blockLen=行有效字节、dstStride=行尾 pad 的 block 数，
// 外层轴通过硬件 LoopMode loop1/loop2 重复搬入，目的步长按 padded 行字节计算。
template <typename T>
__aicore__ inline void TransposeGather<T>::BuildRowPadCopyInPlan(PhaseParams& phaseParams, uint32_t ubBlockBytes) const
{
    CopyInPlan& plan = phaseParams.inPlan;
    const int32_t ubAxisCount = tiling_->ubAxesCnt;
    const int8_t lastAxisIndex = static_cast<int8_t>(ubAxisCount - GATHER_DIM_COUNT_1);
    const int32_t rowCols = inUbAxes_[lastAxisIndex];
    const int32_t rowCount = inUbAxes_[lastAxisIndex - GATHER_DIM_COUNT_1];
    const uint32_t rowBytes = static_cast<uint32_t>(rowCols) * static_cast<uint32_t>(sizeof(T));
    const uint32_t paddedRowBytes = (static_cast<uint32_t>(rowCols) + tiling_->inRowPadElems) *
                                    static_cast<uint32_t>(sizeof(T));
    plan.useRowPad = true;
    plan.params.blockCount = static_cast<uint16_t>(rowCount);
    plan.params.blockLen = rowBytes;
    if (rowCount > 1) {
        // 源侧相邻行按 Host 下发的原始行距跳转，目的侧跳过行尾 pad（以 32B block 为单位）。
        // arch35 DataCopyExtParams::srcStride/dstStride 为 int64_t：按 64 位 GM 字节差值赋值。
        const int64_t rowSrcStrideBytes = tiling_->inRowPadRowSrcStride * static_cast<int64_t>(sizeof(T));
        plan.params.srcStride = (rowSrcStrideBytes > static_cast<int64_t>(rowBytes)) ?
                                    (rowSrcStrideBytes - static_cast<int64_t>(rowBytes)) :
                                    0;
        plan.params.dstStride = (paddedRowBytes > rowBytes) ? static_cast<int64_t>(paddedRowBytes - rowBytes) /
                                                                  static_cast<int64_t>(ubBlockBytes) :
                                                              0;
    } else {
        plan.params.srcStride = 0;
        plan.params.dstStride = 0;
    }
    const int32_t outerAxis1Count = (lastAxisIndex >= GATHER_DIM_COUNT_2) ?
                                        inUbAxes_[lastAxisIndex - GATHER_DIM_COUNT_2] :
                                        1;
    const int32_t outerAxis2Count = (lastAxisIndex >= GATHER_DIM_COUNT_3) ?
                                        inUbAxes_[lastAxisIndex - GATHER_DIM_COUNT_3] :
                                        1;
    plan.loop.loop1Size = static_cast<uint32_t>(outerAxis1Count);
    plan.loop.loop2Size = static_cast<uint32_t>(outerAxis2Count);
    const int64_t loop1SrcStrideBytes = tiling_->inPadOuterSrcStride0 * static_cast<int64_t>(sizeof(T));
    const int64_t loop2SrcStrideBytes = tiling_->inPadOuterSrcStride1 * static_cast<int64_t>(sizeof(T));
    plan.loop.loop1SrcStride = (loop1SrcStrideBytes > 0) ? static_cast<uint64_t>(loop1SrcStrideBytes) : 0;
    plan.loop.loop2SrcStride = (loop2SrcStrideBytes > 0) ? static_cast<uint64_t>(loop2SrcStrideBytes) : 0;
    const uint32_t loop1DstBytes = static_cast<uint32_t>(rowCount) * paddedRowBytes;
    const uint32_t loop2DstBytes = static_cast<uint32_t>(outerAxis1Count) * loop1DstBytes;
    plan.loop.loop1DstStride = loop1DstBytes;
    plan.loop.loop2DstStride = loop2DstBytes;
    phaseParams.loop1StrideElems = 0;
}

// 普通紧凑布局：按切分轴数量把输入 UB 轴映射到基础块（轴0）与 loop1/loop2 外层轴。
template <typename T>
__aicore__ inline void TransposeGather<T>::BuildCompactCopyInPlan(PhaseParams& phaseParams, uint32_t ubBlockBytes)
{
    CopyInPlan& plan = phaseParams.inPlan;
    const int8_t cutAxisCount = tiling_->inUbInCutPos;
    int32_t inAxis0Count = 1;
    int32_t inAxis1Count = 1;
    int32_t inAxis2Count = 1;
    if (cutAxisCount == GATHER_DIM_COUNT_1) {
        inAxis0Count = inUbAxes_[GATHER_AXIS_INDEX_0];
    } else if (cutAxisCount == GATHER_DIM_COUNT_2) {
        inAxis0Count = inUbAxes_[GATHER_AXIS_INDEX_1];
        inAxis1Count = inUbAxes_[GATHER_AXIS_INDEX_0];
    } else if (cutAxisCount == GATHER_DIM_COUNT_3) {
        inAxis0Count = inUbAxes_[GATHER_AXIS_INDEX_2];
        inAxis1Count = inUbAxes_[GATHER_AXIS_INDEX_1];
        inAxis2Count = inUbAxes_[GATHER_AXIS_INDEX_0];
    }
    const int32_t inCubeElems = CalcUbAxesInOffset(static_cast<int8_t>(cutAxisCount - GATHER_DIM_COUNT_1));
    const uint32_t inCubeBytes = static_cast<uint32_t>(inCubeElems) * static_cast<uint32_t>(sizeof(T));
    const int64_t inSrcStrideBytes = tiling_->axis0InSrcStride * static_cast<int64_t>(sizeof(T));
    plan.params.blockCount = static_cast<uint16_t>(inAxis0Count);
    plan.params.blockLen = inCubeBytes;
    // 轴0 多行时，源侧相邻块跨步需扣除单块连续字节；若源步长不足以跨过一块则裁剪为 0
    // （由外层 loop 或 Host 侧布局保证连续）。arch35 srcStride 为 int64_t，直接按 64 位赋值。
    plan.params.srcStride = (inAxis0Count > 1 && inSrcStrideBytes > static_cast<int64_t>(inCubeBytes)) ?
                                (inSrcStrideBytes - static_cast<int64_t>(inCubeBytes)) :
                                0;
    plan.params.dstStride = 0;
    plan.loop.loop1Size = static_cast<uint32_t>(inAxis1Count);
    plan.loop.loop2Size = static_cast<uint32_t>(inAxis2Count);
    const int64_t loop1SrcStrideBytes = tiling_->axis1InSrcStride * static_cast<int64_t>(sizeof(T));
    const int64_t loop2SrcStrideBytes = tiling_->axis2InSrcStride * static_cast<int64_t>(sizeof(T));
    plan.loop.loop1SrcStride = (loop1SrcStrideBytes > 0) ? static_cast<uint64_t>(loop1SrcStrideBytes) : 0;
    plan.loop.loop2SrcStride = (loop2SrcStrideBytes > 0) ? static_cast<uint64_t>(loop2SrcStrideBytes) : 0;
    // 每个 loop1 外层块在 UB 中按 UB block 对齐，避免小行宽跨块重叠；Host 保证 UB 字节量 ≤ 单数据槽。
    const uint32_t loop1DstBytes = Ops::Base::CeilAlign(static_cast<uint32_t>(inAxis0Count) * inCubeBytes,
                                                        ubBlockBytes);
    const uint32_t loop2DstBytes = static_cast<uint32_t>(inAxis1Count) * loop1DstBytes;
    plan.loop.loop1DstStride = loop1DstBytes;
    plan.loop.loop2DstStride = loop2DstBytes;
    const int32_t loop1StrideElems = static_cast<int32_t>(loop1DstBytes / static_cast<uint32_t>(sizeof(T)));
    // 轴0 连续且无外层轴时，可把多行折叠成一个连续 block 搬运。
    if (plan.params.srcStride == 0) {
        if (inAxis1Count == static_cast<int32_t>(1) && inAxis2Count == static_cast<int32_t>(1)) {
            plan.params.blockCount = 1;
            plan.params.blockLen = static_cast<uint32_t>(inAxis0Count) * inCubeBytes;
        }
    }
    currentLoop1StrideElems_ = (inAxis1Count > static_cast<int32_t>(1) || inAxis2Count > static_cast<int32_t>(1)) ?
                                   loop1StrideElems :
                                   0;
    phaseParams.loop1StrideElems = currentLoop1StrideElems_;
}

// 构造本相位的输出搬出计划：
//   - 输出 UB 以紧凑行排列，单行字节数 outCube 按 UB 对齐向上取整得到 srcStride 基准；
//     若 Host 下发了更大的 outRowPitchElems（用于避免写回 bank 冲突），按该行距跳读；
//   - blockCount/blockLen 描述轴0 多行写回，dstStride 为输出 GM 相邻行跨步；
//   - loop1/loop2 描述输出外层轴重复搬出，源步长按行距领先，目的步长取 GM 轴跨步。
template <typename T>
__aicore__ inline void TransposeGather<T>::BuildCopyOutPlan(PhaseParams& phaseParams) const
{
    CopyOutPlan& plan = phaseParams.outPlan;
    plan = CopyOutPlan{};
    const uint32_t ubBlockBytes = static_cast<uint32_t>(Ops::Base::GetUbBlockSize());
    const uint32_t outCubeBytes = static_cast<uint32_t>(
                                      CalcUbAxesOutOffset(tiling_->outUbOutCutPos - GATHER_DIM_COUNT_1)) *
                                  static_cast<uint32_t>(sizeof(T));
    const uint32_t outCubeAlignBytes = Ops::Base::CeilAlign(outCubeBytes, ubBlockBytes);
    uint32_t outRowPitchBytes = (tiling_->outRowPitchElems > 0) ?
                                    tiling_->outRowPitchElems * static_cast<uint32_t>(sizeof(T)) :
                                    outCubeAlignBytes;
    if (outRowPitchBytes < outCubeAlignBytes) {
        outRowPitchBytes = outCubeAlignBytes;
    }
    plan.params.blockCount = phaseParams.outUbAxis0;
    plan.params.blockLen = outCubeBytes;
    if (phaseParams.outUbAxis0 > static_cast<uint16_t>(1)) {
        // 源侧跳过行距中的空洞（以 32B block 为单位），目的侧按 GM 行跨步前进；
        // arch35 DataCopyExtParams::srcStride/dstStride 为 int64_t，直接按 64 位赋值避免截断。
        plan.params.srcStride = static_cast<int64_t>(outRowPitchBytes - outCubeAlignBytes) /
                                static_cast<int64_t>(ubBlockBytes);
        const int64_t outDstStrideBytes = tiling_->axis0OutDstStride * static_cast<int64_t>(sizeof(T));
        plan.params.dstStride = (outDstStrideBytes > static_cast<int64_t>(outCubeBytes)) ?
                                    (outDstStrideBytes - static_cast<int64_t>(outCubeBytes)) :
                                    0;
    } else {
        plan.params.srcStride = 0;
        plan.params.dstStride = 0;
    }
    plan.loop.loop1Size = phaseParams.outUbAxis1;
    plan.loop.loop2Size = phaseParams.outUbAxis2;
    const uint32_t loop1SrcStrideBytes = static_cast<uint32_t>(phaseParams.outUbAxis0) * outRowPitchBytes;
    const uint32_t loop2SrcStrideBytes = static_cast<uint32_t>(phaseParams.outUbAxis1) * loop1SrcStrideBytes;
    plan.loop.loop1SrcStride = loop1SrcStrideBytes;
    plan.loop.loop2SrcStride = loop2SrcStrideBytes;
    const int64_t loop1DstStrideBytes = tiling_->axis1OutDstStride * static_cast<int64_t>(sizeof(T));
    const int64_t loop2DstStrideBytes = tiling_->axis2OutDstStride * static_cast<int64_t>(sizeof(T));
    plan.loop.loop1DstStride = (loop1DstStrideBytes > 0) ? static_cast<uint64_t>(loop1DstStrideBytes) : 0;
    plan.loop.loop2DstStride = (loop2DstStrideBytes > 0) ? static_cast<uint64_t>(loop2DstStrideBytes) : 0;
}

// 按相位位把输入/输出尾块轴及其对应视图轴同步收缩到尾块因子。
template <typename T>
__aicore__ inline void TransposeGather<T>::ApplyPhaseTailAxes(int8_t phaseId)
{
    if ((phaseId & GATHER_PHASE_BIT_IN_TAIL) != 0) {
        inUbAxes_[tiling_->inUbInCutPos] = static_cast<int32_t>(tiling_->inTailFactor);
        outUbAxes_[tiling_->outUbInCutPos] = static_cast<int32_t>(tiling_->inTailFactor);
    }
    if ((phaseId & GATHER_PHASE_BIT_OUT_TAIL) != 0) {
        inUbAxes_[tiling_->inUbOutCutPos] = static_cast<int32_t>(tiling_->outTailFactor);
        outUbAxes_[tiling_->outUbOutCutPos] = static_cast<int32_t>(tiling_->outTailFactor);
    }
}

// 准备并填充指定相位参数缓存；已缓存时仅刷新其索引槽偏移。
template <typename T>
__aicore__ inline void TransposeGather<T>::BuildPhaseParams(int8_t phaseId)
{
    PhaseParams& params = phaseParams_[phaseId];
    params.indexOffsetElems = static_cast<int32_t>(tiling_->indexPhaseOffsetElems[phaseId]);
    if (params.valid) {
        return;
    }
    BuildCopyInPlan(params);
    GetOutLoopAxes(params);
    params.outLen = static_cast<uint32_t>(CalcUbAxesOutOffset(tiling_->outUbOutCutPos - GATHER_DIM_COUNT_1));
    params.outLenAlign = (tiling_->outRowPitchElems > 0) ?
                             tiling_->outRowPitchElems :
                             static_cast<uint32_t>(
                                 Ops::Base::CeilAlign(params.outLen, static_cast<uint32_t>(GATHER_DATA_BLOCK_ELEMS)));
    BuildCopyOutPlan(params);
    params.valid = true;
}

// 准备指定尾块相位：
//   - 先从 Host 基准轴状态恢复 in/out UB 轴数组（防止上一相位轴收缩残留）；
//   - 按相位 bit 收缩对应尾块轴；
//   - 首次进入该相位时构造并缓存 CopyIn/CopyOut/输出展开轴/输出长度与行距，
//     已缓存时仅恢复当前 loop1 步长与索引槽偏移。
template <typename T>
__aicore__ inline void TransposeGather<T>::PreparePhase(int8_t phaseId)
{
    ResetBaseUbAxes();
    ApplyPhaseTailAxes(phaseId);
    BuildPhaseParams(phaseId);
    currentLoop1StrideElems_ = phaseParams_[phaseId].loop1StrideElems;
}

// 查询索引生成所需的一个输出维度参数（从末轴往前数 offsetFromLastAxis 个轴）：
//   axisSize        = 该输出轴在当前相位 UB 中的有效长度（尾块相位已收缩）；
//   inputAxisOffset = 该输出轴对应的输入轴在输入 UB 中的相邻元素步长。
template <typename T>
__aicore__ inline void TransposeGather<T>::GetIndexDimParams(int8_t offsetFromLastAxis, uint32_t& axisSize,
                                                             RangeType_& inputAxisOffset) const
{
    const int8_t ubAxisIndex = static_cast<int8_t>(tiling_->ubAxesCnt - offsetFromLastAxis);
    const int8_t inputAxisIndex = tiling_->ubPerm[ubAxisIndex];
    axisSize = static_cast<uint32_t>(outUbAxes_[ubAxisIndex]);
    inputAxisOffset = static_cast<RangeType_>(CalcUbAxesInOffset(inputAxisIndex));
}

// 计算索引生成的 burst 数与尾部元素数：首个 VREG 在 VF 内直接生成，
// 其余元素按索引 VREG 宽度向上取整为 burst 数，尾部由掩码精确控制。
template <typename T>
__aicore__ inline void TransposeGather<T>::CalcIndexBurstPlan(uint32_t totalIndexCount, uint16_t& burstLoopCount,
                                                              uint32_t& tailElemCount) const
{
    burstLoopCount = 0;
    tailElemCount = 0;
    const uint32_t vregElems = DATraits::IDX_VREG_ELEMS;
    if (totalIndexCount > vregElems) {
        tailElemCount = totalIndexCount - vregElems;
        burstLoopCount = static_cast<uint16_t>(Ops::Base::CeilDiv(tailElemCount, vregElems));
    }
}

// 1D 索引生成入口：输出仅 1 个切分轴，按 VREG 宽度拆分 burst 调用 VF，
// 索引槽起始偏移由本相位 offset 给出（256B 对齐，互不重叠）。
template <typename T>
__aicore__ inline void TransposeGather<T>::GenIndex4Dim1(int32_t globalIndexOffset)
{
    uint32_t lastAxisSize = 0;
    RangeType_ lastAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_1, lastAxisSize, lastAxisInputOffset);
    __ubuf__ RangeType_* indexUbAddr = (__ubuf__ RangeType_*)indexUbTensor_.GetPhyAddr();
    indexUbAddr += globalIndexOffset;
    const uint16_t burstLoopCount = static_cast<uint16_t>(Ops::Base::CeilDiv(lastAxisSize, DATraits::IDX_VREG_ELEMS));
    asc_vf_call<GatherIndexVf<T>::GenIndex4Dim1VF>(indexUbAddr, burstLoopCount, lastAxisSize, lastAxisInputOffset);
}

// 2D 索引生成入口：计算两个输出轴尺寸/步长以及每个 VREG 的混合进制增量，
// 首 VREG 之后的剩余元素数决定循环 burst 数与尾掩码宽度。
template <typename T>
__aicore__ inline void TransposeGather<T>::GenIndex4Dim2(int32_t globalIndexOffset)
{
    uint32_t lastAxisSize = 0;
    RangeType_ lastAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_1, lastAxisSize, lastAxisInputOffset);
    uint32_t last2ndAxisSize = 0;
    RangeType_ last2ndAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_2, last2ndAxisSize, last2ndAxisInputOffset);
    const uint32_t totalIndexCount = lastAxisSize * last2ndAxisSize;
    const RangeType_ lastAxisInc = static_cast<RangeType_>(DATraits::IDX_VREG_ELEMS % lastAxisSize);
    const RangeType_ last2ndAxisInc = static_cast<RangeType_>(DATraits::IDX_VREG_ELEMS / lastAxisSize);
    __ubuf__ RangeType_* indexUbAddr = (__ubuf__ RangeType_*)indexUbTensor_.GetPhyAddr();
    indexUbAddr += globalIndexOffset;
    uint16_t burstLoopCount = 0;
    uint32_t tailElemCount = 0;
    CalcIndexBurstPlan(totalIndexCount, burstLoopCount, tailElemCount);
    asc_vf_call<GatherIndexVf<T>::GenIndex4Dim2VF>(indexUbAddr, burstLoopCount, tailElemCount, lastAxisSize,
                                                   lastAxisInputOffset, last2ndAxisSize, last2ndAxisInputOffset,
                                                   lastAxisInc, last2ndAxisInc);
}

// 3D 索引生成入口：三个输出轴的尺寸/输入步长由 Host 轴布局推导，
// 外层轴增量按 VREG 宽度逐级除算（取模保证落在该轴尺寸范围内）。
template <typename T>
__aicore__ inline void TransposeGather<T>::GenIndex4Dim3(int32_t globalIndexOffset)
{
    uint32_t lastAxisSize = 0;
    RangeType_ lastAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_1, lastAxisSize, lastAxisInputOffset);
    uint32_t last2ndAxisSize = 0;
    RangeType_ last2ndAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_2, last2ndAxisSize, last2ndAxisInputOffset);
    const int8_t last3rdInputAxis = tiling_->ubPerm[tiling_->ubAxesCnt - GATHER_INDEX_DIM_OFFSET_3];
    const uint32_t last3rdAxisSize = static_cast<uint32_t>(outUbAxes_[tiling_->ubAxesCnt - GATHER_INDEX_DIM_OFFSET_3]);
    const RangeType_ last3rdAxisInputOffset = static_cast<RangeType_>(CalcUbAxesInOffset(last3rdInputAxis));
    const uint32_t totalIndexCount = lastAxisSize * last2ndAxisSize * last3rdAxisSize;
    const RangeType_ lastAxisInc = static_cast<RangeType_>(DATraits::IDX_VREG_ELEMS % lastAxisSize);
    const RangeType_ last2ndAxisInc = static_cast<RangeType_>((DATraits::IDX_VREG_ELEMS / lastAxisSize) %
                                                              last2ndAxisSize);
    const RangeType_ last3rdAxisInc = static_cast<RangeType_>(DATraits::IDX_VREG_ELEMS /
                                                              (lastAxisSize * last2ndAxisSize));
    __ubuf__ RangeType_* indexUbAddr = (__ubuf__ RangeType_*)indexUbTensor_.GetPhyAddr();
    indexUbAddr += globalIndexOffset;
    uint16_t burstLoopCount = 0;
    uint32_t tailElemCount = 0;
    CalcIndexBurstPlan(totalIndexCount, burstLoopCount, tailElemCount);
    asc_vf_call<GatherIndexVf<T>::GenIndex4Dim3VF>(
        indexUbAddr, burstLoopCount, tailElemCount, lastAxisSize, lastAxisInputOffset, last2ndAxisSize,
        last2ndAxisInputOffset, last3rdAxisSize, last3rdAxisInputOffset, lastAxisInc, last2ndAxisInc, last3rdAxisInc);
}

// 4D 索引生成入口：Host 门禁保证单相位输出元素数 ≤ UINT32_MAX，总索引数用 uint32 计算，
// 4 个输出轴尺寸/输入步长与各轴 VREG 增量一并传给索引 VF。
template <typename T>
__aicore__ inline void TransposeGather<T>::GenIndex4Dim4(int32_t globalIndexOffset)
{
    uint32_t lastAxisSize = 0;
    RangeType_ lastAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_1, lastAxisSize, lastAxisInputOffset);
    uint32_t last2ndAxisSize = 0;
    RangeType_ last2ndAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_2, last2ndAxisSize, last2ndAxisInputOffset);
    uint32_t last3rdAxisSize = 0;
    RangeType_ last3rdAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_3, last3rdAxisSize, last3rdAxisInputOffset);
    uint32_t last4thAxisSize = 0;
    RangeType_ last4thAxisInputOffset = 0;
    GetIndexDimParams(GATHER_INDEX_DIM_OFFSET_4, last4thAxisSize, last4thAxisInputOffset);
    const uint32_t totalIndexCount = lastAxisSize * last2ndAxisSize * last3rdAxisSize * last4thAxisSize;
    const uint32_t vregElems = DATraits::IDX_VREG_ELEMS;
    const RangeType_ lastAxisInc = static_cast<RangeType_>(vregElems % lastAxisSize);
    const RangeType_ last2ndAxisInc = static_cast<RangeType_>((vregElems / lastAxisSize) % last2ndAxisSize);
    const RangeType_ last3rdAxisInc = static_cast<RangeType_>((vregElems / (lastAxisSize * last2ndAxisSize)) %
                                                              last3rdAxisSize);
    const RangeType_ last4thAxisInc = static_cast<RangeType_>(vregElems /
                                                              (lastAxisSize * last2ndAxisSize * last3rdAxisSize));
    __ubuf__ RangeType_* indexUbAddr = (__ubuf__ RangeType_*)indexUbTensor_.GetPhyAddr();
    indexUbAddr += globalIndexOffset;
    uint16_t burstLoopCount = 0;
    uint32_t tailElemCount = 0;
    CalcIndexBurstPlan(totalIndexCount, burstLoopCount, tailElemCount);
    asc_vf_call<GatherIndexVf<T>::GenIndex4Dim4VF>(indexUbAddr, burstLoopCount, tailElemCount, lastAxisSize,
                                                   lastAxisInputOffset, last2ndAxisSize, last2ndAxisInputOffset,
                                                   last3rdAxisSize, last3rdAxisInputOffset, last4thAxisInputOffset,
                                                   lastAxisInc, last2ndAxisInc, last3rdAxisInc, last4thAxisInc);
}

// 索引生成分发：按输出切分轴数量（ubAxesCnt - outUbOutCutPos）选择 1~4 维生成路径。
// 参数 globalIndexOffset 为本相位索引槽相对索引区起点的元素偏移。
template <typename T>
__aicore__ inline void TransposeGather<T>::GenGatherIndex(int32_t globalIndexOffset)
{
    const int8_t outputAxisCount = static_cast<int8_t>(tiling_->ubAxesCnt - tiling_->outUbOutCutPos);
    if (outputAxisCount == GATHER_DIM_COUNT_1) {
        GenIndex4Dim1(globalIndexOffset);
    } else if (outputAxisCount == GATHER_DIM_COUNT_2) {
        GenIndex4Dim2(globalIndexOffset);
    } else if (outputAxisCount == GATHER_DIM_COUNT_3) {
        GenIndex4Dim3(globalIndexOffset);
    } else {
        GenIndex4Dim4(globalIndexOffset);
    }
}

// 仅当外层 loop1 或 loop2 重复次数大于 1 时才需要设置硬件 LoopMode；
// 单 loop 时直接把全部元素作为一次 DataCopyPad 处理，避免无谓的 Set/Reset 标量开销。
template <typename T>
__aicore__ inline bool TransposeGather<T>::NeedsLoopMode(const LoopModeParams& params) const
{
    return params.loop1Size > 1 || params.loop2Size > 1;
}

// 输入搬入：在输入槽 Mutex（PIPE_MTE2）保护下执行 DataCopyPad。
// LoopMode 仅包裹本次 DataCopyPad（Mutex 内 Set/Reset），保证硬件 LoopMode 状态
// 不会泄漏到后续 Compute 或其他 MTE 命令；行距 pad 相位使用 Normal 模式保留
// 行尾空洞，普通路径使用 Compact 模式按有效字节紧密排布。
template <typename T>
__aicore__ inline void TransposeGather<T>::CopyIn(uint32_t bufferSlot, const PhaseParams& phaseParams)
{
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    const MutexID inMutexId = static_cast<MutexID>(bufferSlot);
    Mutex::Lock<PIPE_MTE2>(inMutexId);
    const bool loopModeActive = NeedsLoopMode(phaseParams.inPlan.loop);
    if (loopModeActive) {
        SetLoopModePara(phaseParams.inPlan.loop, DataCopyMVType::OUT_TO_UB);
    }
#if defined(__DAV_920R1__) || defined(__DAV_920R2__)
    if (phaseParams.inPlan.useRowPad) {
        DataCopyPad<T, PaddingMode::Normal>(xInSlot_[bufferSlot], xGm_[blockInAddr_], phaseParams.inPlan.params,
                                            padParams, true);
    } else {
        DataCopyPad<T, PaddingMode::Compact>(xInSlot_[bufferSlot], xGm_[blockInAddr_], phaseParams.inPlan.params,
                                             padParams, true);
    }
#else
    if (phaseParams.inPlan.useRowPad) {
        DataCopyPad<T, PaddingMode::Normal>(xInSlot_[bufferSlot], xGm_[blockInAddr_], phaseParams.inPlan.params,
                                            padParams);
    } else {
        DataCopyPad<T, PaddingMode::Compact>(xInSlot_[bufferSlot], xGm_[blockInAddr_], phaseParams.inPlan.params,
                                             padParams);
    }
#endif
    if (loopModeActive) {
        ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    }
    Mutex::Unlock<PIPE_MTE2>(inMutexId);
}

// 输出搬出：在输出槽 Mutex（PIPE_MTE3）保护下执行 DataCopyPad。
// 与搬入同理，LoopMode 仅在多外层轴时局部 Set/Reset，确保不同输出槽/相位的
// 写回独立；输出行距已编码在 CopyOutPlan 的 srcStride 中。
template <typename T>
__aicore__ inline void TransposeGather<T>::CopyOut(uint32_t bufferSlot, const PhaseParams& phaseParams)
{
    const MutexID outMutexId = static_cast<MutexID>(GATHER_OUTPUT_MUTEX_BASE + bufferSlot);
    Mutex::Lock<PIPE_MTE3>(outMutexId);
    const bool loopModeActive = NeedsLoopMode(phaseParams.outPlan.loop);
    if (loopModeActive) {
        SetLoopModePara(phaseParams.outPlan.loop, DataCopyMVType::UB_TO_OUT);
    }
    DataCopyPad(yGm_[blockOutAddr_], xOutSlot_[bufferSlot], phaseParams.outPlan.params);
    if (loopModeActive) {
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }
    Mutex::Unlock<PIPE_MTE3>(outMutexId);
}

// 向量 gather：同时对当前输入槽与输出槽加 PIPE_V Mutex，保证搬入完成后再读输入、
// 写输出完成后再搬出。索引基址指向当前相位预生成槽（offset 为元素偏移）。
// 按输出切分轴数量选择 GatherDataVF 的编译期循环层：切分轴为 0/1/2/3 分别
// 对应 LOOP_LEVEL 0/1/2/3（展开 0/1/2/3 个输出轴偏移），其余参数来自相位缓存。
template <typename T>
__aicore__ inline void TransposeGather<T>::Compute(uint32_t bufferSlot, const PhaseParams& phaseParams)
{
    const uint32_t outLen = phaseParams.outLen;
    const uint32_t outLenAlign = phaseParams.outLenAlign;
    const uint16_t burstLoopCount = static_cast<uint16_t>(Ops::Base::CeilDiv(outLen, DATraits::CAST_VREG_ELEMS));
    const uint32_t storeElemCount = outLen;
    LocalTensor<T> xInSlot = xInSlot_[bufferSlot];
    LocalTensor<T> xOutSlot = xOutSlot_[bufferSlot];
    const MutexID inMutexId = static_cast<MutexID>(bufferSlot);
    const MutexID outMutexId = static_cast<MutexID>(GATHER_OUTPUT_MUTEX_BASE + bufferSlot);
    __ubuf__ T* xInUbAddr = (__ubuf__ T*)xInSlot.GetPhyAddr();
    __ubuf__ T* xOutUbAddr = (__ubuf__ T*)xOutSlot.GetPhyAddr();
    __ubuf__ RangeType_* indexUbAddr = (__ubuf__ RangeType_*)indexUbTensor_.GetPhyAddr();
    indexUbAddr += static_cast<uint32_t>(phaseParams.indexOffsetElems);
    Mutex::Lock<PIPE_V>(inMutexId);
    Mutex::Lock<PIPE_V>(outMutexId);
    switch (tiling_->outUbOutCutPos) {
        case GATHER_AXIS_INDEX_0:
            asc_vf_call<GatherDataVf<T>::template GatherDataVF<GATHER_LOOP_LEVEL_0>>(
                xInUbAddr, xOutUbAddr, indexUbAddr, burstLoopCount, storeElemCount, outLenAlign, phaseParams.outUbAxis0,
                phaseParams.outUbAxis1, phaseParams.outUbAxis2, phaseParams.outUbAxis0InROffset,
                phaseParams.outUbAxis1InROffset, phaseParams.outUbAxis2InROffset);
            break;
        case GATHER_AXIS_INDEX_1:
            asc_vf_call<GatherDataVf<T>::template GatherDataVF<GATHER_LOOP_LEVEL_1>>(
                xInUbAddr, xOutUbAddr, indexUbAddr, burstLoopCount, storeElemCount, outLenAlign, phaseParams.outUbAxis0,
                phaseParams.outUbAxis1, phaseParams.outUbAxis2, phaseParams.outUbAxis0InROffset,
                phaseParams.outUbAxis1InROffset, phaseParams.outUbAxis2InROffset);
            break;
        case GATHER_AXIS_INDEX_2:
            asc_vf_call<GatherDataVf<T>::template GatherDataVF<GATHER_LOOP_LEVEL_2>>(
                xInUbAddr, xOutUbAddr, indexUbAddr, burstLoopCount, storeElemCount, outLenAlign, phaseParams.outUbAxis0,
                phaseParams.outUbAxis1, phaseParams.outUbAxis2, phaseParams.outUbAxis0InROffset,
                phaseParams.outUbAxis1InROffset, phaseParams.outUbAxis2InROffset);
            break;
        default:
            asc_vf_call<GatherDataVf<T>::template GatherDataVF<GATHER_LOOP_LEVEL_3>>(
                xInUbAddr, xOutUbAddr, indexUbAddr, burstLoopCount, storeElemCount, outLenAlign, phaseParams.outUbAxis0,
                phaseParams.outUbAxis1, phaseParams.outUbAxis2, phaseParams.outUbAxis0InROffset,
                phaseParams.outUbAxis1InROffset, phaseParams.outUbAxis2InROffset);
            break;
    }
    Mutex::Unlock<PIPE_V>(inMutexId);
    Mutex::Unlock<PIPE_V>(outMutexId);
}

// 主循环前按可达相位一次性预生成各自独立索引槽（Host 下发偏移，256B 对齐、互不重叠）。
template <typename T>
__aicore__ inline void TransposeGather<T>::PreGeneratePhaseIndexes()
{
    for (int8_t phaseId = GATHER_PHASE_MAIN; phaseId < GATHER_PHASE_COUNT; ++phaseId) {
        if (!IsTailPhaseReachable(phaseId, hasInTail_, hasOutTail_)) {
            continue;
        }
        PreparePhase(phaseId);
        GenGatherIndex(phaseParams_[phaseId].indexOffsetElems);
    }
}

// 主流程：
//   1) 计算本核 block 区间并初始化轴状态；无 block 时返回；
//   2) 对所有可达尾块相位做 PreparePhase + GenGatherIndex，一次性预生成各相位独立索引槽；
//      索引槽互不重叠且索引生成与 gather 均在 PIPE_V 顺序发射，无需额外 PipeBarrier；
//   3) 初始化块游标到本核首个 block，计算并缓存起始相位；
//   4) 逐 block 推进游标、刷新尾块相位（仅在相位变化时重建参数），
//      以 block 奇偶选择双缓冲槽，依次执行 搬入 -> gather -> 搬出。
template <typename T>
__aicore__ inline void TransposeGather<T>::Process()
{
    GetCoreLoopRange();
    InitAxes();
    if (blockBegin_ >= blockEnd_) {
        return;
    }
    PreGeneratePhaseIndexes();
    BlkCursor blockCursor;
    blockCursor.Init(tiling_, blockBegin_);
    bool currentInTail = false;
    bool currentOutTail = false;
    blockCursor.TailFlags(tiling_, currentInTail, currentOutTail);
    int8_t currentPhase = PhaseIdFromTailFlags(currentInTail, currentOutTail);
    PreparePhase(currentPhase);
    for (int64_t blockLoopIndex = blockBegin_; blockLoopIndex < blockEnd_; ++blockLoopIndex) {
        if (blockLoopIndex != blockBegin_) {
            blockCursor.Advance(tiling_);
            blockCursor.TailFlags(tiling_, currentInTail, currentOutTail);
            const int8_t nextPhase = PhaseIdFromTailFlags(currentInTail, currentOutTail);
            if (nextPhase != currentPhase) {
                currentPhase = nextPhase;
                PreparePhase(currentPhase);
            }
        }
        blockInAddr_ = blockCursor.inAddr;
        blockOutAddr_ = blockCursor.outAddr;
        // 双缓冲：block 序号奇偶映射到 2 份输入槽/输出槽，Mutex 保证同槽搬入/计算/搬出顺序。
        const uint32_t bufferSlot = static_cast<uint32_t>(blockLoopIndex - blockBegin_) & 1U;
        const PhaseParams& params = phaseParams_[currentPhase];
        CopyIn(bufferSlot, params);
        Compute(bufferSlot, params);
        CopyOut(bufferSlot, params);
    }
}

} // namespace Transpose

#endif // KERNEL_TRANSPOSE_GATHER_H_
