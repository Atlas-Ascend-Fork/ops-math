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
 * \file transpose_reggather_scatter.h
 * \brief TilingKey=10016 RegGatherScatterTranspose(TK_REGGATHER_SCATTER) Kernel 侧实现
 *
 * 适用场景：末 bestM 维集合自封闭且第 -bestM 维也参与转置，bestM >= 2。
 * 子块 k×x（x = Π(shape[dim-bestM+1..dim-1])）∈ [192B, 256B]。
 * 支持通用 perm：转置索引/Scatter 索引由 __aicore__ Init 根据 scatterDims/scatterPerm
 * 循环生成（不再假设末两维互换）。支持 1B/2B/4B/8B 元素：
 *   - 1B：Gather 用 u8 vselr；Scatter 在输出尾轴长度（s 轴位于输出尾轴时为 k）为偶数时，
 *         把相邻输出字节拼成 16bit 对一次 b16 vscatter 写出，否则 UnPack 成 b16 lane 分低/高半区两次；
 *   - 8B：Gather 不支持 8B，按“4B + 大小为 2 的不转置尾轴”用 b32 vselr 换序；
 *         Scatter 索引同样按 4B 字展开，最后用一次满宽 b32 vscatter 落位。
 *
 * 核心：连续 CopyIn 整块 → VF 循环所有 k×x 子块：
 *   LoadUnAlignPre（循环外一次）→ LoadUnAlign 连续读 → Gather 寄存器内转置（索引预计算）→ Scatter 离散写
 * → CopyOut 整块。
 *
 * 索引缓冲布局（IdxT 视角，IdxT=uint16_t for fp16, uint32_t for fp32）：
 *   [0 .. subBlockSize):                   满块转置索引
 *   [subBlockSize .. 2*subBlockSize):      满块 Scatter 基础索引
 *   [2*subBlockSize .. 2*subBlockSize+tailSize):              尾块转置索引（无尾块时省略）
 *   [2*subBlockSize+tailSize .. 2*subBlockSize+2*tailSize):   尾块 Scatter 基础索引
 *
 * 编程模型：静态 Tensor（LocalTensor 直接构造）+ Mutex 流水同步 + TBuf 索引缓冲。
 */
#ifndef KERNEL_TRANSPOSE_REGGATHER_SCATTER_H_
#define KERNEL_TRANSPOSE_REGGATHER_SCATTER_H_

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"
#include "transpose_tiling_data.h"

using namespace AscendC;

namespace Transpose {

/**
 * @brief RegGatherScatterTranspose Kernel 类
 * @tparam T 数据元素类型
 */
template <typename T>
class TransposeRegGatherScatter {
private:
    // 类型定义
    // 索引计算类型
    using RangeType = std::conditional_t<sizeof(T) <= sizeof(int16_t), int16_t, int32_t>;
    using IdxType = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    // Gather索引类型
    using GatherIdxType = std::conditional_t<sizeof(T) == sizeof(int8_t), uint8_t,
                                             std::conditional_t<sizeof(T) == sizeof(int16_t), uint16_t, uint32_t>>;
    // Scatter索引类型
    using ScatterIdxType = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;
    // Scatter 数据视图类型：1B/2B 用 b16（1B 打包成对），4B/8B 用 b32（8B 按 4B 字处理）
    using ScatterDataType = std::conditional_t<sizeof(T) <= sizeof(int16_t), uint16_t, uint32_t>;

private:
    // 常量定义
    constexpr static uint32_t UB_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
    constexpr static uint32_t UB_BLOCK_ELES = UB_BLOCK_BYTES / sizeof(T);

    // 数据槽：输入 ping/pong + 输出 ping/pong，每轮各占 1 个输入槽与 1 个输出槽
    constexpr static uint32_t BUFFER_NUM = 2;
    constexpr static uint32_t DATA_NUM_PER_BUF = 2;
    constexpr static uint32_t DATA_BUF_NUM = static_cast<uint32_t>(TP_REGGATHER_SCATTER_DATA_BUF_NUM);
    constexpr static uint32_t OUTPUT_SLOT_OFFSET = 1;
    static_assert((BUFFER_NUM & (BUFFER_NUM - 1)) == 0, "BUFFER_NUM must be a power of two");
    static_assert(DATA_BUF_NUM == BUFFER_NUM * DATA_NUM_PER_BUF, "DATA_BUF_NUM mismatch");

    // 索引缓冲区在所有数据槽之间共享，用独立 mutex 串行化 GenRowIndices 与 Compute
    constexpr static MutexID MUTEX_ID_IDX = static_cast<MutexID>(DATA_BUF_NUM);

    // 索引缓冲预留 VReg 数（与 Host 侧共享常量保持一致）
    constexpr static uint32_t INDEX_BUF_VREG_NUM = static_cast<uint32_t>(TP_REGGATHER_SCATTER_INDEX_BUF_VREG_NUM);
    constexpr static uint32_t IDX_BUF_SIZE = Ops::Base::GetVRegSize();
    constexpr static uint32_t SCATTER_IDX_SLOT = 1;
    constexpr static uint32_t SCATTER_IDX_2_SLOT = 2;
    constexpr static uint32_t SCATTER_IDX_1_OFFSET = IDX_BUF_SIZE * SCATTER_IDX_SLOT;
    constexpr static uint32_t SCATTER_IDX_2_OFFSET = IDX_BUF_SIZE * SCATTER_IDX_2_SLOT;
    constexpr static uint32_t DATA_BUF_OFFSET = IDX_BUF_SIZE * INDEX_BUF_VREG_NUM;
    constexpr static uint32_t TOTAL_DATA_BUF_SIZE = GetUBSizeInBytes() - DATA_BUF_OFFSET;
    constexpr static uint32_t DATA_BUF_SIZE = TOTAL_DATA_BUF_SIZE / DATA_BUF_NUM / sizeof(T);

    // Host / Kernel 共享的轴数约束
    constexpr static uint8_t MAX_AXIS_CNT = static_cast<uint8_t>(TP_REGGATHER_SCATTER_MAX_AXIS_NUM);
    constexpr static uint8_t MAX_REG_INNER_AXIS_CNT = static_cast<uint8_t>(TP_REGGATHER_SCATTER_MAX_INNER_AXIS_NUM);
    constexpr static uint8_t MIN_REG_INNER_AXIS_CNT = static_cast<uint8_t>(TP_REGGATHER_SCATTER_MIN_INNER_AXIS_NUM);
    constexpr static uint8_t MAX_REG_OUTER_AXIS_CNT = MAX_AXIS_CNT - MIN_REG_INNER_AXIS_CNT; // 最大寄存器外轴数
    constexpr static uint8_t INNER_AXIS_0 = 0;
    constexpr static uint8_t INNER_AXIS_1 = 1;
    constexpr static uint8_t INNER_AXIS_2 = 2;
    constexpr static uint8_t INNER_AXIS_3 = 3;
    // 外轴搬出循环层级：loop1/loop2 由硬件 LoopMode 承担，其余层级手动循环
    constexpr static int32_t LOOP_LEVEL_0 = 0;
    constexpr static int32_t LOOP_LEVEL_1 = 1;
    constexpr static int32_t LOOP_LEVEL_2 = 2;
    constexpr static int32_t LOOP_LEVEL_3 = 3;
    constexpr static int32_t LOOP_LEVEL_4 = 4;
    constexpr static int32_t LOOP_LEVEL_5 = 5;
    constexpr static int32_t HW_LOOP_LEVEL_NUM = LOOP_LEVEL_2; // 硬件支持 loop1/loop2 两级
    constexpr static int32_t NO_CUT_AXIS_LOOP_LEVEL = -1;
    static_assert(LOOP_LEVEL_5 == MAX_REG_OUTER_AXIS_CNT - 1, "loop level constants mismatch MAX_REG_OUTER_AXIS_CNT");

    // 索引计算中的固定偏移/移位
    constexpr static int16_t WORD_INDEX_SHIFT = 1;     // 8B 元素索引 -> 4B 低字索引：2 * elemIdx
    constexpr static uint32_t SECOND_WORD_OFFSET = 1U; // 8B 高字索引 = 低字索引 + 1
    constexpr static int16_t PAIR_INDEX_SHIFT = 1;     // 1B 元素偏移 -> 2B 对偏移：elemIdx >> 1

public:
    __aicore__ inline TransposeRegGatherScatter() {}
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TransposeRegGatherScatterTilingData* td);
    __aicore__ inline void Process();

private:
    // 内部方法定义
    // 三个一次性参数计算方法（入参均与 tileIdx 无关，每个核只执行一次）：
    //   CalcInitParams：首次 CopyIn 依赖的参数（必须在首个 CopyIn 之前算完）
    //   CalcRowIndicesParam：仅索引生成依赖的参数（在索引计算之前）
    //   CalcRestParams：其余全部公共参数（在索引计算之后，与索引 VF 执行重叠）
    __aicore__ inline void CalcInitParams();
    __aicore__ inline void CalcRowIndicesParam();
    __aicore__ inline void CalcRestParams();
    __aicore__ inline void CalcRowStrideParams();
    __aicore__ inline void CalcOutBlockParams();
    __aicore__ inline void CalcOutAxisLoopParams();
    __aicore__ inline void UpdateTileParams(int64_t tileIdx);
    __aicore__ inline void CalcInnerIndexParams(uint32_t yShape[MAX_REG_INNER_AXIS_CNT],
                                                uint32_t yXStride[MAX_REG_INNER_AXIS_CNT],
                                                uint32_t yUbStride[MAX_REG_INNER_AXIS_CNT]) const;
    __aicore__ inline void GenRowIndices();

    __aicore__ inline void Compute(const LocalTensor<T>& xLocal, const LocalTensor<T>& yLocal);
    __aicore__ inline void CopyIn(const LocalTensor<T>& xLocal);
    __aicore__ inline void CopyOut(const LocalTensor<T>& yLocal);
    __aicore__ inline uint64_t CalcOutStartOffset() const;

private:
    // VF方法定义
    // 寄存器内索引生成辅助函数（VF callee，由 VFGenRowIndices 调用）
    static __simd_callee__ inline void VFCalcIndiceWithYi(Reg::RegTensor<IdxType>& gatherIdx,
                                                          Reg::RegTensor<IdxType>& scatterIdx,
                                                          Reg::RegTensor<IdxType>& yAxisCoord, Reg::MaskReg& mask,
                                                          IdxType yXStride, IdxType yUbStride);
    static __simd_callee__ inline void VFCalcIndiceWithRestIdx(Reg::RegTensor<IdxType>& gatherIdx,
                                                               Reg::RegTensor<IdxType>& scatterIdx,
                                                               Reg::RegTensor<IdxType>& yLinearIndex,
                                                               Reg::MaskReg& mask, IdxType yShape, IdxType yXStride,
                                                               IdxType yUbStride);
    // 注意：gatherIdx/scatterIdx 必须按引用传递。若按值传递，callee 内计算的是形参副本，
    // 调用方寄存器不会被写入（UB 上残留脏索引），Scatter 会按脏索引写到 tile 之外，表现为 UB 越界。
    static __simd_callee__ inline void VFGenRowIndicesOneReg(
        Reg::RegTensor<IdxType>& gatherIdx, Reg::RegTensor<IdxType>& scatterIdx, Reg::MaskReg& mask, RangeType start,
        IdxType yShape1, IdxType yShape2, IdxType yShape3, IdxType yXStride0, IdxType yXStride1, IdxType yXStride2,
        IdxType yXStride3, IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2, IdxType yUbStride3);
    static __simd_callee__ inline void VFExpandWordIdx(Reg::RegTensor<IdxType>& wordIdx,
                                                       Reg::RegTensor<IdxType>& elemIdx, Reg::MaskReg& mask);
    static __simd_callee__ inline void VFCalcHalfMasks(Reg::MaskReg& maskLow, Reg::MaskReg& maskHigh, IdxType rowLen);
    template <bool packScatter>
    static __simd_callee__ inline void VFGenRowIndices1B(__ubuf__ T* idxBase, IdxType rowLen, IdxType yShape1,
                                                         IdxType yShape2, IdxType yShape3, IdxType yXStride0,
                                                         IdxType yXStride1, IdxType yXStride2, IdxType yXStride3,
                                                         IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2,
                                                         IdxType yUbStride3);
    static __simd_callee__ inline void VFGenRowIndicesNon1B(__ubuf__ T* idxBase, IdxType rowLen, IdxType yShape1,
                                                            IdxType yShape2, IdxType yShape3, IdxType yXStride0,
                                                            IdxType yXStride1, IdxType yXStride2, IdxType yXStride3,
                                                            IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2,
                                                            IdxType yUbStride3);

    template <bool packScatter = false>
    static __simd_vf__ inline void VFGenRowIndices(__ubuf__ T* idxBase, IdxType rowLen, IdxType yShape1,
                                                   IdxType yShape2, IdxType yShape3, IdxType yXStride0,
                                                   IdxType yXStride1, IdxType yXStride2, IdxType yXStride3,
                                                   IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2,
                                                   IdxType yUbStride3);

    template <bool packScatter = false>
    static __simd_vf__ inline void ComputeScatterVF(__ubuf__ T* xBase, __ubuf__ T* yBase, __ubuf__ T* idxBase,
                                                    uint16_t groupCnt, uint16_t grpRowCnt, uint16_t rowLen,
                                                    uint32_t yRowOffset, uint32_t inGroupBlockSize,
                                                    uint32_t outGroupStride);

private:
    const TransposeRegGatherScatterTilingData* td_{nullptr};
    LocalTensor<T> idxLocal_;
    LocalTensor<T> dataLocal_;
    GlobalTensor<T> xGM_;
    GlobalTensor<T> yGM_;

    int8_t cutAxis_{0};         // 切分轴
    int8_t xInnerAxisStart_{0}; // 内轴的起始轴（s轴）
    int8_t yInnerAxisStart_{0}; // 内轴的起始轴（s轴）

    uint8_t perm_[MAX_AXIS_CNT] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t permX2Y_[MAX_AXIS_CNT] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint8_t sInnerFactor_{0}; // s轴在内轴切分因子
    uint32_t cutFactor_{0};   // 切分因子

    uint64_t xShape_[MAX_AXIS_CNT] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t yShape_[MAX_AXIS_CNT] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t tileBegin_{0}; // 起始块ID
    int64_t tileEnd_{0};   // 结束块ID（不包括）
    uint64_t batchId_{0};
    uint64_t cutAxisId_{0};

    uint32_t rowInnerProd_{1}; // 行内轴积
    uint32_t sAxisFull_{1};    // s 轴整轴长度（切 s 时 GM 上相邻 before 位置的行距）
    uint32_t sMainPad_{0};     // s轴补pad大小（切 s 时为切分主块跨度补 pad，尾块共用主块索引）
    uint32_t sIdxSpan_{0};     // Scatter 索引使用的 (s 跨度 + pad)：主块/尾块共用同一份索引
    uint32_t rowLen_{1};       // 行长度
    uint32_t yRowSOuterProd_{1}; // y侧行内s外轴积（输出序中 s 轴之前的内轴积，即 beforeProd）
    uint32_t ySEles_{1};         // y侧每子块每before位置的有效s元素数 = sInnerFactor_ * yInnerProdAfterS_
    uint32_t yInnerProdAfterS_{1}; // 输出序中 s 轴之后（更内）的内轴积（afterProd）
    uint32_t xUbGrpStride_{0};     // 输入UB tile 组间距（元素，32B对齐）
    uint32_t yUbGrpStride_{0};     // 输出UB tile 组间距（元素，32B对齐）
    uint32_t groupMainCnt_{1};     // 主块组数量
    uint32_t groupTailCnt_{1};     // 尾块组数量
    uint32_t groupCnt_{1};         // 当前块组数量
    uint32_t groupRowCnt_{1};      // 当前每组行数量 = ceil(s 跨度 / k)
    uint32_t groupSize_{0};        // 当前每组有效元素数 = s 跨度 * x
    uint32_t cutMainSize_{0};      // 切分轴主块大小
    uint32_t cutTailSize_{0};      // 切分轴尾块大小
    uint64_t cutAxisTileCnt_{0};   // 切分轴块数
    uint32_t mainTileEles_{0};     // 主块元素数
    uint64_t batchEles_{0};        // 一批元素数
    bool isTail_{false};           // 是否尾块
    bool isCutAxisS_{false};       // 是否切分 s 轴
    bool packScatter1B_{false}; // 1B：输出尾轴长度（s 在尾轴时为 k）偶数，Scatter 按 2B 对写一次

    // 与 tileIdx 无关的一次性参数（由 CalcInitParams / CalcRowIndicesParam / CalcRestParams 计算）
    // 主块 / 尾块的 s 轴跨度（非切 s 时二者均为 s 轴整轴）
    uint32_t sMainSpan_{1}; // 主块 s 跨度（切 s 时为 cutMainSize，否则为 s 轴整轴）
    uint32_t sTailSpan_{1}; // 尾块 s 跨度（切 s 时为 cutTailSize，否则为 s 轴整轴）
    // CopyIn：主块 / 尾块的组内行数、组有效元素数（CalcInitParams 计算；
    // UpdateTileParams 按 isTail_ 选择到 groupRowCnt_ / groupSize_）
    uint32_t groupRowCntMain_{1};
    uint32_t groupRowCntTail_{1};
    uint32_t groupSizeMain_{0};
    uint32_t groupSizeTail_{0};
    // CopyIn：组间 32B 对齐跳步（CalcInitParams 计算主/尾块两套，UpdateTileParams 按 isTail_ 选择）
    int64_t inDstStrideMain_{0};
    int64_t inDstStrideTail_{0};
    int64_t inDstStride_{0}; // 当前 tile 选择的组间跳步
    // CopyOut：主块 / 尾块的块级搬出参数（CalcRestParams 计算，CopyOut 按 isTail_ 选择）
    uint32_t outBlockLenMain_{0};
    uint32_t outBlockLenTail_{0};
    uint32_t outBlockCount_{1};
    int64_t outSrcStrideMain_{0};
    int64_t outSrcStrideTail_{0};
    int64_t outDstStrideMain_{0};
    int64_t outDstStrideTail_{0};
    // CopyOut：输出侧 GM 步长 / 外轴组步长 / 外轴搬出顺序（CalcRestParams 计算）
    uint64_t yGmStride_[MAX_AXIS_CNT] = {1, 1, 1, 1, 1, 1, 1, 1};
    uint64_t groupsPerStep_[MAX_AXIS_CNT] = {0, 0, 0, 0, 0, 0, 0, 0};
    int8_t outerAxis_[MAX_REG_OUTER_AXIS_CNT] = {0, 0, 0, 0, 0, 0};
    int32_t outerAxisCnt_{0}; // 参与搬出的外轴层数（即 CopyOut 的 loopCnt）
    uint32_t loopSize_[MAX_REG_OUTER_AXIS_CNT] = {1, 1, 1, 1, 1, 1};
    int64_t loopSrcStride_[MAX_REG_OUTER_AXIS_CNT] = {0, 0, 0, 0, 0, 0};
    int64_t loopDstStride_[MAX_REG_OUTER_AXIS_CNT] = {0, 0, 0, 0, 0, 0};
    int32_t cutAxisLoopLevel_{NO_CUT_AXIS_LOOP_LEVEL}; // 切分轴所在的 loop 层级；切 s 轴时切分轴不参与搬出

    // 搬运参数
    const DataCopyPadExtParams<T> padParams_{};
};

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::Init(GM_ADDR x, GM_ADDR y,
                                                          const TransposeRegGatherScatterTilingData* td)
{
    // 静态tensor编程，初始化状态
    AscendC::InitSocState();

    // 初始化指针
    xGM_.SetGlobalBuffer((__gm__ T*)x);
    yGM_.SetGlobalBuffer((__gm__ T*)y);
    td_ = td;

    // tiling data 数据初始化
    cutAxis_ = td_->cutAxis;
    xInnerAxisStart_ = td_->xInnerAxisStart;
    sInnerFactor_ = td_->sInnerFactor;
    cutFactor_ = td_->cutFactor;
    sMainPad_ = td_->sMainPad;
    for (int8_t i = 0; i < MAX_AXIS_CNT; ++i) {
        perm_[i] = td_->perm[i];
        xShape_[i] = td_->xShape[i];
    }

    // 计算块区间
    tileBegin_ = GetBlockIdx() * td_->mainCoreTileCnt;
    tileEnd_ = Std::min(td_->totalTileCnt, tileBegin_ + td_->mainCoreTileCnt);

    // 分配静态tensor
    idxLocal_ = LocalTensor<T>(TPosition::VECCALC, 0, DATA_BUF_OFFSET / sizeof(T));
    dataLocal_ = LocalTensor<T>(TPosition::VECCALC, DATA_BUF_OFFSET, TOTAL_DATA_BUF_SIZE / sizeof(T));
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::Process()
{
    if constexpr (sizeof(T) != sizeof(int8_t) && sizeof(T) != sizeof(int16_t) && sizeof(T) != sizeof(int32_t) &&
                  sizeof(T) != sizeof(int64_t)) {
        return;
    }
    // 计算初始化参数
    CalcInitParams();

    for (int64_t tileIdx = tileBegin_; tileIdx < tileEnd_; ++tileIdx) {
        UpdateTileParams(tileIdx);
        uint32_t stage = static_cast<uint32_t>(tileIdx & static_cast<int64_t>(BUFFER_NUM - 1));
        uint32_t inId = stage * DATA_NUM_PER_BUF; // 每轮占 DATA_NUM_PER_BUF 个数据槽

        auto xLocal = dataLocal_[inId * DATA_BUF_SIZE];
        Mutex::Lock<PIPE_MTE2>(static_cast<MutexID>(inId));
        CopyIn(xLocal);
        Mutex::Unlock<PIPE_MTE2>(static_cast<MutexID>(inId));

        // 首个 tile：生成唯一一份 Scatter 索引（主块/尾块共用，契约见 CalcInitParams 中 sIdxSpan_ 的说明）。
        // 索引只依赖 CalcRowIndicesParam 的少量参数，先算这部分并启动 VF 索引生成；
        // 其余公共参数（CalcRestParams）放在索引 VF 之后计算，与其执行重叠，降低头开销。
        if (tileIdx == tileBegin_) {
            CalcRowIndicesParam();
            Mutex::Lock<PIPE_V>(MUTEX_ID_IDX);
            GenRowIndices();
            Mutex::Unlock<PIPE_V>(MUTEX_ID_IDX);
            CalcRestParams();
        }

        uint32_t outId = inId + OUTPUT_SLOT_OFFSET;
        auto yLocal = dataLocal_[outId * DATA_BUF_SIZE];
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(inId));
        Mutex::Lock<PIPE_V>(static_cast<MutexID>(outId));
        Mutex::Lock<PIPE_V>(MUTEX_ID_IDX);
        Compute(xLocal, yLocal);
        Mutex::Unlock<PIPE_V>(MUTEX_ID_IDX);
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(inId));
        Mutex::Unlock<PIPE_V>(static_cast<MutexID>(outId));

        Mutex::Lock<PIPE_MTE3>(static_cast<MutexID>(outId));
        CopyOut(yLocal);
        Mutex::Unlock<PIPE_MTE3>(static_cast<MutexID>(outId));
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcInitParams()
{
    // 计算切分轴：Host 可选 s 轴外侧紧邻轴或 s 轴本身
    isCutAxisS_ = cutAxis_ == xInnerAxisStart_;
    cutMainSize_ = cutFactor_;
    cutTailSize_ = static_cast<uint32_t>(xShape_[cutAxis_] -
                                         Ops::Base::FloorAlign(xShape_[cutAxis_], static_cast<uint64_t>(cutMainSize_)));
    cutAxisTileCnt_ = Ops::Base::CeilDiv(xShape_[cutAxis_], static_cast<uint64_t>(cutFactor_));
    // s 轴整轴长度（切 s 时 GM 上相邻 before 位置的行距仍按整轴计算）
    sAxisFull_ = static_cast<uint32_t>(xShape_[xInnerAxisStart_]);
    // 主块 / 尾块的 s 轴跨度：切 s 时主块为 cutMainSize_、尾块为 cutTailSize_，否则均为 s 轴整轴
    sMainSpan_ = isCutAxisS_ ? cutMainSize_ : sAxisFull_;
    sTailSpan_ = isCutAxisS_ ? cutTailSize_ : sAxisFull_;
    // 索引只生成一份、主块/尾块共用：索引里的 s 段跨度取主块跨度 + pad
    sIdxSpan_ = sMainSpan_ + sMainPad_;

    // 计算所有内轴大小
    uint64_t innerEles = 1;
    for (int8_t i = MAX_AXIS_CNT - 1; i > cutAxis_; --i) {
        innerEles *= xShape_[i];
    }
    mainTileEles_ = static_cast<uint32_t>(innerEles * cutFactor_);
    batchEles_ = innerEles * xShape_[cutAxis_];
    // 计算行长度，k * 行内轴积
    int8_t axis = MAX_AXIS_CNT - 1;
    for (; axis > xInnerAxisStart_; --axis) {
        rowInnerProd_ *= xShape_[axis];
    }
    rowLen_ = rowInnerProd_ * sInnerFactor_;
    // 计算组数，区间：[切分轴,...,s轴)
    --axis;
    uint32_t groupCnt = 1;
    for (; axis > cutAxis_; --axis) {
        groupCnt *= xShape_[axis];
    }
    // 切 s 轴时组数量为 1；否则组数量 = (s 轴与切分轴之间的轴积) × 切分轴主/尾块大小
    groupMainCnt_ = isCutAxisS_ ? 1 : groupCnt * cutMainSize_;
    groupTailCnt_ = isCutAxisS_ ? 1 : groupCnt * cutTailSize_;

    // CopyIn 参数（首次 CopyIn 依赖，必须在拷贝前算完）
    // 组内行数 = ceil(s 跨度 / k)；组有效元素数 = s 跨度 * 行内轴积；
    // dstStride = 32B 对齐后组内占用的 block 数 - 组有效数据占用的 block 数（GM->UB 的组间跳步）。
    groupRowCntMain_ = Ops::Base::CeilDiv(sMainSpan_, static_cast<uint32_t>(sInnerFactor_));
    groupRowCntTail_ = Ops::Base::CeilDiv(sTailSpan_, static_cast<uint32_t>(sInnerFactor_));
    groupSizeMain_ = sMainSpan_ * rowInnerProd_;
    groupSizeTail_ = sTailSpan_ * rowInnerProd_;
    inDstStrideMain_ = static_cast<int64_t>(Ops::Base::CeilDiv(groupRowCntMain_ * rowLen_, UB_BLOCK_ELES)) -
                       static_cast<int64_t>(Ops::Base::CeilDiv(groupSizeMain_, UB_BLOCK_ELES));
    inDstStrideTail_ = static_cast<int64_t>(Ops::Base::CeilDiv(groupRowCntTail_ * rowLen_, UB_BLOCK_ELES)) -
                       static_cast<int64_t>(Ops::Base::CeilDiv(groupSizeTail_, UB_BLOCK_ELES));
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcRowIndicesParam()
{
    // GenRowIndices 只依赖：输出侧各轴 shape（yShape_）、输入/输出轴映射（permX2Y_）、
    // s 轴在输出侧的位置（yInnerAxisStart_）。只把这三项提前到索引计算之前，
    // 剩余公共参数全部放到索引之后的 CalcRestParams，让 VF 索引生成尽早启动。
    for (int8_t i = 0; i < MAX_AXIS_CNT; i++) {
        yShape_[i] = xShape_[perm_[i]];
        permX2Y_[perm_[i]] = i;
    }
    yInnerAxisStart_ = permX2Y_[xInnerAxisStart_];
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcRestParams()
{
    CalcRowStrideParams();
    CalcOutBlockParams();
    CalcOutAxisLoopParams();
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcRowStrideParams()
{
    // 计算输出侧 s 轴之外/之内（寄存器内轴）的乘积：
    //   yRowSOuterProd_（beforeProd）= 输出序中 s 轴之前（更外）的内轴积
    //   yInnerProdAfterS_（afterProd）= 输出序中 s 轴之后（更内）的内轴积
    // 二者均为寄存器内轴（s 轴之外）的 shape 乘积，搬出时用于 s 轴补pad的分解。
    // 依赖 CalcRowIndicesParam 产出的 permX2Y_ / yInnerAxisStart_。
    yRowSOuterProd_ = 1;
    yInnerProdAfterS_ = 1;
    for (int8_t r = xInnerAxisStart_ + 1; r < MAX_AXIS_CNT; ++r) {
        if (permX2Y_[r] < yInnerAxisStart_) {
            yRowSOuterProd_ *= xShape_[r];
        } else if (permX2Y_[r] > yInnerAxisStart_) {
            yInnerProdAfterS_ *= xShape_[r];
        }
    }
    // 输入 tile 组间距（32B对齐）：组数据大小 + 组间补pad。组内行数用主块值（索引按主块生成，
    // 切 s 时组数为 1，尾块的组距不参与寻址）。
    xUbGrpStride_ = Ops::Base::CeilDiv(groupRowCntMain_ * rowLen_, UB_BLOCK_ELES) * UB_BLOCK_ELES;
    // y 侧每子块每 before 位置的有效 s 元素数 = k * afterProd
    ySEles_ = sInnerFactor_ * yInnerProdAfterS_;
    // 输出 tile 组间距（Compute 的 Scatter 与 CopyOut 共用同一 yLocal 布局）：
    //   布局恒为 [beforeProd][sIdxSpan_][afterProd]，即本 tile 的 s 段在组内连续、pad 追加在 s 段之后，
    //   子块（k 行）按 ySEles_ 在 s 段内推进；索引按主块 s 跨度生成，主块/尾块共用。
    //   无pad：组内完全连续（sMainPad_ = 0 时段首尾相接），组距 = groupRowCntMain_ * rowLen_（32B对齐）
    //   有pad：组距 = beforeProd * sIdxSpan_ * afterProd（32B对齐），即主块 s 跨度 + sMainPad 段
    if (sMainPad_ > 0) {
        yUbGrpStride_ = Ops::Base::CeilAlign(yRowSOuterProd_ * sIdxSpan_ * yInnerProdAfterS_, UB_BLOCK_ELES);
    } else {
        yUbGrpStride_ = Ops::Base::CeilAlign(groupRowCntMain_ * rowLen_, UB_BLOCK_ELES);
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcOutBlockParams()
{
    // CopyOut 块级搬出参数（主块/尾块两套，与 tileIdx 无关）
    // 不切 s 且无 pad 时整个组在 GM/UB 上都连续，一次搬出；其余情况按
    // [beforeProd][tile 内 s 跨度][afterProd] 分块：块内连续，块间 UB 有 pad 间隙、GM 有轴长间隙。
    // 分支条件 (isCutAxisS_ || sMainPad_ > 0) 与 tileIdx 无关：非切 s 时 pad 恒为 sMainPad_。
    if (isCutAxisS_ || sMainPad_ > 0) {
        //   blockLen  = tile 内 s 跨度 × afterProd（一个 before 位置上的整段 s，字节）
        //   blockCount= beforeProd（before 位置循环）
        //   srcStride = UB 上相邻 before 位置的块后空隙（32B 单位，见下方说明）
        //   dstStride = GM 上相邻 before 位置的间隔 = (s 轴整轴 - 本 tile 的 s 跨度)×afterProd（字节）；
        //               非切 s 时本 tile 覆盖整轴，间隔为 0（输出组内完全连续）
        // UB 上一段（一个 before 位置）的跨度 = (s 跨度 + pad) × afterProd，即 sIdxSpan_ 段；
        // beforeProd > 1 时 tiling 保证其为 32B 整数倍（beforeProd == 1 时 blockCount=1，srcStride 不生效）。
        // DataCopyPad UB->GM 的块步进为 align32(blockLen) + srcStride×32B（blockLen 未对齐时硬件会在
        // 块尾补 dummy 到 32B），因此块后空隙 = 段跨度 - align32(blockLen)，不能用 pad 字节数直接换算。
        outBlockCount_ = yRowSOuterProd_;
        outBlockLenMain_ = sMainSpan_ * yInnerProdAfterS_ * sizeof(T);
        outBlockLenTail_ = sTailSpan_ * yInnerProdAfterS_ * sizeof(T);
        const uint64_t ySegBytes = static_cast<uint64_t>(sIdxSpan_) * yInnerProdAfterS_ * sizeof(T);
        const uint64_t yBlockLenMainAligned = Ops::Base::CeilAlign(static_cast<uint64_t>(outBlockLenMain_),
                                                                   static_cast<uint64_t>(UB_BLOCK_BYTES));
        const uint64_t yBlockLenTailAligned = Ops::Base::CeilAlign(static_cast<uint64_t>(outBlockLenTail_),
                                                                   static_cast<uint64_t>(UB_BLOCK_BYTES));
        // 块后空隙（32B 单位）= (段跨度 - align32(blockLen)) / 32B；blockCount<=1 时块间步长不生效，
        // 置 0 避免 beforeProd==1/切 s 且 blockLen 未按 32B 对齐时出现负步长
        if (outBlockCount_ > 1) {
            outSrcStrideMain_ = (static_cast<int64_t>(ySegBytes) - static_cast<int64_t>(yBlockLenMainAligned)) /
                                static_cast<int64_t>(UB_BLOCK_BYTES);
            outSrcStrideTail_ = (static_cast<int64_t>(ySegBytes) - static_cast<int64_t>(yBlockLenTailAligned)) /
                                static_cast<int64_t>(UB_BLOCK_BYTES);
        } else {
            outSrcStrideMain_ = 0;
            outSrcStrideTail_ = 0;
        }
        outDstStrideMain_ = static_cast<int64_t>(sAxisFull_ - sMainSpan_) * yInnerProdAfterS_ * sizeof(T);
        outDstStrideTail_ = static_cast<int64_t>(sAxisFull_ - sTailSpan_) * yInnerProdAfterS_ * sizeof(T);
        if (outBlockCount_ <= 1) {
            outDstStrideMain_ = 0;
            outDstStrideTail_ = 0;
        }
    } else {
        // 不切 s 且无 pad：组内数据（含所有 before 位置）连续，整组一次搬出
        outBlockCount_ = 1;
        outBlockLenMain_ = groupSizeMain_ * sizeof(T);
        outBlockLenTail_ = groupSizeTail_ * sizeof(T);
        outSrcStrideMain_ = 0;
        outSrcStrideTail_ = 0;
        outDstStrideMain_ = 0;
        outDstStrideTail_ = 0;
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcOutAxisLoopParams()
{
    // CopyOut 输出侧 GM 步长 / 外轴搬出顺序（与 tileIdx 无关）
    // y 各输出轴在 GM 上的步长（元素）
    yGmStride_[MAX_AXIS_CNT - 1] = 1;
    for (int8_t i = MAX_AXIS_CNT - 1; i > 0; --i) {
        yGmStride_[i - 1] = yGmStride_[i] * yShape_[i];
    }
    // 组枚举按输入轴序（s-1 最快），轴 a 每步跨越的组数 = Π_{i>a}^{s-1} xShape_[i]
    uint64_t groupStepAccum = 1;
    for (int8_t a = xInnerAxisStart_ - 1; a >= cutAxis_; --a) {
        groupsPerStep_[a] = groupStepAccum;
        groupStepAccum *= xShape_[a];
    }
    // 收集参与搬出的外轴（切 s 轴时切分轴不参与，s 轴已由块级覆盖），并按输出位置降序（内→外）
    outerAxisCnt_ = 0;
    for (int8_t a = cutAxis_; a < xInnerAxisStart_; ++a) {
        if (a == cutAxis_ && isCutAxisS_) {
            continue;
        }
        outerAxis_[outerAxisCnt_++] = a;
    }
    for (int32_t i = 0; i < outerAxisCnt_; ++i) {
        for (int32_t j = i + 1; j < outerAxisCnt_; ++j) {
            if (permX2Y_[outerAxis_[j]] > permX2Y_[outerAxis_[i]]) {
                int8_t tmp = outerAxis_[i];
                outerAxis_[i] = outerAxis_[j];
                outerAxis_[j] = tmp;
            }
        }
    }
    // 每级 loop 的块大小 / 源跳步 / 目标跳步。块大小只在切分轴层级区分主块/尾块，
    // 该层级在 CopyOut 中按 isTail_ 覆盖为 cutMainSize_/cutTailSize_。
    cutAxisLoopLevel_ = NO_CUT_AXIS_LOOP_LEVEL;
    for (int32_t l = 0; l < outerAxisCnt_; ++l) {
        if (l >= MAX_REG_OUTER_AXIS_CNT) {
            break; // 超出支持层数（tiling 应保证不触发）
        }
        int8_t outerAxisIdx = outerAxis_[l];
        if (outerAxisIdx == cutAxis_) {
            loopSize_[l] = cutMainSize_;
            cutAxisLoopLevel_ = l;
        } else {
            loopSize_[l] = static_cast<uint32_t>(xShape_[outerAxisIdx]);
        }
        loopSrcStride_[l] = static_cast<int64_t>(groupsPerStep_[outerAxisIdx]) * yUbGrpStride_ * sizeof(T);
        loopDstStride_[l] = static_cast<int64_t>(yGmStride_[permX2Y_[outerAxisIdx]]) * sizeof(T);
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::UpdateTileParams(int64_t tileIdx)
{
    batchId_ = static_cast<uint64_t>(tileIdx) / cutAxisTileCnt_;
    cutAxisId_ = static_cast<uint64_t>(tileIdx) - batchId_ * cutAxisTileCnt_;
    isTail_ = (cutAxisId_ + 1) * mainTileEles_ > batchEles_;
    // 以下几项的主块/尾块取值均与 tileIdx 无关，已在 CalcInitParams / CalcRestParams 中一次算好，
    // 这里只按 isTail_ 选择，避免在 tile 循环里重复计算（切 s 轴时尾块 s 跨度与主块不同）。
    groupCnt_ = isTail_ ? groupTailCnt_ : groupMainCnt_;
    groupRowCnt_ = isTail_ ? groupRowCntTail_ : groupRowCntMain_;
    groupSize_ = isTail_ ? groupSizeTail_ : groupSizeMain_;
    inDstStride_ = isTail_ ? inDstStrideTail_ : inDstStrideMain_;
}

template <typename T>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFCalcIndiceWithYi(Reg::RegTensor<IdxType>& gatherIdx,
                                                                             Reg::RegTensor<IdxType>& scatterIdx,
                                                                             Reg::RegTensor<IdxType>& yAxisCoord,
                                                                             Reg::MaskReg& mask, IdxType yXStride,
                                                                             IdxType yUbStride)
{
    // gather索引： gIdx += yAxisCoord * y_x_stride_i
    Reg::RegTensor<IdxType> xStrideReg;
    Reg::Duplicate(xStrideReg, yXStride);
    Reg::MulAddDst(gatherIdx, yAxisCoord, xStrideReg, mask);
    // scatter索引： sIdx += yAxisCoord * y_ub_stride_i
    Reg::RegTensor<IdxType> ubStrideReg;
    Reg::Duplicate(ubStrideReg, yUbStride);
    Reg::MulAddDst(scatterIdx, yAxisCoord, ubStrideReg, mask);
}

template <typename T>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFCalcIndiceWithRestIdx(Reg::RegTensor<IdxType>& gatherIdx,
                                                                                  Reg::RegTensor<IdxType>& scatterIdx,
                                                                                  Reg::RegTensor<IdxType>& yLinearIndex,
                                                                                  Reg::MaskReg& mask, IdxType yShape,
                                                                                  IdxType yXStride, IdxType yUbStride)
{
    Reg::RegTensor<IdxType> tmpRest;
    Reg::RegTensor<IdxType> tmpProd;
    Reg::RegTensor<IdxType> tmpDivisor;
    // 索引组成： yLinearIndex = (...) * y_shape_n + lastAxisCoord
    Reg::RegTensor<IdxType> lastAxisCoord;
    // 计算末维值： lastAxisCoord = yLinearIndex % y_shape_n
    Reg::Duplicate(tmpDivisor, yShape);
    Reg::Div(tmpRest, yLinearIndex, tmpDivisor, mask);
    Reg::Muls(tmpProd, tmpRest, yShape, mask);
    Reg::Sub(lastAxisCoord, yLinearIndex, tmpProd, mask);
    yLinearIndex = tmpRest;
    VFCalcIndiceWithYi(gatherIdx, scatterIdx, lastAxisCoord, mask, yXStride, yUbStride);
}

template <typename T>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFGenRowIndicesOneReg(
    Reg::RegTensor<IdxType>& gatherIdx, Reg::RegTensor<IdxType>& scatterIdx, Reg::MaskReg& mask, RangeType start,
    IdxType yShape1, IdxType yShape2, IdxType yShape3, IdxType yXStride0, IdxType yXStride1, IdxType yXStride2,
    IdxType yXStride3, IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2, IdxType yUbStride3)
{
    Reg::Duplicate(gatherIdx, 0U);
    Reg::Duplicate(scatterIdx, 0U);
    Reg::RegTensor<IdxType> yLinearIndex;
    Reg::Arange((Reg::RegTensor<RangeType>&)yLinearIndex, start);
    VFCalcIndiceWithRestIdx(gatherIdx, scatterIdx, yLinearIndex, mask, yShape3, yXStride3, yUbStride3);
    VFCalcIndiceWithRestIdx(gatherIdx, scatterIdx, yLinearIndex, mask, yShape2, yXStride2, yUbStride2);
    VFCalcIndiceWithRestIdx(gatherIdx, scatterIdx, yLinearIndex, mask, yShape1, yXStride1, yUbStride1);
    VFCalcIndiceWithYi(gatherIdx, scatterIdx, yLinearIndex, mask, yXStride0, yUbStride0);
}

template <typename T>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFExpandWordIdx(Reg::RegTensor<IdxType>& wordIdx,
                                                                          Reg::RegTensor<IdxType>& elemIdx,
                                                                          Reg::MaskReg& mask)
{
    // 8B：元素索引按“4B + 大小为 2 的不转置尾轴”展开成字索引（2e, 2e+1），交错成 64 个字 lane
    Reg::RegTensor<IdxType> lowWord;
    Reg::RegTensor<IdxType> highWord;
    Reg::RegTensor<IdxType> wordIdxTmp;
    Reg::ShiftLefts(lowWord, elemIdx, WORD_INDEX_SHIFT, mask);
    Reg::Adds(highWord, lowWord, SECOND_WORD_OFFSET, mask);
    Reg::Interleave(wordIdx, wordIdxTmp, lowWord, highWord);
}

template <typename T>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFCalcHalfMasks(Reg::MaskReg& maskLow, Reg::MaskReg& maskHigh,
                                                                          IdxType rowLen)
{
    // 1B：行内最多 256 个元素，拆成低/高各 128 个 b16 lane 计算（过程计算不支持 u8 算术）
    Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<IdxType> dataIdx;
    Reg::Arange((Reg::RegTensor<RangeType>&)dataIdx, 0);
    const IdxType halfLen = static_cast<IdxType>(IDX_BUF_SIZE / sizeof(IdxType));
    // Host 保证 1B 的 rowLen ∈ (halfLen, 2 * halfLen]，低半区固定满 128 lane，高半区取剩余部分
    const IdxType highCount = static_cast<IdxType>(rowLen - halfLen);
    maskLow = maskAll;
    Reg::Compares<IdxType, CMPMODE::LT>(maskHigh, dataIdx, highCount, maskAll);
}

template <typename T>
template <bool packScatter>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFGenRowIndices1B(
    __ubuf__ T* idxBase, IdxType rowLen, IdxType yShape1, IdxType yShape2, IdxType yShape3, IdxType yXStride0,
    IdxType yXStride1, IdxType yXStride2, IdxType yXStride3, IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2,
    IdxType yUbStride3)
{
    Reg::MaskReg maskLow;
    Reg::MaskReg maskHigh;
    VFCalcHalfMasks(maskLow, maskHigh, rowLen);
    Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    const IdxType halfLen = static_cast<IdxType>(IDX_BUF_SIZE / sizeof(IdxType));

    Reg::RegTensor<IdxType> gatherIdxLow;
    Reg::RegTensor<IdxType> scatterIdxLow;
    VFGenRowIndicesOneReg(gatherIdxLow, scatterIdxLow, maskLow, 0U, yShape1, yShape2, yShape3, yXStride0, yXStride1,
                          yXStride2, yXStride3, yUbStride0, yUbStride1, yUbStride2, yUbStride3);
    Reg::RegTensor<IdxType> gatherIdxHigh;
    Reg::RegTensor<IdxType> scatterIdxHigh;
    VFGenRowIndicesOneReg(gatherIdxHigh, scatterIdxHigh, maskHigh, halfLen, yShape1, yShape2, yShape3, yXStride0,
                          yXStride1, yXStride2, yXStride3, yUbStride0, yUbStride1, yUbStride2, yUbStride3);

    // Gather 索引按 128B 半区写入 UB：DIST_PACK_B16 直接取每个 b16 lane 的低字节连续写出，
    // 省去先 Pack 再 Store 的指令
    Reg::StoreAlign<GatherIdxType, Reg::StoreDist::DIST_PACK_B16>(
        (__ubuf__ GatherIdxType*)idxBase, (Reg::RegTensor<GatherIdxType>&)gatherIdxLow, maskAll);
    Reg::StoreAlign<GatherIdxType, Reg::StoreDist::DIST_PACK_B16>(
        (__ubuf__ GatherIdxType*)(idxBase + halfLen), (Reg::RegTensor<GatherIdxType>&)gatherIdxHigh, maskAll);

    if constexpr (packScatter) {
        // 输出尾轴长度为偶数：直接复用元素级 scatterIdxLow/High，
        // 取偶数元素（每对第一个）拼成 128 个 pair，元素偏移右移 1 位转为 2B scatter 索引。
        Reg::RegTensor<IdxType> scatterPair;
        Reg::RegTensor<IdxType> scatterPairOdd;
        Reg::DeInterleave(scatterPair, scatterPairOdd, scatterIdxLow, scatterIdxHigh);
        Reg::ShiftRights(scatterPair, scatterPair, PAIR_INDEX_SHIFT, maskAll);
        // 索引区整块写出即可，多余 lane 为 0，实际有效 lane 由 Compute 的 Scatter mask 控制
        Reg::StoreAlign((__ubuf__ IdxType*)(idxBase + SCATTER_IDX_1_OFFSET / sizeof(T)), scatterPair, maskAll);
    } else {
        // 分两份：低/高半区各 128 个元素，供两次 scatter 使用
        Reg::StoreAlign((__ubuf__ IdxType*)(idxBase + SCATTER_IDX_1_OFFSET / sizeof(T)), scatterIdxLow, maskAll);
        Reg::StoreAlign((__ubuf__ IdxType*)(idxBase + SCATTER_IDX_2_OFFSET / sizeof(T)), scatterIdxHigh, maskAll);
    }
}

template <typename T>
inline __simd_callee__ void TransposeRegGatherScatter<T>::VFGenRowIndicesNon1B(
    __ubuf__ T* idxBase, IdxType rowLen, IdxType yShape1, IdxType yShape2, IdxType yShape3, IdxType yXStride0,
    IdxType yXStride1, IdxType yXStride2, IdxType yXStride3, IdxType yUbStride0, IdxType yUbStride1, IdxType yUbStride2,
    IdxType yUbStride3)
{
    Reg::MaskReg maskAll = Reg::CreateMask<IdxType, Reg::MaskPattern::ALL>();
    Reg::RegTensor<IdxType> dataIdx;
    Reg::MaskReg mask;
    Reg::Arange((Reg::RegTensor<RangeType>&)dataIdx, 0);
    Reg::Compares<IdxType, CMPMODE::LT>(mask, dataIdx, rowLen, maskAll);
    Reg::RegTensor<IdxType> gatherIdx;
    Reg::RegTensor<IdxType> scatterIdx;
    VFGenRowIndicesOneReg(gatherIdx, scatterIdx, mask, 0U, yShape1, yShape2, yShape3, yXStride0, yXStride1, yXStride2,
                          yXStride3, yUbStride0, yUbStride1, yUbStride2, yUbStride3);
    if constexpr (sizeof(T) == sizeof(int64_t)) {
        // 8B：元素索引按“4B + 大小为 2 的不转置尾轴”展开成 64 个 4B 字索引
        Reg::RegTensor<IdxType> gatherWordIdx;
        Reg::RegTensor<IdxType> scatterWordIdx;
        VFExpandWordIdx(gatherWordIdx, gatherIdx, maskAll);
        VFExpandWordIdx(scatterWordIdx, scatterIdx, maskAll);
        Reg::StoreAlign((__ubuf__ IdxType*)idxBase, gatherWordIdx, maskAll);
        Reg::StoreAlign((__ubuf__ ScatterIdxType*)(idxBase + SCATTER_IDX_1_OFFSET / sizeof(T)), scatterWordIdx,
                        maskAll);
    } else {
        Reg::StoreAlign((__ubuf__ IdxType*)idxBase, gatherIdx, maskAll);
        Reg::StoreAlign((__ubuf__ ScatterIdxType*)(idxBase + SCATTER_IDX_1_OFFSET / sizeof(T)), scatterIdx, maskAll);
    }
}

template <typename T>
template <bool packScatter>
inline __simd_vf__ void TransposeRegGatherScatter<T>::VFGenRowIndices(__ubuf__ T* idxBase, IdxType rowLen,
                                                                      IdxType yShape1, IdxType yShape2, IdxType yShape3,
                                                                      IdxType yXStride0, IdxType yXStride1,
                                                                      IdxType yXStride2, IdxType yXStride3,
                                                                      IdxType yUbStride0, IdxType yUbStride1,
                                                                      IdxType yUbStride2, IdxType yUbStride3)
{
    if constexpr (sizeof(T) == sizeof(int8_t)) {
        VFGenRowIndices1B<packScatter>(idxBase, rowLen, yShape1, yShape2, yShape3, yXStride0, yXStride1, yXStride2,
                                       yXStride3, yUbStride0, yUbStride1, yUbStride2, yUbStride3);
    } else {
        VFGenRowIndicesNon1B(idxBase, rowLen, yShape1, yShape2, yShape3, yXStride0, yXStride1, yXStride2, yXStride3,
                             yUbStride0, yUbStride1, yUbStride2, yUbStride3);
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CalcInnerIndexParams(
    uint32_t yShape[MAX_REG_INNER_AXIS_CNT], uint32_t yXStride[MAX_REG_INNER_AXIS_CNT],
    uint32_t yUbStride[MAX_REG_INNER_AXIS_CNT]) const
{
    uint32_t xStride[MAX_REG_INNER_AXIS_CNT] = {1, 1, 1, 1};
    // 1/2/4/8B 统一按元素粒度生成索引；8B 在 VF 内再展开为 32bit 字索引
    const int8_t innerAxisOffset = MAX_AXIS_CNT - MAX_REG_INNER_AXIS_CNT;
    for (int8_t i = 0; i < MAX_AXIS_CNT - xInnerAxisStart_; ++i) {
        int8_t rightAxis = MAX_AXIS_CNT - i;
        int8_t axis = rightAxis - 1;
        int8_t innerAxis = axis - innerAxisOffset;
        // 获取内轴shape
        yShape[innerAxis] = yShape_[axis];

        // 计算输入内轴在输入上的跳步
        if (rightAxis >= MAX_AXIS_CNT) {
            continue;
        }
        xStride[innerAxis] = xStride[innerAxis + 1] * xShape_[rightAxis];
    }
    // 输出shape是寄存器上的，需要把s轴修正为内轴因子
    yShape[yInnerAxisStart_ - innerAxisOffset] = sInnerFactor_;

    for (int8_t i = 0; i < MAX_AXIS_CNT - xInnerAxisStart_; ++i) {
        int8_t rightAxis = MAX_AXIS_CNT - i;
        int8_t axis = rightAxis - 1;
        int8_t innerAxis = axis - innerAxisOffset;
        // 计算输出内轴在输入上的跳步
        yXStride[innerAxis] = xStride[perm_[axis] - innerAxisOffset];

        // 计算输出内轴在输出UB上的跳步
        if (rightAxis >= MAX_AXIS_CNT) {
            continue;
        }
        int32_t rightAxisShape = yShape_[rightAxis];
        // 如果当前是 s 轴
        if (rightAxis == yInnerAxisStart_) {
            if (isCutAxisS_) {
                // 切 s 轴：主块/尾块共用一份索引，跨度取 sIdxSpan_ = 主块 s 跨度 + sMainPad
                // （sIdxSpan_ 已含 pad，不能再叠加当前 tile 的 pad）
                rightAxisShape = static_cast<int32_t>(sIdxSpan_);
            } else {
                // 不切 s 轴：s 轴整轴进 tile，跨度 = 输出轴长 + sMainPad
                rightAxisShape = static_cast<int32_t>(yShape_[rightAxis]) + static_cast<int32_t>(sMainPad_);
            }
        }
        yUbStride[innerAxis] = yUbStride[innerAxis + 1] * rightAxisShape;
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::GenRowIndices()
{
    // 内轴大小在UB上能放下
    uint32_t yShape[MAX_REG_INNER_AXIS_CNT] = {1, 1, 1, 1};
    uint32_t yXStride[MAX_REG_INNER_AXIS_CNT] = {1, 1, 1, 1};
    uint32_t yUbStride[MAX_REG_INNER_AXIS_CNT] = {1, 1, 1, 1};
    CalcInnerIndexParams(yShape, yXStride, yUbStride);

    __ubuf__ T* idxBase = (__ubuf__ T*)idxLocal_.GetPhyAddr();
    if constexpr (sizeof(T) == sizeof(int8_t)) {
        // 1B 输出尾轴（寄存器内最内层轴；s 轴位于输出尾轴时为 k）长度为偶数，可成对合并 Scatter
        packScatter1B_ = ((yShape[INNER_AXIS_3] & 1) == 0);
        if (packScatter1B_) {
            asc_vf_call<VFGenRowIndices<true>>(
                idxBase, rowLen_, yShape[INNER_AXIS_1], yShape[INNER_AXIS_2], yShape[INNER_AXIS_3],
                yXStride[INNER_AXIS_0], yXStride[INNER_AXIS_1], yXStride[INNER_AXIS_2], yXStride[INNER_AXIS_3],
                yUbStride[INNER_AXIS_0], yUbStride[INNER_AXIS_1], yUbStride[INNER_AXIS_2], yUbStride[INNER_AXIS_3]);
            return;
        }
    }
    asc_vf_call<VFGenRowIndices<false>>(idxBase, rowLen_, yShape[INNER_AXIS_1], yShape[INNER_AXIS_2],
                                        yShape[INNER_AXIS_3], yXStride[INNER_AXIS_0], yXStride[INNER_AXIS_1],
                                        yXStride[INNER_AXIS_2], yXStride[INNER_AXIS_3], yUbStride[INNER_AXIS_0],
                                        yUbStride[INNER_AXIS_1], yUbStride[INNER_AXIS_2], yUbStride[INNER_AXIS_3]);
}

template <typename T>
template <bool packScatter>
inline __simd_vf__ void TransposeRegGatherScatter<T>::ComputeScatterVF(__ubuf__ T* xBase, __ubuf__ T* yBase,
                                                                       __ubuf__ T* idxBase, uint16_t groupCnt,
                                                                       uint16_t grpRowCnt, uint16_t rowLen,
                                                                       uint32_t yRowOffset, uint32_t inGroupBlockSize,
                                                                       uint32_t outGroupStride)
{
    Reg::MaskReg mask;
    Reg::MaskReg maskLow;
    Reg::MaskReg maskHigh;
    if constexpr (sizeof(T) == sizeof(int8_t) && !packScatter) {
        VFCalcHalfMasks(maskLow, maskHigh, rowLen);
    } else {
        // 2B/4B：每元素 1 个 scatter lane；1B packScatter：相邻字节合并为 1 个 b16 lane；
        // 8B 按 4B 字：每个元素展开为 sizeof(T)/sizeof(uint32_t) 个 lane
        uint32_t scatterLaneCnt = static_cast<uint32_t>(rowLen);
        if constexpr (sizeof(T) == sizeof(int8_t)) {
            scatterLaneCnt /= static_cast<uint32_t>(sizeof(ScatterDataType));
        } else if constexpr (sizeof(T) > sizeof(ScatterDataType)) {
            scatterLaneCnt *= static_cast<uint32_t>(sizeof(T) / sizeof(ScatterDataType));
        }
        mask = Reg::UpdateMask<ScatterDataType>(scatterLaneCnt);
    }

    // 加载预计算索引（主块/尾块共用；索引按主块 s 跨度生成）
    Reg::RegTensor<GatherIdxType> gatherIdxReg;
    Reg::LoadAlign(gatherIdxReg, (__ubuf__ GatherIdxType*)idxBase);
    Reg::RegTensor<ScatterIdxType> scatterIdxReg;
    Reg::RegTensor<ScatterIdxType> scatterIdxReg2;
    Reg::LoadAlign(scatterIdxReg, (__ubuf__ ScatterIdxType*)(idxBase + SCATTER_IDX_1_OFFSET / sizeof(T)));
    if constexpr (sizeof(T) == sizeof(int8_t) && !packScatter) {
        Reg::LoadAlign(scatterIdxReg2, (__ubuf__ ScatterIdxType*)(idxBase + SCATTER_IDX_2_OFFSET / sizeof(T)));
    }

    Reg::RegTensor<T> xReg;
    Reg::RegTensor<T> yReg;
    Reg::RegTensor<ScatterDataType> yRegLow;
    Reg::RegTensor<ScatterDataType> yRegHigh;

    // 外轴循环
    for (uint16_t gIdx = 0; gIdx < groupCnt; ++gIdx) {
        __ubuf__ T* xGrpAddr = xBase + gIdx * inGroupBlockSize;
        __ubuf__ T* yGrpAddr = yBase + gIdx * outGroupStride;

        Reg::UnalignRegForLoad uregLoad;
        Reg::LoadUnAlignPre<T>(uregLoad, xGrpAddr);

        // 组内行循环
        for (uint16_t row = 0; row < grpRowCnt; ++row) {
            __ubuf__ T* xRowAddr = xGrpAddr + row * rowLen;
            __ubuf__ T* yRowAddr = yGrpAddr + row * yRowOffset;
            Reg::LoadUnAlign(xReg, uregLoad, xRowAddr);
            if constexpr (sizeof(T) == sizeof(int8_t) && !packScatter) {
                Reg::Gather((Reg::RegTensor<GatherIdxType>&)yReg, (Reg::RegTensor<GatherIdxType>&)xReg, gatherIdxReg);
                // 1B：UnPack 成 b16 lane 后分低/高半区各 scatter 一次（Scatter 不支持 u8 过程值）
                Reg::UnPack<ScatterDataType, GatherIdxType, Reg::HighLowPart::LOWEST>(
                    (Reg::RegTensor<ScatterDataType>&)yRegLow, (Reg::RegTensor<GatherIdxType>&)yReg);
                Reg::UnPack<ScatterDataType, GatherIdxType, Reg::HighLowPart::HIGHEST>(
                    (Reg::RegTensor<ScatterDataType>&)yRegHigh, (Reg::RegTensor<GatherIdxType>&)yReg);
                Reg::Scatter(yRowAddr, (Reg::RegTensor<T>&)yRegLow, scatterIdxReg, maskLow);
                Reg::Scatter(yRowAddr, (Reg::RegTensor<T>&)yRegHigh, scatterIdxReg2, maskHigh);
            } else {
                // 2B/4B 按元素宽度；1B packScatter 按相邻字节对（b16）；8B 按 4B 字
                Reg::Gather((Reg::RegTensor<GatherIdxType>&)yReg, (Reg::RegTensor<GatherIdxType>&)xReg, gatherIdxReg);
                Reg::Scatter((__ubuf__ ScatterDataType*)yRowAddr, (Reg::RegTensor<ScatterDataType>&)yReg, scatterIdxReg,
                             mask);
            }
        }
    }
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::Compute(const LocalTensor<T>& xLocal, const LocalTensor<T>& yLocal)
{
    __ubuf__ T* xBase = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ T* yBase = (__ubuf__ T*)yLocal.GetPhyAddr();
    __ubuf__ T* idxBase = (__ubuf__ T*)idxLocal_.GetPhyAddr();
    if constexpr (sizeof(T) == sizeof(int8_t)) {
        if (packScatter1B_) {
            asc_vf_call<ComputeScatterVF<true>>(xBase, yBase, idxBase, static_cast<uint16_t>(groupCnt_),
                                                static_cast<uint16_t>(groupRowCnt_), static_cast<uint16_t>(rowLen_),
                                                ySEles_, xUbGrpStride_, yUbGrpStride_);
            return;
        }
    }
    asc_vf_call<ComputeScatterVF<false>>(xBase, yBase, idxBase, static_cast<uint16_t>(groupCnt_),
                                         static_cast<uint16_t>(groupRowCnt_), static_cast<uint16_t>(rowLen_), ySEles_,
                                         xUbGrpStride_, yUbGrpStride_);
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CopyIn(const LocalTensor<T>& xLocal)
{
    // 计算X起始地址，将输入切分轴前面的轴合并视为 batch轴
    uint64_t xStart = batchId_ * batchEles_ + cutAxisId_ * mainTileEles_;
    // 以s轴之外为外轴，以s轴为内轴，s轴对齐到k的倍数，从而忽略尾行。
    // groupCnt_ / groupRowCnt_ / groupSize_（UpdateTileParams 按主块/尾块选择）以及 dstStride
    // （CalcInitParams 预计算的 inDstStride*_）均与 tileIdx 无关，这里只做搬移参数组装。
    int64_t dstStride = inDstStride_;
    DataCopyExtParams copyInParams;
    copyInParams.blockCount = static_cast<uint16_t>(groupCnt_);
    copyInParams.blockLen = static_cast<uint32_t>(groupSize_ * sizeof(T));
    copyInParams.srcStride = 0;
    copyInParams.dstStride = static_cast<uint32_t>(dstStride);
    DataCopyPad(xLocal, xGM_[xStart], copyInParams, padParams_);
}

template <typename T>
inline __aicore__ uint64_t TransposeRegGatherScatter<T>::CalcOutStartOffset() const
{
    // 分解 tileIdx → 输入轴坐标（batch 轴 + 切分轴）
    // 切分轴之前的外轴整体视为 batch 轴，混合进制解码
    uint64_t inputAxisCoords[MAX_AXIS_CNT] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t rest = batchId_;
    for (int8_t i = cutAxis_ - 1; i > 0; --i) {
        inputAxisCoords[i] = rest % xShape_[i];
        rest /= xShape_[i];
    }
    inputAxisCoords[0] = rest;
    inputAxisCoords[cutAxis_] = cutAxisId_ * cutFactor_;

    // 输出 GM 起始偏移：输入轴坐标按 permX2Y_ 映射到输出轴
    // 区间 [cutAxis_+1, s) 的 CO 轴整轴进入本 tile，由下方外轴循环覆盖，不计入 yStart
    uint64_t yStart = 0;
    for (int8_t i = cutAxis_; i >= 0; --i) {
        yStart += yGmStride_[permX2Y_[i]] * inputAxisCoords[i];
    }
    return yStart;
}

template <typename T>
inline __aicore__ void TransposeRegGatherScatter<T>::CopyOut(const LocalTensor<T>& yLocal)
{
    const uint64_t yStart = CalcOutStartOffset();

    // 块级 / 外轴搬出参数（与 tileIdx 无关，CalcRestParams 已按主块/尾块算好）
    // DataCopyPad 内层：blockLen(字节) + blockCount，块间间隔为
    //   srcStride(UB, 32B单位) / dstStride(GM, 字节)
    // LoopMode loop1/loop2 及手动循环：每级 size + 全步长（字节，从本级 cycle 起点算）
    uint32_t blockLen = isTail_ ? outBlockLenTail_ : outBlockLenMain_;
    int64_t srcStride = isTail_ ? outSrcStrideTail_ : outSrcStrideMain_; // UB 侧块间隔（32B 单位）
    int64_t dstStride = isTail_ ? outDstStrideTail_ : outDstStrideMain_; // GM 侧块间隔（字节）
    // 切分轴所在 loop 层级的块大小主块/尾块不同，其余层级与 tileIdx 无关
    if (cutAxisLoopLevel_ != NO_CUT_AXIS_LOOP_LEVEL) {
        loopSize_[cutAxisLoopLevel_] = isTail_ ? cutTailSize_ : cutMainSize_;
    }

    // 组装 DataCopyPad + LoopMode 并执行
    DataCopyExtParams copyOutParams;
    copyOutParams.blockLen = blockLen;
    copyOutParams.blockCount = outBlockCount_;
    copyOutParams.srcStride = srcStride;
    copyOutParams.dstStride = dstStride;

    LoopModeParams loopParams;
    loopParams.loop1Size = loopSize_[LOOP_LEVEL_0];
    loopParams.loop1SrcStride = loopSrcStride_[LOOP_LEVEL_0];
    loopParams.loop1DstStride = loopDstStride_[LOOP_LEVEL_0];
    loopParams.loop2Size = loopSize_[LOOP_LEVEL_1];
    loopParams.loop2SrcStride = loopSrcStride_[LOOP_LEVEL_1];
    loopParams.loop2DstStride = loopDstStride_[LOOP_LEVEL_1];

    SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
    if (outerAxisCnt_ <= HW_LOOP_LEVEL_NUM) {
        DataCopyPad(yGM_[yStart], yLocal, copyOutParams);
    } else {
        // 手动循环：LOOP_LEVEL_2 最内、LOOP_LEVEL_5 最外
        for (uint32_t l5 = 0; l5 < loopSize_[LOOP_LEVEL_5]; ++l5) {
            for (uint32_t l4 = 0; l4 < loopSize_[LOOP_LEVEL_4]; ++l4) {
                for (uint32_t l3 = 0; l3 < loopSize_[LOOP_LEVEL_3]; ++l3) {
                    for (uint32_t l2 = 0; l2 < loopSize_[LOOP_LEVEL_2]; ++l2) {
                        int64_t srcOff = l2 * loopSrcStride_[LOOP_LEVEL_2] + l3 * loopSrcStride_[LOOP_LEVEL_3] +
                                         l4 * loopSrcStride_[LOOP_LEVEL_4] + l5 * loopSrcStride_[LOOP_LEVEL_5];
                        int64_t dstOff = l2 * loopDstStride_[LOOP_LEVEL_2] + l3 * loopDstStride_[LOOP_LEVEL_3] +
                                         l4 * loopDstStride_[LOOP_LEVEL_4] + l5 * loopDstStride_[LOOP_LEVEL_5];
                        DataCopyPad(yGM_[yStart + dstOff / sizeof(T)], yLocal[srcOff / sizeof(T)], copyOutParams);
                    }
                }
            }
        }
    }
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
}

} // namespace Transpose

#endif // KERNEL_TRANSPOSE_REGGATHER_SCATTER_H_
