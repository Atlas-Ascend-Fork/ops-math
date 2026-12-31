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
 * \file transpose_tiling_dual_side_tiling.h
 * \brief 输入/输出双切分通用 tiling 模板（gather Host 侧）
 */

#ifndef OP_HOST_TRANSPOSE_TILING_DUAL_SIDE_TILING_H
#define OP_HOST_TRANSPOSE_TILING_DUAL_SIDE_TILING_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include "util/math_util.h"

namespace optiling {
namespace TransposeGather {
static constexpr int16_t DST_INVALID_ALIGN_AXIS = -1;

/**
 * @brief 输入/输出双切分通用 tiling 模板（Header-Only，纯计算，无 TilingContext 依赖）
 *
 * 输入/输出两侧同时按各自轴序把区域拟合进 UB 预算：每侧维护切分轴、公共轴
 * 与独占整轴，并通过块对齐行距/预算兜底保证双方 UB 占用均不超过上限。
 *
 * ### 切分模型（十字区域）
 * 输入 shape 必须已完成"去一合轴"（去 size-1 轴 + 合并 perm 相邻递增连续轴，如 transpose 的
 * RemoveAxisV2 + MergeAxisV2），本模板不再做任何 compact。切分结果满足：
 *   - inAxis_/inFactor_：输入切分轴及每块因子（输入轴索引口径）；
 *   - outAxis_/outFactor_：输出切分轴及每块因子（outAxis_ 为"输出切分轴对应的输入轴索引"）；
 *     inAxis_ == outAxis_（两侧切同一根轴）时两侧因子恒相等；
 *   - totalCount_：块数 = CeilDiv(axis[inAxis_], inFactor_) [× CeilDiv(axis[outAxis_], outFactor_)（异轴时）]
 *     × 核间轴全量。每个 block 处理的区域（元素集合）：
 *       region = inFactor_（切 inAxis_）× outFactor_（切 outAxis_，同轴时不重复计）× 公共轴(整轴)
 *                × 单侧独占整轴(整轴)；核间轴每块步进 1；
 *   - 输入 UB tile 为该区域的 compact 布局，占用 = region；输出 UB tile 最内轴（输出尾轴）
 *     按 block 对齐存放，占用 = 行数 × CeilAlign(行长, blockElements)。
 *
 * ### 实现约定
 *   1. 纯计算类，不依赖 gert::TilingContext，便于单测直接构造输入与断言输出；
 *   2. 尾轴处理：尾轴大概率参与转置（输出尾轴 != 输入尾轴），初始内轴积走 sqrt 正方形块启发式；
 *      公共尾轴只有“按 block 对齐后能装进单侧预算且 UB 轴数量有余量”才预并入，
 *      否则留给切轴流程按同轴切分处理；
 *   3. 对齐轴：输入/输出两侧各自维护对齐轴位置（本侧迭代序）。gather 布局为输入 compact
 *      （inAlignPos = INVALID）、输出尾轴行对齐（outAlignPos = rank-1）；切分轴恰为对齐轴时
 *      因子受“对齐后仍不超预算”约束；
 *   4. 预算兜底（CapFactorByBudget）：按真实区域与输出对齐占用收敛因子，保证
 *      region <= maxBufElements 且输出对齐占用 <= maxBufElements；
 *   5. UB 轴数量上限（maxUbAxisCnt，含切分轴）：适配 kernel 的 UB 最大轴数限制；
 *      输入/输出轴总数上限由调用方在化简后保证；
 *   6. 全整型运算使用 uint64，公共轴积/期望内轴积不会发生 uint32 溢出。
 *
 * ### 输出 UB 布局契约（供 kernel 侧对齐）
 *   - 输入侧 compact：每块搬入 region 个元素，UB 占用 = region × eleLen；
 *   - 输出侧行对齐（outAlignPos = rank-1 时）：输出 tile 最内轴为输出尾轴（整轴或切分因子），
 *     行占用 = CeilAlign(行长, ubBlockElements)，与 gather 模板 outLenAlign 语义一致。
 */
class DualSideTiling {
private:
    // 单侧切分信息
    struct CutInfo {
        const size_t* axisPerm; // 轴排列（输入侧 nullptr：位置即轴号；输出侧为 outAxisPerm_.data()）
        const int16_t alignAxis; // 对齐轴位置（本侧迭代序下的位置，DST_INVALID_ALIGN_AXIS 表示不对齐）
        std::set<size_t> axisSet{};   // 本侧独占整轴集合（不含公共轴）
        size_t cutAxis{0};            // 切分轴（轴号）
        int16_t cutIdx{-1};           // 切分轴位置（本侧迭代序下，用于对齐判定）
        uint64_t cutFactor{1};        // 切分轴因子
        uint64_t innerProd{1};        // 内轴积 = 公共轴积 × 本侧独占轴积
        uint64_t alignedInnerProd{1}; // 对齐修正后的内轴积（UB 占用视角）
        uint64_t outterProd{1};       // 外轴积 = 对侧独占轴积（本侧按块循环的轴）
        uint64_t ownProd{1};          // 本侧独占轴积（区域计算用，公共轴不计入）

        CutInfo(const size_t* perm, const int16_t align, uint64_t initInnerProd, uint64_t initAlignedInnerProd)
            : axisPerm(perm), alignAxis(align), innerProd(initInnerProd), alignedInnerProd(initAlignedInnerProd)
        {}

        /// 将本侧迭代序位置映射为输入轴号（输入侧位置即轴号，输出侧经 axisPerm 映射）。
        inline size_t Idx2Axis(int16_t axisPos) const
        {
            return axisPerm == nullptr ? static_cast<size_t>(axisPos) : axisPerm[axisPos];
        }
        /// 判断给定位置是否为该侧对齐轴（对齐轴整轴入 tile 时 UB 占用需按 block 向上对齐）。
        inline bool IsNeedAlign(int16_t axisPos) const { return alignAxis == axisPos; }
    };

public:
    // 输出
    size_t inAxis_{0};       // 输入切分轴
    size_t outAxis_{0};      // 输出切分轴（按输入索引）
    uint32_t inFactor_{1};   // 输入切分轴维度数量
    uint32_t outFactor_{1};  // 输出切分轴维度数量
    uint64_t totalCount_{1}; // 块数

    // 核间轴集合（未进入任何单侧 tile 的轴：每块步进 1，块数 = 其轴长全量）。
    // 区域轴（进入 tile 的轴）= 全部轴 - 核间轴 = 两根切分轴 + 公共轴 + 单侧独占轴。
    const std::set<size_t>& KernelAxes() const { return kernelAxisSet_; }

public:
    /**
     * @param ubBlockElements 一个 32B block 对应的元素个数（32 / eleLen）
     * @param axisSizeList    输入视角各轴大小（要求已"去一合轴"）
     * @param outAxisPerm     输出位置 -> 输入轴索引的映射（rank 个元素）
     * @param rank            轴数（去一合轴后的维度数，>= 1）
     * @param inAlignPos      输入侧对齐轴位置（本侧迭代序；compact 布局传 DST_INVALID_ALIGN_AXIS）
     * @param outAlignPos     输出侧对齐轴位置（输出尾轴行对齐传 rank-1；compact 传 DST_INVALID_ALIGN_AXIS）
     * @param maxUbAxisCnt    进 UB 的最大轴数（含切分轴，如 transpose kernel 的 UB_MAX_DIM_NUM；
     *                        0 表示不限制）
     */
    DualSideTiling(const uint32_t ubBlockElements, const uint64_t* axisSizeList, const size_t* outAxisPerm,
                   const size_t rank, const int16_t inAlignPos = DST_INVALID_ALIGN_AXIS,
                   const int16_t outAlignPos = DST_INVALID_ALIGN_AXIS, const size_t maxUbAxisCnt = 0)
        : ubBlockElements_(ubBlockElements),
          axisSizeList_(axisSizeList == nullptr ? std::vector<uint64_t>{} :
                                                  std::vector<uint64_t>(axisSizeList, axisSizeList + rank)),
          outAxisPerm_(outAxisPerm == nullptr ? std::vector<size_t>{} :
                                                std::vector<size_t>(outAxisPerm, outAxisPerm + rank)),
          inAlignPos_(inAlignPos),
          outAlignPos_(outAlignPos),
          rank_(rank),
          maxUbAxisCnt_(maxUbAxisCnt) {};

    /// 双切分求解入口：先尝试整张量全载，装不下时走非全载切轴；结果为切分轴/因子与总块数。
    void DoTiling(uint32_t maxBufElements);

private:
    // block 对齐
    template <typename T>
    inline T CeilAlignBlockElement(T elementCount) const;
    template <typename T>
    inline T FloorAlignBlockElement(T elementCount) const;

    // UB 轴数量：整轴之外需预留两个切分轴位置（同轴切分时实际只占 1 个，此处保守预留）
    static constexpr size_t GATHER_RESERVE_UB_AXIS = 2;
    /// 判断继续整轴并入 UB 后 UB 轴数是否仍不超过 maxUbAxisCnt（为两个切分轴预留位置）。
    inline bool HasUbAxisRoom() const
    {
        return maxUbAxisCnt_ == 0 || ubAxisCnt_ + GATHER_RESERVE_UB_AXIS <= maxUbAxisCnt_;
    }

    // 初始化
    void Init();
    // 计算最大内轴积
    inline uint64_t ComputeActualMaxInnerProd(uint64_t outterProd) const;
    // 新增公共轴
    inline void AddCommonAxis(size_t axis);
    // 计算新增轴后的内轴积
    inline uint64_t ComputeAlignedInnerProdAfterAddAxis(const CutInfo& currInfo, int16_t axisPos) const;
    // 新增内轴
    inline void AddInnerAxis(CutInfo& currInfo, size_t axis, int16_t axisPos) const;
    // 计算应该切哪根轴
    inline size_t ComputeCutAxis(int16_t& currIdx, CutInfo& currInfo, CutInfo& otherInfo);
    // 计算切分轴上的最大维度数量
    inline uint64_t ComputeMaxFactor(const CutInfo& currInfo, uint64_t maxInnerProd) const;
    // 因子收敛到 [1, min(轴长, uint32 上限)]
    inline uint32_t ClampFactor(uint64_t factor, size_t axis) const;
    // 计算切分轴上的维度数量
    inline uint64_t ComputeAxisFactor(const CutInfo& currInfo) const;
    // 调整每侧的切分轴维度数量（填凑较小一侧）
    inline void FillAxisFactor(CutInfo& currInfo, const CutInfo& otherInfo) const;
    inline void AdjustAxisFactor(CutInfo& inputInfo, CutInfo& outputInfo) const;
    // UB 预算兜底：按真实区域与输出对齐占用收敛因子
    inline uint64_t RegionElements(uint64_t regionBase, uint64_t inCutFactor, uint64_t outCutFactor) const;
    inline uint64_t OutRowLen(uint64_t outCutFactor) const;
    inline uint64_t OutUbElements(uint64_t regionBase, uint64_t inCutFactor, uint64_t outCutFactor) const;
    void CapFactorByBudget(const CutInfo& inputInfo, const CutInfo& outputInfo);
    void CapSameAxisByBudget(const CutInfo& inputInfo, uint64_t regionBase, uint64_t maxBuf, uint64_t inLimit,
                             bool outRowAligned, size_t outTailAxis);
    void CapCompactDifferentAxes(const CutInfo& inputInfo, const CutInfo& outputInfo, uint64_t inLimit);
    void CapAlignedDifferentAxes(const CutInfo& inputInfo, const CutInfo& outputInfo, uint64_t regionBase,
                                 uint64_t maxBuf, uint64_t inLimit, size_t outTailAxis);
    void CapAlignedOutTailAxis(uint64_t regionBase, uint64_t maxBuf, uint64_t inCutFactor, uint64_t outCutFactor);
    static inline void ShrinkProductToLimit(uint64_t& inCutFactor, uint64_t& outCutFactor, uint64_t limit);
    // 切轴
    void CutAxis();
    bool TryAbsorbCommonCutAxis(CutInfo& inputInfo, CutInfo& outputInfo, int16_t& inputCutAxisPos,
                                int16_t& outputCutAxisPos);
    void ResolveDifferentCutAxisFactors(CutInfo& inputInfo, CutInfo& outputInfo) const;
    void CommitCutAxisFactors(const CutInfo& inputInfo, const CutInfo& outputInfo);
    // 计算总块数
    void ComputeTotalCount();

    // 全载
    bool TryFullLoad();
    // 非全载
    void DoNonFullLoad();

    // 预并入公共尾轴后，两侧 CutInfo 的初始内轴积（公共尾轴为对齐轴时需按 block 对齐）
    inline uint64_t InitAlignedInnerProd(bool isOutputSide) const;

private:
    // 输入（构造后不变）
    const uint32_t ubBlockElements_;           // UB block 对应元素个数
    const std::vector<uint64_t> axisSizeList_; // 输入视角每根轴大小（已去一合轴，构造时值拷贝）
    const std::vector<size_t> outAxisPerm_;    // 输出位置 -> 输入轴（构造时值拷贝）
    const int16_t inAlignPos_;                 // 输入侧对齐轴位置
    const int16_t outAlignPos_;                // 输出侧对齐轴位置
    const size_t rank_;                        // 轴的数量
    const size_t maxUbAxisCnt_;                // 进 UB 的最大轴数（0 表示不限制）
    uint32_t maxBufElements_{0};               // 单侧最大缓存元素个数

    // 中间变量
    int startIdx_{0};                  // 起始轴
    uint64_t commAxisProd_{1};         // 公共轴的积
    uint64_t expectMaxInnerProd_{0};   // 每一侧内轴积期望最大值
    std::set<size_t> kernelAxisSet_{}; // 所有核间轴集合
    bool isCommAxisUpdated_{false};    // 公共轴是否有更新
    bool tailPreAdded_{false};         // 公共尾轴是否已预并入
    size_t ubAxisCnt_{0};              // 已整轴进入 UB 的轴数（公共轴 + 独占轴，切分轴另计）
};

template <typename T>
/// 将元素数向上对齐到 UB block 对应的元素数。
inline T DualSideTiling::CeilAlignBlockElement(T elementCount) const
{
    return Ops::Base::CeilAlign(elementCount, static_cast<T>(ubBlockElements_));
}

template <typename T>
/// 将元素数向下对齐到 UB block 对应的元素数。
inline T DualSideTiling::FloorAlignBlockElement(T elementCount) const
{
    return Ops::Base::FloorAlign(elementCount, static_cast<T>(ubBlockElements_));
}

/// 计算初始化内轴积：预并入公共尾轴且该侧尾轴为对齐轴时按 block 向上对齐，否则取公共轴积。
inline uint64_t DualSideTiling::InitAlignedInnerProd(bool isOutputSide) const
{
    if (!tailPreAdded_) {
        return commAxisProd_;
    }
    // 预并入的公共尾轴位于两侧迭代序末位（位置 rank-1），
    // 若该位置是所在侧的对齐轴，初始内轴积按 block 对齐（UB 行占用视角）
    int16_t tailPos = static_cast<int16_t>(rank_ - 1);
    bool needAlign = isOutputSide ? (outAlignPos_ == tailPos) : (inAlignPos_ == tailPos);
    return needAlign ? CeilAlignBlockElement(commAxisProd_) : commAxisProd_;
}

/// 初始化双切分：设置起始轴与核间轴集合；公共尾轴可整轴装下时预并入并计入对齐占用。
inline void DualSideTiling::Init()
{
    startIdx_ = static_cast<int>(rank_) - 1;
    // 核间轴初始为 0 ~ rank-2 轴，必不包含 -1 轴（尾轴要么整轴进 tile 要么被切，不会是核间轴）
    for (size_t axisIndex = 0; axisIndex < rank_ - 1; ++axisIndex) {
        kernelAxisSet_.emplace_hint(kernelAxisSet_.end(), axisIndex);
    }
    if (static_cast<size_t>(startIdx_) == outAxisPerm_[startIdx_]) {
        // 输出尾轴与输入尾轴相同（公共尾轴）。
        // 公共尾轴可能很大，只有整轴（按 block 对齐）装得进单侧预算且 UB 轴数量有余量时
        // 才预并入；否则保持待切状态，由输入/输出切同一条尾轴（同轴切分）。
        uint64_t tailSize = axisSizeList_[startIdx_];
        uint64_t alignedTail = tailSize;
        if (inAlignPos_ == startIdx_ || outAlignPos_ == startIdx_) {
            alignedTail = CeilAlignBlockElement(tailSize);
        }
        if (alignedTail <= maxBufElements_ && HasUbAxisRoom()) {
            AddCommonAxis(static_cast<size_t>(startIdx_));
            --startIdx_;
            ++ubAxisCnt_;
            tailPreAdded_ = true;
        }
    }
    if (expectMaxInnerProd_ == 0) {
        // 尾轴参与转置或公共尾轴未并入：输入/输出各自从自己的尾轴起切，
        // 内轴积按正方形块（sqrt）启发式估计
        expectMaxInnerProd_ = FloorAlignBlockElement(
            static_cast<uint64_t>(std::sqrt(static_cast<double>(maxBufElements_))));
    }
}

/// 计算当前外轴积下该侧允许的最大内轴积：预算元素数 / 外轴积后向下 block 对齐。
inline uint64_t DualSideTiling::ComputeActualMaxInnerProd(uint64_t outterProd) const
{
    // 每侧元素数 = 内轴向上 block 对齐 * 外轴
    // 则每侧的最大值为：最大元素数/当前侧的 UB 外轴，然后向下 block 对齐
    return FloorAlignBlockElement(
        Ops::Base::FloorDiv(static_cast<uint64_t>(maxBufElements_), std::max<uint64_t>(outterProd, 1)));
}

/// 将某轴并入公共轴：累乘公共轴积并同步更新期望内轴积（两侧预算同时被占用）。
inline void DualSideTiling::AddCommonAxis(size_t axis)
{
    commAxisProd_ *= axisSizeList_[axis];
    // 公共轴同时占用输入/输出两侧预算，期望内轴积随公共积放大
    expectMaxInnerProd_ = FloorAlignBlockElement(
        static_cast<uint64_t>(std::sqrt(static_cast<double>(maxBufElements_) * static_cast<double>(commAxisProd_))));
    isCommAxisUpdated_ = true;
}

/// 计算新增一根整轴后的对齐内轴积：若为对齐轴则按 block 向上对齐。
inline uint64_t DualSideTiling::ComputeAlignedInnerProdAfterAddAxis(const CutInfo& currInfo, int16_t axisPos) const
{
    uint64_t addedInnerProd = currInfo.alignedInnerProd * axisSizeList_[currInfo.Idx2Axis(axisPos)];
    if (currInfo.IsNeedAlign(axisPos)) {
        // 对齐轴整轴入 tile：UB 行占用按 block 向上对齐（行长 = 该轴尺寸）
        addedInnerProd = CeilAlignBlockElement(addedInnerProd);
    }
    return addedInnerProd;
}

/// 将轴并入单侧内轴：累乘内轴积并刷新对齐后的内轴积。
inline void DualSideTiling::AddInnerAxis(CutInfo& currInfo, size_t axis, int16_t axisPos) const
{
    currInfo.innerProd *= axisSizeList_[axis];
    currInfo.alignedInnerProd = ComputeAlignedInnerProdAfterAddAxis(currInfo, axisPos);
}

/// 从当前迭代位置向外扫描，将能装下的轴整轴并入 UB（对侧已放入的轴转为公共轴），
/// 返回第一个无法装下（或 UB 轴数到上限）的切分轴。
inline size_t DualSideTiling::ComputeCutAxis(int16_t& currIdx, CutInfo& currInfo, CutInfo& otherInfo)
{
    uint64_t maxInnerProd = ComputeActualMaxInnerProd(currInfo.outterProd);
    size_t currAxis;
    for (; currIdx >= 0; --currIdx) {
        currAxis = currInfo.Idx2Axis(currIdx);
        uint64_t axisSize = axisSizeList_[currAxis];
        // 如果另一边已经整轴放下了这根轴，则表示为公共轴（并入公共轴不新增 UB 轴数量），
        // 对侧预算已校验、且并入前后本侧"预算/内积"比例不变，必然能放下
        if (otherInfo.axisSet.find(currAxis) != otherInfo.axisSet.end()) {
            // 加入公共轴
            AddCommonAxis(currAxis);
            otherInfo.axisSet.erase(currAxis);
            // 该轴由对侧独占转为公共轴，同步回退对侧独占积
            otherInfo.ownProd /= std::max(axisSize, static_cast<uint64_t>(1));
            // 加入内轴（公共轴不计入独占积 ownProd）
            AddInnerAxis(currInfo, currAxis, currIdx);
            // 从外轴中去除
            currInfo.outterProd /= std::max(axisSize, static_cast<uint64_t>(1));
            maxInnerProd = ComputeActualMaxInnerProd(currInfo.outterProd);
            continue;
        }
        // 启发式拟合检查用未对齐数据量：行对齐膨胀（如 3 元素尾轴对齐到 32/256B）不应
        // 支配吸收决策，否则扫描会在小尾轴后提前切断、漏掉应被切分的大轴；
        // 预算检查用对齐后 UB 占用（含行 pad），保证不超预算
        uint64_t addedInnerProd = currInfo.innerProd * axisSize;
        uint64_t addedAlignedInnerProd = ComputeAlignedInnerProdAfterAddAxis(currInfo, currIdx);
        // UB 轴数量到上限或装不下，当前轴即为切分轴
        if (!HasUbAxisRoom() || addedInnerProd > expectMaxInnerProd_ || addedAlignedInnerProd > maxInnerProd) {
            currInfo.cutIdx = currIdx;
            return currAxis;
        }
        currInfo.alignedInnerProd = addedAlignedInnerProd;
        currInfo.innerProd = addedInnerProd;
        currInfo.ownProd *= axisSize;
        currInfo.axisSet.emplace(currAxis);
        otherInfo.outterProd *= axisSize; // 加入另一侧外轴
        kernelAxisSet_.erase(currAxis);
        ++ubAxisCnt_;
    }
    // 全部轴均已整轴入 tile（不可达：全量装得下时 TryFullLoad 已返回），防御性返回位置 0
    currInfo.cutIdx = 0;
    return currInfo.Idx2Axis(0);
}

/// 计算当前切分轴在该侧允许的最大因子；切分轴即对齐轴时按 block 对齐占用约束收敛。
inline uint64_t DualSideTiling::ComputeMaxFactor(const CutInfo& currInfo, uint64_t maxInnerProd) const
{
    uint64_t maxFactor = Ops::Base::FloorDiv(maxInnerProd, std::max<uint64_t>(currInfo.alignedInnerProd, 1));
    if (currInfo.alignAxis >= 0 && currInfo.cutIdx == currInfo.alignAxis) {
        // 切分轴即对齐轴：tile 为单行、行长 = 切分因子，
        // 需保证按 block 向上对齐后仍不超预算：CeilAlign(factor, block) ≤ maxInnerProd
        maxFactor = Ops::Base::FloorDiv(FloorAlignBlockElement(std::max<uint64_t>(maxInnerProd, 1)),
                                        std::max<uint64_t>(currInfo.alignedInnerProd, 1));
    }
    return maxFactor;
}

/// 将切分因子收敛到 [1, min(轴长, UINT32_MAX)]。
inline uint32_t DualSideTiling::ClampFactor(uint64_t factor, size_t axis) const
{
    uint64_t clamped = std::max<uint64_t>(factor, 1);
    clamped = std::min(clamped, axisSizeList_[axis]);
    return static_cast<uint32_t>(std::min(clamped, static_cast<uint64_t>(UINT32_MAX)));
}

/// 计算单侧切分轴初始因子：取期望内轴积与实际外轴预算上限的较小值。
inline uint64_t DualSideTiling::ComputeAxisFactor(const CutInfo& currInfo) const
{
    // 实际最大内轴积
    uint64_t actualMaxInnerProd = ComputeActualMaxInnerProd(currInfo.outterProd);
    uint64_t maxInnerProd = std::min(expectMaxInnerProd_, actualMaxInnerProd);
    return ComputeMaxFactor(currInfo, maxInnerProd);
}

/// 按最终外轴（含对侧切分因子）重新计算该侧切分因子，使 UB 占用不超过预算。
inline void DualSideTiling::FillAxisFactor(CutInfo& currInfo, const CutInfo& otherInfo) const
{
    // 使用 UB 内最终外轴计算（含对侧切分因子），最终外轴不会超过 UB 大小
    uint64_t crossProd = currInfo.outterProd * std::max<uint64_t>(otherInfo.cutFactor, 1);
    uint64_t maxInnerProd = Ops::Base::FloorDiv(static_cast<uint64_t>(maxBufElements_),
                                                std::max<uint64_t>(crossProd, 1));
    currInfo.cutFactor = ClampFactor(ComputeMaxFactor(currInfo, maxInnerProd), currInfo.cutAxis);
}

/// 调整两侧切分因子：把剩余预算补充给当前内轴积较小的一侧。
inline void DualSideTiling::AdjustAxisFactor(CutInfo& inputInfo, CutInfo& outputInfo) const
{
    // 把剩余部分调给小轴
    uint64_t inputInner = inputInfo.cutFactor * inputInfo.innerProd;
    uint64_t outputInner = outputInfo.cutFactor * outputInfo.innerProd;
    if (inputInner <= outputInner) {
        FillAxisFactor(inputInfo, outputInfo);
    } else {
        FillAxisFactor(outputInfo, inputInfo);
    }
}

/// 计算单个 block 区域元素数 = 公共/独占轴基数 × 输入因子 × 输出因子（同轴只计一次）。
inline uint64_t DualSideTiling::RegionElements(uint64_t regionBase, uint64_t inCutFactor, uint64_t outCutFactor) const
{
    // block 区域（输入侧 compact 布局占用的元素数）；同轴切分时切分轴只计一次
    uint64_t region = regionBase * inCutFactor;
    if (inAxis_ != outAxis_) {
        region *= outCutFactor;
    }
    return region;
}

/// 返回输出 tile 最内轴行长（元素）：切分轴即输出尾轴时取切分因子，否则取输出尾轴整轴长。
inline uint64_t DualSideTiling::OutRowLen(uint64_t outCutFactor) const
{
    // 输出 tile 最内轴（输出尾轴）的行长：切分轴为输出尾轴时为切分因子，否则为整轴长
    size_t outTailAxis = outAxisPerm_[rank_ - 1];
    return (outAxis_ == outTailAxis) ? outCutFactor : axisSizeList_[outTailAxis];
}

/// 计算输出 tile 的 UB 占用元素数 = 行数 × 向上 block 对齐后的行长。
inline uint64_t DualSideTiling::OutUbElements(uint64_t regionBase, uint64_t inCutFactor, uint64_t outCutFactor) const
{
    // 输出 tile UB 占用 = 行数 × 向上对齐行长
    uint64_t rowLen = std::max<uint64_t>(OutRowLen(outCutFactor), 1);
    uint64_t rows = RegionElements(regionBase, inCutFactor, outCutFactor) / rowLen;
    return rows * CeilAlignBlockElement(rowLen);
}

/// 将两侧切分因子乘积收缩到上限内：优先收缩较大一侧，必要时两侧交替收敛。
inline void DualSideTiling::ShrinkProductToLimit(uint64_t& inCutFactor, uint64_t& outCutFactor, uint64_t limit)
{
    if (inCutFactor * outCutFactor <= limit) {
        return;
    }
    // 优先收缩较大的一侧因子；一侧已到下界后再收敛另一侧
    if (inCutFactor >= outCutFactor) {
        inCutFactor = std::max<uint64_t>(Ops::Base::FloorDiv(limit, outCutFactor), 1);
    } else {
        outCutFactor = std::max<uint64_t>(Ops::Base::FloorDiv(limit, inCutFactor), 1);
    }
    if (inCutFactor * outCutFactor > limit) {
        outCutFactor = std::max<uint64_t>(Ops::Base::FloorDiv(limit, std::max<uint64_t>(inCutFactor, 1)), 1);
        inCutFactor = std::max<uint64_t>(Ops::Base::FloorDiv(limit, std::max<uint64_t>(outCutFactor, 1)), 1);
    }
}

/// 同轴切分下的预算兜底：两侧因子一致，并按输出行对齐规则收敛公共因子。
inline void DualSideTiling::CapSameAxisByBudget(const CutInfo& inputInfo, uint64_t regionBase, uint64_t maxBuf,
                                                uint64_t inLimit, bool outRowAligned, size_t outTailAxis)
{
    // 同轴切分：两侧因子一致，区域 = regionBase × factor
    uint64_t factor = std::min(std::max<uint64_t>(inputInfo.cutFactor, 1), inLimit);
    if (outRowAligned) {
        if (outAxis_ == outTailAxis) {
            // 切分轴即输出尾轴：占用 = regionBase × CeilAlign(factor, block)
            // CeilAlign(factor, block) <= inLimit 等价于 factor <= FloorAlign(inLimit, block)
            factor = std::min(factor, FloorAlignBlockElement(std::max<uint64_t>(inLimit, 1)));
        } else {
            // 输出尾轴整轴为行长：占用 = regionBase × factor / tail × CeilAlign(tail, block)
            uint64_t tail = std::max<uint64_t>(axisSizeList_[outTailAxis], 1);
            uint64_t rowAligned = std::max<uint64_t>(CeilAlignBlockElement(tail), 1);
            factor = std::min(factor, Ops::Base::FloorDiv(Ops::Base::FloorDiv(maxBuf, rowAligned) * tail, regionBase));
        }
    }
    inFactor_ = ClampFactor(factor, inAxis_);
    outFactor_ = inFactor_;
}

/// 异轴切分且输出非行对齐布局下的预算兜底：按乘积上限收缩切分因子。
inline void DualSideTiling::CapCompactDifferentAxes(const CutInfo& inputInfo, const CutInfo& outputInfo,
                                                    uint64_t inLimit)
{
    uint64_t inCutFactor = std::max<uint64_t>(inputInfo.cutFactor, 1);
    uint64_t outCutFactor = std::max<uint64_t>(outputInfo.cutFactor, 1);
    ShrinkProductToLimit(inCutFactor, outCutFactor, inLimit);
    inFactor_ = ClampFactor(inCutFactor, inAxis_);
    outFactor_ = ClampFactor(outCutFactor, outAxis_);
}

/// 输出切分轴即输出尾轴时的精确预算收敛：按 CeilAlign(outFactor, block) 约束输出因子。
inline void DualSideTiling::CapAlignedOutTailAxis(uint64_t regionBase, uint64_t maxBuf, uint64_t inCutFactor,
                                                  uint64_t outCutFactor)
{
    // 精确约束：CeilAlign(outFactor_, block) <= maxBuf / (regionBase × inFactor_)
    uint64_t alignedCap = Ops::Base::FloorDiv(maxBuf,
                                              std::max<uint64_t>(regionBase * std::max<uint64_t>(inCutFactor, 1), 1));
    outCutFactor = std::min<uint64_t>(outCutFactor,
                                      std::max<uint64_t>(FloorAlignBlockElement(std::max<uint64_t>(alignedCap, 1)), 1));
    if (OutUbElements(regionBase, inCutFactor, outCutFactor) > maxBuf) {
        // outFactor_ 已到下界仍越界：按 outFactor_=1（行对齐占一个 block）收缩 inFactor_
        inCutFactor = std::max<uint64_t>(
            Ops::Base::FloorDiv(maxBuf, std::max<uint64_t>(regionBase * std::max<uint64_t>(ubBlockElements_, 1), 1)),
            1);
        uint64_t retryCap = Ops::Base::FloorDiv(maxBuf,
                                                std::max<uint64_t>(regionBase * std::max<uint64_t>(inCutFactor, 1), 1));
        outCutFactor = std::max<uint64_t>(FloorAlignBlockElement(std::max<uint64_t>(retryCap, 1)), 1);
    }
    inFactor_ = ClampFactor(inCutFactor, inAxis_);
    outFactor_ = ClampFactor(outCutFactor, outAxis_);
}

/// 异轴切分且输出行对齐布局下的预算兜底：按行对齐固定比值或输出尾轴对齐约束收敛因子。
inline void DualSideTiling::CapAlignedDifferentAxes(const CutInfo& inputInfo, const CutInfo& outputInfo,
                                                    uint64_t regionBase, uint64_t maxBuf, uint64_t inLimit,
                                                    size_t outTailAxis)
{
    uint64_t inCutFactor = std::max<uint64_t>(inputInfo.cutFactor, 1);
    uint64_t outCutFactor = std::max<uint64_t>(outputInfo.cutFactor, 1);
    // 输出侧行对齐：
    //   切分轴 != 输出尾轴：行对齐开销为固定比值 CeilAlign(tail)/tail，仍为乘积形式（精确）；
    //   切分轴 == 输出尾轴：CeilAlign(outFactor_) 依赖因子本身，用精确约束单独收敛（不做保守放大）。
    uint64_t prodLimit = inLimit;
    if (outAxis_ != outTailAxis) {
        // 输出尾轴整轴为行长：占用 = region × CeilAlign(tail) / tail <= maxBuf
        uint64_t tail = std::max<uint64_t>(axisSizeList_[outTailAxis], 1);
        uint64_t rowAligned = std::max<uint64_t>(CeilAlignBlockElement(tail), 1);
        prodLimit = std::min(prodLimit,
                             Ops::Base::FloorDiv(Ops::Base::FloorDiv(maxBuf, rowAligned) * tail, regionBase));
    }
    ShrinkProductToLimit(inCutFactor, outCutFactor, prodLimit);
    if (outAxis_ == outTailAxis) {
        CapAlignedOutTailAxis(regionBase, maxBuf, inCutFactor, outCutFactor);
        return;
    }
    inFactor_ = ClampFactor(inCutFactor, inAxis_);
    outFactor_ = ClampFactor(outCutFactor, outAxis_);
}

/// 按真实区域元素与输出行对齐占用收敛两侧切分因子，保证输入/输出 UB 占用不超过预算。
inline void DualSideTiling::CapFactorByBudget(const CutInfo& inputInfo, const CutInfo& outputInfo)
{
    // 兜底：迭代/填凑后的因子只保证各自侧的近似预算，未显式包含对侧因子与输出侧行对齐开销。
    // 此处按真实 UB 占用收敛：
    //   输入侧（compact）：region = regionBase × inFactor_ × outFactor_(异轴时) <= maxBufElements
    //   输出侧（outAlignPos = rank-1 时行对齐）：行数 × CeilAlign(行长, block) <= maxBufElements
    const bool outRowAligned = (outAlignPos_ == static_cast<int16_t>(rank_ - 1));
    const size_t outTailAxis = outAxisPerm_[rank_ - 1];
    const uint64_t regionBase = std::max<uint64_t>(commAxisProd_ * inputInfo.ownProd * outputInfo.ownProd, 1);
    const uint64_t maxBuf = static_cast<uint64_t>(maxBufElements_);
    const uint64_t inLimit = Ops::Base::FloorDiv(maxBuf, regionBase);
    if (inAxis_ == outAxis_) {
        CapSameAxisByBudget(inputInfo, regionBase, maxBuf, inLimit, outRowAligned, outTailAxis);
        return;
    }
    if (!outRowAligned) {
        CapCompactDifferentAxes(inputInfo, outputInfo, inLimit);
        return;
    }
    CapAlignedDifferentAxes(inputInfo, outputInfo, regionBase, maxBuf, inLimit, outTailAxis);
}

/// 两侧切分轴为同一根轴时：能整轴装入则吸收为公共轴，否则设置同轴公共因子并返回 false。
inline bool DualSideTiling::TryAbsorbCommonCutAxis(CutInfo& inputInfo, CutInfo& outputInfo, int16_t& inputCutAxisPos,
                                                   int16_t& outputCutAxisPos)
{
    const uint64_t axisSize = axisSizeList_[inputInfo.cutAxis];
    // 输入侧/输出侧当前轴最大切分值
    const uint64_t maxInFactor = ComputeMaxFactor(inputInfo, ComputeActualMaxInnerProd(inputInfo.outterProd));
    const uint64_t maxOutFactor = ComputeMaxFactor(outputInfo, ComputeActualMaxInnerProd(outputInfo.outterProd));
    // 能整轴放下（且 UB 轴数量有余量）
    if (axisSize <= maxInFactor && axisSize <= maxOutFactor && HasUbAxisRoom()) {
        AddCommonAxis(inputInfo.cutAxis);
        kernelAxisSet_.erase(inputInfo.cutAxis);
        // 加入内轴，不需要更新外轴（两侧位置不同，对齐判定分别进行）
        AddInnerAxis(inputInfo, inputInfo.cutAxis, inputCutAxisPos);
        AddInnerAxis(outputInfo, outputInfo.cutAxis, outputCutAxisPos);
        ++ubAxisCnt_;
        --inputCutAxisPos;
        --outputCutAxisPos;
        return true;
    }
    // 放不下，就切这根轴（同轴切分：两侧因子必须一致）
    const uint64_t factor = std::min(maxInFactor, maxOutFactor);
    inputInfo.cutFactor = ClampFactor(factor, inputInfo.cutAxis);
    outputInfo.cutFactor = inputInfo.cutFactor;
    return false;
}

/// 异轴切分时分别计算两侧切分因子并做预算再分配。
inline void DualSideTiling::ResolveDifferentCutAxisFactors(CutInfo& inputInfo, CutInfo& outputInfo) const
{
    // 计算切分大小
    inputInfo.cutFactor = ClampFactor(ComputeAxisFactor(inputInfo), inputInfo.cutAxis);
    outputInfo.cutFactor = ClampFactor(ComputeAxisFactor(outputInfo), outputInfo.cutAxis);
    AdjustAxisFactor(inputInfo, outputInfo);
}

/// 提交切分轴/因子到结果字段，并将切分轴从核间轴集合移除，最后执行预算兜底。
inline void DualSideTiling::CommitCutAxisFactors(const CutInfo& inputInfo, const CutInfo& outputInfo)
{
    // 剔除当前切分轴
    kernelAxisSet_.erase(inputInfo.cutAxis);
    kernelAxisSet_.erase(outputInfo.cutAxis);
    // 赋值
    inAxis_ = inputInfo.cutAxis;
    inFactor_ = static_cast<uint32_t>(inputInfo.cutFactor);
    outAxis_ = outputInfo.cutAxis;
    outFactor_ = static_cast<uint32_t>(outputInfo.cutFactor);
    // UB 预算兜底：保证两侧 tile 实际占用不超过 maxBufElements
    CapFactorByBudget(inputInfo, outputInfo);
}

/// 主切轴流程：交替为输入/输出两侧寻找切分轴；遇公共轴可吸收则继续，否则确定两侧因子并提交。
inline void DualSideTiling::CutAxis()
{
    // 起始索引
    int16_t inputCutAxisPos = static_cast<int16_t>(startIdx_);
    int16_t outputCutAxisPos = static_cast<int16_t>(startIdx_);
    // 初始内积为公共轴积（预并入的公共尾轴为对齐轴时，初始内轴积按 block 对齐）
    CutInfo inputInfo{nullptr, inAlignPos_, commAxisProd_, InitAlignedInnerProd(false)}; // 输入切分信息
    CutInfo outputInfo{outAxisPerm_.data(), outAlignPos_, commAxisProd_, InitAlignedInnerProd(true)}; // 输出切分信息

    while (true) {
        isCommAxisUpdated_ = false;
        // 遍历输入切分轴
        inputInfo.cutAxis = ComputeCutAxis(inputCutAxisPos, inputInfo, outputInfo);
        // 遍历输出切分轴
        outputInfo.cutAxis = ComputeCutAxis(outputCutAxisPos, outputInfo, inputInfo);
        if (isCommAxisUpdated_) {
            continue;
        }
        // 切同一根轴，即当前切分轴为公共轴候选
        if (inputInfo.cutAxis == outputInfo.cutAxis) {
            if (TryAbsorbCommonCutAxis(inputInfo, outputInfo, inputCutAxisPos, outputCutAxisPos)) {
                continue;
            }
            break;
        }
        ResolveDifferentCutAxisFactors(inputInfo, outputInfo);
        break;
    }
    CommitCutAxisFactors(inputInfo, outputInfo);
}

/// 计算总块数：两侧切分轴块数乘积 × 核间轴（每块步进 1）乘积。
inline void DualSideTiling::ComputeTotalCount()
{
    // 核间轴乘积即为总块数
    totalCount_ = 1;
    // 被切的轴的外轴
    if (inAxis_ == outAxis_) {
        totalCount_ *= Ops::Base::CeilDiv(static_cast<uint64_t>(axisSizeList_[inAxis_]),
                                          static_cast<uint64_t>(inFactor_));
    } else {
        totalCount_ *= Ops::Base::CeilDiv(static_cast<uint64_t>(axisSizeList_[inAxis_]),
                                          static_cast<uint64_t>(inFactor_));
        totalCount_ *= Ops::Base::CeilDiv(static_cast<uint64_t>(axisSizeList_[outAxis_]),
                                          static_cast<uint64_t>(outFactor_));
    }
    // 剩余核间轴（每块步进 1）
    for (auto axisIndex : kernelAxisSet_) {
        totalCount_ *= axisSizeList_[axisIndex];
    }
}

/// 尝试整张量全载 UB：校验 UB 轴数、总元素数与输出行对齐占用均不超预算，成功时填全轴因子。
inline bool DualSideTiling::TryFullLoad()
{
    // 全量进 UB 要求轴数量也在上限内
    if (maxUbAxisCnt_ != 0 && rank_ > maxUbAxisCnt_) {
        return false;
    }
    uint64_t totalElements = 1;
    for (size_t axisIndex = 0; axisIndex < rank_; ++axisIndex) {
        totalElements *= axisSizeList_[axisIndex];
    }
    // 输入侧（compact）：全部元素
    if (totalElements > maxBufElements_) {
        return false;
    }
    // 输出侧（outAlignPos 为输出尾轴时行对齐）：最内轴按 block 对齐存放
    if (outAlignPos_ == static_cast<int16_t>(rank_ - 1)) {
        size_t outTailAxis = outAxisPerm_[rank_ - 1];
        uint64_t rowLen = std::max<uint64_t>(axisSizeList_[outTailAxis], 1);
        uint64_t rows = totalElements / rowLen;
        if (rows * CeilAlignBlockElement(rowLen) > maxBufElements_) {
            return false;
        }
    }
    inAxis_ = 0;
    inFactor_ = ClampFactor(axisSizeList_[0], 0);
    outAxis_ = outAxisPerm_[0];
    outFactor_ = ClampFactor(axisSizeList_[outAxis_], outAxis_);
    totalCount_ = 1;
    return true;
}

/// 非全载流程：初始化后执行切轴，并计算总块数。
inline void DualSideTiling::DoNonFullLoad()
{
    Init();

    CutAxis();

    // 计算核间轴
    ComputeTotalCount();
}

/// 双切分入口：记录单侧 UB 元素预算；空轴直接返回，能全载则全载，否则执行非全载切轴。
inline void DualSideTiling::DoTiling(uint32_t maxBufElements)
{
    maxBufElements_ = maxBufElements;
    if (rank_ == 0) {
        return; // 空轴：保持缺省输出
    }
    // 全载
    if (TryFullLoad()) {
        return;
    }

    DoNonFullLoad();
}
} // namespace TransposeGather
} // namespace optiling

#endif
