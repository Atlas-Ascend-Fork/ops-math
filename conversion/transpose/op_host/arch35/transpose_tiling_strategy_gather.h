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
 * \file transpose_tiling_strategy_gather.h
 * \brief gather 模板 Host 策略类：确定性最大块 + bank 冲突缩小因子
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_STRATEGY_GATHER_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_STRATEGY_GATHER_H

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "transpose_tiling_strategy.h"
#include "transpose_tiling_gather_platform.h"

namespace optiling {

namespace TransposeGather {
// TilingData 快照中的最大轴数/UB 轴数（Host/Kernel 共用同一上限）。
static constexpr int8_t GATHER_MAX_TRANS_AXIS_NUM = Transpose::TP_MAX_AXIS_NUM;
static constexpr int8_t GATHER_MAX_UB_AXIS_NUM = Transpose::TP_GATHER_UB_MAX_DIM_NUM;
static_assert(GATHER_PHASE_COUNT == Transpose::TP_GATHER_PHASE_COUNT, "phase count mismatch");

/// UB 内轴布局：输入/输出各轴长度与步长、UB 内轴序、切轴位置、rowPad 及 GM/UB 跨步。
struct UbSplitInfo {
    int64_t inUbCutAxisSize = 1;
    int64_t outUbCutAxisSize = 1;
    int64_t axis0InSrcStride = 0;
    int64_t axis1InSrcStride = 0;
    int64_t axis2InSrcStride = 0;
    int64_t axis0OutDstStride = 0;
    int64_t axis1OutDstStride = 0;
    int64_t axis2OutDstStride = 0;
    int32_t inUbCutAxisFactor = 1;
    int32_t outUbCutAxisFactor = 1;
    int32_t inRowPadElems = 0;
    int64_t inPadOuterSrcStride0 = 0;
    int64_t inPadOuterSrcStride1 = 0;
    int64_t inRowPadRowSrcStride = 0;
    int32_t inUbAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    int32_t outUbAxes[GATHER_MAX_UB_AXIS_NUM] = {1, 1, 1, 1, 1, 1};
    int8_t ubPerm[GATHER_MAX_UB_AXIS_NUM] = {GATHER_UNSET_UB_PERM, GATHER_UNSET_UB_PERM, GATHER_UNSET_UB_PERM,
                                             GATHER_UNSET_UB_PERM, GATHER_UNSET_UB_PERM, GATHER_UNSET_UB_PERM};
    int8_t ubAxesCnt = 0;
    int8_t inUbInCutPos = 0;
    int8_t inUbOutCutPos = 0;
    int8_t outUbInCutPos = 0;
    int8_t outUbOutCutPos = 0;
};

/// block 维（核间/块内）切分信息：各 block 轴尺寸与输入/输出偏移、商余分核参数与尾块轴位置。
struct BlockSplitInfo {
    int64_t blkAxes[GATHER_MAX_TRANS_AXIS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t blkAxesInAOffset[GATHER_MAX_TRANS_AXIS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t blkAxesOutAOffset[GATHER_MAX_TRANS_AXIS_NUM] = {1, 1, 1, 1, 1, 1, 1, 1};
    int64_t blkFactor = 0;
    int64_t blkTailFactor = 0;
    uint32_t usedCoreCnt = 0;
    int8_t blkAxesCnt = 0;
    int8_t blkInUbCutPos = GATHER_INVALID_CUT_POS;
    int8_t blkOutUbCutPos = GATHER_INVALID_CUT_POS;
};

/**
 * @brief 候选指标（确定性排序键与调试/后续代价模型共用）
 */
struct CandidateMetrics {
    int64_t inFactor = 1;
    int64_t outFactor = 1;
    uint64_t tileBytes = 0;
    int64_t outRun = 1;
    int64_t outRows = 1;
    int64_t outRowPitchElems = 1;
    int64_t outBurstScore = 1;
    int64_t totalBlocks = 1;
    int64_t usedCores = 0;
    int64_t blkFactor = 0;
    int64_t blkTailFactor = 0;
    int64_t cap = 0;
    int64_t bankMaxHits = 0;
    int64_t phaseCount = 1;
    int64_t indexBytes = 0;
    int64_t indexPhaseOffsetElems[GATHER_PHASE_COUNT] = {};
    int64_t rowPad = 0;
    int64_t dataBudget = 0;
    int64_t inTailFactor = 0;
    int64_t outTailFactor = 0;
    bool hasInTail = false;
    bool hasOutTail = false;
    bool fallbackCore = false;

    double laneUtil = 1.0;
    int64_t inRunBytes = 1;
    int64_t inRows = 1;
    double inSegAvg = 0.0;
    double outSegAvg = 0.0;
    double vfBurstAvg = 0.0;
    double vfBurstAvgCore = 0.0;
    double tailBlockFrac = 0.0;
    double tailRatioMin = 1.0;
    double underUtil = 0.0;
    int64_t rawRankScore = 0;
    int64_t rankScore = 0;
    int64_t legacyRankScore = 0;
    UbSplitInfo ub{};
    BlockSplitInfo blk{};
    int8_t inCutAxis = GATHER_INVALID_AXIS;
    int8_t outCutAxis = GATHER_INVALID_AXIS;
    int8_t axisAtPos[GATHER_MAX_UB_AXIS_NUM] = {};
    bool blkFlags[GATHER_MAX_TRANS_AXIS_NUM] = {};
    bool borrow = false;
    bool preGridLegacy = false;
};

/**
 * @brief 确定性候选排序器（基于分值与多级决胜键）
 */
class DeterministicRanker {
public:
    /// 判定 lhs 是否优于 rhs：按 rankScore -> laneUtil(带容差) -> outBurstScore -> tileBytes(10% 容差) ->
    /// totalBlocks -> bankMaxHits -> phaseCount -> indexBytes -> cap -> inFactor/outFactor 的确定性决胜顺序。
    bool Better(const CandidateMetrics& lhs, const CandidateMetrics& rhs) const;
};

/// 双切分轴集合候选（由 DualSideTiling 派生，供布局评估/搜索复用）
struct AxisSet {
    int8_t axisCount = 0;
    int64_t eleLen = 0;
    int64_t elemPerBlock = 1;
    int8_t curInAxis = GATHER_INVALID_AXIS;
    int8_t curOutAxis = GATHER_INVALID_AXIS;
    bool sameCutAxis = false;
    int8_t ubAxesCnt = 0;
    uint32_t baseIn = 1;
    uint32_t baseOut = 1;
    uint64_t inAxisSize = 0;
    uint64_t outAxisSize = 0;
    int64_t cap = 0;
    std::vector<int8_t> axisAtPos;
    std::vector<int8_t> outOrdered;
    int8_t outPosOfAxis[GATHER_MAX_TRANS_AXIS_NUM] = {0};
    bool blkFlags[GATHER_MAX_TRANS_AXIS_NUM] = {};
};

/// 单次预算搜索的候选累计状态（主候选/低用核 fallback 候选及各自 raw 基线）
struct SearchState {
    bool havePrimary = false;
    CandidateMetrics bestPrimary{};
    bool haveFallback = false;
    CandidateMetrics bestFallback{};
    bool haveRawPrimary = false;
    CandidateMetrics rawPrimary{};
    bool haveRawFallback = false;
    CandidateMetrics rawFallback{};
    bool haveLegacyPrimary = false;
    CandidateMetrics bestLegacyPrimary{};
    bool haveLegacyFallback = false;
    CandidateMetrics bestLegacyFallback{};
};

/// 异轴贪心候选结果（inFactor/outFactor 与评估指标）
struct GreedyResult {
    uint32_t inFactor = 1;
    uint32_t outFactor = 1;
    CandidateMetrics metrics{};
};

/// 异轴贪心起点（因子初值与优先增长侧）
struct StartSpec {
    uint32_t inFactor;
    uint32_t outFactor;
    bool preferOut;
};

/// 单候选布局几何/预算中间结果（UB 切分、行列/tile、尾块、索引与行距预算）
struct LayoutGeometry {
    int64_t inUbBytes = 0;
    int64_t inUbElems = 0;
    int64_t outRun = 1;
    int64_t outRows = 1;
    uint64_t tileElems = 1;
    uint64_t tileBytes = 0;
    int64_t inSize = 1;
    int64_t outSize = 1;
    bool hasInTail = false;
    bool hasOutTail = false;
    int64_t inTailFactor = 0;
    int64_t outTailFactor = 0;
    int64_t indexNeedBytes = 0;
    int64_t effectiveBudget = 0;
    int64_t pitch = 1;
    int64_t phaseOffset[GATHER_PHASE_COUNT] = {};
    int64_t phaseCount = 1;
    int64_t pad = 0;
    int64_t vlData = 1;
    double laneUtil = 1.0;
};

} // namespace TransposeGather

/**
 * @brief gather 模板 Host 策略
 */
class TransposeGatherStrategy : public TransposeTilingStrategy {
public:
    using TransposeTilingStrategy::TransposeTilingStrategy;

    /// 准入判断：仅非融合内联、尾轴转置、非 4bit、dtype 宽度属于 {1,2,4,8}B、维度合法且 UB/VREG 预算
    /// 满足下限时支持；SIMT 平台下总工作量低于阈值时返回 false 交回后续小 shape 策略。
    bool IsSupport() const override;

protected:
    /// 执行 gather 布局搜索：按不同预算/cap 模式收集候选，经排序与护栏后选出精确满足 bank 门禁的
    /// 候选并提交；无可行候选返回 FALLBACK。
    TilingStatus DoExecute() override;
    /// 将已提交的 UB 切分、block 切分、跨步与索引相位偏移等字段写入 TilingData；获取 TilingData 失败返回 false。
    bool SetTilingData() override;
    /// 以统一格式打印最终 gather TilingData 日志（标量字段与数组字段）。
    void LogTilingData() override;
    /// 返回本次分核实际使用的 AIV 核数（用于设置 blockDim）。
    uint32_t GetUsedCoreNum() const override { return blkSplitInfo_.usedCoreCnt; }
    /// 返回 gather 模板对应的 TilingKey（TK_GATHER）。
    uint64_t GetTilingKey() const override { return static_cast<uint64_t>(TK_GATHER); }

private:
    /// 由注入的平台信息与架构常量生成策略使用的平台参数（VREG/UB/核数/UB subbank 拓扑）。
    TransposeGather::GatherPlatformParams ResolveEffectivePlatformParams() const;
    /// 初始化缓存的平台参数（DoExecute 入口调用）。
    void InitPlatformParams();
    /// 按派生预算与最大 UB 轴数调用 DualSideTiling 求解，生成切分轴/因子、UB 轴集合与 block 轴标记。
    /// 轴数/UB 轴数不合法时返回 false。
    bool BuildAxisSet(uint32_t deriveBudget, size_t maxUbAxisCnt, TransposeGather::AxisSet& axisSet) const;
    /// 由轴集合与两侧切分因子构造 UB 轴布局（支持 borrow 尾轴重排），回填切轴位置并校验视图/连续段约束。
    bool InitUbSplitForLayout(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor,
                              uint32_t outFactor, TransposeGather::UbSplitInfo& ubLayout,
                              std::vector<int8_t>& axisAtPos, uint8_t& failStage) const;
    /// 按主块/输入尾/输出尾/双尾相位的块占比权重估算 VF burst 数、输入/输出访存段数与尾块代价。
    void CalcPhaseStats(const TransposeGather::UbSplitInfo& ubLayout, int64_t eleLen, int64_t vlData,
                        int64_t ubBlockBytes, bool hasInTail, bool hasOutTail, int64_t inTailFactor,
                        int64_t outTailFactor, int64_t inCutBlocksTotal, int64_t outCutBlocksTotal,
                        TransposeGather::CandidateMetrics& metrics) const;
    /// 依据相位代价、bank 超额、用核率、相位/段均衡与 tile 上限计算候选的 raw/正式/legacy 排序分（含波次惩罚）。
    void CalcRankScore(int64_t idealHits, int64_t coreNum, int64_t maxBlocksPerCore,
                       TransposeGather::CandidateMetrics& metrics) const;
    /// 构建初始 UB 轴布局（含 rowPad 覆盖），计算输入 UB 字节/元素数、输出行列、tile 元素/字节数与尾块因子。
    bool PrepareLayoutSplitAndTile(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor,
                                   uint32_t outFactor, int64_t rowPadOverride, TransposeGather::UbSplitInfo& ubLayout,
                                   std::vector<int8_t>& axisAtPos, TransposeGather::LayoutGeometry& geo,
                                   uint8_t& failStage) const;
    /// 依据 dataBudget 与索引实际占用计算有效数据预算、索引槽大小/相位偏移、输出行距与 lane 利用率。
    bool CalcLayoutBudgetAndIndex(const TransposeGather::AxisSet& axisSet, const TransposeGather::UbSplitInfo& ubLayout,
                                  int64_t dataBudget, TransposeGather::LayoutGeometry& geo, uint8_t& failStage) const;
    /// 汇总布局资源门禁：UB 预算门禁、kernel uint16 门禁、UB 侧 copy 参数对齐与 GM 跨步安全检查。
    bool CheckLayoutResourceGates(const TransposeGather::AxisSet& axisSet, const TransposeGather::UbSplitInfo& ubLayout,
                                  int64_t inUbBytes, int64_t inUbElems, int64_t outRows, int64_t pitch,
                                  int64_t effectiveBudget, int64_t indexBytes,
                                  TransposeGather::CandidateMetrics& metrics, uint8_t& failStage) const;
    /// 校验输入/输出 UB 字节不超过有效预算，以及 16bit 索引可表达的输入元素数上限。
    bool CheckLayoutBudgetGates(int64_t inUbBytes, int64_t inUbElems, int64_t outRows, int64_t pitch,
                                int64_t effectiveBudget, int64_t indexBytes, int64_t eleLen, uint8_t& failStage) const;
    /// 校验 kernel uint16 参数约束：DataCopyPad blockCount、输出展开轴长及各相位 burst 循环数不超过 65535。
    bool CheckLayoutUint16Gates(const TransposeGather::UbSplitInfo& ubLayout,
                                const TransposeGather::CandidateMetrics& metrics, int64_t eleLen,
                                uint8_t& failStage) const;
    /// 校验 UB 侧 copy 参数对齐：数据槽基址、输出行距、rowPad 行宽按 UB block 对齐；GM 跨步仅做非负/溢出检查。
    bool CheckLayoutCopyParamGates(const TransposeGather::AxisSet& axisSet,
                                   const TransposeGather::UbSplitInfo& ubLayout, int64_t eleLen, int64_t pitch,
                                   int64_t effectiveBudget, uint8_t& failStage) const;
    /// 计算 UB 轴 stride、bank 冲突最大命中数（按精确/采样模式）、block 切分与总块数/用核数。
    void ComputeBankAndBlocks(const TransposeGather::AxisSet& axisSet, TransposeGather::UbSplitInfo& ubLayout,
                              const std::vector<int8_t>& axisAtPos, int64_t eleLen, int64_t elemPerBlock,
                              int64_t idealHits, int64_t coreNum, bool hasInTail, bool hasOutTail, int64_t inTailFactor,
                              int64_t outTailFactor, int64_t pad, TransposeGather::CandidateMetrics& metrics) const;
    /// 累计相位代价与排序分数并执行 bank 冲突上限门禁；通过后候选有效。
    bool FinalizeLayoutCandidate(const TransposeGather::AxisSet& axisSet, const TransposeGather::UbSplitInfo& ubLayout,
                                 int64_t eleLen, int64_t vlData, int64_t idealHits, int64_t coreNum, bool hasInTail,
                                 bool hasOutTail, int64_t inTailFactor, int64_t outTailFactor, int64_t inSize,
                                 int64_t outSize, int64_t maxBlocksPerCore, uint8_t& failStage,
                                 TransposeGather::CandidateMetrics& metrics) const;
    /// 用轴集合与切分因子初始化候选指标的基础字段（因子/切轴/UB 轴数上限/block 标记/borrow）。
    void InitCandidateMetrics(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor,
                              uint32_t outFactor, TransposeGather::CandidateMetrics& metrics) const;
    /// 将布局几何结果回填到候选指标（tile、输出行列与行距、尾块、索引相位偏移、UB 布局等）。
    void ApplyLayoutGeometryToMetrics(const TransposeGather::AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                                      const TransposeGather::UbSplitInfo& ubLayout,
                                      const TransposeGather::LayoutGeometry& geo, int64_t eleLen,
                                      TransposeGather::CandidateMetrics& metrics) const;
    /// 评估给定切分因子与可选 rowPad 覆盖下的完整布局；任一门禁失败返回 false 并回填 failStage。
    bool EvalLayout(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                    int64_t dataBudget, int64_t rowPadOverride, uint8_t& failStage,
                    TransposeGather::CandidateMetrics& metrics) const;
    /// 评估布局；bank 冲突门禁失败时尝试 rowPad 修复（requireBank=false 时允许带冲突通过）。
    bool EvalWithRepair(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                        int64_t dataBudget, bool requireBank, uint8_t& failStage,
                        TransposeGather::CandidateMetrics& metrics) const;
    /// 在输入最内轴尾部按整块步长递增 rowPad，搜索可通过布局门禁的候选。
    bool TryRowPadRepair(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                         int64_t dataBudget, bool requireBank, const TransposeGather::CandidateMetrics& initialMetrics,
                         TransposeGather::CandidateMetrics& metrics, uint8_t& failStage) const;
    /// 非 bank 门禁评估入口（requireBank=false）。
    bool EvalNonBank(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t inFactor, uint32_t outFactor,
                     int64_t dataBudget, TransposeGather::CandidateMetrics& metrics) const;
    /// 统计单相位下各 burst 在 UB subbank 槽位上的最大命中次数；hitsCap>0 时超限提前返回，
    /// allowSample 控制 burst 很多时是否采样。
    uint32_t CalcPhaseBankMaxHits(const int64_t* inAx, const int64_t* outAx, const int8_t* ubPerm, int8_t ubAxisCount,
                                  int8_t inUbInCutPos, int8_t outCutAxisStart, int64_t rowPad, int64_t eleLen,
                                  int64_t elemPerBlock, uint32_t hitsCap, bool allowSample) const;
    /// 判断布局是否满足 rowPad 资格：UB 轴数 2~4、输入尾轴整轴位于 UB 末位且切分轴未切尾轴、
    /// 输出尾轴位于 UB 内非末位。
    bool IsRowPadEligible(const TransposeGather::UbSplitInfo& ubLayout, const TransposeGather::AxisSet& axisSet,
                          const std::vector<int8_t>& axisAtPos) const;
    /// 写入 rowPad 元素数，并按 UB 末轴位置计算行/外层 loop 的 GM 源跨步。
    void ApplyRowPadStrides(const TransposeGather::AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                            TransposeGather::UbSplitInfo& ubLayout, int64_t pad) const;
    /// 校验 UB 轴布局/cut 位置/循环层数/索引维数等视图层约束，以及输入/输出 GM 连续段步长一致。
    bool CheckViewLevelAndContiguousRuns(const TransposeGather::AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                                         const TransposeGather::UbSplitInfo& ubLayout, uint8_t& failStage) const;
    /// 计算输出行距（元素）：需规避 bank 冲突时在 block 对齐基础上增加奇数对齐单元，并受 pad 膨胀与预算约束。
    int64_t CalcBudgetAwareRowPitch(int64_t outRun, int64_t outRows, int8_t outCutPos, int64_t eleLen,
                                    int64_t elemPerBlock, int64_t dataBudget) const;
    /// 按 UB 轴布局精确计算单块输入 UB 字节数（含 rowPad 或 block 对齐）。
    int64_t CalcInUbBytesExact(const TransposeGather::AxisSet& axisSet,
                               const TransposeGather::UbSplitInfo& ubLayout) const;
    /// 计算各可达到相位的索引元素终点、槽字节数（256B 对齐）、相位偏移与相位数量。
    int64_t CalcIndexNeed(const TransposeGather::UbSplitInfo& ubLayout, int64_t eleLen, int64_t indexBytes,
                          bool hasInTail, bool hasOutTail, int64_t inTailFactor, int64_t outTailFactor,
                          int64_t* phaseOffsetElems, int64_t& phaseCount) const;
    /// 统计主块及所有可达尾块相位的 bank 最大命中数（用于门禁与排序）。
    int64_t CalcBankMaxHits(const TransposeGather::UbSplitInfo& ubLayout, int64_t eleLen, int64_t elemPerBlock,
                            bool hasInTail, bool hasOutTail, int64_t inTailFactor, int64_t outTailFactor,
                            int64_t rowPad, uint32_t hitsCap = 0, bool allowSample = true) const;
    /// 按输入/输出切轴位置计算 loop0/1/2 的 GM 源/目的元素跨步并写回 UB 布局。
    void CalcUbStride(const TransposeGather::AxisSet& axisSet, const std::vector<int8_t>& axisAtPos,
                      TransposeGather::UbSplitInfo& ubLayout) const;
    /// 生成 block 轴尺寸与输入/输出偏移、尾块轴位置及商余分核参数（blkFactor/blkTailFactor/用核数）。
    void BuildBlockSplitInfo(const TransposeGather::CandidateMetrics& metrics, TransposeGather::BlockSplitInfo& blk,
                             int64_t& usedCoreCnt) const;
    /// 从给定起点的 in/out 因子出发按数据预算收缩，并按占用较大侧逐步回退，直到得到可行布局。
    bool ShrinkGreedyToFit(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget, uint64_t baseElems,
                           uint32_t& inFactor, uint32_t& outFactor,
                           TransposeGather::CandidateMetrics& currentMetrics) const;
    /// 固定另一侧因子，二分搜索当前侧在剩余预算内可增长到的最大可行因子。
    uint32_t MaxFeasibleGrowFactor(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                   uint32_t inFactor, uint32_t outFactor, bool growOut, uint32_t maxValue, int64_t free,
                                   uint64_t baseElems) const;
    /// 在数据预算内按 preferOut 优先方向贪心增大 in/out 因子，直至两侧均无法继续增长。
    bool GrowGreedyToBudget(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget, uint32_t maxIn,
                            uint32_t maxOut, uint64_t baseElems, bool preferOut, uint32_t& inFactor,
                            uint32_t& outFactor) const;
    /// 以指定起点与增长偏好执行一次「收缩到可行 + 贪心增长」搜索，输出最终因子与指标。
    bool RunGreedy(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget, uint32_t startIn,
                   uint32_t startOut, bool preferOut, uint32_t maxIn, uint32_t maxOut, uint64_t baseElems,
                   TransposeGather::GreedyResult& result) const;
    /// 计算 UB 内除两根切分轴外其余整轴的元素数乘积（tile 因子基数）。
    int64_t CalcAxisBaseElems(const TransposeGather::AxisSet& axisSet) const;
    /// 求输出切分轴在输出轴序中的位置及其内侧轴元素数乘积（用于输出步长/对齐推导）。
    int64_t CalcOutBaseRunAndCutPos(const TransposeGather::AxisSet& axisSet, int8_t& outCutPos) const;
    /// 同轴切分下二分搜索满足非 bank 门禁的最大公共切分因子。
    uint32_t SearchSameCutFactor(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                 uint32_t highBound) const;
    /// 同轴切分二分失败（门禁非单调）时，从上限向下有限扫描回退求可行因子。
    uint32_t ScanSameCutFactorFallback(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                       uint32_t highBound) const;
    /// 同轴切分布局的因子搜索入口，成功后输出公共因子与候选指标。
    bool GrowSameCutAxis(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                         uint32_t& outInFactor, uint32_t& outOutFactor,
                         std::vector<TransposeGather::CandidateMetrics>* outAllResults) const;
    /// 异轴切分布局：从多个起点/优先侧贪心增长并按确定性排序键选出最佳候选。
    bool GrowDifferentAxes(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                           uint32_t& outInFactor, uint32_t& outOutFactor,
                           std::vector<TransposeGather::CandidateMetrics>* outAllResults) const;
    /// 批量评估给定 (inFactor, outFactor) 候选对，通过后并入搜索状态。
    void EvaluateCandidatePairs(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                const std::vector<std::pair<uint32_t, uint32_t>>& pairs,
                                TransposeGather::SearchState& state) const;
    /// 最大块搜索入口：按同轴/异轴分派到对应贪心增长实现。
    bool GrowMaxBlock(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget, uint32_t& outInFactor,
                      uint32_t& outOutFactor,
                      std::vector<TransposeGather::CandidateMetrics>* outAllResults = nullptr) const;
    /// 将候选并入搜索状态：维护 primary/fallback、raw 与 legacy 基线最优解。
    void ConsiderCandidate(const TransposeGather::CandidateMetrics& metrics, TransposeGather::SearchState& state) const;
    /// bank 门禁失败时按缩小阶梯收缩 in/out 因子并重新评估候选。
    void TryShrinkForBank(const TransposeGather::AxisSet& axisSet, bool borrow, uint32_t baseIn, uint32_t baseOut,
                          int64_t dataBudget, TransposeGather::SearchState& state) const;
    /// 收集精修候选对（输出目标对齐与平方根约数组合），去重后供进一步评估。
    void CollectRefinedPairs(const TransposeGather::AxisSet& axisSet, int64_t maxIn, int64_t maxOut,
                             int64_t budgetElems, int64_t baseElems, int64_t stepOut, int64_t maxFeasibleOut,
                             const std::vector<TransposeGather::CandidateMetrics>& growResults,
                             std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 由输出目标集生成候选对：按预算反推最大输入因子并枚举其约数。
    void CollectRefinedOutTargetPairs(uint32_t maxInU, uint32_t maxOutU, int64_t maxIn, int64_t budgetElems,
                                      int64_t baseElems, const std::vector<int64_t>& outTargets,
                                      std::set<std::pair<uint32_t, uint32_t>>& tried, int& refinedCount,
                                      std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 围绕 sqrt(budget/base) 附近枚举输入约数，并配对最大/步长对齐的输出因子。
    void CollectRefinedSqrtDivisorPairs(uint32_t maxInU, uint32_t maxOutU, int64_t maxIn, int64_t maxOut,
                                        int64_t budgetElems, int64_t baseElems, int64_t stepOut,
                                        std::set<std::pair<uint32_t, uint32_t>>& tried, int& refinedCount,
                                        std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 生成并评估精修候选对，扩展搜索状态。
    void TryRefinedCandidates(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                              const std::vector<TransposeGather::CandidateMetrics>& growResults,
                              TransposeGather::SearchState& state) const;
    /// 收集波次/并行度均衡候选对（基线比例缩放 + 目标切分数），用于低每核块数场景。
    void CollectWavePairs(const TransposeGather::AxisSet& axisSet, int64_t dataBudget, uint32_t baseInW,
                          uint32_t baseOutW, std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 基于基线因子按比例缩放并交叉生成波次候选对。
    void CollectWaveScaledPairs(const TransposeGather::AxisSet& axisSet, uint32_t baseInW, uint32_t baseOutW,
                                std::set<std::pair<uint32_t, uint32_t>>& tried, int& triedCount,
                                std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 按目标切分数（核数 × 倍率）生成同轴/异轴波次候选对。
    void CollectWaveTargetPairs(const TransposeGather::AxisSet& axisSet, uint32_t baseInW, uint32_t baseOutW,
                                int64_t dataBudget, int64_t baseElemsW, std::set<std::pair<uint32_t, uint32_t>>& tried,
                                int& triedCount, std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 同轴切分下围绕目标切分数的公共因子生成候选对（含 ±1 邻域）。
    void CollectWaveSameCutPairs(int64_t targetCut, int64_t inSizeW, uint32_t maxInWU, uint32_t maxOutWU,
                                 std::set<std::pair<uint32_t, uint32_t>>& tried, int& triedCount,
                                 std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 异轴切分下按目标切分数生成输入/输出因子候选对，并受 UB 预算约束。
    void CollectWaveDifferentAxisPairs(int64_t targetCut, uint32_t baseInW, uint32_t baseOutW, int64_t budgetElemsW,
                                       int64_t baseElemsW, int64_t inSizeW, int64_t outSizeW, uint32_t maxInWU,
                                       uint32_t maxOutWU, std::set<std::pair<uint32_t, uint32_t>>& tried,
                                       int& triedCount, std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 在满足波次惩罚触发条件时评估波次候选并考虑候选。
    void TryWaveCandidates(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                           TransposeGather::SearchState& state) const;
    /// 为低用核 fallback 候选生成提高切分块数/用核数的平衡因子组合。
    void CollectCoreBalancePairs(const TransposeGather::AxisSet& axisSet, uint32_t baseInFactor, uint32_t baseOutFactor,
                                 std::vector<std::pair<uint32_t, uint32_t>>& pairs) const;
    /// 生成并评估核心均衡候选。
    void TryCoreBalanceCandidates(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                                  uint32_t baseInFactor, uint32_t baseOutFactor,
                                  TransposeGather::SearchState& state) const;
    /// 由选出的候选指标重建轴集合（切轴/因子/UB 轴序/block 标记）。
    TransposeGather::AxisSet RebuildAxisSetFromMetrics(const TransposeGather::CandidateMetrics& metrics) const;
    /// 以候选为锚点的 axisSet 上生成网格候选（约数/切分数/核数倍率锚点）并评估。
    void TryGridCandidates(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                           TransposeGather::SearchState& state) const;
    /// 对一个轴集合在给定预算下执行完整搜索：贪心、缩小、精修、波次、核心均衡与候选收集。
    bool SearchAxisSet(const TransposeGather::AxisSet& axisSet, bool borrow, int64_t dataBudget,
                       TransposeGather::SearchState& state) const;
    /// 在给定数据预算下遍历派生预算/UB 轴数上限/borrow 组合，完成全部轴集合搜索。
    bool SearchForBudget(int64_t dataBudget, TransposeGather::SearchState& state) const;
    /// 估算初始索引区预留字节数（8B 数据按 sqrt 分组对齐，其余按单索引 VREG 对齐）。
    int64_t CalcInitialIndexReserve(int64_t eleLen, int64_t ubSize, int64_t ubBlock, int64_t indexBytes) const;
    /// 按 dtype 的 cap 模式与起始预算（最大预算/legacy 预算）搜索并收集候选。
    void CollectBudgetCandidates(int64_t eleLen, int64_t ubSize, int64_t ubBlock, int64_t indexBytes, int64_t capLimit,
                                 std::vector<TransposeGather::CandidateMetrics>& candidates) const;
    /// 预算候选为空时的兜底：用 legacy 固定比例预算再搜索一次。
    void CollectFallbackCandidates(int64_t eleLen, int64_t ubSize, int64_t ubBlock, int64_t indexBytes,
                                   int64_t capLimit, std::vector<TransposeGather::CandidateMetrics>& candidates) const;
    /// 预算固定点迭代：按当前最优候选的实际索引占用回收数据预算，直到预算不再收缩或失败。
    bool ConvergeBudgetFixedPoint(int64_t startD, bool capMode, int64_t ubSize, int64_t ubBlock, int64_t capLimit,
                                  int64_t& dataBudget) const;
    /// 用最终固定点预算对 primary/fallback 候选分别展开网格候选。
    void ExtendStateWithGridCandidates(TransposeGather::SearchState& state, int64_t dataBudget) const;
    /// 预算固定点搜索：先收敛预算再重搜，并保留 grid 前 legacy 锚点、grid 后 legacy 与最优候选。
    void SearchBudgetFixedPoint(int64_t startD, bool capMode, int64_t ubSize, int64_t ubBlock, int64_t capLimit,
                                std::vector<TransposeGather::CandidateMetrics>& candidates) const;
    /// 应用候选护栏：避免 primary/fallback 混选，并裁剪块数膨胀、碎片化、无收益收缩与相位塌缩等退化候选。
    void ApplyCandidateGuards(std::vector<TransposeGather::CandidateMetrics>& candidates) const;
    /// 选择首个精确满足 bank 重放上限的候选：exact 模式复用搜索期精确值，普通模式复核并超限提前返回。
    bool SelectExactBankCandidate(const std::vector<TransposeGather::CandidateMetrics>& candidates, int64_t eleLen,
                                  int64_t elemPerBlock, int64_t slotLimit,
                                  TransposeGather::CandidateMetrics& chosen) const;
    /// 提交最终候选到策略状态（数据/索引槽字节数、UB/block/行距布局与指标快照）。
    void CommitChosenCandidate(const TransposeGather::CandidateMetrics& chosen);

private:
    TransposeGather::GatherPlatformParams platformParams_{};
    TransposeGather::GatherHeuristics heuristics_{};
    uint32_t dataTensorSize_ = 0;
    uint32_t indexTensorSize_ = 0;
    TransposeGather::UbSplitInfo ubSplitInfo_{};
    TransposeGather::BlockSplitInfo blkSplitInfo_{};
    TransposeGather::CandidateMetrics lastMetrics_{};
    bool exactBankMode_ = false;
    int64_t lastOutRowPitchElems_ = 0;
};

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_STRATEGY_GATHER_H
