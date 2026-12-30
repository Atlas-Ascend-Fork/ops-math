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
 * \file transpose_tiling_strategy_reggather_scatter.h
 * \brief REGGATHER_SCATTER(10016) 策略类
 *
 * 适用场景：末 m 维（m ∈ [2, 4]）集合自封闭且第 -m 维（记为 s 轴）参与转置。
 * 子块 k×x（x = Π(末 m-1 维)）落在 1 个 VReg（[0.75 VReg, 1 VReg] 且按 UB block 对齐），
 * Kernel 侧连续 LoadUnAlign → Gather 寄存器内转置 → Scatter 离散写；支持 1/2/4/8B 元素宽度。
 */

#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_STRATEGY_REGGATHER_SCATTER_H
#define AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_STRATEGY_REGGATHER_SCATTER_H

#include <cstdint>
#include "transpose_tiling_strategy.h"

namespace optiling {

/**
 * @brief REGGATHER_SCATTER(10016) 策略
 *
 * IsSupport 只做与参数无关的廉价门控（关联入口 / dtype / 维度）；
 * DoExecute 负责参数推导、准入判定与切分，结果统一写入成员 params_。
 * 若 DoExecute 中发现形状不满足模板条件或 UB 预算不足，返回 FALLBACK 由调度器尝试后续策略；
 * TilingData 写回失败返回 FAILURE（由基类 SetContext 统一转换为失败）。
 *
 * tilingKey/blockDim/workspace 由基类 SetContext 统一写回。
 */
class TransposeRegGatherScatterStrategy : public TransposeTilingStrategy {
public:
    using TransposeTilingStrategy::TransposeTilingStrategy;

    // 准入门控：仅做与参数推导无关的检查，最后一项内联到 return
    bool IsSupport() const override;

protected:
    // 参数推导 + 准入判定 + 切分
    TilingStatus DoExecute() override;
    // 回填 TransposeRegGatherScatterTilingData（容量不足 → FAILURE）
    bool SetTilingData() override;
    // 打印最终 TilingData（直接使用 params_，不再回读 TilingData 指针）
    void LogTilingData() override;
    uint32_t GetUsedCoreNum() const override { return static_cast<uint32_t>(params_.usedCoreCnt); }
    uint64_t GetTilingKey() const override { return static_cast<uint64_t>(TK_REGGATHER_SCATTER); }

private:
    /** @brief 参数推导结果（类成员，供 DoExecute/SetTilingData/日志共用） */
    struct DerivedParams {
        int64_t dsize = 0;           ///< 元素字节数（1/2/4/8）
        int64_t volumeBytes = 0;     ///< 总数据体积（bytes）
        int64_t innerBlockBytes = 0; ///< 内轴块字节数 innerBlockSize*dsize（离散读步长）
        int64_t innerAxisDim = 0;    ///< 内轴块维数（2..4）
        int64_t innerBlockSize = 0;  ///< 内轴块元素数 = 末 innerAxisDim-1 维乘积
        int64_t sAxisLen = 0;        ///< s 轴长度 = shape[dim-innerAxisDim]
        int64_t splitFactor = 0;     ///< s 轴内层切分因子（子块行数）
        int64_t sAxis = 0;           ///< 8 轴空间 s 轴下标（= 8 - innerAxisDim）
        int64_t cutAxis = 0;         ///< 8 轴空间切分轴下标（[pad, sAxis-1] 或 sAxis）
        bool isCutAxisS = false;     ///< 是否切分 s 轴（cutAxis == sAxis）
        int64_t sPad = 0;            ///< s 轴补 pad 元素数（切 s 时为切分主块跨度补 pad）
        int64_t groupBytes = 0; ///< 单个主块（s×x 或切 s 主块跨度）在 UB 上的字节数（含 pad 并已对齐）
        int64_t usableBytes = 0; ///< 单个 UB 数据槽可用字节数
        int64_t cutFactor = 0; ///< 切分轴主块长度（非切 s 时为 s×x 块数，切 s 时为单个 tile 的 s 行数）
        int64_t maxCutFactor = 0;    ///< 切 s 轴时满足 UB / u16 约束的最大 k 对齐 s 跨度
        int64_t totalTileCnt = 0;    ///< tile 总数
        int64_t mainCoreTileCnt = 0; ///< 每核 tile 数
        int64_t usedCoreCnt = 0;     ///< 实际使用核数
        uint64_t xShape[Transpose::TP_REGGATHER_SCATTER_MAX_AXIS_NUM] = {1, 1, 1, 1,
                                                                         1, 1, 1, 1}; ///< 8 轴空间输入 shape
        int64_t perm[Transpose::TP_REGGATHER_SCATTER_MAX_AXIS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0}; ///< 8 轴空间 perm
    };
    /** @brief 分核切分中间量 */
    struct SplitParams {
        int64_t cutAxisLen = 0;      ///< 切分轴长度
        int64_t batchProd = 1;       ///< 切分轴外侧轴乘积（batch 并行度）
        int64_t outerGroupCnt = 1;   ///< 切分轴与 s 轴之间的中间外轴乘积（tile 内组数因子）
        int64_t coreNum = 1;         ///< 可用核数
        int64_t minGroups = 1;       ///< 单 tile 最少 s×x 块数（块大小下限）
        int64_t maxCutFactor = 0;    ///< UB / u16 允许的最大 cutFactor
        int64_t cutFactor = 1;       ///< 当前切分轴主块长度
        int64_t cutTileCnt = 0;      ///< 切分轴切出的块数
        int64_t totalTileCnt = 0;    ///< tile 总数
        int64_t mainCoreTileCnt = 0; ///< 每核最大 tile 数
    };

    // 初始化
    /** @brief 初始化成员：复位派生参数、记录 dsize 并缓存向量寄存器字节数 */
    void Init();

    // 参数推导（按功能拆分，直接读写 params_）
    /** @brief 推导内轴块参数：扫描末 innerAxisDim 维，找内轴块 ≤ 1 VReg 且并入 s 轴后超 1 VReg 的 m */
    bool DeriveInnerBlock();
    /** @brief 推导切分因子：在子块字节数窗口内选满足 UB block 对齐、整除 s 轴、s/k 不超 u16 的最大因子 */
    bool DeriveInnerFactor();
    /** @brief 8 轴空间展开（外侧补 1 轴），并定位 s 轴与切分轴 */
    void ExpandEightAxis();
    /** @brief 参数切分轴外侧轴选择：在 [pad, sAxis-1] 内按预测指标择优 */
    bool SelectNonCutSAxis();
    /** @brief 计算指定 s 跨度下用于规避 Scatter 写写冲突与段间对齐的 pad 元素数 */
    int64_t CalcSPadForSpan(int64_t sSpan) const;
    /** @brief 计算切 s 轴某 s 跨度下的 pad/groupBytes，并校验 UB 与 u16 索引约束 */
    bool CalcCutSSpanLayout(int64_t sSpan, int64_t& padOut, int64_t& groupBytesOut) const;
    /** @brief 计算整 s 轴场景的 s 轴 pad（非切 s 布局及切 s 前的整轴容量判定共用） */
    void CalcSPad();
    /** @brief 计算单个 s×x 块字节数与 UB 单槽可用字节数 */
    void CalcUbCapacity();

    // 依赖推导结果的准入检查
    /** @brief 末 innerAxisDim 维集合自封闭 + s 轴参与转置（允许 dim == innerAxisDim，此时仅切 s 轴） */
    bool CheckLastDims() const;
    /** @brief UB 单槽容量是否足够 */
    bool CheckUbCapacity() const;
    /** @brief 整 s 轴不满足 UB / u16 索引约束时，规划以 s 轴为切分轴并求最大可行 k 对齐 s 跨度 */
    bool PlanCutSAxis();

    // 性能准入
    /** @brief 小数据量/大内轴步长场景下本模板性能不占优，应 FALLBACK（平台不支持 SIMT 时放行） */
    bool IsTooSmall() const;

    // 分核切分
    /** @brief 切分轴主块 → tile 总数 → 多核切分（切 s 轴无可行 span 时返回 false） */
    bool CalcBlockSplit();
    /** @brief 初始化统一 SplitParams（切分轴长度、batch、核数、块大小下限与上限） */
    void InitSplitParams(SplitParams& splitParams) const;
    /** @brief 切 s 轴：按最终 cutFactor 重算 pad/groupBytes 并校正可行 span */
    bool FinalizeCutSSplit(SplitParams& splitParams);
    /** @brief 将最终 SplitParams 写回 params_ 并计算每核/实际使用核数 */
    void CommitBlockSplit(const SplitParams& splitParams);
    /** @brief 将候选 cutFactor 夹取到 [minGroups, maxCutFactor] 并按需对齐到 k */
    int64_t NormalizeCutFactor(const SplitParams& splitParams, int64_t candCutFactor) const;
    /** @brief 按并行度均分得到初始 cutFactor 与 tile 统计 */
    void SelectInitialCutFactor(SplitParams& splitParams) const;
    /** @brief 波次修正：减小 cutFactor，使 tile 尽量填满当前波次 */
    void ApplyWaveCorrection(SplitParams& splitParams) const;
    /** @brief batchProd==1 时尝试多切一波（main+1）缩短流水线填充/排空 */
    void TryNextWaveSplit(SplitParams& splitParams) const;
    /** @brief batchProd>1 时按 floor(coreNum/batchProd) 整波均分 */
    void TryMultiBatchFloorSplit(SplitParams& splitParams) const;
    /** @brief 按候选 cutFactor 计算 tile 总数与每核最大 tile 数 */
    void CalcTileSplit(const SplitParams& splitParams, int64_t candCutFactor, int64_t& candTotalTileCnt,
                       int64_t& candMainCoreTileCnt) const;

    DerivedParams params_{}; ///< DoExecute 产出的参数，供 SetTilingData/日志/分核使用
};

} // namespace optiling

#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_TRANSPOSE_TILING_STRATEGY_REGGATHER_SCATTER_H
