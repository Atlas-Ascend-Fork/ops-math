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
 * \file transpose_tiling_strategy_reggather_scatter.cpp
 * \brief TilingKey=10016 RegGatherScatterTranspose Host 侧 Tiling 实现
 *
 * 适用场景：末 m 维（m ∈ [2, 4]）集合自封闭且第 -m 维（记为 s 轴）参与转置。
 *
 * 准入条件：
 * 1. dsize ∈ {1, 2, 4, 8}（b8/b16/b32/b64；b8 用 u8 Gather + u16 Scatter，b64 在寄存器内按 b32 字处理）
 * 2. dim >= 2 且 dim <= 8
 * 3. 内轴块 x = Π(末 m-1 维) 满足 x*dsize <= 1 VReg，并入第 -m 维（s 轴）后 x 与 s 的乘积超 1 VReg
 *    （即 s 轴必须切子块），据此扫描出 m
 * 4. k = 1 VReg / (x*dsize)，要求 k >= 2、k*x*dsize ∈ [0.75 VReg, 1 VReg] 且按 UB block 对齐
 *    （子块行起点对齐，Kernel 每组只在组首做一次 LoadUnAlignPre）
 * 5. s 轴长度需被 k 整除（无 s 尾行，Scatter 整 VReg 写）且 s/k 不超 u16；
 *    切 s 轴时 cutFactor 与尾块也都必须为 k 整数倍
 * 6. 末 m 维集合自封闭，且 perm[dim-m] != dim-m（s 轴参与转置，输出侧 qS >= 1）
 * 7. s 轴外侧有可切分外轴（dim > m）且整 s 轴 × 内轴块（含 sPad）能放进单个 UB 数据槽
 *    且 1B/2B 索引不超 u16 时，切 s 轴外侧邻轴；否则（含 dim == m 无外轴场景）切 s 轴本身：
 *    单 tile s 跨度 × 内轴块（含 pad）需放入单槽并满足 1B/2B u16 索引约束，
 *    且存在 k 对齐可行跨度；否则本模板不适用，静默回退到其他模板
 *
 * 切分：
 * - cutAxis 取 s 轴外侧紧邻轴（整 s 轴放入单槽）或 s 轴本身（整 s 轴不满足 UB/索引约束时）；
 *   非切 s 时一个 tile = cutFactor 个连续的 s×x 块，切 s 时一个 tile = cutFactor 个 s 行
 *   （cutFactor 为 k 整数倍）；切分轴外侧所有轴整体视为 batch，
 *   tile 总数 = batch * ceil(cutAxisLen / cutFactor)
 * - cutFactor 上限由 UB 预算决定：与 Kernel 一致，4 份数据槽 + 4*VReg 索引缓冲，
 *   单份数据槽 = (ubSize - 4*VReg) / 4，每份需容纳 tile 数据 + 1 个 VReg 的 LoadUnAlign 余量
 * - 并行度：切分轴按目标块数 targetCutTiles = max(1, ceil(coreNum / batchProd)) 均分
 *   （cutFactor = ceil(cutAxisLen / targetCutTiles)，再按实际块数做一次均匀化），
 *   同时以最小块大小下限 max(256 elems, ceil(512B/dsize)) 约束 cutFactor 不被切得过小；
 *   UB 上限不足以满足下限时取 UB 允许的最大 cutFactor（放宽而非失败）。
 *   若 tile 数刚超过 coreNum 导致每核轮数翻倍、活跃核数骤降，则在同轮数与最小块下限内
 *   减小 cutFactor，使总 tile 数尽量填满 mainCoreTileCnt * coreNum
 *
 * 布局：索引按主块 s 跨度生成、主块/尾块共用。输出侧 UB 布局为
 * [beforeProd][tile 内 s 跨度 + pad][afterProd]（非切 s 时 s 跨度为整轴，切 s 时主块为
 * cutFactor、尾块为剩余行数；pad 以主块跨度计算）：
 * - 非切 s 且 sPad = 0 时组内完全连续，CopyOut 整组一次搬出；
 * - 切 s 或 sPad > 0 时，CopyOut 按 before 位置分块（blockLen = tile s 跨度×afterProd），
 *   srcStride 由段跨度与对齐后的 blockLen 差值换算（UB block 单位），GM 侧按 sAxisFull 留轴长间隙
 *   （非切 s 时无 GM 间隙）。
 * 两者均与 Kernel 中 CopyIn 的 xUbGrpStride、CopyOut 的组/块参数保持一致。
 *
 * 策略框架约定：IsSupport 只做廉价门控，DoExecute 负责参数推导、准入判定与切分；
 * tilingKey/blockDim/workspace 由基类 SetContext() 统一写回。
 */

#include "transpose_tiling_strategy_reggather_scatter.h"
#include <algorithm>
#include <cstdint>
#include <limits>
#include "util/math_util.h"
#include "log/log.h"

namespace optiling {

namespace {
static constexpr int64_t MAX_AXIS_NUM = Transpose::TP_REGGATHER_SCATTER_MAX_AXIS_NUM;
static constexpr int64_t MIN_TRANSPOSE_DIM = 2; // 最小转置维数
static constexpr int64_t MIN_INNER_AXIS_CNT = Transpose::TP_REGGATHER_SCATTER_MIN_INNER_AXIS_NUM;
static constexpr int64_t MAX_INNER_AXIS_CNT = Transpose::TP_REGGATHER_SCATTER_MAX_INNER_AXIS_NUM;
static constexpr int64_t MIN_INNER_FACTOR = 2; // 子块行数下限（Scatter 至少一次写 2 行）
static constexpr int64_t DATA_BUF_NUM = Transpose::TP_REGGATHER_SCATTER_DATA_BUF_NUM;
static constexpr int64_t INDEX_BUF_VREG_NUM = Transpose::TP_REGGATHER_SCATTER_INDEX_BUF_VREG_NUM;
static constexpr int64_t SUBBLOCK_MIN_NUMER = 3; // 子块下限 = 0.75 VReg
static constexpr int64_t SUBBLOCK_MIN_DENOM = 4;
static constexpr int64_t MIN_TILE_ELEMS = 256;    // 单个 tile 最小元素数（摊薄 per-tile 固定开销）
static constexpr int64_t MIN_TILE_BYTES = 512;    // 单个 tile 最小字节数（保证 MTE 搬运粒度）
static constexpr int64_t SMALL_SHAPE_DIM_MAX = 3; // 2/3D 走小 shape 模板，4-8D 走通用模板
static constexpr int64_t SUPPORTED_DSIZE_BYTES[] = {
    static_cast<int64_t>(sizeof(int8_t)), static_cast<int64_t>(sizeof(int16_t)), static_cast<int64_t>(sizeof(int32_t)),
    static_cast<int64_t>(sizeof(int64_t))};
static constexpr int64_t DSIZE_KIND_COUNT = sizeof(SUPPORTED_DSIZE_BYTES) / sizeof(SUPPORTED_DSIZE_BYTES[0]);
// 内轴块字节分档阈值 = ubBlockSize_ * 系数 / 分母（16B/32B/64B 对应 ubBlockSize_=32B 的 0.5x/1x/2x）
static constexpr int64_t INNER_BLOCK_TIER_COUNT = 4;
static constexpr int64_t INNER_BLOCK_TIER_STEP_DENOM = 2;
static constexpr int64_t INNER_BLOCK_TIER_STEP_NUM[INNER_BLOCK_TIER_COUNT - 1] = {1, 2, 4};
static constexpr int64_t NEXT_WAVE_MAX_CUR_MAIN = 3; // batchProd==1 时尝试下一波的上限（当前 main<=3 → main+1）

// 本模板性能准入阈值（单位：bytes）：数据体积低于表项时本模板固定开销占主导，
// 性能不如轻量的小 shape 路径，本模板直接返回 FALLBACK 让后续模板接管。
// 阈值仅属于本模板自身的准入策略，不依赖其他模板实现或常量，保证模板间相互独立。
//
// 判定维度：
//   1) 维数：dim<=3 为 2/3D 模板（10011），dim>3 为 4-8D 通用模板（10001，索引除法更多，阈值更低）；
//   2) 内轴块字节 innerBlockBytes = x * dsize：即离散读的输入步长，超过 UB block（32B）后
//      每个 cache line 的有效元素减少、访存效率下降，因此按 <=16B/<=32B/<=64B/>64B 四档降低阈值。
// 表项含义：volumeBytes < 表项时拒绝本模板；0 表示不拒绝。
static constexpr int64_t REG_GATHER_MIN_VOLUME_BYTES_23D[DSIZE_KIND_COUNT][INNER_BLOCK_TIER_COUNT] = {
    // innerBlockBytes: <=16B, <=32B, <=64B, >64B
    {96 * 1024, 1024, 1024, 384 * 1024},            // dsize=1
    {320 * 1024, 168 * 1024, 72 * 1024, 64 * 1024}, // dsize=2
    {3000000, 688 * 1024, 384 * 1024, 224 * 1024},  // dsize=4
    {4000000, 1024 * 1024, 384 * 1024, 224 * 1024}, // dsize=8
};
static constexpr int64_t REG_GATHER_MIN_VOLUME_BYTES_48D[DSIZE_KIND_COUNT][INNER_BLOCK_TIER_COUNT] = {
    // innerBlockBytes: <=16B, <=32B, <=64B, >64B
    {1024, 1024, 1024, 384 * 1024},                    // dsize=1
    {128 * 1024, 32 * 1024, 32 * 1024, 32 * 1024},     // dsize=2
    {512 * 1024, 384 * 1024, 64 * 1024, 128 * 1024},   // dsize=4
    {1536 * 1024, 384 * 1024, 128 * 1024, 128 * 1024}, // dsize=8
};

} // namespace

/**
 * @brief 准入门控
 *
 * 只做与参数推导无关的检查（关联入口 / dtype / 维度 / 小 shape 让位），不做任何参数推导；
 * 形状是否真正适用由 DoExecute 推导后判定，不满足返回 FALLBACK。
 */
bool TransposeRegGatherScatterStrategy::IsSupport() const
{
    if (isRelatedTranspose_) {
        return false;
    }
    if (npuArch_ == Ops::Base::DAV_5102 || npuArch_ == Ops::Base::DAV_5162) {
        return false;
    }
    const int64_t dsize = shapeInfo_.eleLenInBytes;
    if (dsize != static_cast<int64_t>(sizeof(int8_t)) && dsize != static_cast<int64_t>(sizeof(int16_t)) &&
        dsize != static_cast<int64_t>(sizeof(int32_t)) && dsize != static_cast<int64_t>(sizeof(int64_t))) {
        return false;
    }
    if (shapeInfo_.dim < MIN_TRANSPOSE_DIM || shapeInfo_.dim > MAX_AXIS_NUM) {
        return false;
    }
    // 性能准入（小数据量让位）需要内轴块字节数 x*dsize，依赖 DoExecute 的几何推导；
    // 在 DoExecute 推导出 x 后由本模板内部阈值表拒绝性能不占优的场景。
    return true;
}

/**
 * @brief 初始化成员
 */
void TransposeRegGatherScatterStrategy::Init()
{
    params_ = DerivedParams{};
    params_.dsize = shapeInfo_.eleLenInBytes;
    params_.volumeBytes = shapeInfo_.totalVolumeActual * params_.dsize;
}

/**
 * @brief 本模板性能准入判定：小数据量/大内轴步长场景下拒绝本模板
 *
 * 仅在平台支持 SIMT 时生效（不支持 SIMT 时没有轻量小 shape 路径可让位）。
 *
 * @return true 本模板性能不占优，应 FALLBACK 交后续模板
 */
bool TransposeRegGatherScatterStrategy::IsTooSmall() const
{
    if (!isSupportSimt_) {
        return false;
    }
    const int64_t dim = shapeInfo_.dim;
    const int64_t dsize = params_.dsize;
    const int64_t innerBlockBytes = params_.innerBlockBytes;
    const int64_t volumeBytes = params_.volumeBytes;
    if (dim < MIN_TRANSPOSE_DIM || dim > MAX_AXIS_NUM || volumeBytes <= 0 || innerBlockBytes <= 0) {
        return false;
    }
    int64_t dsizeIdx = 0;
    while (dsizeIdx < DSIZE_KIND_COUNT && dsize != SUPPORTED_DSIZE_BYTES[dsizeIdx]) {
        ++dsizeIdx;
    }
    if (dsizeIdx == DSIZE_KIND_COUNT) {
        return false;
    }
    int64_t tier = 0;
    while (tier + 1 < INNER_BLOCK_TIER_COUNT) {
        const int64_t tierMaxBytes = ubBlockSize_ * INNER_BLOCK_TIER_STEP_NUM[tier] / INNER_BLOCK_TIER_STEP_DENOM;
        if (innerBlockBytes <= tierMaxBytes) {
            break;
        }
        ++tier;
    }
    const int64_t minVolume = (dim <= SMALL_SHAPE_DIM_MAX) ? REG_GATHER_MIN_VOLUME_BYTES_23D[dsizeIdx][tier] :
                                                             REG_GATHER_MIN_VOLUME_BYTES_48D[dsizeIdx][tier];
    if (minVolume > 0 && volumeBytes < minVolume) {
        OP_LOGD(context_,
                "[RegGatherScatter] fallback: volumeBytes=%ld < minVolume=%ld, dim=%ld, dsize=%ld, "
                "innerBlockBytes=%ld, tier=%ld.",
                volumeBytes, minVolume, dim, dsize, innerBlockBytes, tier);
        return true;
    }
    return false;
}

/**
 * @brief 参数推导 + 准入判定 + 切分
 *
 * 推导结果直接写入成员 params_，不产生局部 DerivedParams；
 * 推导失败或形状不满足模板条件时返回 FALLBACK，由调度器尝试后续策略。
 */
TilingStatus TransposeRegGatherScatterStrategy::DoExecute()
{
    Init();

    // 参数推导：内轴块参数 → 切分因子 → 8 轴展开 → s 轴 pad → UB 预算
    if (!DeriveInnerBlock()) {
        return TilingStatus::FALLBACK;
    }
    if (!DeriveInnerFactor()) {
        return TilingStatus::FALLBACK;
    }
    // 性能准入：极小体积下本模板固定开销占主导，按本模板内部阈值表拒绝，返回 FALLBACK 交后续模板接管。
    if (IsTooSmall()) {
        return TilingStatus::FALLBACK;
    }
    ExpandEightAxis();
    CalcSPad();
    CalcUbCapacity();

    // 依赖推导结果的准入判定：存在外侧切分轴且整 s 轴满足 UB/u16 索引约束时切外侧邻轴；
    // 否则（整 s 轴不满足约束，或 dim == m 无外侧切分轴）切 s 轴本身
    if (!CheckLastDims()) {
        return TilingStatus::FALLBACK;
    }
    if (shapeInfo_.dim > params_.innerAxisDim && CheckUbCapacity()) {
        params_.isCutAxisS = false;
        if (!SelectNonCutSAxis()) {
            return TilingStatus::FALLBACK;
        }
    } else if (!PlanCutSAxis()) {
        return TilingStatus::FALLBACK;
    }

    // 分核切分
    if (!CalcBlockSplit()) {
        return TilingStatus::FALLBACK;
    }
    return TilingStatus::SUCCESS;
}

/**
 * @brief 推导 m/x/s：扫描末 m 维内轴块
 *
 * 找第一个"内轴块 x*dsize <= 1 VReg、并入 s 轴后 (s*x)*dsize > 1 VReg"的 m，
 * 即内轴块可整体进 1 个 VReg、而 s 轴必须切子块。
 */
bool TransposeRegGatherScatterStrategy::DeriveInnerBlock()
{
    const int64_t dim = shapeInfo_.dim;
    const auto& shape = shapeInfo_.reducedInShape;
    const int64_t vreg = vRegBytes_;

    int64_t innerBlockSize = 1;
    int64_t innerAxisDimFound = 0;
    for (int64_t candInnerAxisDim = MIN_INNER_AXIS_CNT; candInnerAxisDim <= std::min(dim, MAX_INNER_AXIS_CNT);
         ++candInnerAxisDim) {
        innerBlockSize *= shape[dim - (candInnerAxisDim - 1)];
        // 内轴块自身已超 1 VReg，更大的内轴块只增不减，直接判定不可用
        if (innerBlockSize * params_.dsize > vreg) {
            OP_LOGD(context_,
                    "[RegGatherScatter] fallback: inner block exceeds 1 vreg, candInnerAxisDim=%ld, "
                    "innerBlockSize=%ld, dsize=%ld, "
                    "vreg=%ld.",
                    candInnerAxisDim, innerBlockSize, params_.dsize, vreg);
            return false;
        }
        if (shape[dim - candInnerAxisDim] * innerBlockSize * params_.dsize > vreg) {
            innerAxisDimFound = candInnerAxisDim;
            break;
        }
    }
    if (innerAxisDimFound == 0) {
        OP_LOGD(context_, "[RegGatherScatter] fallback: no valid inner block m found, dim=%ld, dsize=%ld, vreg=%ld.",
                dim, params_.dsize, vreg);
        return false;
    }
    params_.innerAxisDim = innerAxisDimFound;
    params_.innerBlockSize = innerBlockSize;
    params_.sAxisLen = shape[dim - innerAxisDimFound];
    params_.innerBlockBytes = params_.innerBlockSize * params_.dsize;
    return true;
}

/**
 * @brief 推导 k：在子块字节数窗口内选最大的合法 k
 *
 * 子块 k*x*dsize 需落在 [0.75 VReg, 1 VReg] 且按 UB block 对齐；
 * 同时 k 必须整除 s（Scatter 末子块按整 VReg 写入，无尾行）。
 */
bool TransposeRegGatherScatterStrategy::DeriveInnerFactor()
{
    const int64_t vreg = vRegBytes_;
    const int64_t align = ubBlockSize_;
    const int64_t subBlockMin = vreg * SUBBLOCK_MIN_NUMER / SUBBLOCK_MIN_DENOM;
    const int64_t maxInnerFactor = vreg / params_.innerBlockBytes;

    params_.splitFactor = 0;
    for (int64_t candSplitFactor = maxInnerFactor; candSplitFactor >= MIN_INNER_FACTOR; --candSplitFactor) {
        if (candSplitFactor * params_.innerBlockBytes < subBlockMin) {
            break;
        }
        if ((candSplitFactor * params_.innerBlockBytes) % align != 0 || params_.sAxisLen % candSplitFactor != 0) {
            continue;
        }
        params_.splitFactor = candSplitFactor;
        break;
    }
    if (params_.splitFactor == 0) {
        OP_LOGD(context_,
                "[RegGatherScatter] fallback: no valid inner factor k, m=%ld, x=%ld, s=%ld, dsize=%ld, "
                "maxInnerFactor=%ld, subBlockMin=%ld, align=%ld.",
                params_.innerAxisDim, params_.innerBlockSize, params_.sAxisLen, params_.dsize, maxInnerFactor,
                subBlockMin, align);
        return false;
    }
    // sInnerFactor 在 TilingData 中为 uint8_t，需保证 k 可无损下发
    if (params_.splitFactor > static_cast<int64_t>(std::numeric_limits<uint8_t>::max())) {
        OP_LOGD(context_, "[RegGatherScatter] fallback: inner factor k=%ld overflows uint8, s=%ld, x=%ld, dsize=%ld.",
                params_.splitFactor, params_.sAxisLen, params_.innerBlockSize, params_.dsize);
        return false;
    }
    if (params_.sAxisLen / params_.splitFactor > static_cast<int64_t>(std::numeric_limits<uint16_t>::max())) {
        OP_LOGD(context_, "[RegGatherScatter] fallback: s/k=%ld overflows uint16, s=%ld, k=%ld.",
                params_.sAxisLen / params_.splitFactor, params_.sAxisLen, params_.splitFactor);
        return false;
    }
    return true;
}

/**
 * @brief 8 轴空间展开（外侧补 1 轴），并定位 s 轴与切分轴
 */
void TransposeRegGatherScatterStrategy::ExpandEightAxis()
{
    const int64_t dim = shapeInfo_.dim;
    const int64_t pad = MAX_AXIS_NUM - dim;
    for (int64_t i = 0; i < MAX_AXIS_NUM; ++i) {
        if (i < pad) {
            params_.xShape[i] = 1;
            params_.perm[i] = 0;
        } else {
            params_.xShape[i] = static_cast<uint64_t>(shapeInfo_.reducedInShape[i - pad]);
            params_.perm[i] = pad + shapeInfo_.reducedPerm[i - pad];
        }
    }
    // s 轴 = 8 - m；切分轴默认初始化为 s 轴外侧紧邻轴，后续由 SelectNonCutSAxis 在
    // [pad, sAxis-1] 内按预测指标择优（切 s 轴时由 PlanCutSAxis 覆盖为 sAxis）
    params_.sAxis = MAX_AXIS_NUM - params_.innerAxisDim;
    params_.cutAxis = params_.sAxis - 1;
}

/**
 * @brief 非切 s 路径下在 [pad, sAxis-1] 内选择切分轴
 *
 * 对外侧候选轴 c 计算 outerGroupCnt = Π xShape[c+1..sAxis-1]，并复用统一 SplitParams
 * 与四段均衡流程评估 cutFactor/totalTileCnt/mainCoreTileCnt/usedCoreCnt。
 * 以 s-1 为基线，仅当候选在 (mainCoreTileCnt 更小, usedCoreCnt 更大, totalTileCnt 更小)
 * 字典序上严格更优时才替换；相同则保留更靠内（更接近 s-1）的轴。
 */
bool TransposeRegGatherScatterStrategy::SelectNonCutSAxis()
{
    const int64_t sAxis = params_.sAxis;
    const int64_t pad = MAX_AXIS_NUM - shapeInfo_.dim;
    int64_t bestCutAxis = 0;
    SplitParams bestSplit;
    bool hasBest = false;
    // 从内到外评估，同分时保留更靠内（更接近 s-1）的候选
    for (int64_t candAxis = sAxis - 1; candAxis >= pad; --candAxis) {
        params_.cutAxis = candAxis;
        SplitParams splitParams;
        InitSplitParams(splitParams);
        if (splitParams.maxCutFactor < 1) {
            continue;
        }
        SelectInitialCutFactor(splitParams);
        ApplyWaveCorrection(splitParams);
        TryNextWaveSplit(splitParams);
        TryMultiBatchFloorSplit(splitParams);

        const int64_t usedCoreCnt = Ops::Base::CeilDiv(splitParams.totalTileCnt, splitParams.mainCoreTileCnt);
        bool better = !hasBest;
        if (hasBest) {
            if (splitParams.mainCoreTileCnt != bestSplit.mainCoreTileCnt) {
                better = splitParams.mainCoreTileCnt < bestSplit.mainCoreTileCnt;
            } else if (usedCoreCnt != Ops::Base::CeilDiv(bestSplit.totalTileCnt, bestSplit.mainCoreTileCnt)) {
                better = usedCoreCnt > Ops::Base::CeilDiv(bestSplit.totalTileCnt, bestSplit.mainCoreTileCnt);
            } else {
                better = splitParams.totalTileCnt < bestSplit.totalTileCnt;
            }
        }
        if (better) {
            hasBest = true;
            bestCutAxis = candAxis;
            bestSplit = splitParams;
        }
    }
    if (!hasBest) {
        return false;
    }
    params_.cutAxis = bestCutAxis;
    OP_LOGD(context_,
            "[RegGatherScatter] select cut axis: cutAxis=%ld, outerGroupCnt=%ld, cutFactor=%ld, totalTileCnt=%ld, "
            "mainCoreTileCnt=%ld.",
            bestCutAxis, bestSplit.outerGroupCnt, bestSplit.cutFactor, bestSplit.totalTileCnt,
            bestSplit.mainCoreTileCnt);
    return true;
}

/**
 * @brief 选择 s 轴 pad（UB 输出布局 [beforeProd][sFull + sPad][afterProd]）
 *
 * 背景一（正确性，必须满足）：CopyOut 按 before 位置把输出 tile 分块搬出，UB 侧一段的
 * 起始地址相对上一段按 align(blockLen) + srcStride×blockSize 前进（DataCopyPad 对非 block
 * 对齐的 blockLen 会在段尾补 dummy）。因此只有当每个 before 段本身
 * （(sFull + sPad)×afterProd×dsize）按 UB block 对齐时，段间距才能用 srcStride 精确表达；
 * 否则硬件会按 align(blockLen) 步进，读到错位的 s 段。
 *
 * 背景二（性能，尽量满足）：Scatter 一次写 rowLen = k×x 个元素，在 UB 上被拆成 beforeProd
 * 个连续段（段间距 = sFull×afterProd）。sFull = 128、fp32 时该间距恰为 16 个 UB block，
 * 16 个 UB bank 回卷后 beforeProd 个段全部落在同一个 bank，Scatter 写写冲突退化为串行。
 * 段间距为奇数个 UB block 时 beforeProd(≤8) 个段即可落到互不相同的 bank。
 *
 * 取值：先取满足 block 对齐的最小 pad（pad 步长 padStep = blockSize / gcd(afterProd×dsize, blockSize)，
 * 保证 (sFull + pad)×afterProd×dsize 恒为 blockSize 整数倍）；若此时段跨度为偶数个 UB block，
 * 再补一个 padStep 让 block 数变奇数。padStep×afterProd×dsize 恰好是整数个 UB block，
 * 因此补 pad 不会破坏对齐前提。
 * 提前返回条件：beforeProd <= 1（一次 Scatter 只有一个 block 段，不存在写写冲突与段间步进）。
 */
int64_t TransposeRegGatherScatterStrategy::CalcSPadForSpan(int64_t sSpan) const
{
    const int64_t align = ubBlockSize_;
    // 内轴块中，输出位置比 s 轴更内（更大）的轴积 = afterProd；其余为 beforeProd。
    // 注意 perm 是“输出位置 -> 输入轴”，需先用逆映射定位 s 轴输出位置，
    // 与 Kernel CalcRestParams 的 permX2Y_ 口径一致（s 轴不总在最内输出位置）。
    int64_t permX2Y[MAX_AXIS_NUM] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < MAX_AXIS_NUM; ++i) {
        permX2Y[params_.perm[i]] = i;
    }
    const int64_t sOutPos = permX2Y[params_.sAxis];
    int64_t afterProd = 1;
    int64_t beforeProd = 1;
    for (int64_t a = params_.sAxis + 1; a < MAX_AXIS_NUM; ++a) {
        if (permX2Y[a] > sOutPos) {
            afterProd *= static_cast<int64_t>(params_.xShape[a]);
        } else if (permX2Y[a] < sOutPos) {
            beforeProd *= static_cast<int64_t>(params_.xShape[a]);
        }
    }
    if (beforeProd <= 1) {
        return 0;
    }
    // 使 (sSpan + pad) × afterProd × dsize 为 blockSize 整数倍的最小 pad 步长
    const int64_t segBytesPerS = afterProd * params_.dsize;
    int64_t gcdValue = segBytesPerS;
    int64_t gcdRest = align;
    while (gcdRest != 0) {
        const int64_t next = gcdValue % gcdRest;
        gcdValue = gcdRest;
        gcdRest = next;
    }
    const int64_t padStep = align / gcdValue;
    int64_t padEles = (padStep - sSpan % padStep) % padStep;
    // 段跨度为偶数个 UB block 时 beforeProd 个段会在 16 个 bank 上回卷碰撞，补一个 padStep。
    if ((((sSpan + padEles) * segBytesPerS / align) & 1) == 0) {
        padEles += padStep;
    }
    return padEles;
}

/**
 * @brief 计算整 s 轴场景的 s 轴 pad（布局 [beforeProd][s 轴整轴 + sPad][afterProd]）
 */
void TransposeRegGatherScatterStrategy::CalcSPad() { params_.sPad = CalcSPadForSpan(params_.sAxisLen); }

/**
 * @brief 计算单个 s×x 块字节数与 UB 单槽可用字节数
 *
 * 与 Kernel 一致：4 份数据槽 + 4 个 VReg 索引缓冲；单槽可用字节数再扣除 1 个 VReg 的
 * LoadUnAlign 越读余量。
 */
void TransposeRegGatherScatterStrategy::CalcUbCapacity()
{
    const int64_t vreg = vRegBytes_;
    const int64_t dataBufBytes = (ubSize_ - INDEX_BUF_VREG_NUM * vreg) / DATA_BUF_NUM;
    params_.groupBytes = Ops::Base::CeilAlign((params_.sAxisLen + params_.sPad) * params_.innerBlockBytes,
                                              ubBlockSize_);
    params_.usableBytes = dataBufBytes - vreg;
}

/**
 * @brief 末 m 维集合自封闭 + s 轴参与转置（dim == m 时仅切 s 轴）
 */
bool TransposeRegGatherScatterStrategy::CheckLastDims() const
{
    const int64_t dim = shapeInfo_.dim;
    const auto& rPerm = shapeInfo_.reducedPerm;

    bool inSet[MAX_AXIS_NUM] = {false};
    for (int64_t i = dim - params_.innerAxisDim; i < dim; ++i) {
        const int64_t axis = rPerm[i];
        if (axis < dim - params_.innerAxisDim || axis >= dim || inSet[axis - (dim - params_.innerAxisDim)]) {
            OP_LOGD(context_,
                    "[RegGatherScatter] fallback: last dims not self-closed, pos=%ld, axis=%ld, dim=%ld, m=%ld.", i,
                    axis, dim, params_.innerAxisDim);
            return false;
        }
        inSet[axis - (dim - params_.innerAxisDim)] = true;
    }
    // s 轴必须参与转置（输出侧 qS >= 1，与末 m 维外的轴区分）
    if (rPerm[dim - params_.innerAxisDim] == dim - params_.innerAxisDim) {
        OP_LOGD(context_, "[RegGatherScatter] fallback: s axis not transposed, sAxis=%ld, dim=%ld, m=%ld.",
                dim - params_.innerAxisDim, dim, params_.innerAxisDim);
        return false;
    }
    return true;
}

/**
 * @brief 计算切 s 轴某 s 跨度下的 pad/groupBytes，并校验 UB 与 u16 索引约束
 */
bool TransposeRegGatherScatterStrategy::CalcCutSSpanLayout(int64_t sSpan, int64_t& padOut, int64_t& groupBytesOut) const
{
    padOut = CalcSPadForSpan(sSpan);
    groupBytesOut = Ops::Base::CeilAlign((sSpan + padOut) * params_.innerBlockBytes, ubBlockSize_);
    if (groupBytesOut > params_.usableBytes) {
        return false;
    }
    // 1B/2B 的 Scatter 索引类型为 uint16，单个 group 内索引不能超过 u16。
    // 1B 索引单位为字节（元素数 = groupBytes），2B 为元素数（groupBytes/2）；4B/8B 索引为 uint32。
    if (params_.dsize <= static_cast<int64_t>(sizeof(int16_t)) &&
        groupBytesOut / params_.dsize > static_cast<int64_t>(std::numeric_limits<uint16_t>::max())) {
        return false;
    }
    return true;
}

/**
 * @brief 以 s 轴为切分轴规划切分参数
 *
 * 仅在整 s 轴×x 块不满足 UB / u16 索引约束时调用：切分轴 = s 轴，cutFactor 为单个 tile 的 s 行数，
 * 要求 cutFactor 与该轴尾块均为 k 的整数倍（Kernel 子块整 VReg 写入、无尾行）。
 * 索引只生成一份、主/尾块共用，主块 s 跨度 + sPad 作为 s 段跨度。
 */
bool TransposeRegGatherScatterStrategy::PlanCutSAxis()
{
    const int64_t k = params_.splitFactor;
    const int64_t sLen = params_.sAxisLen;
    const int64_t innerBytes = params_.innerBlockBytes;
    if (params_.usableBytes <= 0 || innerBytes <= 0 || k <= 0 || sLen < k) {
        OP_LOGD(context_,
                "[RegGatherScatter] fallback: cut s axis precheck failed, usableBytes=%ld, innerBlockBytes=%ld, "
                "k=%ld, s=%ld.",
                params_.usableBytes, innerBytes, k, sLen);
        return false;
    }

    // 按 UB 预算与 k 对齐求最大可行主块 s 跨度
    int64_t maxSpan = std::min(sLen, params_.usableBytes / innerBytes);
    maxSpan = (maxSpan / k) * k;
    int64_t pad = 0;
    int64_t groupBytes = 0;
    while (maxSpan >= k && !CalcCutSSpanLayout(maxSpan, pad, groupBytes)) {
        maxSpan -= k;
    }
    if (maxSpan < k) {
        OP_LOGD(context_, "[RegGatherScatter] fallback: cut s axis has no feasible k-aligned span, s=%ld, k=%ld.", sLen,
                k);
        return false;
    }

    params_.isCutAxisS = true;
    params_.cutAxis = params_.sAxis;
    params_.maxCutFactor = maxSpan;
    OP_LOGD(context_, "[RegGatherScatter] cut s axis plan: s=%ld, k=%ld, maxCutFactor=%ld.", sLen, k, maxSpan);
    return true;
}

/**
 * @brief UB 单槽容量是否足够容纳一个 s×x 块
 */
bool TransposeRegGatherScatterStrategy::CheckUbCapacity() const
{
    if (params_.groupBytes > params_.usableBytes) {
        OP_LOGD(context_,
                "[RegGatherScatter] fallback: ub capacity insufficient, groupBytes=%ld > usableBytes=%ld, "
                "s=%ld, x=%ld, dsize=%ld, ubSize=%ld, vreg=%ld.",
                params_.groupBytes, params_.usableBytes, params_.sAxisLen, params_.innerBlockSize, params_.dsize,
                ubSize_, vRegBytes_);
        return false;
    }
    // 1B/2B 的 Scatter 索引类型为 uint16，单个 group 内索引不能超过 u16。
    // 1B 索引单位为字节（元素数 = groupBytes），2B 为元素数（groupBytes/2）；4B/8B 索引为 uint32。
    if (params_.dsize <= static_cast<int64_t>(sizeof(int16_t)) &&
        params_.groupBytes / params_.dsize > static_cast<int64_t>(std::numeric_limits<uint16_t>::max())) {
        OP_LOGD(context_,
                "[RegGatherScatter] fallback: u16 scatter index overflow, groupBytes=%ld, indexElems=%ld > 65535, "
                "dsize=%ld, s=%ld, x=%ld.",
                params_.groupBytes, params_.groupBytes / params_.dsize, params_.dsize, params_.sAxisLen,
                params_.innerBlockSize);
        return false;
    }
    return true;
}

/**
 * @brief 将候选 cutFactor 夹取到 [minGroups, maxCutFactor]，切 s 轴时再向下对齐到 k 整数倍
 */
int64_t TransposeRegGatherScatterStrategy::NormalizeCutFactor(const SplitParams& splitParams,
                                                              int64_t candCutFactor) const
{
    // 优先满足块大小下限；UB 上限不足以满足下限时退化为 UB 允许的最大 cutFactor
    candCutFactor = std::min(std::max(candCutFactor, splitParams.minGroups), splitParams.maxCutFactor);
    candCutFactor = std::max(candCutFactor, static_cast<int64_t>(1));
    if (params_.isCutAxisS) {
        const int64_t k = params_.splitFactor;
        candCutFactor = (candCutFactor / k) * k;
        candCutFactor = std::max(candCutFactor, k);
    }
    return candCutFactor;
}

/**
 * @brief 按并行度均分得到初始 cutFactor 与 tile 统计
 */
void TransposeRegGatherScatterStrategy::SelectInitialCutFactor(SplitParams& splitParams) const
{
    // 均分多核：batchProd 已提供并行度，切分轴只需 ceil(coreNum / batchProd) 个块
    const int64_t targetCutTiles = std::max(Ops::Base::CeilDiv(splitParams.coreNum, splitParams.batchProd),
                                            static_cast<int64_t>(1));
    int64_t cutFactor = std::max(Ops::Base::CeilDiv(splitParams.cutAxisLen, targetCutTiles), static_cast<int64_t>(1));
    // 按实际块数再均分一次，避免最后一块过小
    cutFactor = Ops::Base::CeilDiv(splitParams.cutAxisLen, Ops::Base::CeilDiv(splitParams.cutAxisLen, cutFactor));
    // 优先满足块大小下限；UB 上限不足以满足下限时退化为 UB 允许的最大 cutFactor
    splitParams.cutFactor = NormalizeCutFactor(splitParams, cutFactor);
    splitParams.cutTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, splitParams.cutFactor);
    splitParams.totalTileCnt = splitParams.batchProd * splitParams.cutTileCnt;
    splitParams.mainCoreTileCnt = Ops::Base::CeilDiv(splitParams.totalTileCnt,
                                                     std::min(splitParams.totalTileCnt, splitParams.coreNum));

    // 切 s 轴要求 cutFactor 为 k 的整数倍，NormalizeCutFactor 向下对齐可能让 tile 数刚好超过 coreNum，
    // 触发每核多波后波次修正又把块砍半（例如 4000 行 / 64 核：raw=63 向下对齐成 62 得 65 个 tile，
    // 修正成 cutFactor=32 的 125 个 4KB 小块）。这里在 UB/下限允许时尝试把 cutFactor 向上对齐到 k：
    // 若能直接收敛到单波（每核 1 个 tile），则采用这个更大块、更少 tile 的方案。
    if (!params_.isCutAxisS || splitParams.mainCoreTileCnt <= 1) {
        return;
    }
    const int64_t k = params_.splitFactor;
    if (k <= 0) {
        return;
    }
    int64_t upFactor = Ops::Base::CeilAlign(cutFactor, k);
    upFactor = std::max(upFactor, splitParams.minGroups);
    upFactor = std::min(upFactor, splitParams.maxCutFactor);
    // 切 s 轴下 minGroups / maxCutFactor 均已按 k 对齐，upFactor 仍为 k 的整数倍
    if (upFactor <= splitParams.cutFactor) {
        return;
    }
    const int64_t upTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, upFactor);
    const int64_t upTotalTileCnt = splitParams.batchProd * upTileCnt;
    const int64_t upMainCoreTileCnt = Ops::Base::CeilDiv(upTotalTileCnt, std::min(upTotalTileCnt, splitParams.coreNum));
    if (upMainCoreTileCnt != 1) {
        return;
    }
    splitParams.cutFactor = upFactor;
    splitParams.cutTileCnt = upTileCnt;
    splitParams.totalTileCnt = upTotalTileCnt;
    splitParams.mainCoreTileCnt = upMainCoreTileCnt;
}

/**
 * @brief 波次修正：减小 cutFactor，使 tile 尽量填满当前波次
 */
void TransposeRegGatherScatterStrategy::ApplyWaveCorrection(SplitParams& splitParams) const
{
    // tile 数刚超过 coreNum 时 mainCoreTileCnt 会翻倍，活跃核数约减半。
    // 不增加每核轮数、且不低于最小块下限的前提下减小 cutFactor，让 tile 尽量填满当前波次。
    if (splitParams.totalTileCnt > splitParams.coreNum && splitParams.mainCoreTileCnt > 1) {
        const int64_t maxCutTilesPerBatch = (splitParams.mainCoreTileCnt * splitParams.coreNum) /
                                            std::max<int64_t>(splitParams.batchProd, 1);
        if (maxCutTilesPerBatch > splitParams.cutTileCnt) {
            const int64_t balancedCutFactor = NormalizeCutFactor(
                splitParams,
                std::max(splitParams.minGroups, Ops::Base::CeilDiv(splitParams.cutAxisLen, maxCutTilesPerBatch)));
            splitParams.cutFactor = std::min(splitParams.cutFactor, balancedCutFactor);
            splitParams.cutTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, splitParams.cutFactor);
            splitParams.totalTileCnt = splitParams.batchProd * splitParams.cutTileCnt;
        }
    }
}

/**
 * @brief 按候选 cutFactor 计算 tile 总数与每核最大 tile 数
 */
void TransposeRegGatherScatterStrategy::CalcTileSplit(const SplitParams& splitParams, int64_t candCutFactor,
                                                      int64_t& candTotalTileCnt, int64_t& candMainCoreTileCnt) const
{
    const int64_t candCutTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, candCutFactor);
    candTotalTileCnt = splitParams.batchProd * candCutTileCnt;
    candMainCoreTileCnt = std::max(
        Ops::Base::CeilDiv(candTotalTileCnt, std::min(candTotalTileCnt, splitParams.coreNum)), static_cast<int64_t>(1));
}

/**
 * @brief batchProd==1 时尝试多切一波（main+1）
 */
void TransposeRegGatherScatterStrategy::TryNextWaveSplit(SplitParams& splitParams) const
{
    // 在同等工作量下多切一波（更小 tile）可缩短流水线填充/排空，
    // 要求每核最大行数不增加、且实际轮数恰为 main+1。
    if (splitParams.batchProd != 1 || splitParams.mainCoreTileCnt <= 1 ||
        splitParams.mainCoreTileCnt > NEXT_WAVE_MAX_CUR_MAIN) {
        return;
    }
    const int64_t nextWaveMain = splitParams.mainCoreTileCnt + 1;
    int64_t nextCutFactor = std::max(splitParams.minGroups,
                                     Ops::Base::CeilDiv(splitParams.cutAxisLen, nextWaveMain * splitParams.coreNum));
    if (nextCutFactor > splitParams.maxCutFactor) {
        return;
    }
    nextCutFactor = NormalizeCutFactor(splitParams, nextCutFactor);
    int64_t nextTotalTileCnt = 0;
    int64_t nextMainCoreTileCnt = 0;
    CalcTileSplit(splitParams, nextCutFactor, nextTotalTileCnt, nextMainCoreTileCnt);
    if (nextMainCoreTileCnt == nextWaveMain &&
        nextMainCoreTileCnt * nextCutFactor <= splitParams.mainCoreTileCnt * splitParams.cutFactor) {
        splitParams.cutFactor = nextCutFactor;
        splitParams.cutTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, splitParams.cutFactor);
        splitParams.totalTileCnt = nextTotalTileCnt;
        splitParams.mainCoreTileCnt = nextMainCoreTileCnt;
    }
}

/**
 * @brief batchProd>1 时按 floor(coreNum/batchProd) 整波均分
 */
void TransposeRegGatherScatterStrategy::TryMultiBatchFloorSplit(SplitParams& splitParams) const
{
    // 按 floor(coreNum/batchProd) 均分，使总 tile 数落在单波内；
    // 仅在轮数下降且每核最大行数严格减少或切分轴可整除（无尾块）时采用，避免扰动已均衡的切分。
    if (splitParams.batchProd <= 1 || splitParams.batchProd > splitParams.coreNum || splitParams.mainCoreTileCnt <= 1) {
        return;
    }
    const int64_t floorTargetCutTiles = splitParams.coreNum / splitParams.batchProd;
    int64_t floorCutFactor = std::max(Ops::Base::CeilDiv(splitParams.cutAxisLen, floorTargetCutTiles),
                                      static_cast<int64_t>(1));
    floorCutFactor = Ops::Base::CeilDiv(splitParams.cutAxisLen,
                                        Ops::Base::CeilDiv(splitParams.cutAxisLen, floorCutFactor));
    floorCutFactor = NormalizeCutFactor(splitParams, floorCutFactor);
    int64_t floorTotalTileCnt = 0;
    int64_t floorMainCoreTileCnt = 0;
    CalcTileSplit(splitParams, floorCutFactor, floorTotalTileCnt, floorMainCoreTileCnt);
    if (floorMainCoreTileCnt < splitParams.mainCoreTileCnt &&
        (floorMainCoreTileCnt * floorCutFactor < splitParams.mainCoreTileCnt * splitParams.cutFactor ||
         splitParams.cutAxisLen % floorCutFactor == 0)) {
        splitParams.cutFactor = floorCutFactor;
        splitParams.cutTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, splitParams.cutFactor);
        splitParams.totalTileCnt = floorTotalTileCnt;
        splitParams.mainCoreTileCnt = floorMainCoreTileCnt;
    }
}

/**
 * @brief 初始化统一 SplitParams（切分轴长度、batch、核数、块大小下限与上限）
 */
void TransposeRegGatherScatterStrategy::InitSplitParams(SplitParams& splitParams) const
{
    const int64_t k = params_.splitFactor;
    splitParams.cutAxisLen = static_cast<int64_t>(params_.xShape[params_.cutAxis]);
    for (int64_t i = 0; i < params_.cutAxis; ++i) {
        splitParams.batchProd *= static_cast<int64_t>(params_.xShape[i]);
    }
    splitParams.outerGroupCnt = 1;
    for (int64_t i = params_.cutAxis + 1; i < params_.sAxis; ++i) {
        splitParams.outerGroupCnt *= static_cast<int64_t>(params_.xShape[i]);
    }
    splitParams.coreNum = std::max(coreNum_, static_cast<int64_t>(1));
    int64_t innerEles = 1;
    for (int64_t i = params_.cutAxis + 1; i < MAX_AXIS_NUM; ++i) {
        innerEles *= static_cast<int64_t>(params_.xShape[i]);
    }

    // 块大小下限：max(256 elems, ceil(512B / dsize))，避免 tile 过小被固定开销拖慢
    const int64_t minTileElems = std::max(MIN_TILE_ELEMS, Ops::Base::CeilDiv(MIN_TILE_BYTES, params_.dsize));
    splitParams.minGroups = std::max<int64_t>(Ops::Base::CeilDiv(minTileElems, std::max<int64_t>(innerEles, 1)), 1);
    if (params_.isCutAxisS) {
        // 主块/尾块均需为 k 整数倍，最小块下限同步向上对齐到 k
        splitParams.minGroups = Ops::Base::CeilAlign(splitParams.minGroups, k);
        splitParams.maxCutFactor = params_.maxCutFactor;
    } else {
        // tile groups = outerGroupCnt * cutFactor：同时受 UB 预算与 u16（CopyIn blockCount /
        // Compute groupCnt 均 cast uint16）约束，故 maxCutFactor 需按 outerGroupCnt 收缩。
        const int64_t groupsMax = params_.usableBytes / params_.groupBytes;
        const int64_t outerGroupCnt = std::max<int64_t>(splitParams.outerGroupCnt, 1);
        const int64_t maxByUb = groupsMax / outerGroupCnt;
        const int64_t maxByU16 = static_cast<int64_t>(std::numeric_limits<uint16_t>::max()) / outerGroupCnt;
        splitParams.maxCutFactor = std::min(maxByUb, std::min(splitParams.cutAxisLen, maxByU16));
    }
}

/**
 * @brief 切 s 轴：按最终 cutFactor 重算 pad/groupBytes 并校正可行 span
 */
bool TransposeRegGatherScatterStrategy::FinalizeCutSSplit(SplitParams& splitParams)
{
    const int64_t k = params_.splitFactor;
    int64_t cutFactor = splitParams.cutFactor;
    int64_t sPad = 0;
    int64_t groupBytes = 0;
    // 若 pad 周期导致当前 span 不可行，向下按 k 调整到可行 span
    while (cutFactor >= k && !CalcCutSSpanLayout(cutFactor, sPad, groupBytes)) {
        cutFactor -= k;
    }
    if (cutFactor < k) {
        OP_LOGD(context_, "[RegGatherScatter] fallback: cut s axis no feasible span after wave split, s=%ld, k=%ld.",
                splitParams.cutAxisLen, k);
        return false;
    }
    splitParams.cutFactor = cutFactor;
    splitParams.cutTileCnt = Ops::Base::CeilDiv(splitParams.cutAxisLen, cutFactor);
    splitParams.totalTileCnt = splitParams.batchProd * splitParams.cutTileCnt;
    splitParams.mainCoreTileCnt = std::max(
        Ops::Base::CeilDiv(splitParams.totalTileCnt, std::min(splitParams.totalTileCnt, splitParams.coreNum)),
        static_cast<int64_t>(1));
    params_.sPad = sPad;
    params_.groupBytes = groupBytes;
    return true;
}

/**
 * @brief 将最终 SplitParams 写回 params_ 并计算每核/实际使用核数
 */
void TransposeRegGatherScatterStrategy::CommitBlockSplit(const SplitParams& splitParams)
{
    params_.cutFactor = splitParams.cutFactor;
    params_.totalTileCnt = splitParams.totalTileCnt;
    params_.mainCoreTileCnt = std::max(
        Ops::Base::CeilDiv(splitParams.totalTileCnt, std::min(splitParams.totalTileCnt, splitParams.coreNum)),
        static_cast<int64_t>(1));
    params_.usedCoreCnt = Ops::Base::CeilDiv(params_.totalTileCnt, params_.mainCoreTileCnt);
}

/**
 * @brief 切分轴主块 → tile 总数 → 多核切分
 *
 * 切 s 轴与不切 s 轴统一走同一套 SplitParams + 四个均衡流程：
 * - cutAxis 统一为 params_.cutAxis；cutAxisLen / batchProd / innerEles 由该轴统一推导
 *   （切 s 轴时 innerEles = x，不切 s 轴时 innerEles = s*x）；
 * - 切 s 轴时 minGroups 向上对齐 k，cutFactor 始终为 k 整数倍，maxCutFactor 取 PlanCutSAxis
 *   算出的最大可行 k 对齐 s 跨度；不切 s 轴时 maxCutFactor 仍为 min(groupsMax, cutAxisLen, u16max)。
 */
bool TransposeRegGatherScatterStrategy::CalcBlockSplit()
{
    SplitParams splitParams;
    InitSplitParams(splitParams);

    SelectInitialCutFactor(splitParams);
    ApplyWaveCorrection(splitParams);
    TryNextWaveSplit(splitParams);
    TryMultiBatchFloorSplit(splitParams);

    if (params_.isCutAxisS && !FinalizeCutSSplit(splitParams)) {
        return false;
    }
    CommitBlockSplit(splitParams);
    return true;
}

/**
 * @brief 回填 TilingData 字段（与 Kernel Init() 读取的字段一一对应）
 */
bool TransposeRegGatherScatterStrategy::SetTilingData()
{
    TransposeRegGatherScatterTilingData* td = context_->GetTilingData<TransposeRegGatherScatterTilingData>();
    if (td == nullptr) {
        const auto* rawTilingData = context_->GetRawTilingData();
        const size_t requiredBytes = sizeof(TransposeRegGatherScatterTilingData);
        const size_t availableBytes = (rawTilingData == nullptr) ? 0U : rawTilingData->GetCapacity();
        const char* nodeName = (context_->GetNodeName() == nullptr) ? "unknown" : context_->GetNodeName();
        OP_LOGE(context_,
                "RegGatherScatter SetTilingData failed: tiling data capacity insufficient, "
                "reason=%s, requiredBytes=%llu, availableBytes=%llu, tilingKey=%lu, stage=SetTilingData, node=%s.",
                (rawTilingData == nullptr) ? "raw tiling data is nullptr" : "capacity < required size",
                static_cast<unsigned long long>(requiredBytes), static_cast<unsigned long long>(availableBytes),
                static_cast<unsigned long>(TK_REGGATHER_SCATTER), nodeName);
        return false;
    }
    td->cutAxis = static_cast<int8_t>(params_.cutAxis);
    td->xInnerAxisStart = static_cast<int8_t>(params_.sAxis);
    td->sInnerFactor = static_cast<uint8_t>(params_.splitFactor);
    td->cutFactor = static_cast<uint32_t>(params_.cutFactor);
    // s 轴整轴或切分时均只下发主块 span 对应的 pad；尾块 pad 由 Kernel 按主块跨度隐式推导
    td->sMainPad = static_cast<uint32_t>(params_.sPad);
    for (int64_t i = 0; i < MAX_AXIS_NUM; ++i) {
        td->perm[i] = static_cast<uint8_t>(params_.perm[i]);
        td->xShape[i] = params_.xShape[i];
    }
    td->mainCoreTileCnt = static_cast<uint64_t>(params_.mainCoreTileCnt);
    td->totalTileCnt = static_cast<uint64_t>(params_.totalTileCnt);
    return true;
}

/**
 * @brief 打印最终 TilingData（供上板定位使用）
 *
 * 直接使用 params_，不再回读 TilingData 指针，避免与 SetTilingData 的字段顺序耦合。
 */
void TransposeRegGatherScatterStrategy::LogTilingData()
{
    OP_LOGI(context_,
            "[RegGatherScatterTiling] innerAxisDim=%ld splitFactor=%ld innerBlockSize=%ld sAxisLen=%ld dsize=%ld "
            "cutAxis=%ld sAxis=%ld cutFactor=%ld sPad=%ld groupBytes=%ld totalTileCnt=%ld mainCoreTileCnt=%ld "
            "usedCoreCnt=%ld ubSize=%ld coreNum=%ld.",
            params_.innerAxisDim, params_.splitFactor, params_.innerBlockSize, params_.sAxisLen, params_.dsize,
            params_.cutAxis, params_.sAxis, params_.cutFactor, params_.sPad, params_.groupBytes, params_.totalTileCnt,
            params_.mainCoreTileCnt, params_.usedCoreCnt, ubSize_, coreNum_);
    OP_LOGI(context_,
            "[RegGatherScatterTilingData] cutAxis=%d xInnerAxisStart=%d sInnerFactor=%u cutFactor=%u "
            "sMainPad=%u mainCoreTileCnt=%llu totalTileCnt=%llu.",
            static_cast<int>(params_.cutAxis), static_cast<int>(params_.sAxis),
            static_cast<unsigned>(params_.splitFactor), static_cast<unsigned>(params_.cutFactor),
            static_cast<unsigned>(params_.sPad), static_cast<unsigned long long>(params_.mainCoreTileCnt),
            static_cast<unsigned long long>(params_.totalTileCnt));
    for (int64_t i = 0; i < MAX_AXIS_NUM; ++i) {
        OP_LOGI(context_, "[RegGatherScatterTilingData] perm[%ld]=%u xShape[%ld]=%llu.", i,
                static_cast<unsigned>(params_.perm[i]), i, static_cast<unsigned long long>(params_.xShape[i]));
    }
}

} // namespace optiling
