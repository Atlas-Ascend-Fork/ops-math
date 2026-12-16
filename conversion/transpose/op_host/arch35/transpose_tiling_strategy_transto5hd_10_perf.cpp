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
 * \file transpose_tiling_strategy_transto5hd_10_perf.cpp
 * \brief TRANSTO5HD_10_PERF(10017) 策略类实现
 *
 * 实现 2D perm=[1,0] 全 tile 转置的 tile 几何计算、TilingData 回填与打印。
 */

#include "transpose_tiling_strategy_transto5hd_10_perf.h"

#include <limits>

namespace optiling {
namespace {
static constexpr uint64_t TRANSDATA_B16_BYTES = 2;             ///< 16bit 类型字节数
static constexpr uint64_t TRANSDATA_B32_BYTES = 4;             ///< 32bit 类型字节数
static constexpr int64_t TRANSDATA_TILE = 16;                  ///< TransDataTo5HD 16x16 块
static constexpr int64_t TRANSDATA_UB_RESERVE = 4096;          ///< UB 预留（字节）
static constexpr int64_t TRANSDATA_MAX_M_16BIT = 256;          ///< 16bit 单块行数上限
static constexpr int64_t TRANSDATA_MAX_M_32BIT = 128;          ///< 32bit 单块行数上限
static constexpr int64_t TRANSDATA_MAX_REPEAT = 255;           ///< 单次最大 repeat
static constexpr int64_t TRANSDATA_MIN_BYTES = 512 * 1024;     ///< DAV_3510 数据量门槛
static constexpr int64_t TRANSDATA_MIN_BYTES_LEGACY = 4000000; ///< 其它代际数据量门槛
// TilingData 中 m/n 为 int32, 准入时拒绝超范围 shape, 避免下发时静默截断
static constexpr int64_t TRANSDATA_MAX_DIM_ELEMS = std::numeric_limits<int32_t>::max();
static constexpr int64_t TRANSDATA_POW_OF_TWO_BASE = 2;  ///< tileM 达上限时 tileN 取 2 的幂次的倍增底数
static constexpr int64_t TRANSDATA_OUT_ELEMS_FACTOR = 2; ///< UB 预算中输出侧按 2 * tileN * (tileM + pad) 计入
static constexpr int64_t TRANSDATA_IN_BUFFER_NUM = 2; ///< UB 预算中输入侧按双缓冲计入 (2 * tileM * (tileN + pad))
static constexpr int64_t TRANSDATA_PERCENT = 100; ///< 百分比基数
static constexpr int64_t TRANSDATA_UB_UTIL_NUM = 4; ///< tileN 取 16 倍数而非 pow2 的判据: 16倍数/pow2 > NUM/DEN (5/4)
static constexpr int64_t TRANSDATA_UB_UTIL_DEN = 5;
static constexpr int64_t TRANSDATA_NARROW_TAIL_DEN = 2;     ///< 窄列判据: 尾列 < tileN / DEN
static constexpr int64_t TRANSDATA_MIN_ROUNDS_PER_CORE = 2; ///< 每核最少轮数(保证可跨 tile 流水)
static constexpr int64_t TRANSDATA_TAIL_WASTE_PERCENT = 5;  ///< 末轮空洞上限(%), 即末轮利用率 >= 95%
static constexpr int64_t TRANSDATA_TILES_MARGIN = 1;        ///< 负载均衡: 目标 tiles 超出 coreNum 的余量
} // namespace

/**
 * @brief 准入检查：本特化模板的全部切分前条件（纯判定、无副作用）
 *
 * 1. 非融合内联（related）场景；
 * 2. 架构为 DAV_3510 / DAV_5102（kernel 仅在这两代实例化）；
 * 3. perm 取值 [1,0]（基类 IsPermValue：同时要求 dim==2。RemoveAxis/MergeAxis 后
 *    identity 已归并为 1 维，因此 dim==2 且 perm=[1,0] 即为真正的二维转置）；
 * 4. dtype 位宽 16bit/32bit（kernel 仅实例化 int16_t/int32_t）；
 * 5. m、n 均 16 对齐且不超过 int32（TransDataTo5HD 按 16x16 块转置，TilingData 为 int32）；
 * 6. 总数据量达到门槛：DAV_3510 为 512KB（实测对 SIMT/gather 交叉点），其它代际 4MB。
 */
bool TransposeTransTo5HD10PerfStrategy::IsSupport() const
{
    if (isRelatedTranspose_) {
        return false;
    }
    if (npuArch_ != Ops::Base::DAV_3510 && npuArch_ != Ops::Base::DAV_5102) {
        return false;
    }
    if (!IsPermValue({1, 0})) {
        return false; // dim==2 且 perm=[1,0]（基类统一 perm 判定）
    }
    const int64_t eleLen = shapeInfo_.eleLenInBytes;
    if (eleLen < static_cast<int64_t>(TRANSDATA_B16_BYTES) || eleLen > static_cast<int64_t>(TRANSDATA_B32_BYTES)) {
        return false;
    }
    const int64_t m = shapeInfo_.reducedInShape[0];
    const int64_t n = shapeInfo_.reducedInShape[1];
    if (m <= 0 || n <= 0 || m > TRANSDATA_MAX_DIM_ELEMS || n > TRANSDATA_MAX_DIM_ELEMS) {
        return false;
    }
    if (m % TRANSDATA_TILE != 0 || n % TRANSDATA_TILE != 0) {
        return false;
    }
    // 用 m*n >= CeilDiv(minBytes, eleLen) 判总量，避免 m*n*eleLen 溢出
    const int64_t minBytes = (npuArch_ == Ops::Base::DAV_3510) ? TRANSDATA_MIN_BYTES : TRANSDATA_MIN_BYTES_LEGACY;
    return m * n >= Ops::Base::CeilDiv(minBytes, eleLen);
}

/**
 * @brief 执行切分（计算 tile 几何）
 */
TilingStatus TransposeTransTo5HD10PerfStrategy::DoExecute() { return CalcTileGeometry(); }

/**
 * @brief 计算 tile 几何（只计算，不写 TilingData、不打印）
 *
 * 准入已在 IsSupport 完成，这里只做 UB 预算相关的几何切分：
 *   - tileM 不超过 m（m<=cap 时保证整行搬出，不把连续输出行切碎），不超过位宽对应的单块上限；
 *   - tileN 按 UB 预算（tileM*(tileN+pad) + 2*tileN*(tileM+pad) 个元素）确定，
 *     避免 m 很小时 tile 退化成 16x128 的 4KB 小块。
 * UB 预算装不下一个 16x16 tile 时返回 FALLBACK。
 */
TilingStatus TransposeTransTo5HD10PerfStrategy::CalcTileGeometry()
{
    m_ = shapeInfo_.reducedInShape[0];
    n_ = shapeInfo_.reducedInShape[1];
    const int64_t eleLen = shapeInfo_.eleLenInBytes;

    int64_t pad = ubBlockSize_ / eleLen;
    int64_t maxTileM = (eleLen == static_cast<int64_t>(TRANSDATA_B16_BYTES)) ? TRANSDATA_MAX_M_16BIT :
                                                                               TRANSDATA_MAX_M_32BIT;
    int64_t tileM = std::min(m_, maxTileM);
    const int64_t inBufNum = TRANSDATA_IN_BUFFER_NUM;
    const int64_t outFactor = TRANSDATA_OUT_ELEMS_FACTOR;
    int64_t ubBudgetElems = (ubSize_ - TRANSDATA_UB_RESERVE) / eleLen;
    int64_t maxTileN = (ubBudgetElems - inBufNum * tileM * pad) / ((inBufNum + outFactor) * tileM + outFactor * pad);
    maxTileN = std::min(maxTileN, TRANSDATA_TILE * TRANSDATA_MAX_REPEAT);
    if (maxTileN < TRANSDATA_TILE) {
        return TilingStatus::FALLBACK; // UB 预算装不下一个 16x16 tile
    }
    // tileM 达到单块行数上限 (m 需要按 cap 行分块) 时, tileN 取 2 的幂次:
    // 此时 tile 已足够大, 2 的幂次行宽对齐收益更高 (实测 m=256/1024 更快);
    // 小 m 场景则取 UB 预算允许的最大 16 倍数, 用更少的 tile 摊薄固定开销。
    // 单缓冲时 tileM==cap 取 2 的幂次实测更优；但双缓冲下 maxTileN 常落在两个 2 的幂次之间，
    // pow2 会浪费近一半 UB。若最大 16 倍数比 pow2 大 25% 以上，则用 16 倍数更充分地利用 UB。
    const int64_t tileN16 = (maxTileN / TRANSDATA_TILE) * TRANSDATA_TILE;
    int64_t tileNPow2 = TRANSDATA_TILE;
    while (tileNPow2 * TRANSDATA_POW_OF_TWO_BASE <= maxTileN) {
        tileNPow2 *= TRANSDATA_POW_OF_TWO_BASE;
    }
    int64_t tileN = (tileN16 * TRANSDATA_UB_UTIL_NUM > tileNPow2 * TRANSDATA_UB_UTIL_DEN) ? tileN16 : tileNPow2;
    // 窄列路由：n 相对 tile 宽度很小（原 n<tileN），或列方向恰好切 2 列且尾列过窄
    // （尾列 < tileN/2）时，改为 tileN=n 的整列铺满 + 行方向切分，
    // 避免产生过窄的低效尾列。是否可行由 UB 预算校验兜底，不可行则回落主路径。
    // tileM 取能满足 "行块数≈k*coreNum" 的最大可行值 (k 从小到大)，兼顾放大 tile 与多核均衡。
    const int64_t blockElems = ubBlockSize_ / eleLen;
    bool wantNarrow = (n_ < tileN);
    if (!wantNarrow && Ops::Base::CeilDiv(n_, tileN) == 2 && (n_ - tileN) * TRANSDATA_NARROW_TAIL_DEN < tileN) {
        wantNarrow = true; // 两列且尾列过窄 → 不如整列铺满
    }
    bool usedNarrow = false;
    if (wantNarrow) {
        const int64_t narrowTileN = n_;
        // 列宽只有一个 32B block 的整数倍时无需 padding 即可让 16 个并发源地址
        // 落在不同 bank; 此时去掉源侧 padding, tile 在 UB 内保持连续, 搬入可退化为
        // 单次连续 DataCopyPad。
        int64_t srcPad = ((narrowTileN / blockElems) % 2 == 1) ? 0 : pad;
        int64_t bestTileM = -1;
        for (int64_t k = 1; k <= coreNum_; ++k) {
            int64_t cand = Ops::Base::CeilDiv(m_, k * coreNum_);
            cand = Ops::Base::CeilAlign(cand, TRANSDATA_TILE);
            cand = std::min(cand, m_);
            int64_t inElems = cand * (narrowTileN + srcPad);
            int64_t outElems = narrowTileN * (cand + pad);
            if (inBufNum * inElems + outFactor * outElems <= ubBudgetElems) {
                bestTileM = cand;
                break;
            }
        }
        if (bestTileM > 0) {
            tileM = bestTileM;
            tileN = narrowTileN;
            usedNarrow = true;
        }
    }
    if (!usedNarrow) {
        // 负载均衡：按 UB 最大化 tileN 会让 tile 数随 UB 增大而减少，可能降到 <= coreNum
        // （单核仅 1 个 tile，无法跨 tile 流水）或末轮尾部空洞过大。UB 选择已均衡时保持不变；
        // 否则收紧 tileN，使 tile 数 > coreNum 且末轮利用率 >= 95%，并取尽量大的 tile。
        const int64_t rowTiles = Ops::Base::CeilDiv(m_, tileM);
        const int64_t colTilesUb = Ops::Base::CeilDiv(n_, tileN);
        const int64_t tilesUb = rowTiles * colTilesUb;
        const int64_t roundsUb = Ops::Base::CeilDiv(tilesUb, coreNum_);
        const bool ubBalanced = (roundsUb >= TRANSDATA_MIN_ROUNDS_PER_CORE) &&
                                ((roundsUb * coreNum_ - tilesUb) * TRANSDATA_PERCENT <=
                                 roundsUb * coreNum_ * TRANSDATA_TAIL_WASTE_PERCENT);
        if (!ubBalanced) {
            const int64_t colTilesMin = coreNum_ / rowTiles + TRANSDATA_TILES_MARGIN; // 保证 tile 数 > coreNum
            const int64_t colTilesMax = std::min(Ops::Base::CeilDiv(n_, TRANSDATA_TILE), colTilesMin + coreNum_);
            int64_t fallbackTileN = tileN;
            int64_t bestWaste = std::numeric_limits<int64_t>::max();
            bool found = false;
            for (int64_t c = colTilesMin; c <= colTilesMax; ++c) {
                int64_t cand = Ops::Base::CeilAlign(Ops::Base::CeilDiv(n_, c), TRANSDATA_TILE);
                if (cand > maxTileN) {
                    continue;
                }
                cand = std::max<int64_t>(cand, TRANSDATA_TILE);
                int64_t cols = Ops::Base::CeilDiv(n_, cand);
                int64_t tiles = rowTiles * cols;
                if (tiles <= coreNum_) {
                    continue;
                }
                int64_t rounds = Ops::Base::CeilDiv(tiles, coreNum_);
                int64_t waste = rounds * coreNum_ - tiles;
                if (waste * TRANSDATA_PERCENT <=
                    rounds * coreNum_ * TRANSDATA_TAIL_WASTE_PERCENT) { // 末轮空洞 <= 5%（利用率 >= 95%）
                    tileN = cand;
                    found = true;
                    break;
                }
                if (waste < bestWaste) {
                    bestWaste = waste;
                    fallbackTileN = cand;
                }
            }
            if (!found) {
                tileN = fallbackTileN;
            }
        }
    }
    tileM_ = tileM;
    tileN_ = tileN;
    return TilingStatus::SUCCESS;
}

/**
 * @brief 写 TransposeTransTo5HD10PerfTilingData（容量不足 → FAILURE）
 */
bool TransposeTransTo5HD10PerfStrategy::SetTilingData()
{
    TransposeTransTo5HD10PerfTilingData* tilingData = context_->GetTilingData<TransposeTransTo5HD10PerfTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE(context_->GetNodeName(), "get tiling data failed, capacity is not enough!");
        return false;
    }
    *tilingData = TransposeTransTo5HD10PerfTilingData{};
    tilingData->m = static_cast<int32_t>(m_);
    tilingData->n = static_cast<int32_t>(n_);
    tilingData->tileM = static_cast<int32_t>(tileM_);
    tilingData->tileN = static_cast<int32_t>(tileN_);
    return true;
}

/**
 * @brief 打印 TilingData
 */
void TransposeTransTo5HD10PerfStrategy::LogTilingData()
{
    OP_LOGI(context_->GetNodeName(),
            "tilingData is m:%ld, n:%ld, coreNum:%ld, tileM:%ld, tileN:%ld, Tiling4Transpose ends.", m_, n_, coreNum_,
            tileM_, tileN_);
}

} // namespace optiling
