/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_V2_DEEP_SELECT_POLICY_H
#define TOP_K_V2_DEEP_SELECT_POLICY_H

#include <algorithm>
#include "top_k_v2_tiling_base.h"

namespace optiling::topkV2 {
constexpr uint32_t DEEP_SELECT_BINARY_FACTOR = 2U;
constexpr uint32_t DEEP_SELECT_QUAD_FACTOR = 4U;
constexpr uint32_t DEEP_SELECT_EIGHTH_DIVISOR = 8U;
constexpr uint32_t DEEP_SELECT_WRITEBACK_BUDGET_DIVISOR = 4U;
constexpr uint32_t DEEP_SELECT_MIN_PADDED_SHARD_LANES = 4U;
constexpr uint32_t DEEP_SELECT_SMALL_GROUP_LANES = 4U;
constexpr int64_t DEEP_SELECT_WIDE_INTEGER_MIN_AXIS = 2500;
struct DeepSelectPagePolicy {
    uint32_t tier;
    bool useUpper;
};

// 分块过滤按 K 选择预热页数和候选容量。
inline DeepSelectPagePolicy SelectDeepSelectPagePolicy(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    const auto tier = ::topkV2::DeepSelectFilterTier(info.kValue);
    return {tier.maxK, info.lastAxisNum > tier.upperAxisPivot};
}

inline bool IsDeepSelectDomain(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    // 64 位整数保留 80% 的准入比例，其他类型允许选取至多半行。
    const bool wideInteger = info.dataType == ge::DT_INT64 || info.dataType == ge::DT_UINT64;
    const int64_t minAxis = wideInteger ? DEEP_SELECT_WIDE_INTEGER_MIN_AXIS : ::topkV2::TOPK_DEEP_SELECT_MIN_AXIS;
    if (info.maxCoreNum == 0 || info.unsortedDimNum == 0 || info.lastAxisNum < minAxis ||
        info.lastAxisNum > ::topkV2::TOPK_DEEP_SELECT_AXIS_LIMIT ||
        info.kValue <= topkV2DataInfo::BITONIC_SMALL_TOPK_MAX_K) {
        return false;
    }
    constexpr int64_t WIDE_K_PERCENT = 80;
    constexpr int64_t DEFAULT_K_PERCENT = 50;
    constexpr int64_t FULL_PERCENT = 100;
    const int64_t maxK = info.lastAxisNum * (wideInteger ? WIDE_K_PERCENT : DEFAULT_K_PERCENT) / FULL_PERCENT;
    return info.kValue <= maxK && topkV2DataInfo::tilingDataTypeKeyMap.count(info.dataType);
}

struct DeepSelectRowPlan {
    uint32_t mode;
    bool resident;

    bool IsPaged() const { return mode == ::topkV2::TOPK_DEEP_SELECT_PAGED_RADIX && !resident; }
};

// 单核路径按行独立处理，多核路径由同一组核协作处理一行。
enum class DeepSelectKind { NONE, MULTI_CORE_PER_ROW, SINGLE_CORE_PER_ROW, FP32_MERGE_SORT };

struct DeepSelectRoute {
    DeepSelectKind kind = DeepSelectKind::NONE;
    uint32_t lanes = 0;
    ::topkV2::DeepSelectMultiCoreStrategy strategy = ::topkV2::DeepSelectMultiCoreStrategy::RADIX;
    DeepSelectRowPlan rowPlan{};
    bool needMultiCoreSort = false;
    // 用于路由和 workspace 选择的内部容量。输出 K 仍从实际 tiling 参数中获取。
    uint32_t tilingK = 0;

    static DeepSelectRoute SingleCore(DeepSelectRowPlan plan)
    {
        return {DeepSelectKind::SINGLE_CORE_PER_ROW, 1, ::topkV2::DeepSelectMultiCoreStrategy::RADIX, plan};
    }
};

// 保留实际输出 K，路由选择使用不小于实际 K 的容量档位。
// 这样可以复用 64、128、256 等档位的分片方案，同时保持输出长度不变。
constexpr uint32_t DEEP_SELECT_BASE_CAPACITY_K = 64;

inline uint32_t DeepSelectEffectiveK(uint32_t k)
{
    if (k <= DEEP_SELECT_BASE_CAPACITY_K) {
        return DEEP_SELECT_BASE_CAPACITY_K;
    }
    uint32_t capacity = DEEP_SELECT_BASE_CAPACITY_K;
    while (capacity < k && capacity < (UINT32_MAX / DEEP_SELECT_BINARY_FACTOR)) {
        capacity <<= 1;
    }
    return capacity;
}

inline DeepSelectRowPlan SelectDeepSelectRowPlan(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    const uint32_t valueBytes = GetDataTypeSize(info.dataType);
    // 16 位输入和 FP32 复用高半字直方图，三档 K 均优先过滤。其余类型按重建成本选择档位。
    const bool halfwordHistogram = valueBytes == sizeof(uint16_t) || info.dataType == ge::DT_FLOAT;
    const uint32_t filterLimit = halfwordHistogram              ? ::topkV2::page_tier::LARGE.maxK :
                                 valueBytes == sizeof(uint64_t) ? ::topkV2::page_tier::MEDIUM.maxK :
                                                                  ::topkV2::page_tier::SMALL.maxK;
    if (info.kValue <= filterLimit) {
        return {::topkV2::TOPK_DEEP_SELECT_FILTER_BY_BLOCK, false};
    }
    const bool resident = ::topkV2::DeepSelectRadixFitsResident(
        info.lastAxisNum, info.kValue, valueBytes, GetDataTypeSize(info.indicesDType),
        info.dataType == ge::DT_INT32 || info.dataType == ge::DT_UINT32, info.isSort);
    if (resident || info.kValue > ::topkV2::TOPK_DEEP_SELECT_UB_MAX_K) {
        return {::topkV2::TOPK_DEEP_SELECT_PAGED_RADIX, resident};
    }
    return {::topkV2::TOPK_DEEP_SELECT_FILTER_BY_BLOCK, false};
}

// 优先使用能覆盖所有页的最小二次幂核组，核数不足时使用全部可用核。
inline uint32_t SelectDeepSelectParallelLanes(uint64_t pages, uint32_t availableLanes)
{
    uint32_t lanes = 1;
    while (lanes < pages && lanes < availableLanes) {
        lanes *= DEEP_SELECT_BINARY_FACTOR;
    }
    return std::min(lanes, availableLanes);
}

inline uint32_t SelectPagedNarrowParallelLanes(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                               uint32_t availableLanes)
{
    constexpr uint32_t valueBytes = sizeof(uint16_t);
    const uint32_t axisSize = static_cast<uint32_t>(info.lastAxisNum);
    const uint32_t residentSlots = ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE_RAW_BYTES / valueBytes -
                                   ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
    const uint32_t page = ::topkV2::DeepSelectNarrowPageSize(valueBytes);
    const uint32_t pages = (axisSize + page - 1) / page;
    if (::topkV2::DeepSelectMultiCoreShardSize(axisSize, 1) <= residentSlots && availableLanes < pages) {
        return 0;
    }
    const uint32_t lanes = SelectDeepSelectParallelLanes(pages, availableLanes);
    return ::topkV2::DeepSelectMultiCoreShardSize(axisSize, lanes) <= residentSlots ? lanes : 0;
}

inline bool DeepSelectShardFitsUb(uint32_t axisSize, uint32_t valueBytes, uint32_t lanes)
{
    const uint32_t capacity = ::topkV2::DeepSelectMultiCoreRawBytes(valueBytes) / valueBytes -
                              ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
    return ::topkV2::DeepSelectMultiCoreShardSize(axisSize, lanes) <= capacity;
}

inline uint32_t SelectDeepSelectInputLanes(uint32_t axisSize, uint32_t valueBytes, uint32_t availableLanes)
{
    constexpr uint32_t pageBytes = ::topkV2::DeepSelectNarrowPageSize(sizeof(uint16_t)) * sizeof(uint16_t);
    const uint64_t inputBytes = uint64_t(axisSize) * valueBytes;
    if (inputBytes < DEEP_SELECT_BINARY_FACTOR * pageBytes) {
        return 0;
    }
    const uint64_t pages = (inputBytes + pageBytes - 1) / pageBytes;
    const uint32_t lanes = SelectDeepSelectParallelLanes(pages, availableLanes);
    return DeepSelectShardFitsUb(axisSize, valueBytes, lanes) ? lanes : 0;
}

inline uint32_t SelectDeepSelectCandidateLanes(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                               uint32_t valueBytes, uint32_t inputLanes)
{
    const uint32_t indexBytes = sizeof(uint32_t);
    const uint32_t k = info.kValue;
    const bool nativeInt32Sort = info.dataType == ge::DT_INT32 || info.dataType == ge::DT_UINT32;
    const uint32_t shardK = ::topkV2::DeepSelectShardK(k, valueBytes);
    // 整数合并时值和索引一起搬入 UB。至少两个分片，最终 K 最多占合并候选的一半。
    constexpr uint32_t maxCandidates = ::topkV2::TOPK_DEEP_SELECT_FILTER_STAGE_BYTES / sizeof(uint32_t);
    constexpr uint32_t maxOutput = maxCandidates / DEEP_SELECT_BINARY_FACTOR;
    static_assert(::topkV2::DeepSelectResidentBytes(maxCandidates, maxOutput, sizeof(uint32_t), sizeof(uint64_t)) +
                      (maxCandidates + maxOutput) * sizeof(uint32_t) +
                      ::topkV2::DeepSelectResidentSortTemp(maxOutput) <=
                  ::topkV2::TOPK_DEEP_SELECT_UB_BYTES);
    // 按实际写回的候选数限制索引映射空间和二次扫描量。
    const uint32_t mapLanes = maxCandidates / shardK;
    const uint32_t trafficLanes = uint64_t(info.lastAxisNum) * valueBytes /
                                  (DEEP_SELECT_WRITEBACK_BUDGET_DIVISOR * shardK * (valueBytes + indexBytes));
    const uint32_t limit = std::min({inputLanes, mapLanes, trafficLanes});
    // K 满足 32 字节写回对齐要求时，其他支持的类型也可分片筛选。
    // K 未对齐时，仅允许 INT32/UINT32 每片额外选取候选元素，并要求至少 4 核以摊销同步和合并开销。
    if (shardK != k && (!nativeInt32Sort || limit < DEEP_SELECT_MIN_PADDED_SHARD_LANES)) {
        return 1;
    }
    uint32_t lanes = 1;
    while (lanes * DEEP_SELECT_BINARY_FACTOR <= limit) {
        lanes *= DEEP_SELECT_BINARY_FACTOR;
    }
    const uint32_t shard = ::topkV2::DeepSelectCandidateShardSize(info.lastAxisNum, lanes);
    const uint32_t maxShard = info.lastAxisNum - (lanes - 1) * shard;
    const bool localResident = ::topkV2::DeepSelectFitsResident(maxShard, shardK, valueBytes, indexBytes,
                                                                nativeInt32Sort, false);
    const bool mergeResident = ::topkV2::DeepSelectFitsResident(
        lanes * shardK, k, valueBytes, GetDataTypeSize(info.indicesDType), nativeInt32Sort, info.isSort);
    return shard >= shardK && localResident && mergeResident ? lanes : 1;
}

// 小核组优先流式扫描，避免为未对齐候选或无法驻留的分片反复归约直方图。
inline constexpr uint32_t DEEP_SELECT_STREAMING_LANES = 9;

// 长轴每行可用核数有限时，单核流式过滤可省去逐字节直方图归约和候选回读。
inline bool PreferDeepSelectLongRowFilter(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info, uint32_t lanes)
{
    const uint32_t valueBytes = GetDataTypeSize(info.dataType);
    // 字节输入只需一轮直方图；超过候选容量的 K 仍需基数筛选。
    if (valueBytes == 1 || info.kValue > ::topkV2::TOPK_DEEP_SELECT_UB_MAX_K) {
        return false;
    }
    // 依据长轴随机输入的核组对照测试设定上限，不依赖设备总核数和具体行数。
    constexpr uint32_t smallGroup = DEEP_SELECT_SMALL_GROUP_LANES;
    const bool resident = DeepSelectShardFitsUb(info.lastAxisNum, valueBytes, lanes);
    if (info.kValue > ::topkV2::page_tier::MEDIUM.maxK) {
        // 大档候选重建更贵，优先保留多核并行，尤其是分片可以驻留时。
        constexpr uint32_t minShardToKRatio = 32;
        return lanes <= DEEP_SELECT_BINARY_FACTOR ||
               (lanes <= smallGroup && !resident && info.lastAxisNum / lanes >= minShardToKRatio * info.kValue);
    }
    // 分片不能驻留时，宽键的多轮扫描和 BF16 的快速过滤使单核路径在更大核组仍有收益。
    const bool preferStreaming = !resident && (valueBytes >= sizeof(uint32_t) || info.dataType == ge::DT_BF16);
    return lanes <= (preferStreaming ? DEEP_SELECT_STREAMING_LANES : smallGroup);
}

// 长轴分片由各核流式过滤，首核合并候选。返回 0 表示沿用单核过滤与共享阈值的分派。
inline uint32_t SelectDeepSelectFilterLanes(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                            uint32_t availableLanes)
{
    if (info.isSort ||
        (info.dataType != ge::DT_FLOAT && info.dataType != ge::DT_FLOAT16 && info.dataType != ge::DT_BF16) ||
        info.kValue > ::topkV2::page_tier::LARGE.maxK) {
        return 0;
    }
    const uint32_t k = info.kValue;
    const uint32_t valueBytes = GetDataTypeSize(info.dataType);
    const bool fastBf16 = info.dataType == ge::DT_BF16 && info.indicesDType == ge::DT_INT32 && info.isLargest;
    // BF16 加 INT64 的多核候选合并路径存在向量访问风险，先保留单核 DeepSelect 过滤路径。
    if (info.dataType == ge::DT_BF16 && info.indicesDType == ge::DT_INT64) {
        return 1;
    }
    if (::topkV2::DeepSelectShardK(k, valueBytes) != k) {
        return fastBf16 && availableLanes <= DEEP_SELECT_STREAMING_LANES ? 1 : 0;
    }
    constexpr uint32_t splitAxis = DEEP_SELECT_BINARY_FACTOR * ::topkV2::TOPK_DEEP_SELECT_LONG_AXIS;
    constexpr uint32_t smallGroup = DEEP_SELECT_SMALL_GROUP_LANES;
    constexpr uint32_t largeGroup = DEEP_SELECT_BINARY_FACTOR * DEEP_SELECT_QUAD_FACTOR;
    const bool largeK = k > ::topkV2::page_tier::MEDIUM.maxK;
    const uint32_t axisSize = info.lastAxisNum;
    uint32_t group = axisSize <= splitAxis ? smallGroup : largeGroup;
    if (fastBf16) {
        // BF16 无序取最大、窄索引的单核开销低，候选占比高时直接整行过滤。
        constexpr uint32_t minAxisToLargeK = 64;
        // BF16 大 K 场景下，根据核组大小、可用核数和候选规模将核组最多减半一次。
        // 该阈值仅用于调整并行度，最终候选集能否驻留 UB 由下方的 mergeFits 校验。
        constexpr uint32_t mergeCandidateThreshold = 6144;
        if ((largeK && axisSize < minAxisToLargeK * k) ||
            (availableLanes < smallGroup && axisSize < splitAxis && k > ::topkV2::page_tier::SMALL.maxK)) {
            return 1;
        }
        if (largeK && (group == largeGroup || availableLanes < largeGroup || group * k > mergeCandidateThreshold)) {
            group /= DEEP_SELECT_BINARY_FACTOR;
        }
    } else {
        // 大档 K 重建候选较贵。若 Radix 各分片已能驻留，保留原分派。
        if (largeK && DeepSelectShardFitsUb(axisSize, valueBytes, availableLanes)) {
            return 0;
        }
        if (k > ::topkV2::page_tier::LARGE.maxK / DEEP_SELECT_BINARY_FACTOR) {
            group = smallGroup;
        }
        // 中小档 K 的合并成本较低，每核仍需扫描两倍 UB 时，将并行度上限加倍。
        constexpr uint32_t minScanBytes = DEEP_SELECT_BINARY_FACTOR * ::topkV2::TOPK_DEEP_SELECT_UB_BYTES;
        const uint64_t inputBytes = uint64_t(axisSize) * valueBytes;
        if (!largeK && inputBytes >= uint64_t(group) * minScanBytes) {
            group *= DEEP_SELECT_BINARY_FACTOR;
        }
        // 输入至少是候选位置字节数的 32 倍。小核组仍按 4 核估算，摊销同步开销。
        constexpr uint32_t minScanRatio = 32;
        const uint32_t budgetLanes = std::max(smallGroup, std::min(group, availableLanes));
        const uint64_t positionBytes = uint64_t(budgetLanes) * k * sizeof(uint32_t);
        // BF16 宽索引的小档和中档可用四核流式分片，合并后再扩展输出索引。
        const bool bf16Wide = info.dataType == ge::DT_BF16 && info.indicesDType == ge::DT_INT64 && info.isLargest &&
                              !largeK && group == smallGroup;
        const uint64_t scanBytes = bf16Wide ? minScanBytes / DEEP_SELECT_BINARY_FACTOR : minScanBytes;
        const uint32_t scanRatio = bf16Wide ? minScanRatio / DEEP_SELECT_BINARY_FACTOR : minScanRatio;
        if (inputBytes < scanBytes || inputBytes < scanRatio * positionBytes) {
            return 0;
        }
    }
    const uint32_t lanes = std::min(availableLanes, group);
    const uint32_t shard = ::topkV2::DeepSelectCandidateShardSize(axisSize, lanes);
    const bool mergeFits = ::topkV2::DeepSelectFitsResident(lanes * k, k, valueBytes,
                                                            GetDataTypeSize(info.indicesDType), false, false);
    if (shard < k || !mergeFits) {
        return fastBf16 ? 1 : 0;
    }
    return lanes;
}

inline DeepSelectRoute SelectDeepSelectLongRowRoute(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                                    uint32_t availableLanes)
{
    const uint32_t lanes = SelectDeepSelectFilterLanes(info, availableLanes);
    if (lanes > 1) {
        return {DeepSelectKind::MULTI_CORE_PER_ROW, lanes, ::topkV2::DeepSelectMultiCoreStrategy::SHARDED};
    }
    if (lanes == 1 || PreferDeepSelectLongRowFilter(info, availableLanes)) {
        return DeepSelectRoute::SingleCore(SelectDeepSelectRowPlan(info));
    }
    // 少行小 K 的长轴浮点输入优先驻留分片，减少逐字节跨核归约。
    const bool smallFloat = info.dataType == ge::DT_FLOAT || info.dataType == ge::DT_FLOAT16 ||
                            info.dataType == ge::DT_BF16;
    constexpr uint32_t SMALL_FLOAT_MAX_K = 256;
    constexpr uint32_t MIN_FLOAT_SHARDS = DEEP_SELECT_BINARY_FACTOR * DEEP_SELECT_QUAD_FACTOR;
    constexpr uint32_t FLOAT_SHARD_ELEMENTS = 16U * 1024U;
    if (smallFloat && info.kValue <= SMALL_FLOAT_MAX_K &&
        info.lastAxisNum <= DEEP_SELECT_BINARY_FACTOR * ::topkV2::TOPK_DEEP_SELECT_LONG_AXIS &&
        availableLanes >= MIN_FLOAT_SHARDS) {
        const uint32_t inputLanes = SelectDeepSelectParallelLanes(
            Ops::Base::CeilDiv(static_cast<uint32_t>(info.lastAxisNum), FLOAT_SHARD_ELEMENTS), availableLanes);
        const uint32_t shards = SelectDeepSelectCandidateLanes(info, GetDataTypeSize(info.dataType), inputLanes);
        if (shards > 1) {
            return {DeepSelectKind::MULTI_CORE_PER_ROW, shards, ::topkV2::DeepSelectMultiCoreStrategy::SHARDED};
        }
    }
    // 32 位整数的分片和合并候选均能驻留 UB 时，复用短轴分片选择，省去逐字节跨核归约。
    if (info.dataType == ge::DT_INT32 || info.dataType == ge::DT_UINT32) {
        const uint32_t shards = SelectDeepSelectCandidateLanes(info, sizeof(uint32_t), availableLanes);
        if (shards > 1) {
            return {DeepSelectKind::MULTI_CORE_PER_ROW, shards, ::topkV2::DeepSelectMultiCoreStrategy::SHARDED};
        }
    }
    // 无序长轴按每核扫描量限制并行度，避免小分片的直方图争用和同步开销超过并行收益。
    // 约 4K 项/核为实测折中点。有序输出还需多核排序，保留原有核数。
    if (!info.isSort) {
        constexpr uint32_t minShardElements = 4096;
        const uint32_t workLanes = (info.lastAxisNum + minShardElements - 1) / minShardElements;
        availableLanes = std::min(availableLanes, workLanes);
    }
    return {DeepSelectKind::MULTI_CORE_PER_ROW, availableLanes};
}

inline DeepSelectRoute SelectDeepSelectShortRowRoute(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                                     uint32_t availableLanes, DeepSelectRowPlan plan)
{
    const auto single = DeepSelectRoute::SingleCore(plan);
    const uint32_t valueBytes = GetDataTypeSize(info.dataType);
    if (plan.IsPaged() && valueBytes == sizeof(uint16_t)) {
        const uint32_t lanes = SelectPagedNarrowParallelLanes(info, availableLanes);
        return lanes == 0 ? single : DeepSelectRoute{DeepSelectKind::MULTI_CORE_PER_ROW, lanes};
    }
    // 单行输入不足两页，或最大分片无法驻留 UB 时，由单核处理整行。
    const uint32_t inputLanes = SelectDeepSelectInputLanes(info.lastAxisNum, valueBytes, availableLanes);
    if (inputLanes < DEEP_SELECT_BINARY_FACTOR) {
        return single;
    }
    const bool filtered = plan.mode == ::topkV2::TOPK_DEEP_SELECT_FILTER_BY_BLOCK;
    // 无序 FP32 短行能整体驻留且 K 不超过大档容量的一半时，单核过滤可省去跨核阈值归约。
    if (filtered && info.dataType == ge::DT_FLOAT && !info.isSort &&
        info.kValue <= ::topkV2::page_tier::LARGE.maxK / DEEP_SELECT_BINARY_FACTOR &&
        ::topkV2::DeepSelectRadixFitsResident(info.lastAxisNum, info.kValue, valueBytes,
                                              GetDataTypeSize(info.indicesDType), false, false)) {
        return single;
    }
    // 分页行或候选写回量已达到输入大小时，直接跨核确定全行阈值。
    const uint64_t candidateBytes = uint64_t(inputLanes) * info.kValue * (valueBytes + sizeof(uint32_t));
    if (plan.IsPaged() || (filtered && candidateBytes >= uint64_t(info.lastAxisNum) * valueBytes)) {
        return {DeepSelectKind::MULTI_CORE_PER_ROW, inputLanes};
    }
    // 短轴 BF16、FP32 优先单核过滤。整行驻留时仅对并行度足够的输入尝试分片。
    if ((filtered && (info.dataType == ge::DT_BF16 || info.dataType == ge::DT_FLOAT)) ||
        (plan.resident && inputLanes < DEEP_SELECT_SMALL_GROUP_LANES)) {
        return single;
    }
    // 候选集容量、搬运量和合并所需的 UB 空间进一步限制分片核数。
    const uint32_t candidateLanes = SelectDeepSelectCandidateLanes(info, valueBytes, inputLanes);
    if (candidateLanes < DEEP_SELECT_BINARY_FACTOR) {
        return single;
    }
    return {DeepSelectKind::MULTI_CORE_PER_ROW, candidateLanes, ::topkV2::DeepSelectMultiCoreStrategy::SHARDED};
}

inline DeepSelectRoute SelectDeepSelectRoute(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    // 平台已扣除公共 SIMT 预留量，多核预算等于单核总预算减去该预留量。
    if (!IsDeepSelectDomain(info) || info.ubSizePlatForm < ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE_UB_BYTES) {
        return {};
    }
    const uint32_t coresPerRow = info.maxCoreNum / info.unsortedDimNum;
    const uint32_t availableLanes = std::min(coresPerRow, ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE_MAX_CORES);
    if (availableLanes < DEEP_SELECT_BINARY_FACTOR) {
        return DeepSelectRoute::SingleCore(SelectDeepSelectRowPlan(info));
    }
    if (info.lastAxisNum >= ::topkV2::TOPK_DEEP_SELECT_LONG_AXIS) {
        return SelectDeepSelectLongRowRoute(info, availableLanes);
    }
    return SelectDeepSelectShortRowRoute(info, availableLanes, SelectDeepSelectRowPlan(info));
}

inline bool NeedsDeepSelectMultiCoreSort(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                         const DeepSelectRoute& route)
{
    if (!info.isSort || route.strategy != ::topkV2::DeepSelectMultiCoreStrategy::RADIX) {
        return false;
    }
    const bool floatKeys = topkV2DataInfo::optDataTypeBitMap.count(info.dataType) != 0;
    return info.kValue > ::topkV2::DeepSelectSingleRunCapacity(GetDataTypeSize(info.dataType),
                                                               GetDataTypeSize(info.indicesDType), floatKeys);
}

// 计算每行的初始分段数。各路径在确定最终分段数后校验总核数。
inline uint32_t GetFp32MergeTargetSplits(const topkV2DataInfo::TopkComputeNowTileSizeInfo& computNowTileInfo)
{
    if (computNowTileInfo.dataType != ge::DT_FLOAT || computNowTileInfo.kValue <= 0 ||
        computNowTileInfo.lastAxisNum <= 0) {
        return 0;
    }
    const double ratio = static_cast<double>(computNowTileInfo.kValue) / computNowTileInfo.lastAxisNum;
    if (ratio < topkV2DataInfo::FP32_K_LAST_AXIS_LOWER_RATIO || ratio >= topkV2DataInfo::FP32_K_LAST_AXIS_UPPER_RATIO) {
        return 0;
    }

    uint32_t onceMaxElements = ComputeTopkMergeMoreCoreOnceMaxElements(computNowTileInfo.ubSizePlatForm,
                                                                       computNowTileInfo.indicesDType);
    if (computNowTileInfo.maxCoreNum == 0 || computNowTileInfo.unsortedDimNum == 0 ||
        onceMaxElements < topkV2DataInfo::MERGE_INTRA_CORE_SORT_ALIGN) {
        return 0;
    }
    const uint32_t splitCoreNum = Ops::Base::CeilDiv(
        static_cast<uint64_t>(computNowTileInfo.lastAxisNum),
        static_cast<uint64_t>(topkV2DataInfo::MERGE_MORE_CORE_ONE_CORE_DATA_SIZE));
    return splitCoreNum > 1 ? splitCoreNum : 0;
}

inline uint32_t GetDeepSelectFp32MergeCores(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    const uint32_t splits = GetFp32MergeTargetSplits(info);
    if (splits == 0) {
        return 0;
    }

    constexpr uint32_t fanIn = topkV2DataInfo::MERGE_MORE_CORE_LIST_MAX_NUM;
    constexpr uint32_t twoRoundCores = fanIn * fanIn;
    const uint32_t available = info.maxCoreNum / info.unsortedDimNum;
    // 先检查压缩后的最小核组，避免初始分段数超预算时排除可行的两轮归并。
    if (available < std::min(splits, twoRoundCores)) {
        return 0;
    }
    if (splits <= twoRoundCores) {
        // 核数充足时补齐末组，均衡首轮各组的归并量，不增加归并轮数。
        const uint32_t aligned = Ops::Base::CeilDiv(splits, fanIn) * fanIn;
        return aligned <= available ? aligned : splits;
    }

    // 尝试将三轮归并压缩为两轮。余数全部由尾核处理，按对齐后的最大负载检查排序缓冲区。
    const uint32_t tail = info.lastAxisNum / twoRoundCores + info.lastAxisNum % twoRoundCores;
    constexpr uint32_t align = topkV2DataInfo::MERGE_INTRA_CORE_SORT_ALIGN;
    const uint32_t slots = Ops::Base::CeilDiv(tail, align) * align;
    // 首轮局部排序占用输入双缓冲、索引和值各一份，以及四份排序结构。归并阶段单独复用 UB。
    constexpr uint32_t bytesPerSlot = DEEP_SELECT_BINARY_FACTOR * sizeof(float) + sizeof(uint32_t) + sizeof(float) +
                                      DEEP_SELECT_QUAD_FACTOR * topkV2DataInfo::SORT_STRUCT_SIZE_FP32;
    // 根据临界区实测，将单核额外负载控制在 1/8 以内，避免长行因减少并行度而劣化。
    constexpr uint32_t target = topkV2DataInfo::MERGE_MORE_CORE_ONE_CORE_DATA_SIZE;
    if (slots <= target + target / DEEP_SELECT_EIGHTH_DIVISOR && slots * bytesPerSlot <= info.ubSizePlatForm) {
        return twoRoundCores;
    }
    // 无法压缩时，实测至 32 个分段的三轮归并仍优于筛选后再排序。
    constexpr uint32_t maxThreeRoundSplits = 32;
    return splits <= available && splits <= maxThreeRoundSplits ? splits : 0;
}

inline DeepSelectRoute SelectDeepSelectExecutionPlan(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    // 准入判断必须使用实际输出 K。对齐后的容量只用于内部布局，不能使小 K 请求进入 DeepSelect。
    if (!IsDeepSelectDomain(info)) {
        return {};
    }
    auto routeInfo = info;
    // FP16/BF16 有序路径当前按实际 K 组织候选和输出索引，保持原始 K。
    // FP32 继续使用容量档位，避免改变既有 FP32 DeepSelect 的布局策略。
    if (info.dataType == ge::DT_FLOAT) {
        routeInfo.kValue = static_cast<int64_t>(DeepSelectEffectiveK(static_cast<uint32_t>(info.kValue)));
    }
    auto route = SelectDeepSelectRoute(routeInfo);
    route.tilingK = static_cast<uint32_t>(routeInfo.kValue);
    if (route.kind != DeepSelectKind::MULTI_CORE_PER_ROW || !NeedsDeepSelectMultiCoreSort(info, route)) {
        return route;
    }
    // 筛选后仍需跨核排序时，先评估直接使用 FP32 归并的方案。
    const uint32_t mergeCores = GetDeepSelectFp32MergeCores(info);
    if (mergeCores != 0) {
        return {DeepSelectKind::FP32_MERGE_SORT, mergeCores};
    }
    route.needMultiCoreSort = true;
    return route;
}

} // namespace optiling::topkV2

#endif // TOP_K_V2_DEEP_SELECT_POLICY_H
