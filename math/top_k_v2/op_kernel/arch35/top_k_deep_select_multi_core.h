/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_MULTI_CORE_H
#define TOP_K_DEEP_SELECT_MULTI_CORE_H

#include "top_k_deep_select_filter_by_block.h"
#include "sort_with_index_entry.h"

namespace topkV2 {
using namespace AscendC;

template <typename T, typename T_INDEX_TO, bool IS_LARGEST, bool IS_SORT>
class TopKDeepSelectMultiCore {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                const TopKV2TilingDataSimd* tilingData, TPipe* pipe)
    {
        tiling_ = tilingData;
        pipe_ = pipe;
        axisSize_ = tilingData->lastAxisNum;
        k_ = static_cast<uint32_t>(tilingData->topKRealValue);
        capacityK_ = tilingData->deepSelectCapacityK == 0 ? k_ : tilingData->deepSelectCapacityK;
        InitShard();
        InitWorkspace(x, values, indices, workspace);
        InitBuffer();
    }

    __aicore__ inline void Process()
    {
        SelectMultiCoreTopK();
        if constexpr (IS_SORT) {
            SortSelectedRow();
        }
    }

private:
    static constexpr uint32_t TWO_RUNS = 2;
    static constexpr uint32_t BYTE_BITS = 8;
    static constexpr uint32_t MIN_HI_SLOT = 2;
    static constexpr uint32_t MAX_HI_SLOT = 3;
    using Position = std::conditional_t<sizeof(T) == sizeof(uint8_t), uint16_t, uint32_t>;
    static constexpr SyncAllConfig MTE3_ALL_SYNC_CONFIG = {PIPE_MTE3, PIPE_ALL};
    static constexpr SyncAllConfig MTE3_MTE2_SYNC_CONFIG = {PIPE_MTE3, PIPE_MTE2};
    // 收集阶段由各核发布到 laneState_ 的记录，其他阶段可复用同一片空间。
    static constexpr uint32_t LANE_BETTER = 0; // 本分片严格优于阈值的元素数。
    static constexpr uint32_t LANE_EQUAL = 1;  // 本分片落入阈值桶的元素数。
    static constexpr uint32_t STATE_WORDS = TOPK_DEEP_SELECT_RADIX_STATE_BYTES / sizeof(uint32_t);
    static constexpr uint32_t BINS = TOPK_DEEP_SELECT_MULTI_CORE_BINS;
    static constexpr uint32_t SLOTS = TOPK_DEEP_SELECT_MULTI_CORE_SLOTS;
    static constexpr uint32_t RAW_BYTES = DeepSelectMultiCoreRawBytes(sizeof(T));
    // 值、索引和块内位置各预留 128 项后，每档按最宽组合能容纳的最大 2 的幂选取收集块长。
    // 8 位输入的输入区占 96 KiB，按 64 位索引和 16 位块内位置取 8192 项。
    // 其余类型的输入区占 188 KiB，按 64 位值、64 位索引和 32 位位置统一取 1024 项。
    static constexpr uint32_t SCATTER_TILE = sizeof(T) == 1 ? 8192 : 1024;
    static constexpr uint32_t RAW_CAPACITY = RAW_BYTES / sizeof(T) - TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
    static constexpr uint32_t HIST_LIMIT = 65536 - TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
    static constexpr uint32_t HIST_TILE = RAW_CAPACITY < HIST_LIMIT ? RAW_CAPACITY : HIST_LIMIT;

    // 每个核组处理一行，组内核号决定分片和候选写入位置。
    struct ClusterGroup {
        uint32_t row_;
        uint32_t lane_;
        uint32_t lanes_;
        // 单行场景直接使用核号，所有启动的核都要参与同步。
        __aicore__ static inline ClusterGroup SingleRow(uint32_t selectionLanes)
        {
            return {0, static_cast<uint32_t>(GetBlockIdx()), selectionLanes};
        }

        __aicore__ static inline ClusterGroup ForRows(uint32_t lanesPerRow)
        {
            const uint32_t block = GetBlockIdx();
            return {block / lanesPerRow, block % lanesPerRow, lanesPerRow};
        }
    };

    struct RadixResult {
        uint64_t threshold;   // 第 K 个比较键，提前结束时为目标桶下界
        uint32_t better;      // 本分片严格优于目标桶的元素数
        uint32_t bucketCount; // 本分片落入目标桶的元素数
        uint32_t equalLimit;  // 全行需要保留的目标桶元素数
    };

    struct ShardQuota {
        uint32_t offset;     // 本核在行内的输出起点
        uint32_t equalCount; // 本核保留的边界元素数
    };

    __aicore__ inline void InitShard()
    {
        const uint64_t rows = tiling_->unsortedDimNum;
        const uint32_t lanes = tiling_->lastDimNeedCore;
        group_ = rows == 1 ? ClusterGroup::SingleRow(lanes) : ClusterGroup::ForRows(lanes);
        const uint32_t shardSize = DeepSelectMultiCoreShardSize(axisSize_, lanes);
        shardBegin_ = min(axisSize_, group_.lane_ * shardSize);
        shardCount_ = min(axisSize_ - shardBegin_, shardSize);
        usedLanes_ = (axisSize_ + shardSize - 1) / shardSize;
        shardInUb_ = shardSize <= RAW_CAPACITY;
        // 比较键与分页筛选一致。多行共享全核同步点，只有单行可以按公共高位缩短筛选轮数。
        useKeyBounds_ = rows == 1 && shardInUb_ && sizeof(T) > 1;
    }

    __aicore__ inline void InitWorkspace(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace)
    {
        const uint64_t rows = tiling_->unsortedDimNum;
        const uint64_t row = group_.row_;
        const uint32_t lanes = group_.lanes_;
        rowInput_ = GetRowAddress<T>(x, axisSize_);
        finalRowValues_ = GetRowAddress<T>(values, k_);
        finalRowIndices_ = GetRowAddress<T_INDEX_TO>(indices, k_);
        const auto layout = GetDeepSelectMultiCoreLayout(rows, k_, capacityK_, lanes, sizeof(T), sizeof(T_INDEX_TO),
                                                         IS_SORT, DeepSelectMultiCoreStrategy::RADIX);
        // 前部依次存放所有核的分片记录、各行每个字节的直方图。
        auto* records = reinterpret_cast<__gm__ uint32_t*>(workspace);
        laneState_ = records + row * lanes * SLOTS;
        rowHistogram_ = records + rows * lanes * SLOTS + row * sizeof(T) * BINS;
        if constexpr (IS_SORT) {
            selectedRowValues_ = GetRowAddress<T>(workspace + layout.valuesOffset, capacityK_);
            selectedRowIndices_ = GetRowAddress<T_INDEX_TO>(workspace + layout.indicesOffset, capacityK_);
            sortWorkspace_ = workspace + layout.workspaceBytes;
        } else {
            selectedRowValues_ = finalRowValues_;
            selectedRowIndices_ = finalRowIndices_;
        }
    }

    template <typename U>
    __aicore__ inline __gm__ U* GetRowAddress(__gm__ void* base, uint64_t stride) const
    {
        return reinterpret_cast<__gm__ U*>(base) + static_cast<uint64_t>(group_.row_) * stride;
    }
    __aicore__ inline void InitBuffer()
    {
        // 输入、收集的值和索引、压缩位置、两份累计直方图及核间状态依次排列。
        pipe_->InitBuffer(workTBuf_, TOPK_DEEP_SELECT_MULTI_CORE_UB_BYTES);
        auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(workTBuf_.Get<uint8_t>().GetPhyAddr());
        constexpr uint32_t stride = SCATTER_TILE + TOPK_DEEP_SELECT_MULTI_CORE_ALIGN;
        static_assert(RAW_BYTES + stride * (sizeof(T) + sizeof(T_INDEX_TO) + sizeof(Position)) +
                          (TWO_RUNS * BINS + STATE_WORDS + TOPK_DEEP_SELECT_MULTI_CORE_MAX_CORES * SLOTS) *
                              sizeof(uint32_t) <=
                      TOPK_DEEP_SELECT_MULTI_CORE_UB_BYTES);
        inputLocal_ = reinterpret_cast<__ubuf__ T*>(ub);
        valuesLocal_ = reinterpret_cast<__ubuf__ T*>(ub + RAW_BYTES);
        indicesLocal_ = reinterpret_cast<__ubuf__ T_INDEX_TO*>(valuesLocal_ + stride);
        positionsLocal_ = reinterpret_cast<__ubuf__ Position*>(indicesLocal_ + stride);
        localCdf_ = reinterpret_cast<__ubuf__ uint32_t*>(positionsLocal_ + stride);
        rowCdf_ = localCdf_ + BINS;
        stateLocal_ = rowCdf_ + BINS;
        laneDataLocal_ = stateLocal_ + STATE_WORDS;
    }

    __aicore__ inline void SelectMultiCoreTopK()
    {
        // 分片可驻留时只搬入一次，后续各轮直方图和候选收集复用输入。
        if (shardCount_ != 0 && shardInUb_) {
            typed_detail::CopyInTile(inputLocal_, rowInput_ + shardBegin_, shardCount_);
        }
        InitRadixWorkspace();
        // 等待各核清零直方图并写回键范围，再读取键范围和原子累加直方图。
        SyncAll<true, MTE3_ALL_SYNC_CONFIG>();

        const RadixResult result = FindRadixThreshold();
        if (shardCount_ != 0) {
            PublishShardCounts(result);
        }
        // 等待各核通过 MTE3 写完分片计数，再由 MTE2 读回计算配额。空分片也参与同步。
        SyncAll<true, MTE3_MTE2_SYNC_CONFIG>();
        if (shardCount_ != 0) {
            CollectSelected(result, ComputeShardQuota(result.equalLimit));
        }
    }

    __aicore__ inline void InitRadixWorkspace()
    {
        for (uint32_t byte = group_.lane_; group_.lane_ < group_.lanes_ && byte < sizeof(T); byte += group_.lanes_) {
            typed_detail::ClearBuffer(localCdf_, BINS);
            CopyOutMetadata(rowHistogram_ + byte * BINS, localCdf_, BINS);
        }
        // 归约结果在 UB 按块对齐，写入 GM 前压紧为一条分片记录。
        if (shardCount_ && useKeyBounds_) {
            typed_detail::DeepSelectKeyBounds<T, IS_LARGEST>(inputLocal_, shardCount_, stateLocal_);
            typed_detail::SyncVectorToScalar(pipe_);
            stateLocal_[1] = stateLocal_[RADIX_STATE_STRIDE];
            if constexpr (sizeof(T) == sizeof(uint64_t)) {
                stateLocal_[MIN_HI_SLOT] = stateLocal_[MIN_HI_SLOT * RADIX_STATE_STRIDE];
                stateLocal_[MAX_HI_SLOT] = stateLocal_[MAX_HI_SLOT * RADIX_STATE_STRIDE];
            }
            WriteLaneState();
        }
    }

    __aicore__ inline void CopyOutMetadata(__gm__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t words)
    {
        event_t eventId = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventId);
        WaitFlag<HardEvent::V_MTE3>(eventId);
        typed_detail::DataCopyToGm(dst, src, words);
        event_t eventIdV = static_cast<event_t>(pipe_->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdV);
        WaitFlag<HardEvent::MTE3_V>(eventIdV);
    }

    __aicore__ inline void WriteLaneState()
    {
        event_t eventIdSToMte3 = static_cast<event_t>(pipe_->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventIdSToMte3);
        WaitFlag<HardEvent::S_MTE3>(eventIdSToMte3);
        CopyOutMetadata(laneState_ + group_.lane_ * SLOTS, stateLocal_, SLOTS);
    }

    __aicore__ inline RadixResult FindRadixThreshold()
    {
        uint64_t prefix = 0, mask = 0;
        int byte = sizeof(T) - 1;
        if (useKeyBounds_) {
            byte = ReadCommonPrefix(prefix, mask);
        }
        // 比较键越大越优，升序累计直方图中第 K 优对应第 N - K + 1 项。
        uint32_t rank = axisSize_ - k_ + 1;
        uint32_t bucketCount = shardCount_;
        uint32_t better = 0;
        uint32_t equalLimit = 0;
        for (; byte >= 0; --byte) {
            if (bucketCount) {
                AccumulateShardHistogram(byte, prefix, mask);
            }
            // MTE3 原子累加完成后，MTE2 才能读取全行直方图。无候选的核也参与同步。
            SyncAll<true, MTE3_MTE2_SYNC_CONFIG>();
            typed_detail::CopyInTile(rowCdf_, rowHistogram_ + byte * BINS, BINS);
            const auto info = RefineRadixBucket(rowCdf_, stateLocal_ + RADIX_BUCKET_OFFSET, byte, rank, prefix, mask,
                                                pipe_);
            // rank 已转换为桶内从 1 开始的升序排名。从该位置到桶尾均入选，提前结束时同样成立。
            equalLimit = info.through - info.before - rank + 1;
            if (bucketCount) {
                // 目标桶由全行计数确定，分片内的严格优项和同值项仍按本核计数计算。
                const uint32_t bucket = info.bucket;
                const uint32_t end = localCdf_[bucket];
                better += bucketCount - end;
                bucketCount = end - (bucket ? localCdf_[bucket - 1] : 0);
            }
            if constexpr (!IS_SORT && sizeof(T) > 1) {
                // 剩余排名为 1 时整个边界前缀均入选，使用其下界即可收集，各核可同时结束细分。
                if (rank == 1 && tiling_->unsortedDimNum == 1) {
                    break;
                }
            }
        }
        return {prefix, better, bucketCount, equalLimit};
    }

    __aicore__ inline int ReadCommonPrefix(uint64_t& prefix, uint64_t& mask)
    {
        typed_detail::CopyInTile(laneDataLocal_, laneState_, usedLanes_ * SLOTS);
        typed_detail::SyncVectorToScalar(pipe_);
        uint32_t minLo = UINT32_MAX, maxLo = 0, minHi = UINT32_MAX, maxHi = 0;
        for (uint32_t i = 0; i < usedLanes_; ++i) {
            minLo = min(minLo, laneDataLocal_[i * SLOTS]);
            maxLo = max(maxLo, laneDataLocal_[i * SLOTS + 1]);
            if constexpr (sizeof(T) == sizeof(uint64_t)) {
                minHi = min(minHi, laneDataLocal_[i * SLOTS + MIN_HI_SLOT]);
                maxHi = max(maxHi, laneDataLocal_[i * SLOTS + MAX_HI_SLOT]);
            }
        }
        const uint64_t differences = (uint64_t(sizeof(T) == sizeof(uint64_t) ? minHi ^ maxHi : 0U)
                                      << (sizeof(uint32_t) * BYTE_BITS)) |
                                     (minLo ^ maxLo);
        // 至少保留最低字节的一轮统计，确保各核读完键范围再复用分片记录。
        int byte = sizeof(T) - 1;
        while (byte > 0 && (differences >> (byte * BYTE_BITS)) == 0) {
            --byte;
        }
        mask = UINT64_MAX << (byte * BYTE_BITS);
        mask <<= BYTE_BITS;
        prefix = ((uint64_t(sizeof(T) == sizeof(uint64_t) ? minHi : 0U) << (sizeof(uint32_t) * BYTE_BITS)) | minLo) &
                 mask;
        return byte;
    }

    __aicore__ inline void AccumulateShardHistogram(uint32_t byte, uint64_t prefix, uint64_t mask)
    {
        typed_detail::ClearBuffer(localCdf_, BINS);
        // 单次向量直方图使用 16 位计数，跨块累计使用 32 位计数。
        for (uint32_t at = 0; at < shardCount_; at += HIST_TILE) {
            const uint32_t length = min(shardCount_ - at, HIST_TILE);
            auto* raw = LoadShardTile(at, length);
            BuildRadixHistogram<T, IS_LARGEST>(raw, length, localCdf_, prefix, mask, byte);
        }
        // 各核向同一行的对应字节累加，后续元数据写回恢复普通写模式。
        SetAtomicAdd<int32_t>();
        CopyOutMetadata(rowHistogram_ + byte * BINS, localCdf_, BINS);
        SetAtomicNone();
    }

    __aicore__ inline __ubuf__ T* LoadShardTile(uint32_t offset, uint32_t count)
    {
        if (shardInUb_) {
            return inputLocal_ + offset;
        }
        typed_detail::CopyInTile(inputLocal_, rowInput_ + shardBegin_ + offset, count);
        return inputLocal_;
    }

    __aicore__ inline void PublishShardCounts(const RadixResult& result)
    {
        stateLocal_[LANE_BETTER] = result.better;
        stateLocal_[LANE_EQUAL] = result.bucketCount;
        WriteLaneState();
    }

    __aicore__ inline ShardQuota ComputeShardQuota(uint32_t equalLimit)
    {
        // 配额由全行直方图确定，只需读到本核的记录，按原始下标顺序分配边界元素。
        typed_detail::CopyInTile(laneDataLocal_, laneState_, (group_.lane_ + 1) * SLOTS);
        typed_detail::SyncVectorToScalar(pipe_);
        uint32_t betterBefore = 0;
        uint32_t equalBefore = 0;
        for (uint32_t lane = 0; lane < group_.lane_; ++lane) {
            const auto* counts = laneDataLocal_ + lane * SLOTS;
            betterBefore += counts[LANE_BETTER];
            equalBefore += counts[LANE_EQUAL];
        }
        const uint32_t keptBefore = min(equalBefore, equalLimit);
        const uint32_t localEqual = laneDataLocal_[group_.lane_ * SLOTS + LANE_EQUAL];
        return {betterBefore + keptBefore, min(localEqual, equalLimit - keptBefore)};
    }

    __aicore__ inline void CollectSelected(const RadixResult& result, ShardQuota quota)
    {
        const deep_select_sort::LocalRun<T, T_INDEX_TO> local{valuesLocal_, indicesLocal_};
        uint32_t remaining = result.better + quota.equalCount;
        uint32_t out = quota.offset;
        for (uint32_t at = 0; at < shardCount_ && remaining; at += SCATTER_TILE) {
            const uint32_t length = min(shardCount_ - at, SCATTER_TILE);
            auto* raw = LoadShardTile(at, length);
            const uint32_t selected = SelectRadixPositions<T, IS_LARGEST>(
                raw, length, result.threshold, quota.equalCount, positionsLocal_, stateLocal_, pipe_);
            if (selected) {
                deep_select_sort::GatherAndCopyOutCandidates(raw, positionsLocal_, local,
                                                             {selectedRowValues_ + out, selectedRowIndices_ + out},
                                                             selected, shardBegin_ + at);
                out += selected;
                remaining -= selected;
            }
        }
    }

    __aicore__ inline void SortSelectedRow()
    {
        pipe_->Reset();
        if (tiling_->lastDimNeedCoreForSort == 0) {
            // 所有核写完候选后，每行首核才能读回整行数据进行单段排序。
            SyncAll<true, MTE3_MTE2_SYNC_CONFIG>();
            if (group_.lane_ == 0) {
                constexpr uint32_t slots = DeepSelectSingleRunCapacity(sizeof(T), sizeof(T_INDEX_TO), IsRadixFloat<T>);
                pipe_->InitBuffer(workTBuf_, TOPK_DEEP_SELECT_UB_BYTES);
                auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(workTBuf_.Get<uint8_t>().GetPhyAddr());
                deep_select_sort::SortAndWriteRunToGm<T, T_INDEX_TO, IS_LARGEST, slots>(
                    {selectedRowValues_, selectedRowIndices_}, {finalRowValues_, finalRowIndices_}, ub, 0, k_);
            }
            return;
        }

        // 公共排序清零独立工作区后会先执行 SyncAll，再读取候选，无需在此重复同步。
        // 排序按 K 重新切分整批数据，不能沿用筛选阶段的行偏移。
        const uint64_t selectedOffset = uint64_t(group_.row_) * capacityK_;
        const uint64_t finalOffset = uint64_t(group_.row_) * k_;
        using Unsigned = typename SortWithIndexForTopKTraits<T>::UnsignedType;
        SortWithIndexMultiBlock<T, Unsigned, IS_LARGEST, uint32_t, T_INDEX_TO> sort;
        sort.Init(reinterpret_cast<GM_ADDR>(selectedRowValues_ - selectedOffset),
                  reinterpret_cast<GM_ADDR>(selectedRowIndices_ - selectedOffset),
                  reinterpret_cast<GM_ADDR>(finalRowValues_ - finalOffset),
                  reinterpret_cast<GM_ADDR>(finalRowIndices_ - finalOffset), sortWorkspace_, tiling_, pipe_);
        sort.Process();
    }

    // 核组和分片信息
    const TopKV2TilingDataSimd* tiling_ = nullptr;
    TPipe* pipe_ = nullptr;
    TBuf<TPosition::VECCALC> workTBuf_;
    ClusterGroup group_{};
    uint32_t axisSize_ = 0;
    uint32_t k_ = 0;
    uint32_t capacityK_ = 0;
    uint32_t shardBegin_ = 0;
    uint32_t shardCount_ = 0;
    uint32_t usedLanes_ = 0;
    bool shardInUb_ = false;
    bool useKeyBounds_ = false;

    // 当前行的 GM 输入、输出及排序工作区
    __gm__ T* rowInput_ = nullptr;
    __gm__ T* finalRowValues_ = nullptr;
    __gm__ T_INDEX_TO* finalRowIndices_ = nullptr;
    __gm__ T* selectedRowValues_ = nullptr;
    __gm__ T_INDEX_TO* selectedRowIndices_ = nullptr;
    // 公共排序按整个批次分核，传入首行地址和独立的排序工作区。
    GM_ADDR sortWorkspace_ = nullptr;
    __gm__ uint32_t* laneState_ = nullptr;
    __gm__ uint32_t* rowHistogram_ = nullptr;

    // 筛选阶段的 UB 缓冲区，排序阶段复用整块空间。
    __ubuf__ T* inputLocal_ = nullptr;
    __ubuf__ T* valuesLocal_ = nullptr;
    __ubuf__ T_INDEX_TO* indicesLocal_ = nullptr;
    __ubuf__ Position* positionsLocal_ = nullptr;
    __ubuf__ uint32_t* localCdf_ = nullptr;
    __ubuf__ uint32_t* rowCdf_ = nullptr;
    __ubuf__ uint32_t* stateLocal_ = nullptr;
    __ubuf__ uint32_t* laneDataLocal_ = nullptr;
};

// 模式 12 只在入口解读分片策略。启用公共排序时 keyParams1 保存清零核数。
template <typename T, typename Index, bool IS_LARGEST, bool IS_SORT>
__aicore__ inline void RunDeepSelectMultiCore(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                              const TopKV2TilingDataSimd& tiling, TPipe& pipe)
{
    if (tiling.lastDimNeedCoreForSort == 0 &&
        tiling.keyParams1 == static_cast<uint32_t>(DeepSelectMultiCoreStrategy::SHARDED)) {
        // SelectDeepSelectFilterLanes 只要求合并候选能驻留 UB，长轴无序浮点分片可流式处理。
        // 下方驻留路径依赖 SelectDeepSelectCandidateLanes 校验最大输入分片也能驻留 UB。
        // 调整类型、排序或轴长条件时须同步核对 Host 的分片准入条件。
        if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) &&
                      !IS_SORT) {
            if (tiling.lastAxisNum >= TOPK_DEEP_SELECT_LONG_AXIS) {
                return RunDeepSelectFilter<T, Index, IS_LARGEST, IS_SORT, true>(x, values, indices, workspace, tiling,
                                                                                pipe);
            }
        }
        using Local = DeepSelectResidentRow<T, uint32_t, IS_LARGEST, false>;
        return RunDeepSelectShards<T, Index, IS_LARGEST, IS_SORT, Local>(x, values, indices, workspace, tiling, pipe);
    }
    using Radix = TopKDeepSelectMultiCore<T, Index, IS_LARGEST, IS_SORT>;
    RunDeepSelectOp<Radix>(x, values, indices, workspace, tiling, pipe);
}

} // namespace topkV2

#endif // TOP_K_DEEP_SELECT_MULTI_CORE_H
