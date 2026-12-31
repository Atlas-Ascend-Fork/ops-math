/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_PAGED_RADIX_H
#define TOP_K_DEEP_SELECT_PAGED_RADIX_H

#include "top_k_deep_select_resident.h"

namespace topkV2 {

template <typename T, bool Largest>
__simd_vf__ inline void BuildMergeKeys(__ubuf__ T* values, __ubuf__ uint32_t* keys, uint32_t count);
template <bool Wide, bool Right>
__simd_vf__ inline void RankMergeBlock(__ubuf__ uint32_t* keys, __ubuf__ uint32_t* ranks, __ubuf__ uint32_t* perm,
                                       uint32_t count, uint32_t other);
template <typename T, typename Index, bool Largest>
__aicore__ inline void MergeKeyTile(__ubuf__ uint8_t* ub, uint32_t& left, uint32_t& right, bool complete);

// 模式 13 共用按行调度。整行能驻留时直接在 UB 内选择，否则按页统计和收集。
template <typename T, typename T_INDEX_TO, bool IS_LARGEST, bool IS_SORT>
class TopKDeepSelectPagedRadix : public DeepSelectRows<T, T_INDEX_TO> {
    using DeepSelectRows<T, T_INDEX_TO>::args;
    using DeepSelectRows<T, T_INDEX_TO>::pipe_;
    using DeepSelectRows<T, T_INDEX_TO>::tiling;
    using DeepSelectRows<T, T_INDEX_TO>::workspace;

public:
    // 按行调度，依据输出顺序和候选规模选择写入位置。
    __aicore__ inline void Process()
    {
        constexpr bool nativeInt32Sort = std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>;
        const bool resident = DeepSelectRadixFitsResident(args.axisSize, args.k, sizeof(T), sizeof(T_INDEX_TO),
                                                          nativeInt32Sort, IS_SORT);
        const uint32_t blockNum = GetBlockNum();
        for (uint64_t rowId = GetBlockIdx(); rowId < tiling->unsortedDimNum; rowId += blockNum) {
            args.rowId = rowId;
            if (resident) {
                DeepSelectResidentRow<T, T_INDEX_TO, IS_LARGEST, IS_SORT> selector;
                selector.ProcessRow(args, pipe_);
            } else {
                ProcessRow();
            }
        }
    }

    __aicore__ inline void ProcessRow()
    {
        InitRow();
        const uint64_t offset = args.rowId * args.k;
        OutputRow output{args.values + offset, args.indices + offset};
        if constexpr (IS_SORT) {
            ProcessSortedRow(output);
        } else {
            ProcessRadixRow(output);
        }
    }

private:
    // 按输入值 T 的宽度区分排序路径。8 位和 16 位输入为窄类型，与输出索引宽度无关。
    static constexpr uint32_t TWO_RUNS = 2;
    static constexpr uint32_t THREE_BUFFERS = 3;
    static constexpr uint32_t LAST_CDF_BIN_OFFSET = 2;
    static constexpr bool isNarrowType = sizeof(T) <= sizeof(uint16_t);
    static constexpr bool floatKeys = IsRadixFloat<T>;
    // MrgSort 的记录使用 32 位行内位置，无序路径直接写目标索引。
    static constexpr bool useMrgSort = DeepSelectPagedUseMrgSort(sizeof(T), floatKeys);
    using Index = std::conditional_t<IS_SORT && useMrgSort, uint32_t, T_INDEX_TO>;
    using Row = deep_select_sort::Row<T, Index>;
    using UbRow = deep_select_sort::LocalRun<T, uint32_t>;
    using OutputRow = deep_select_sort::Row<T, T_INDEX_TO>;
    using Raw = std::conditional_t<sizeof(T) == 1, uint8_t,
                                   std::conditional_t<sizeof(T) == sizeof(uint16_t), uint16_t,
                                                      std::conditional_t<sizeof(T) == sizeof(uint32_t), uint32_t, T>>>;
    using Position = std::conditional_t<sizeof(T) == sizeof(uint64_t), uint32_t, uint16_t>;

    // UB 按输入页、页内位置、输出值、输出索引、累计桶计数和状态区排列。
    struct RowLayout {
        // 每页的元素上限。窄类型与 Host 共用 16 KiB 输入页，宽类型按 UB 布局在编译期计算。
        static constexpr uint32_t TILE_SIZE = isNarrowType ?
                                                  DeepSelectNarrowPageSize(sizeof(T)) :
                                                  DeepSelectWidePageSize(sizeof(T), sizeof(Index), sizeof(Position));
        static_assert(TILE_SIZE > 0, "UB cannot hold one radix page");
        static constexpr uint32_t PADDED_TILE_SIZE = TILE_SIZE + TOPK_DEEP_SELECT_RADIX_PAGE_PADDING;
        static constexpr uintptr_t POSITIONS_OFFSET = PADDED_TILE_SIZE * sizeof(T);
        static constexpr uintptr_t VALUES_OFFSET = POSITIONS_OFFSET + PADDED_TILE_SIZE * sizeof(Position);
        static constexpr uintptr_t INDICES_OFFSET = VALUES_OFFSET + PADDED_TILE_SIZE * sizeof(T);
        static constexpr uintptr_t HISTOGRAM_OFFSET = INDICES_OFFSET + PADDED_TILE_SIZE * sizeof(Index);
        static constexpr uintptr_t STATE_OFFSET = HISTOGRAM_OFFSET + TOPK_DEEP_SELECT_RADIX_BINS * sizeof(uint32_t);
        static_assert(STATE_OFFSET + TOPK_DEEP_SELECT_RADIX_STATE_BYTES <= TOPK_DEEP_SELECT_UB_BYTES);
    };

    struct RadixBoundary {
        uint32_t rank; // 从 1 开始的桶内排名。
        uint64_t prefix = 0;
        uint64_t mask = 0;
        uint32_t quota = 0; // 按页序收集同值项，剩余配额跨页递减。
    };

    __aicore__ inline void InitRow()
    {
        source_ = reinterpret_cast<__gm__ Raw*>(args.input) + args.rowId * args.axisSize;
        raw_ = reinterpret_cast<__ubuf__ Raw*>(args.ubBase);
        positions_ = reinterpret_cast<__ubuf__ Position*>(args.ubBase + RowLayout::POSITIONS_OFFSET);
        // 非字节输入可按 K 缩短页长。整行能放入一页时，各轮统计和筛选共用一次搬入。
        pageSize_ = RowLayout::TILE_SIZE;
        if constexpr (sizeof(T) != 1) {
            pageSize_ = min(pageSize_, DeepSelectVectorSlots(args.k));
        }
        loadedBase_ = args.axisSize; // 当前行尚未加载任何页。
    }

    __aicore__ inline uint32_t LoadPage(uint32_t base)
    {
        const uint32_t count = min(args.axisSize - base, pageSize_);
        if (base != loadedBase_) {
            typed_detail::CopyInTile(raw_, source_ + base, count);
            loadedBase_ = base;
        }
        return count;
    }

    __aicore__ inline RadixBoundary FindThreshold()
    {
        // 比较键越大越优。升序第 N-K+1 项就是入选阈值，每轮只统计与已确定前缀匹配的元素。
        RadixBoundary threshold{args.axisSize - args.k + 1};
        // 直方图与页序无关。相邻两轮反向遍历，复用上轮最后一页，最低字节统计结束时保留首页。
        const uint32_t lastPage = (args.axisSize - 1) / pageSize_ * pageSize_;
        for (int byte = sizeof(T) - 1; byte >= 0; --byte) {
            typed_detail::ClearBuffer(cdf_, TOPK_DEEP_SELECT_RADIX_BINS);
            const bool reverse = byte % 2 == 0;
            for (uint32_t offset = 0; offset < args.axisSize; offset += pageSize_) {
                const uint32_t count = LoadPage(reverse ? lastPage - offset : offset);
                BuildRadixHistogram<T, IS_LARGEST>(reinterpret_cast<__ubuf__ T*>(raw_), count, cdf_, threshold.prefix,
                                                   threshold.mask, byte);
            }
            const auto rank = threshold.rank;
            const auto info = RefineRadixBucket(cdf_, state_ + RADIX_BUCKET_OFFSET, byte, threshold.rank,
                                                threshold.prefix, threshold.mask, pipe_);
            if constexpr (IS_SORT && std::is_same_v<T, float>) {
                // MrgSort 直接比较浮点值，不能按最大键处理 NaN。复用首轮 CDF 保守判断：
                // 取最大时 NaN 在末桶，取最小时反转后在首桶，只有阈值落入首桶才可能入选。
                if (byte == sizeof(float) - 1) {
                    maySelectNan_ = IS_LARGEST ?
                                        cdf_[TOPK_DEEP_SELECT_RADIX_BINS - LAST_CDF_BIN_OFFSET] < args.axisSize :
                                        info.bucket == 0;
                }
            }
            threshold.quota = info.through - rank + 1;
            // 标量读完桶计数后，向量侧才可复用统计区。
            typed_detail::SyncScalarToVector(pipe_);
            // 桶内排名为 1 时整桶入选，未确定的低位补零即可，无需再扫描剩余字节。
            if (threshold.rank == 1) {
                break;
            }
        }
        return threshold;
    }

    // 目标地址类型决定候选存放位置。直接追加到 UB 时可省去页输出缓冲区，桶计数紧跟页内位置。
    template <typename Destination>
    __aicore__ inline void ProcessRadixRow(Destination output)
    {
        constexpr bool toUb = std::is_same_v<Destination, UbRow>;
        constexpr uint32_t cdfOffset = toUb ? RowLayout::VALUES_OFFSET : RowLayout::HISTOGRAM_OFFSET;
        cdf_ = reinterpret_cast<__ubuf__ uint32_t*>(args.ubBase + cdfOffset);
        state_ = cdf_ + TOPK_DEEP_SELECT_RADIX_BINS;
        typed_detail::ClearBuffer(state_, TOPK_DEEP_SELECT_RADIX_STATE_BYTES / sizeof(uint32_t));
        // Host 已限制 K 小于轴长，分页路径只需按阈值及同值配额收集候选。
        auto threshold = FindThreshold();
        // 按原始页序收集，保证同值时优先保留较小的行内索引。收满 K 项后跳过剩余页。
        auto* input = reinterpret_cast<__ubuf__ T*>(raw_);
        uint32_t written = 0;
        for (uint32_t base = 0; base < args.axisSize && written < args.k; base += pageSize_) {
            const uint32_t count = LoadPage(base);
            const uint32_t selected = SelectRadixPositions<T, IS_LARGEST>(input, count, threshold.prefix,
                                                                          threshold.quota, positions_, state_, pipe_);
            if (selected == 0) {
                continue;
            }
            if constexpr (toUb) {
                typed16::GatherNarrowCandidates<true>(raw_, positions_,
                                                      reinterpret_cast<__ubuf__ Raw*>(output.values) + written,
                                                      output.indices + written, selected, base);
            } else {
                const deep_select_sort::LocalRun<T, Index> local{
                    reinterpret_cast<__ubuf__ T*>(args.ubBase + RowLayout::VALUES_OFFSET),
                    reinterpret_cast<__ubuf__ Index*>(args.ubBase + RowLayout::INDICES_OFFSET)};
                deep_select_sort::GatherAndCopyOutCandidates(
                    input, positions_, local, {output.values + written, output.indices + written}, selected, base);
            }
            written += selected;
        }
        ascendc_assert(written == args.k, "row output count mismatch");
    }

    __aicore__ inline void ProcessSortedRow(OutputRow output)
    {
        const uint32_t k = args.k;
        const auto mode = DeepSelectPagedSortMode(k, sizeof(T), sizeof(T_INDEX_TO), floatKeys);
        if constexpr (isNarrowType) {
            // UB 能同时容纳 K 个候选、行内位置和排序临时区时，直接在 UB 中完成筛选和排序。
            if (mode == DeepSelectPagedSort::UB_SINGLE_RUN) {
                SelectAndSortInUb(output);
                return;
            }
        }
        // 其余路径先把候选写入当前输出行。使用 32 位中间位置时仅在最终写回时扩展索引。
        Row row{output.values, reinterpret_cast<__gm__ Index*>(output.indices)};
        ProcessRadixRow(row);
        // CopyOutTopK 和 LoadSortedRun 的 CopyInTile 通过 MTE3 → V → MTE2 串联写回与读入。
        if (mode == DeepSelectPagedSort::GM_MULTI_RUN_MERGE) {
            SortAndMergeMultipleRuns(row, output);
            return;
        }
        if constexpr (isNarrowType) {
            // UB_TWO_RUN_MERGE：两段分别排序后在 UB 内一次归并。
            SortAndMergeTwoRunsInUb(row, output);
        } else {
            // GM_SINGLE_RUN：全部候选一次搬入 UB 排序，原地写回 GM。
            constexpr uint32_t slots = DeepSelectSingleRunCapacity(sizeof(T), sizeof(Index), floatKeys);
            deep_select_sort::SortAndWriteRunToGm<T, Index, IS_LARGEST, slots>(row, output, args.ubBase, 0, k);
        }
    }

    // 将各页入选的候选直接追加到 UB，完成单段排序并还原行内索引后写回 GM。
    __aicore__ inline void SelectAndSortInUb(OutputRow output)
    {
        constexpr uint32_t slots = DeepSelectPagedVectorCapacity(sizeof(T));
        constexpr uint32_t candidateOffset = TOPK_DEEP_SELECT_UB_BYTES - slots * (sizeof(T) + sizeof(uint32_t));
        constexpr uint32_t tempBytes = DeepSelectResidentSortTemp(slots);
        // UB 尾部保存候选值和原始位置，前部先用于分页统计，随后复用为排序输出、排列索引和临时区。
        static_assert(slots * (sizeof(T) + sizeof(uint32_t)) + tempBytes <= candidateOffset);
        auto* values = reinterpret_cast<__ubuf__ T*>(args.ubBase + candidateOffset);
        auto* indices = reinterpret_cast<__ubuf__ uint32_t*>(values + slots);
        // 筛选阶段的桶计数和状态区不能覆盖 UB 尾部的候选。
        constexpr uint32_t stateEnd = RowLayout::VALUES_OFFSET + TOPK_DEEP_SELECT_RADIX_BINS * sizeof(uint32_t) +
                                      TOPK_DEEP_SELECT_RADIX_STATE_BYTES;
        static_assert(stateEnd <= candidateOffset);
        ProcessRadixRow(UbRow{values, indices});

        auto* sorted = reinterpret_cast<__ubuf__ T*>(args.ubBase);
        auto* perm = reinterpret_cast<__ubuf__ uint32_t*>(sorted + slots);
        // 直接按输出位宽恢复下标。排列索引仍需保留，排序临时区已可复用。
        static_assert(slots * sizeof(T_INDEX_TO) <= tempBytes);
        auto* positions = reinterpret_cast<__ubuf__ T_INDEX_TO*>(perm + slots);
        deep_select_sort::SortCandidateValues<T, T_INDEX_TO, IS_LARGEST>(values, indices, sorted, positions, perm,
                                                                         slots, args.k);
        typed_detail::CopyOutTopK(output.values, output.indices, sorted, positions, args.k);
    }

    __aicore__ inline void SortAndMergeTwoRunsInUb(Row input, OutputRow output)
    {
        constexpr uint32_t run = TOPK_PAGED_MERGE_RUN;
        constexpr uint32_t words = TWO_RUNS * run;
        static_assert(run <= DeepSelectPagedVectorCapacity(sizeof(T)) && run <= UINT16_MAX);
        static_assert(DeepSelectSortRunBytes(run, sizeof(T), sizeof(Index), floatKeys, true) <=
                      THREE_BUFFERS * words * sizeof(uint32_t));
        // UB 四等分。先将首段放到末区，第二段排序可复用前三个区，打包后放到第三区。
        auto* ub = reinterpret_cast<__ubuf__ uint32_t*>(args.ubBase);
        const uint32_t tail = args.k - run;
        for (uint32_t i = 0; i < TWO_RUNS; ++i) {
            const uint32_t length = i == 0 ? run : tail;
            auto sorted = deep_select_sort::LoadSortedRun<T, Index, IS_LARGEST, run, true>(input, args.ubBase, i * run,
                                                                                           length);
            deep_select_sort::ConvertMergeRecords<T, IS_LARGEST, false>(sorted.values, sorted.indices,
                                                                        ub + (THREE_BUFFERS - i) * words, length);
        }
        uint32_t left = run;
        uint32_t right = tail;
        const auto merged = deep_select_sort::MergeRecords<T, IS_LARGEST, run, false>(ub, left, right);
        WriteSortedTile(input, output, 0, merged.values, merged.indices, args.k, true);
    }

    __aicore__ inline void SortAndMergeMultipleRuns(Row input, OutputRow output)
    {
        // run 是 UB 一次可排序的候选数。归并时每侧的搬入量由 MergePair 单独确定。
        constexpr uint32_t run = DeepSelectSingleRunCapacity(sizeof(T), sizeof(Index), floatKeys, isNarrowType);
        static_assert(!isNarrowType || run <= 2 * TOPK_PAGED_MERGE_RUN);

        // 每核独占一行工作区，值和中间索引分别对齐，与当前输出行交替读写。
        const uint32_t k = args.k;
        const uint64_t valueBytes = DeepSelectAlignedRowBytes(k, sizeof(T));
        const uint64_t rowBytes = valueBytes + DeepSelectAlignedRowBytes(k, sizeof(Index));
        auto* base = workspace + GetBlockIdx() * rowBytes;
        Row src = input;
        Row dst{reinterpret_cast<__gm__ T*>(base), reinterpret_cast<__gm__ Index*>(base + valueBytes)};
        // 按归并轮数的奇偶性选择分段排序的写入位置，确保最后一轮直接写入输出行。
        deep_select_sort::InitMergeBuffers(src, dst, k, run);

        // 窄类型延迟加载原始位置以复用排序临时区，FP16 和 BF16 保留排序键到最后一轮。
        for (uint32_t at = 0; at < k; at += run) {
            deep_select_sort::SortAndWriteRunToGm<T, Index, IS_LARGEST, run, isNarrowType>(input, src, args.ubBase, at,
                                                                                           min(k - at, run));
        }

        // 每轮将相邻有序段两两归并。写回和下轮读入已通过 MTE3 → V → MTE2 同步。
        for (uint32_t width = run; width < k; width *= 2) {
            const uint32_t pairWidth = 2 * width;
            for (uint32_t at = 0; at < k; at += pairWidth) {
                const uint32_t mid = min(at + width, k);
                const uint32_t end = min(at + pairWidth, k);
                if constexpr (std::is_same_v<T, float>) {
                    if (maySelectNan_) {
                        MergePair<false>(src, dst, output, at, mid, end, pairWidth >= k);
                        continue;
                    }
                }
                MergePair<useMrgSort>(src, dst, output, at, mid, end, pairWidth >= k);
            }
            // 交换读写缓冲区指针，下一轮直接读取本轮归并结果，避免整行回拷。
            deep_select_sort::SwapRows(src, dst);
        }
    }

    template <bool HardwareMerge>
    __aicore__ inline void MergePair(Row src, Row dst, OutputRow output, uint32_t begin, uint32_t mid, uint32_t end,
                                     bool last)
    {
        constexpr uint32_t tile = HardwareMerge ? TOPK_PAGED_MERGE_RUN : TOPK_PAGED_WIDE_TILE;
        // UB 前半区分别存放左右块的值和索引，后半区接收归并结果。
        auto* values = reinterpret_cast<__ubuf__ T*>(args.ubBase);
        auto* indices = reinterpret_cast<__ubuf__ Index*>(values + 2 * tile);
        auto* merged = reinterpret_cast<__ubuf__ T*>(args.ubBase + TOPK_DEEP_SELECT_UB_BYTES / 2);
        auto* positions = reinterpret_cast<__ubuf__ Index*>(merged + 2 * tile);
        uint32_t leftPos = begin;
        uint32_t rightPos = mid;
        uint32_t outputPos = begin;
        while (leftPos < mid && rightPos < end) {
            uint32_t left = min(mid - leftPos, tile);
            uint32_t right = min(end - rightPos, tile);
            const bool complete = leftPos + left == mid && rightPos + right == end;
            deep_select_sort::CopyInRun(src, leftPos, {values, indices}, left);
            deep_select_sort::CopyInRun(src, rightPos, {values + tile, indices + tile}, right);

            // 两块未同时到达段尾时，只输出确定有序的前缀。归并后 left、right 表示各侧实际消费量。
            if constexpr (HardwareMerge) {
                deep_select_sort::MergeTileWithMrgSort<T, IS_LARGEST, tile>(args.ubBase, {values, indices}, left, right,
                                                                            complete);
            } else {
                MergeKeyTile<T, Index, IS_LARGEST>(args.ubBase, left, right, complete);
            }
            WriteSortedTile(dst, output, outputPos, merged, positions, left + right, last);
            leftPos += left;
            rightPos += right;
            outputPos += left + right;
        }
        // 剩余区间已有序，直接分块写回。奇数段中未配对的末段也走这里。
        uint32_t tail = leftPos < mid ? leftPos : rightPos;
        while (outputPos < end) {
            const uint32_t count = min(end - outputPos, tile);
            deep_select_sort::CopyInRun(src, tail, {merged, positions}, count);
            WriteSortedTile(dst, output, outputPos, merged, positions, count, last);
            tail += count;
            outputPos += count;
        }
    }

    __aicore__ inline void WriteSortedTile(Row dst, OutputRow output, uint32_t offset, __ubuf__ T* values,
                                           __ubuf__ Index* indices, uint32_t count, bool last)
    {
        if constexpr (isNarrowType && floatKeys) {
            if (last) {
                deep_select_sort::TransformFloatKeys16<true>(reinterpret_cast<__ubuf__ uint16_t*>(values), count);
            }
        }
        if constexpr (sizeof(Index) < sizeof(T_INDEX_TO)) {
            if (last) {
                // 归并结果位于 UB 后半区，前半区恰好能容纳两段扩展后的下标。
                static_assert(useMrgSort &&
                              2 * TOPK_PAGED_MERGE_RUN * sizeof(T_INDEX_TO) <= TOPK_DEEP_SELECT_UB_BYTES / 2);
                auto* expanded = reinterpret_cast<__ubuf__ T_INDEX_TO*>(args.ubBase);
                typed16::ConvertIndices(indices, expanded, count);
                typed_detail::CopyOutTopK(output.values + offset, output.indices + offset, values, expanded, count);
                return;
            }
        }
        typed_detail::CopyOutTopK(dst.values + offset, dst.indices + offset, values, indices, count);
    }

    __gm__ Raw* source_;
    __ubuf__ Raw* raw_;
    __ubuf__ Position* positions_;
    __ubuf__ uint32_t* cdf_;
    __ubuf__ uint32_t* state_;
    uint32_t pageSize_;
    uint32_t loadedBase_;
    bool maySelectNan_ = false;
};

// 32 位和 64 位整数转换为 FP32 可能丢失精度。保留完整位序，64 位键拆成高低两个字。
template <typename T, bool Largest>
__simd_vf__ inline void BuildMergeKeys(__ubuf__ T* values, __ubuf__ uint32_t* keys, uint32_t count)
{
    auto all = Reg::CreateMask<uint32_t>();
    for (uint32_t i = 0; i < count; i += VECTOR_B32_LANES) {
        RegTensor<uint32_t> low;
        RegTensor<uint32_t> high;
        typed_detail::LoadSelectionKeys<T, Largest>(values, i, low, high);
        Reg::StoreAlign(keys + i, low, all);
        if constexpr (sizeof(T) == sizeof(uint64_t)) {
            Reg::StoreAlign(keys + 2 * TOPK_PAGED_WIDE_TILE + i, high, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 每个向量通道在对侧有序块中二分查找。左段只统计严格领先项，右段还统计等值项，
// 因此合并排名互不冲突，同值项保持原始索引顺序。
template <bool Wide, bool Right>
__simd_vf__ inline void RankMergeBlock(__ubuf__ uint32_t* keys, __ubuf__ uint32_t* ranks, __ubuf__ uint32_t* perm,
                                       uint32_t count, uint32_t other)
{
    constexpr uint32_t base = Right ? TOPK_PAGED_WIDE_TILE : 0;
    constexpr uint32_t peer = Right ? 0 : TOPK_PAGED_WIDE_TILE;
    constexpr auto cmp = Right ? CMPMODE::GE : CMPMODE::GT;
    auto all = Reg::CreateMask<uint32_t>();
    RegTensor<uint32_t> lane;
    Reg::Arange(reinterpret_cast<RegTensor<int32_t>&>(lane), 0);
    uint32_t remaining = count;
    for (uint32_t i = 0; i < count; i += VECTOR_B32_LANES) {
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> low;
        RegTensor<uint32_t> high;
        RegTensor<uint32_t> before;
        Reg::LoadAlign(low, keys + base + i);
        if constexpr (Wide) {
            Reg::LoadAlign(high, keys + base + i + 2 * TOPK_PAGED_WIDE_TILE);
        }
        Reg::Duplicate(before, 0U, all);
        for (uint32_t step = TOPK_PAGED_WIDE_TILE; step != 0; step >>= 1) {
            RegTensor<uint32_t> pos;
            RegTensor<uint32_t> probe;
            RegTensor<uint32_t> next;
            Reg::Adds(pos, before, step - 1, all);
            MaskReg valid;
            MaskReg ahead;
            Reg::Compares<Reg::DefaultType, CMPMODE::LT>(valid, pos, other, active);
            Reg::Gather(probe, keys + peer, pos, valid);
            Reg::Compare<Reg::DefaultType, cmp>(ahead, probe, low, valid);
            if constexpr (Wide) {
                MaskReg greater;
                MaskReg equal;
                Reg::Gather(probe, keys + peer + 2 * TOPK_PAGED_WIDE_TILE, pos, valid);
                Reg::Compare<Reg::DefaultType, CMPMODE::GT>(greater, probe, high, valid);
                Reg::Compare<Reg::DefaultType, CMPMODE::EQ>(equal, probe, high, valid);
                Reg::And(ahead, ahead, equal, valid);
                Reg::Or(ahead, greater, ahead, valid);
            }
            Reg::Adds(next, before, step, all);
            Reg::Select(before, next, before, ahead);
        }
        RegTensor<uint32_t> rank;
        RegTensor<uint32_t> source;
        Reg::Adds(source, lane, i, all);
        Reg::Add(rank, source, before, all);
        Reg::Adds(source, source, base, all);
        Reg::StoreAlign(ranks + base + i, rank, active);
        Reg::Scatter(perm, source, rank, active);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename T, typename Index, bool Largest>
__aicore__ inline void MergeKeyTile(__ubuf__ uint8_t* ub, uint32_t& left, uint32_t& right, bool complete)
{
    constexpr uint32_t slots = 2 * TOPK_PAGED_WIDE_TILE;
    constexpr bool wide = sizeof(T) == sizeof(uint64_t);
    static_assert(slots * (sizeof(T) + sizeof(Index) + 2 * sizeof(uint32_t)) <= TOPK_DEEP_SELECT_UB_BYTES / 2);
    auto* values = reinterpret_cast<__ubuf__ T*>(ub);
    auto* indices = reinterpret_cast<__ubuf__ Index*>(values + slots);
    auto* keys = reinterpret_cast<__ubuf__ uint32_t*>(indices + slots);
    auto* merged = reinterpret_cast<__ubuf__ T*>(ub + TOPK_DEEP_SELECT_UB_BYTES / 2);
    auto* positions = reinterpret_cast<__ubuf__ Index*>(merged + slots);
    auto* perm = reinterpret_cast<__ubuf__ uint32_t*>(positions + slots);
    auto* ranks = perm + slots;
    BuildMergeKeys<T, Largest>(values, keys, left);
    BuildMergeKeys<T, Largest>(values + TOPK_PAGED_WIDE_TILE, keys + TOPK_PAGED_WIDE_TILE, right);
    RankMergeBlock<wide, false>(keys, ranks, perm, left, right);
    RankMergeBlock<wide, true>(keys, ranks, perm, right, left);
    if (!complete) {
        // 先耗尽的一侧决定安全输出长度，另一侧尚未提交的部分在下一轮重新读入。
        typed_detail::SyncVectorToScalar();
        const uint32_t a = ranks[left - 1] + 1;
        const uint32_t b = ranks[TOPK_PAGED_WIDE_TILE + right - 1] + 1;
        if (a < b) {
            right = a - left;
        } else {
            left = b - right;
        }
    }
    typed_detail::GatherValuesByPosition(values, perm, merged, left + right);
    typed_detail::GatherValuesByPosition(indices, perm, positions, left + right);
}

} // namespace topkV2

#endif // TOP_K_DEEP_SELECT_PAGED_RADIX_H
