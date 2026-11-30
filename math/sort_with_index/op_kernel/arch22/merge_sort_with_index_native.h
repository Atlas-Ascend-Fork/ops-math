/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MERGE_SORT_WITH_INDEX_NATIVE_H
#define MERGE_SORT_WITH_INDEX_NATIVE_H
#include "merge_sort_with_index_base.h"
namespace SortWithIndexA2 {
// GM 归并各轮保留原生排序记录，避免逐窗口重建记录并重新读取全部值和索引。
template <class T, bool RankPayload = false, bool FourWindow = false, bool ThreePrefix = false>
class NativeMergeSortWithIndex : public MergeSortWithIndexBase<T> {
    static constexpr bool DIRECT_RANK_RECORDS = FourWindow || ThreePrefix;
    static constexpr uint32_t THREE_PREFIX_LANES = 3;

public:
    template <bool UseWorkspace = true>
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR outputIndex, GM_ADDR workspace,
                                const SortWithIndexTilingDataA2& data)
    {
        this->length_ = data.length;
        this->rows_ = data.rows;
        this->chunk_ = data.alignedLength;
        this->descending_ = data.descending & 1U;
        this->fanout_ = ThreePrefix ? THREE_PREFIX_LANES : (FourWindow ? MERGE_LIST_COUNT : data.localFanout);
        contiguousRows_ = DIRECT_RANK_RECORDS || data.mergeGroupSpan != 0;
        span_ = data.mergeGroupSpan;
        rowsPerCore_ = data.rowsPerCore;
        lane_ = GetBlockIdx() % this->fanout_;
        groups_ = GetBlockNum() / this->fanout_;
        runs_ = data.tileCount;
        total_ = contiguousRows_ ? this->length_ : runs_ * this->chunk_;
        const uint32_t rankSpan = AlignUp((this->length_ + this->fanout_ - 1) / this->fanout_, 128);
        ownedBegin_ = lane_ * rankSpan;
        if (ownedBegin_ > this->length_)
            ownedBegin_ = this->length_;
        ownedEnd_ = ownedBegin_ + rankSpan;
        if (ownedEnd_ > this->length_)
            ownedEnd_ = this->length_;
        const bool payloadInRecords = UseWorkspace && RankPayload && contiguousRows_;
        const bool compactMerge = !UseWorkspace && this->length_ >= COMPACT_THREE_WAY_FIRST_LENGTH;
        fineCompact_ = !UseWorkspace && this->length_ > COMPACT_MERGE_LIMIT;
        const uint32_t maskBytes = payloadInRecords || fineCompact_ ?
                                       UB_BLOCK_BYTES :
                                       (compactMerge ? COMPACT_MERGE_MASK_BYTES : NATIVE_MERGE_SMALL_BYTES);
        uint32_t packedUbBytes = data.descending >> GM_MERGE_UB_SHIFT;
        if constexpr (UseWorkspace && RankPayload) {
            packedLocalRuns_ = !DIRECT_RANK_RECORDS && (data.descending & GM_MERGE_LOCAL_RUNS_FLAG) != 0;
            packedUbBytes &= ~(GM_MERGE_LOCAL_RUNS_FLAG >> GM_MERGE_UB_SHIFT);
        }
        const uint32_t gmUbBytes = packedUbBytes > GM_MERGE_UB_BYTES ? packedUbBytes : GM_MERGE_UB_BYTES;
        const uint32_t minimumArena = payloadInRecords ? gmUbBytes - maskBytes : NATIVE_MERGE_ARENA_BYTES;
        const uint32_t chunkBytes = NATIVE_MERGE_LOCAL_BYTES_PER_ELEMENT * this->chunk_;
        arenaBytes_ = chunkBytes > minimumArena ? chunkBytes : minimumArena;
        this->pipe_.InitBuffer(this->arena_, arenaBytes_);
        this->pipe_.InitBuffer(this->small_, maskBytes);
        // 整行 UB 排序直接携带调用方的索引，无需初始化局部位置序列。
        if constexpr (UseWorkspace) {
            if (!payloadInRecords) {
                this->pipe_.InitBuffer(positionSeed_, NATIVE_MERGE_POSITION_SEED_BYTES);
                auto seed = positionSeed_.template Get<float>();
                for (uint32_t i = 0; i < 64; ++i)
                    seed.SetValue(i, float(int32_t(i)));
                EventSync<HardEvent::S_V>();
            }
        }

        this->input_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(x));
        this->inputIndex_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(index));
        this->output_.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(y));
        this->outputIndex_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(outputIndex));
        if constexpr (UseWorkspace) {
            const uint32_t banks = !DIRECT_RANK_RECORDS && packedLocalRuns_ ? 1 : MERGE_WORKSPACE_BUFFERS;
            workspace += uint64_t(GetBlockIdx() / this->fanout_) * AlignUp(total_, 16U) * MERGE_PROPOSAL_BYTES * banks;
            for (uint32_t s = 0; s < banks; ++s) {
                positions_[s].SetGlobalBuffer(
                    reinterpret_cast<__gm__ float*>(workspace + uint64_t(s) * AlignUp(total_, 16U) * 8));
                compactRecords_[s].SetGlobalBuffer(
                    reinterpret_cast<__gm__ uint32_t*>(workspace + uint64_t(s) * AlignUp(total_, 16U) * 8));
            }
        }
    }
    __aicore__ inline void ProcessFourWindow()
    {
        static_assert(FourWindow && RankPayload, "Four-window merge carries the input indices");
        const uint64_t row = GetBlockIdx() / MERGE_LIST_COUNT;
        overrideOff_ = lane_ * span_;
        const uint32_t remaining = this->length_ - overrideOff_;
        overrideCount_ = remaining < span_ ? remaining : span_;
        SortRun(row, lane_);
        SyncAll();
        if (lane_ == 0) {
            Merge(row, 0, 0, span_, MERGE_LIST_COUNT, true);
        }
    }

    __aicore__ inline void ProcessThreePrefix()
    {
        static_assert(ThreePrefix && RankPayload, "Three-prefix merge carries input indices");
        const uint32_t span = this->length_ <= THREE_PREFIX_LANES * NATIVE_MERGE_RUN_ELEMENTS ?
                                  NATIVE_MERGE_RUN_ELEMENTS :
                                  AlignUp((this->length_ + THREE_PREFIX_LANES - 1) / THREE_PREFIX_LANES,
                                          SIMD_ALIGN_ELEMENTS);
        this->chunk_ = span_ = span;
        constexpr uint32_t alignment = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        const uint32_t capacity = arenaBytes_ / (2 * MERGE_PROPOSAL_BYTES);
        const uint32_t prefix = AlignUp(this->length_ - capacity + MERGE_LIST_COUNT * alignment, alignment);
        const uint64_t row = GetBlockIdx() / THREE_PREFIX_LANES;
        overrideOff_ = lane_ * span;
        const uint32_t remaining = this->length_ - overrideOff_;
        overrideCount_ = remaining < span ? remaining : span;
        SortRun(row, lane_);
        SyncAll();
        if (lane_ < 2) {
            MergePrefixAndRemainder(row, prefix);
        }
    }

    __aicore__ inline void ProcessThreeShortPrefix()
    {
        static_assert(ThreePrefix && RankPayload, "The three-run merge carries input indices");
        rankValues_ = true;
        carryPayload_ = true;
        constexpr uint32_t alignment = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        const uint32_t capacity = arenaBytes_ / (2 * MERGE_PROPOSAL_BYTES);
        const uint32_t prefix = AlignUp(this->length_ - capacity + MERGE_LIST_COUNT * alignment, alignment);
        const uint64_t row = GetBlockIdx() / THREE_PREFIX_LANES;
        overrideOff_ = lane_ * span_;
        const uint32_t remaining = this->length_ - overrideOff_;
        overrideCount_ = remaining < span_ ? remaining : span_;
        SortRun(row, lane_);
        SyncAll();
        if (lane_ < 2) {
            MergePrefixAndRemainder<true>(row, prefix);
        }
    }

    __aicore__ inline void ProcessThreeWhole()
    {
        static_assert(ThreePrefix && RankPayload, "Three-run merge carries the input indices");
        const uint64_t row = GetBlockIdx() / THREE_PREFIX_LANES;
        overrideOff_ = lane_ * span_;
        const uint32_t remaining = this->length_ - overrideOff_;
        overrideCount_ = remaining < span_ ? remaining : span_;
        auto sorted = NativeLocalSort(row, lane_, false, false);
        if (lane_ != 0) {
            EventSync<HardEvent::V_MTE3>();
            DataCopyPad(positions_[0][2 * overrideOff_], sorted, {1, overrideCount_ * MERGE_PROPOSAL_BYTES, 0, 0, 0});
            PipeBarrier<PIPE_ALL>();
        }
        SyncAll();
        if (lane_ != 0) {
            return;
        }

        // 归并核的本地段已在 UB，仅搬入另外两个核的有序段。
        constexpr uint32_t alignment = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        const uint32_t tail = this->length_ - 2 * span_;
        const uint32_t stride = span_ * MERGE_PROPOSAL_ELEMENTS;
        auto input = this->template At<float>();
        const bool localInFirstSlot = sorted.GetPhyAddr() == input.GetPhyAddr();
        auto second = localInFirstSlot ? input[stride] : input;
        auto third = input[2 * stride];
        const auto peers = positions_[0][stride];
        if (localInFirstSlot) {
            DataCopyPad(second, peers, {1, (span_ + tail) * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
        } else {
            DataCopyPad(second, peers, {1, span_ * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
            DataCopyPad(third, peers[stride], {1, tail * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
        }
        EventSync<HardEvent::MTE2_V>();
        auto output = input[AlignUp(this->length_, alignment) * MERGE_PROPOSAL_ELEMENTS];
        MrgSortSrcList<float> lists(sorted, second, third, sorted);
        const uint16_t full = static_cast<uint16_t>(span_);
        const uint16_t lengths[MERGE_LIST_COUNT] = {full, full, static_cast<uint16_t>(tail), 0};
        uint32_t used[MERGE_LIST_COUNT];
        MrgSort<float, false>(output, lists, lengths, used, (1U << THREE_PREFIX_LANES) - 1, 1);
        PipeBarrier<PIPE_V>();
        WriteThreeWholeOutput(row, output);
    }

    __aicore__ inline void Process()
    {
        if (!contiguousRows_) {
            for (uint64_t row = GetBlockIdx(); row < this->rows_; row += GetBlockNum()) {
                nativeValues_ = UseFiniteValues(row);
                halfRecords_ = nativeValues_ && AscendC::IsSameType<T, half>::value;
                ownedBegin_ = 0;
                ownedEnd_ = this->length_;
                for (uint32_t p = 0; p < runs_; ++p)
                    SortRun(row, p);
                uint32_t source = 0;
                mergeEnd_ = total_;
                for (uint32_t width = 1; width < runs_; width *= 4) {
                    bool final = width * 4 >= runs_;
                    for (uint32_t start = 0; start < runs_; start += width * 4) {
                        uint32_t lists = (runs_ - start + width - 1) / width;
                        if (lists > 4)
                            lists = 4;
                        Merge(row, source, start * this->chunk_, width * this->chunk_, lists, final);
                    }
                    source = 1 - source;
                }
                WriteValues(row, source);
            }
            return;
        }
        const uint32_t group = GetBlockIdx() / this->fanout_;
        const uint32_t packedBytes = AlignUp(this->length_, UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES) *
                                     MERGE_PROPOSAL_BYTES;
        if constexpr (RankPayload) {
            if (packedLocalRuns_) {
                ProcessPackedCooperativeRow(group, packedBytes, 0);
                return;
            }
        }
        // 三个独立分段统一使用可逆键，避免每个核重复扫描同一行。
        const bool rankShortRow = RankPayload && AscendC::IsSameType<T, half>::value && this->rows_ == 2 &&
                                  rowsPerCore_ == 1 && this->fanout_ == 3 && span_ == this->chunk_;
        // 两个核各发布两个有序段，最终直接四路归并。
        const bool publishAllRuns = RankPayload && this->rows_ >= 9 && this->fanout_ == 2 &&
                                    this->length_ > STREAM_NATIVE_AXIS_LIMIT && span_ == 2 * this->chunk_ &&
                                    runs_ == MERGE_LIST_COUNT;
        constexpr uint32_t maxWindow = 3968;
        const bool shortCooperativeRuns = RankPayload && this->fanout_ >= 3 && this->fanout_ <= MERGE_LIST_COUNT &&
                                          this->rows_ >= 5 && span_ % SIMD_ALIGN_ELEMENTS == 0 && span_ <= maxWindow &&
                                          this->length_ > COMPACT_MERGE_LIMIT &&
                                          this->length_ <= STREAM_NATIVE_AXIS_LIMIT;
        const bool packedCooperative = RankPayload && this->fanout_ >= 3 && this->fanout_ <= MERGE_LIST_COUNT &&
                                       span_ % SIMD_ALIGN_ELEMENTS == 0 && span_ <= maxWindow &&
                                       this->length_ <= STREAM_NATIVE_AXIS_LIMIT &&
                                       (this->rows_ >= 5 || this->length_ > STREAM_SINGLE_RUN_AXIS_LIMIT ||
                                        AscendC::IsSameType<T, bfloat16_t>::value);
        constexpr bool useHalfRecords = AscendC::IsSameType<T, half>::value;
        const bool directRuns = RankPayload && rowsPerCore_ == 1 && this->fanout_ >= 3 &&
                                this->fanout_ <= MERGE_LIST_COUNT && span_ == this->chunk_ &&
                                span_ >= NATIVE_MERGE_RUN_ELEMENTS;
        // 这些协作行由各核独立构造可逆排序键，避免读取本核分段以外的输入。
        const uint32_t scanLength = AlignUp(this->length_, SIMD_ALIGN_ELEMENTS);
        const bool useLocalRankScores = shortCooperativeRuns ||
                                        (RankPayload && this->fanout_ > 1 &&
                                         (directRuns ||
                                          (!useHalfRecords && this->length_ > STREAM_NATIVE_AXIS_LIMIT)) &&
                                         scanLength <= UINT8_MAX * SIMD_ALIGN_ELEMENTS &&
                                         uint64_t(scanLength) * VALUE_BYTES +
                                                 uint64_t(this->chunk_) * NATIVE_MERGE_LOCAL_BYTES_PER_ELEMENT <=
                                             arenaBytes_);
        const bool packedWhole = packedCooperative && rowsPerCore_ == 1 && span_ == this->chunk_ &&
                                 this->length_ > span_ * (this->fanout_ - 1) && 2 * packedBytes <= arenaBytes_;
        // 只差少量 UB 时先归并各段的前缀。首个前缀耗尽后，剩余输入和输出即可同时放入 UB。
        constexpr uint32_t alignRecords = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        const uint32_t capacity = arenaBytes_ / (2 * MERGE_PROPOSAL_BYTES);
        uint32_t prefix = 0;
        uint32_t mergeSpan = span_;
        bool fullRun = false;
        if constexpr (RankPayload) {
            if (this->fanout_ == 3 && span_ == NATIVE_MERGE_RUN_ELEMENTS && span_ == this->chunk_) {
                // Host 保留按 128 对齐的缓冲布局。局部输入跨度只需要满足 DMA 对齐。
                // 让每路有效项数低于 MrgSort 的单路上限，并继续复用已分配的 GM 记录区。
                mergeSpan = AlignUp((this->length_ + 2) / 3, DMA_VALUE_ELEMENTS);
                fullRun = mergeSpan == NATIVE_MERGE_RUN_ELEMENTS;
            }
        }
        // 超过三段容量时，按实际长度对齐后均分。只有前缀和余段均满足 UB 容量才启用。
        bool balancedLongRuns = false;
        if constexpr (RankPayload) {
            constexpr uint32_t threeRuns = MERGE_LIST_COUNT - 1;
            if (this->fanout_ == threeRuns && this->rows_ >= 5 && rowsPerCore_ == 1 && span_ == this->chunk_ &&
                this->length_ > threeRuns * NATIVE_MERGE_RUN_ELEMENTS) {
                const uint32_t balanced = AlignUp((this->length_ + threeRuns - 1) / threeRuns, SIMD_ALIGN_ELEMENTS);
                if (balanced <= span_) {
                    mergeSpan = balanced;
                    balancedLongRuns = true;
                }
            }
        }
        // 双核各自发布一个长段。默认跨度超过 6144 后，按 128 项均分以限制长段和尾段的差距。
        const bool pairedLongRuns = RankPayload && AscendC::IsSameType<T, bfloat16_t>::value &&
                                    this->fanout_ == MERGE_PAIR_LIST_COUNT && rowsPerCore_ == 1 &&
                                    span_ == this->chunk_ && span_ > NATIVE_MERGE_RUN_ELEMENTS &&
                                    this->length_ > span_ && this->length_ <= STREAM_NATIVE_AXIS_LIMIT;
        if (pairedLongRuns && span_ > NATIVE_MERGE_RUN_ELEMENTS * 3 / 2) {
            const uint32_t balanced = AlignUp((this->length_ + 1) / MERGE_PAIR_LIST_COUNT, SIMD_ALIGN_ELEMENTS);
            if (balanced < span_) {
                mergeSpan = balanced;
                balancedLongRuns = true;
            }
        }
        const bool pairedPrefix = pairedLongRuns && this->length_ - mergeSpan > NATIVE_MERGE_RUN_ELEMENTS;
        const bool canMergePrefix = packedCooperative || fullRun || (balancedLongRuns && !pairedLongRuns) ||
                                    pairedPrefix ||
                                    (RankPayload && span_ == this->chunk_ && mergeSpan < NATIVE_MERGE_RUN_ELEMENTS &&
                                     mergeSpan < span_ && this->length_ <= STREAM_NATIVE_AXIS_LIMIT);
        if (canMergePrefix && rowsPerCore_ == 1 && span_ == this->chunk_ && !packedWhole &&
            this->length_ > mergeSpan * (this->fanout_ - 1) && (this->length_ >= capacity || pairedPrefix)) {
            const uint32_t excess = pairedPrefix && this->length_ < capacity ? 0 : this->length_ - capacity;
            uint32_t required = AlignUp(excess + MERGE_LIST_COUNT * alignRecords, alignRecords);
            if (pairedPrefix) {
                // 若前缀两路消费均衡，剩余的每路都能一次装入 MrgSort 的窗口。
                const uint32_t target = AlignUp(mergeSpan - (NATIVE_MERGE_RUN_ELEMENTS - alignRecords),
                                                SIMD_ALIGN_ELEMENTS);
                if (required < target) {
                    required = target;
                }
                // 尾段按每路 4092 项续读，两路窗口可以同时放在 UB。
                // 前缀只需满足单路归并长度上限。
                constexpr uint32_t maxPrefix = NATIVE_MERGE_RUN_ELEMENTS - alignRecords;
                if (required > maxPrefix) {
                    required = maxPrefix;
                }
            }
            const uint32_t tail = this->length_ - mergeSpan * (this->fanout_ - 1);
            if (required < tail && required <= mergeSpan && required * this->fanout_ <= capacity) {
                prefix = required;
                span_ = mergeSpan;
                if (balancedLongRuns) {
                    this->chunk_ = span_;
                }
            }
        }
        if (packedWhole || prefix != 0) {
            ProcessPackedCooperativeRow(group, packedBytes, prefix);
            return;
        }
        for (uint32_t wave = 0; wave < rowsPerCore_; ++wave) {
            const uint64_t row = uint64_t(group) * rowsPerCore_ + wave;
            const bool valid = row < this->rows_;
            nativeValues_ = false;
            cachedInput_ = false;
            cachedScores_ = false;
            if (valid && !rankShortRow && !useLocalRankScores) {
                nativeValues_ = UseFiniteValues(row);
            }
            rankValues_ = RankPayload && valid && !nativeValues_;
            carryPayload_ = nativeValues_ || rankValues_;
            halfRecords_ = nativeValues_ && AscendC::IsSameType<T, half>::value;
            if (valid) {
                const uint32_t first = lane_ * span_;
                uint32_t end = first + span_;
                if (end > this->length_)
                    end = this->length_;
                for (uint32_t off = first; off < end; off += this->chunk_) {
                    overrideOff_ = off;
                    overrideCount_ = end - off < this->chunk_ ? end - off : this->chunk_;
                    SortRun(row, off / this->chunk_);
                }
                if (this->fanout_ > 1 && !publishAllRuns && first < end) {
                    mergeEnd_ = end;
                    const uint32_t maximumRuns = (span_ + this->chunk_ - 1) / this->chunk_;
                    const uint32_t localRuns = (end - first + this->chunk_ - 1) / this->chunk_;
                    uint32_t source = 0;
                    for (uint32_t width = 1; width < maximumRuns; width *= 4) {
                        for (uint32_t start = 0; start < localRuns; start += width * 4) {
                            uint32_t lists = (localRuns - start + width - 1) / width;
                            if (lists > 4)
                                lists = 4;
                            Merge(row, source, first + start * this->chunk_, width * this->chunk_, lists, false);
                        }
                        source = 1 - source;
                    }
                }
            }
            if (this->fanout_ > 1)
                SyncAll();
            uint32_t source = 0;
            if (this->fanout_ > 1 && !publishAllRuns) {
                const uint32_t maximumRuns = (span_ + this->chunk_ - 1) / this->chunk_;
                for (uint32_t width = 1; width < maximumRuns; width *= 4)
                    source = 1 - source;
            }
            mergeEnd_ = total_;
            const uint32_t run = this->fanout_ > 1 && !publishAllRuns ? span_ : this->chunk_;
            const uint32_t count = this->fanout_ > 1 && !publishAllRuns ? this->fanout_ : runs_;
            if (valid && lane_ == 0) {
                // 即使只有一个有序段，也需通过最终 Merge 解出记录中的值和索引。
                if (count == 1 && carryPayload_) {
                    Merge(row, source, 0, run, 1, true);
                    source = 1 - source;
                }
                for (uint32_t width = 1; width < count; width *= 4) {
                    const bool final = width * 4 >= count;
                    for (uint32_t start = 0; start < count; start += width * 4) {
                        uint32_t lists = (count - start + width - 1) / width;
                        if (lists > 4)
                            lists = 4;
                        Merge(row, source, start * run, width * run, lists, final);
                    }
                    source = 1 - source;
                }
            } else {
                for (uint32_t width = 1; width < count; width *= 4)
                    source = 1 - source;
            }
            // 各段都携带实际索引时，最终归并已直接写出值和索引。
            const bool writesFinalOutputs = RankPayload &&
                                            (rowsPerCore_ == 1 ||
                                             (this->rows_ >= 5 && this->length_ <= 5 * NATIVE_MERGE_RUN_ELEMENTS));
            if (this->fanout_ > 1 && !rankShortRow && !writesFinalOutputs)
                SyncAll();
            if (valid)
                WriteValues(row, source);
            if (this->fanout_ > 1 && wave + 1 < rowsPerCore_)
                SyncAll();
        }
    }

protected:
    __aicore__ inline void SeedPositions(LocalTensor<float> positions, uint32_t count)
    {
        const uint32_t seed = count < 64 ? count : 64;
        DataCopy(positions, positionSeed_.template Get<float>(), seed);
        PipeBarrier<PIPE_V>();
        for (uint32_t filled = 64; filled < count; filled *= 2) {
            const uint32_t size = count - filled < filled ? count - filled : filled;
            Adds(positions[filled], positions, float(int32_t(filled)), size);
            PipeBarrier<PIPE_V>();
        }
    }
    template <bool WholeBf16Row = false>
    __aicore__ inline bool UseFiniteValues(uint64_t row)
    {
        constexpr uint32_t scanElements = STREAM_NATIVE_AXIS_LIMIT;
        const uint32_t arenaBytes = arenaBytes_;
        cachedScores_ = false;
        if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            if (contiguousRows_ && this->fanout_ == 1 && this->length_ <= scanElements) {
                return CacheNativeScores<WholeBf16Row>(row, arenaBytes);
            }
        }
        cachedInput_ = contiguousRows_ && this->fanout_ == 1 && this->length_ <= scanElements;
        constexpr uint32_t cacheAlignment = RankPayload ? DMA_VALUE_ELEMENTS : SIMD_ALIGN_ELEMENTS;
        cachedInputOffset_ = arenaBytes - AlignUp(this->length_, cacheAlignment) * VALUE_BYTES;
        // 短行输入暂存于缓冲区高地址部分，全部 SortRun 消费后该区域才可供归并复用。
        auto raw = this->template At<uint16_t>(cachedInput_ ? cachedInputOffset_ : 0);
        auto codes = this->template At<uint16_t>(2 * scanElements);
        auto scratch = this->template At<half>(4 * scanElements);
        auto result = this->small_.template Get<half>();
        constexpr uint16_t infinityCode = AscendC::IsSameType<T, half>::value ? FP16_INFINITY_BITS : BF16_INFINITY_BITS;
        for (uint32_t off = 0; off < this->length_; off += scanElements) {
            const uint32_t count = this->length_ - off < scanElements ? this->length_ - off : scanElements;
            DataCopyPad(raw, this->input_[row * this->length_ + off], {1, count * VALUE_BYTES, 0, 0, 0},
                        {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
            Duplicate(codes, uint16_t(ABS_MASK), count);
            PipeBarrier<PIPE_V>();
            And(codes, raw, codes, count);
            PipeBarrier<PIPE_V>();
            // ceil(absBits/2) 位于 [0,0x4000]，按 half 解释为有序有限值。
            // 无穷大的编码为偶数，因此最小 NaN 编码也严格排在其后，无需对 NaN 做浮点运算。
            Adds(codes.template ReinterpretCast<int16_t>(), codes.template ReinterpretCast<int16_t>(), int16_t(1),
                 count);
            PipeBarrier<PIPE_V>();
            ShiftRight(codes, codes, uint16_t(1), count);
            PipeBarrier<PIPE_V>();
            ReduceMax(result, codes.template ReinterpretCast<half>(), scratch, count, false);
            EventSync<HardEvent::V_S>();
            const uint16_t maxCode = result.template ReinterpretCast<uint16_t>().GetValue(0);
            EventSync<HardEvent::S_V>();
            if (maxCode > infinityCode / 2)
                return false;
        }
        return true;
    }
    template <bool WholeBf16Row = false>
    __aicore__ inline bool CacheNativeScores(uint64_t row, uint32_t arenaBytes)
    {
        const uint32_t aligned = AlignUp(this->length_, SIMD_ALIGN_ELEMENTS);
        cachedInput_ = false;
        cachedScores_ = true;
        // 更长的整行将编码放在 [8*A, 12*A)，给 12*A 后的掩码和归约保留空间。
        const bool fullArena = WholeBf16Row && this->length_ > COMPACT_THREE_WAY_LIMIT;
        cachedInputOffset_ = fullArena ? 8 * this->chunk_ : arenaBytes - aligned * sizeof(float);
        if constexpr (WholeBf16Row) {
            mappedBf16Scores_ = this->length_ <= STREAM_SINGLE_RUN_AXIS_LIMIT;
            if (mappedBf16Scores_)
                cachedInputOffset_ = this->SCORE_OFFSET * this->chunk_;
        }
        auto raw = this->template At<uint16_t>();
        auto scores = this->template At<float>(cachedInputOffset_);
        const uint32_t maskBytes = AlignUp(aligned / BITS_PER_BYTE, UB_BLOCK_BYTES);
        // 整行路径将 NaN 掩码保留在编码临时区之后，供可逆键生成复用。
        const uint32_t maskOffset = WholeBf16Row ? 12 * this->chunk_ : STREAM_NATIVE_AXIS_LIMIT * VALUE_BYTES;
        const uint32_t flagsOffset = WholeBf16Row ? maskOffset + maskBytes : STREAM_NATIVE_AXIS_LIMIT * INDEX_BYTES;
        const uint32_t scratchOffset = flagsOffset + (WholeBf16Row ? maskBytes : STREAM_NATIVE_AXIS_LIMIT / 8);
        auto mask = this->template At<uint8_t>(maskOffset);
        auto flags = this->template At<half>(flagsOffset);
        auto scratch = this->template At<half>(scratchOffset);
        if constexpr (WholeBf16Row) {
            if (mappedBf16Scores_ && this->length_ != aligned) {
                Duplicate(raw[aligned - SIMD_ALIGN_ELEMENTS], uint16_t(0), SIMD_ALIGN_ELEMENTS);
                EventSync<HardEvent::V_MTE2>();
            }
        }
        DataCopyPad(raw, this->input_[row * this->length_], {1, this->length_ * VALUE_BYTES, 0, 0, 0},
                    {false, 0, 0, 0});
        EventSync<HardEvent::MTE2_V>();
        if (!WholeBf16Row || this->length_ != aligned) {
            Duplicate(scores.template ReinterpretCast<uint32_t>(), uint32_t(0xff800000), aligned);
            PipeBarrier<PIPE_V>();
        }
        Cast(scores, raw.template ReinterpretCast<T>(), RoundMode::CAST_NONE, this->length_);
        PipeBarrier<PIPE_V>();
        // 对自身相等比较的结果取反，再归约压缩掩码，检测包括尾段在内的 NaN。
        // A2 有序 NE 比较对 NaN 返回假，因此不能直接用 NE 检测。
        Compare(mask, scores, scores, CMPMODE::EQ, aligned);
        PipeBarrier<PIPE_V>();
        if constexpr (WholeBf16Row) {
            if (mappedBf16Scores_) {
                // 在最大有限 BF16 和正无穷之间保留两个有序 FP32 编码，避免按行归约 NaN 掩码。
                constexpr int32_t infScoreBits = 0x7f7f0001;
                constexpr uint32_t nanScoreBits = 0x7f7f0080;
                auto words = scores.template ReinterpretCast<int32_t>();
                auto nanScores = this->template At<float>(this->TEMP_OFFSET * this->chunk_);
                Mins(words, words, infScoreBits, this->length_);
                Duplicate(nanScores.template ReinterpretCast<uint32_t>(), nanScoreBits, this->length_);
                PipeBarrier<PIPE_V>();
                Select(scores, mask, scores, nanScores, SELMODE::VSEL_TENSOR_TENSOR_MODE, this->length_);
                PipeBarrier<PIPE_V>();
                return true;
            }
        }
        Not(mask.template ReinterpretCast<int16_t>(), mask.template ReinterpretCast<int16_t>(), aligned / 16);
        PipeBarrier<PIPE_V>();
        Cast(flags, mask.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, aligned / 16);
        PipeBarrier<PIPE_V>();
        Abs(flags, flags, aligned / 16);
        PipeBarrier<PIPE_V>();
        auto result = this->small_.template Get<half>();
        ReduceMax(result, flags, scratch, aligned / 16, false);
        EventSync<HardEvent::V_S>();
        const bool finite = result.template ReinterpretCast<uint16_t>().GetValue(0) == 0;
        EventSync<HardEvent::S_V>();
        return finite;
    }
    __aicore__ inline void HalfMergeStage(LocalTensor<half> dst, LocalTensor<half> src, uint32_t total,
                                          uint32_t runLength, uint32_t runCount)
    {
        uint32_t fullGroups = runCount / MERGE_LIST_COUNT;
        uint32_t tailRuns = runCount % MERGE_LIST_COUNT;
        if (tailRuns == 0 && total != runCount * runLength) {
            --fullGroups;
            tailRuns = MERGE_LIST_COUNT;
        }
        uint32_t mergedCounts[MERGE_LIST_COUNT];
        if (fullGroups > 0) {
            uint16_t counts[MERGE_LIST_COUNT] = {uint16_t(runLength), uint16_t(runLength), uint16_t(runLength),
                                                 uint16_t(runLength)};
            uint32_t stride = GetSortOffset<half>(runLength);
            MrgSortSrcList<half> lists(src, src[stride], src[stride * 2], src[stride * 3]);
            MrgSort<half, false>(dst, lists, counts, mergedCounts, (1U << MERGE_LIST_COUNT) - 1, fullGroups);
        }
        uint32_t tailStart = fullGroups * MERGE_LIST_COUNT * runLength;
        if (tailStart == total) {
            return;
        }
        if (tailRuns == 1) {
            DataCopy(dst[GetSortOffset<half>(tailStart)], src[GetSortOffset<half>(tailStart)],
                     GetSortOffset<half>(total - tailStart));
            return;
        }
        uint16_t counts[MERGE_LIST_COUNT] = {0, 0, 0, 0};
        uint32_t offsets[MERGE_LIST_COUNT] = {tailStart, tailStart, tailStart, tailStart};
        for (uint32_t list = 0; list < tailRuns; ++list) {
            offsets[list] = tailStart + list * runLength;
            uint32_t remaining = total - offsets[list];
            counts[list] = remaining < runLength ? remaining : runLength;
        }
        MrgSortSrcList<half> lists(src[GetSortOffset<half>(offsets[0])], src[GetSortOffset<half>(offsets[1])],
                                   src[GetSortOffset<half>(offsets[2])], src[GetSortOffset<half>(offsets[3])]);
        MrgSort<half, false>(dst[GetSortOffset<half>(tailStart)], lists, counts, mergedCounts, (1U << tailRuns) - 1, 1);
    }

    template <typename Record>
    __aicore__ inline void MergeCompactStage(LocalTensor<Record> dst, LocalTensor<Record> src, uint32_t count,
                                             uint32_t runLength)
    {
        const uint32_t runs = (count + runLength - 1) / runLength;
        if constexpr (AscendC::IsSameType<Record, half>::value) {
            HalfMergeStage(dst, src, count, runLength, runs);
        } else {
            MergeStage(dst, src, count, runLength, runs);
        }
    }

    template <typename Record>
    __aicore__ inline void MergeCompactRuns(LocalTensor<Record> dst, LocalTensor<Record> src, uint32_t total)
    {
        constexpr uint32_t stage = COMPACT_THREE_WAY_STAGE;
        const uint32_t parts = total <= COMPACT_THREE_WAY_LIMIT ? COMPACT_THREE_WAY_COUNT : MERGE_LIST_COUNT;
        const uint32_t span = AlignUp((total + parts - 1) / parts, stage);
        uint16_t counts[MERGE_LIST_COUNT] = {0, 0, 0, 0};
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t remaining = total - part * span;
            counts[part] = static_cast<uint16_t>(remaining < span ? remaining : span);
            const uint32_t offset = GetSortOffset<Record>(part * span);
            MergeCompactStage(dst[offset], src[offset], counts[part], stage);
        }
        PipeBarrier<PIPE_V>();
        for (uint32_t part = 0; part < parts; ++part) {
            const uint32_t offset = GetSortOffset<Record>(part * span);
            MergeCompactStage(src[offset], dst[offset], counts[part], stage * MERGE_LIST_COUNT);
        }
        PipeBarrier<PIPE_V>();
        const uint32_t stride = GetSortOffset<Record>(span);
        uint32_t consumed[MERGE_LIST_COUNT];
        MrgSortSrcList<Record> lists(src, src[stride], src[2 * stride], src[(parts - 1) * stride]);
        MrgSort<Record, false>(dst, lists, counts, consumed, (1U << parts) - 1, 1);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline LocalTensor<float> HalfLocalSort(uint64_t row, uint32_t part)
    {
        uint32_t n = this->chunk_, off = contiguousRows_ ? overrideOff_ : part * n;
        uint32_t count = contiguousRows_ ?
                             overrideCount_ :
                             (off < this->length_ ? (this->length_ - off < n ? this->length_ - off : n) : 0);
        const uint32_t sortCount = contiguousRows_ ? AlignUp(count, 32U) : n;
        auto positions = this->template At<int32_t>(2 * n);
        if (carryPayload_) {
            if (count != sortCount)
                Duplicate(positions[sortCount - MERGE_SORT_RUN_ELEMENTS], int32_t(0), MERGE_SORT_RUN_ELEMENTS);
            EventSync<HardEvent::V_MTE2>();
            DataCopyPad(positions, this->inputIndex_[row * this->length_ + off], {1, count * INDEX_BYTES, 0, 0, 0},
                        {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
        } else {
            SeedPositions(positions.template ReinterpretCast<float>(), sortCount);
            Cast(positions, positions.template ReinterpretCast<float>(), RoundMode::CAST_RINT, sortCount);
            PipeBarrier<PIPE_V>();
            Adds(positions, positions, int32_t(off), sortCount);
            PipeBarrier<PIPE_V>();
        }
        auto values = this->template At<half>();
        if (count) {
            if (cachedInput_) {
                DataCopy(values.template ReinterpretCast<uint16_t>(),
                         this->template At<uint16_t>(cachedInputOffset_)[off], AlignUp(count, DMA_VALUE_ELEMENTS));
                PipeBarrier<PIPE_V>();
            } else {
                EventSync<HardEvent::V_MTE2>();
                DataCopyPad(values.template ReinterpretCast<uint16_t>(), this->input_[row * this->length_ + off],
                            {1, count * VALUE_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                EventSync<HardEvent::MTE2_V>();
            }
        }
        if (count < sortCount) {
            const uint32_t lastGroup = sortCount - MERGE_SORT_RUN_ELEMENTS;
            const uint32_t valid = count - lastGroup;
            uint64_t paddingMask[2] = {0xffffffffULL & (0xffffffffULL << valid), 0};
            Duplicate(values.template ReinterpretCast<uint16_t>()[lastGroup], uint16_t(0xfc00), paddingMask, 1, 1, 8);
            PipeBarrier<PIPE_V>();
        }
        if (!this->descending_) {
            Adds(values.template ReinterpretCast<int16_t>(), values.template ReinterpretCast<int16_t>(),
                 int16_t(-32768), count);
            PipeBarrier<PIPE_V>();
        }
        auto ping = this->template At<half>(8 * n), pong = this->template At<half>();
        for (uint32_t block = 0; block < sortCount / 32; block += 255) {
            const uint32_t repeats = sortCount / 32 - block < 255 ? sortCount / 32 - block : 255;
            Sort32(ping[GetSortOffset<half>(block * 32)], values[block * 32],
                   positions.template ReinterpretCast<uint32_t>()[block * 32], repeats);
        }
        PipeBarrier<PIPE_V>();
        uint32_t runs = sortCount / 32, len = 32;
        bool inPing = true;
        while (runs > 1) {
            if constexpr (!RankPayload) {
                if (len == COMPACT_THREE_WAY_STAGE && this->length_ >= COMPACT_THREE_WAY_FIRST_LENGTH) {
                    MergeCompactRuns(inPing ? pong : ping, inPing ? ping : pong, sortCount);
                    inPing = !inPing;
                    break;
                }
            }
            HalfMergeStage(inPing ? pong : ping, inPing ? ping : pong, sortCount, len, runs);
            PipeBarrier<PIPE_V>();
            inPing = !inPing;
            len *= 4;
            runs = (runs + 3) / 4;
        }
        return (inPing ? ping : pong).template ReinterpretCast<float>();
    }
    __aicore__ inline void NativeScores(uint32_t count)
    {
        auto score = this->template At<float>(this->SCORE_OFFSET * this->chunk_);
        auto temp = this->template At<float>(this->TEMP_OFFSET * this->chunk_);
        auto mask = this->small_.template Get<uint8_t>();
        Duplicate(score, MERGE_PADDING_SCORE, this->chunk_);
        PipeBarrier<PIPE_V>();
        Cast(score, this->template At<int16_t>(this->KEY_OFFSET * this->chunk_), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Compares<float, uint8_t>(mask, score, 0.0f, CMPMODE::LT, AlignUp(count, 128));
        Adds(temp, score, 65536.0f, count);
        PipeBarrier<PIPE_V>();
        Select(score, mask, temp, score, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        Muls(score, score, -1.0f, count);
        PipeBarrier<PIPE_V>();
    }
    // 将原始 16 位编码映射为可精确还原的 FP32 排序编码；行内存在 NaN 时所有段统一使用该表示。
    // BF16 NaN 规范化为 0x7fff，FP16 保留符号和有效载荷位。
    template <bool WholeBf16Row = false>
    __aicore__ inline void MakeRankScores(LocalTensor<uint16_t> raw, uint32_t count, uint32_t sortCount)
    {
        if constexpr (AscendC::IsSameType<T, half>::value) {
            auto magnitude = this->template At<uint16_t>(this->KEY_OFFSET * this->chunk_);
            auto scores = this->template At<float>(this->SCORE_OFFSET * this->chunk_);
            auto temp = this->template At<float>(this->TEMP_OFFSET * this->chunk_);
            if (count != sortCount) {
                Duplicate(scores[sortCount - MERGE_SORT_RUN_ELEMENTS], MERGE_PADDING_SCORE, MERGE_SORT_RUN_ELEMENTS);
            }
            Duplicate(magnitude, uint16_t(ABS_MASK), count);
            PipeBarrier<PIPE_V>();
            And(magnitude, raw, magnitude, count);
            PipeBarrier<PIPE_V>();
            Cast(scores, magnitude.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            // 原码减去绝对值编码只余符号位，按 half 转 FP32 可得到原符号的零。
            auto signs = magnitude.template ReinterpretCast<int16_t>();
            Sub(signs, raw.template ReinterpretCast<int16_t>(), signs, count);
            Mins(temp, scores, 1.0f, count);
            PipeBarrier<PIPE_V>();
            // 非零编码加上 2^23，整数间距正好是 1，低半字完整保留绝对值编码。
            Axpy(scores, temp, float(1U << 23), count);
            if (!this->descending_) {
                Adds(signs, signs, int16_t(-32768), count);
            }
            PipeBarrier<PIPE_V>();
            Cast(temp, signs.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            auto words = scores.template ReinterpretCast<int32_t>();
            Add(words, words, temp.template ReinterpretCast<int32_t>(), count);
            PipeBarrier<PIPE_V>();
            return;
        }
        if constexpr (RankPayload && AscendC::IsSameType<T, bfloat16_t>::value) {
            if (ThreePrefix || (!FourWindow && nativeBf16MergeScores_)) {
                // 两个有限 FP32 值分别编码正无穷和已规范化的 NaN。
                // 除这两个值外，BF16 原码保留在 FP32 的高 16 位。
                auto scores = this->template At<float>(this->SCORE_OFFSET * this->chunk_);
                auto sentinel = this->template At<float>(this->TEMP_OFFSET * this->chunk_);
                auto mask = this->template At<uint8_t>(12 * this->chunk_);
                const uint32_t aligned = AlignUp(count, SIMD_ALIGN_ELEMENTS);
                if (count != aligned) {
                    Duplicate(scores.template ReinterpretCast<uint32_t>()[aligned - SIMD_ALIGN_ELEMENTS],
                              uint32_t(0xff800000), SIMD_ALIGN_ELEMENTS);
                    PipeBarrier<PIPE_V>();
                }
                Cast(scores, raw.template ReinterpretCast<T>(), RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                Compare(mask, scores, scores, CMPMODE::EQ, aligned);
                PipeBarrier<PIPE_V>();
                auto words = scores.template ReinterpretCast<int32_t>();
                Mins(words, words, int32_t(0x7f7f0001), count);
                Duplicate(sentinel.template ReinterpretCast<uint32_t>(), uint32_t(0x7f7f0080), count);
                PipeBarrier<PIPE_V>();
                Select(scores, mask, scores, sentinel, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
                PipeBarrier<PIPE_V>();
                if (!this->descending_) {
                    Adds(words, words, int32_t(-2147483647 - 1), count);
                    PipeBarrier<PIPE_V>();
                }
                return;
            }
        }
        auto magnitude = this->template At<uint16_t>(this->KEY_OFFSET * this->chunk_);
        auto scores = this->template At<float>(this->SCORE_OFFSET * this->chunk_);
        auto negative = this->template At<float>(this->TEMP_OFFSET * this->chunk_);
        const uint32_t compareCount = AlignUp(count, SIMD_ALIGN_ELEMENTS);
        const uint32_t maskElements = fineCompact_ ? AlignUp(this->chunk_, SIMD_ALIGN_ELEMENTS) : this->chunk_;
        const uint32_t maskOffset = 8 * this->chunk_ + maskElements * sizeof(float);
        const uint32_t segmentMaskBytes = AlignUp(maskElements / BITS_PER_BYTE, UB_BLOCK_BYTES);
        auto nanMask = this->template At<uint8_t>(maskOffset);
        auto negativeMask = this->small_.template Get<uint8_t>();
        if constexpr (RankPayload) {
            if (contiguousRows_) {
                // 排序前记录区尾部空闲，两份掩码都放在这里。
                negativeMask = this->template At<uint8_t>(maskOffset + segmentMaskBytes);
            }
        }
        if (fineCompact_) {
            negativeMask = this->template At<uint8_t>(maskOffset + segmentMaskBytes);
        }
        if (count != sortCount || count != compareCount) {
            Duplicate(scores, MERGE_PADDING_SCORE, fineCompact_ ? compareCount : sortCount);
            PipeBarrier<PIPE_V>();
        }
        Cast(scores, raw.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Compares<float, uint8_t>(negativeMask, scores, 0.0f, CMPMODE::LT, compareCount);
        if constexpr (!WholeBf16Row && AscendC::IsSameType<T, bfloat16_t>::value) {
            if (fineCompact_ && count != compareCount) {
                PipeBarrier<PIPE_V>();
                Duplicate(negative, 0.0f, compareCount);
            }
            Duplicate(magnitude, uint16_t(ABS_MASK), count);
            PipeBarrier<PIPE_V>();
            And(magnitude, raw, magnitude, count);
            PipeBarrier<PIPE_V>();
            Cast(negative, magnitude.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, count);
            PipeBarrier<PIPE_V>();
            Compares<float, uint8_t>(nanMask, negative, float(BF16_INFINITY_BITS), CMPMODE::GT, compareCount);
        }
        // FP32 尾数低 16 位保存原始编码。负值使用负键，比较次序与绝对值编码相反。
        constexpr float mantissaBase = float(1U << 23);
        PipeBarrier<PIPE_V>();
        Adds(negative, scores, mantissaBase + 65536.0f, count);
        Adds(scores, scores, mantissaBase, count);
        PipeBarrier<PIPE_V>();
        if (this->descending_) {
            Muls(negative, negative, -1.0f, count);
        } else {
            Muls(scores, scores, -1.0f, count);
        }
        PipeBarrier<PIPE_V>();
        Select(scores, negativeMask, negative, scores, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            constexpr float canonical = mantissaBase + float(ABS_MASK);
            Duplicate(negative, this->descending_ ? canonical : -canonical, count);
            PipeBarrier<PIPE_V>();
            Select(scores, nanMask, negative, scores, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
            PipeBarrier<PIPE_V>();
        }
        // 带原始索引的归并将两种零编码为数值相等的 FP32 零，排序时保留输入次序。
        if constexpr (!AscendC::IsSameType<T, bfloat16_t>::value || WholeBf16Row) {
            Duplicate(magnitude, uint16_t(ABS_MASK), count);
            PipeBarrier<PIPE_V>();
            And(magnitude, raw, magnitude, count);
            PipeBarrier<PIPE_V>();
        }
        Cast(negative, magnitude.template ReinterpretCast<int16_t>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        Compares<float, uint8_t>(negativeMask, negative, 0.0f, CMPMODE::EQ, compareCount);
        PipeBarrier<PIPE_V>();
        // 两种输入类型的零都使用第 15 位记录符号，按 half 转换可直接保留零符号。
        Cast(negative, raw.template ReinterpretCast<half>(), RoundMode::CAST_NONE, count);
        PipeBarrier<PIPE_V>();
        if (!this->descending_) {
            Adds(negative.template ReinterpretCast<int32_t>(), negative.template ReinterpretCast<int32_t>(),
                 int32_t(-2147483647 - 1), count);
            PipeBarrier<PIPE_V>();
        }
        Select(scores, negativeMask, negative, scores, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void UnpackCarriedRecords(LocalTensor<uint16_t> values, LocalTensor<uint32_t> tokens,
                                                LocalTensor<float> records, uint32_t count)
    {
        uint64_t selected = 0;
        if constexpr (RankPayload && AscendC::IsSameType<T, bfloat16_t>::value) {
            if (ThreePrefix || (!FourWindow && nativeBf16MergeScores_)) {
                GatherMask(tokens, records.template ReinterpretCast<uint32_t>(), uint8_t(2), true, 2 * count,
                           {1, 1, 0, 0}, selected);
                PipeBarrier<PIPE_V>();
                auto words = records.template ReinterpretCast<int32_t>();
                if (!this->descending_) {
                    Adds(words, words, int32_t(-2147483647 - 1), 2 * count);
                    PipeBarrier<PIPE_V>();
                }
                // 高 16 位直接恢复原码，两个特殊值用低 16 位携带的差值恢复。
                Muls(words, words, int32_t(65537), 2 * count);
                PipeBarrier<PIPE_V>();
                GatherMask(values, records.template ReinterpretCast<uint16_t>(), uint8_t(4), true, 4 * count,
                           {1, 1, 0, 0}, selected);
                PipeBarrier<PIPE_V>();
                return;
            }
        }
        // 每条记录含低 16 位原始编码和高 32 位索引，两路按实际项数提取。
        GatherMask(values, records.template ReinterpretCast<uint16_t>(), uint8_t(3), true, 4 * count, {1, 1, 0, 0},
                   selected);
        PipeBarrier<PIPE_V>();
        if (DIRECT_RANK_RECORDS || rankValues_) {
            // 低半字保留非零编码。把分数符号还原到值的第 15 位，同时复原负零。
            auto signs = tokens.template ReinterpretCast<uint16_t>();
            GatherMask(signs, records.template ReinterpretCast<uint16_t>(), uint8_t(4), true, 4 * count, {1, 1, 0, 0},
                       selected);
            PipeBarrier<PIPE_V>();
            ShiftRight(signs, signs, uint16_t(15), count);
            PipeBarrier<PIPE_V>();
            ShiftLeft(signs, signs, uint16_t(15), count);
            PipeBarrier<PIPE_V>();
            if (!this->descending_) {
                Adds(signs.template ReinterpretCast<int16_t>(), signs.template ReinterpretCast<int16_t>(),
                     int16_t(-32768), count);
                PipeBarrier<PIPE_V>();
            }
            Or(values, values, signs, count);
            PipeBarrier<PIPE_V>();
        }
        GatherMask(tokens, records.template ReinterpretCast<uint32_t>(), uint8_t(2), true, 2 * count, {1, 1, 0, 0},
                   selected);
        PipeBarrier<PIPE_V>();
    }

    template <bool WholeBf16Row = false>
    __aicore__ inline LocalTensor<float> NativeLocalSort(uint64_t row, uint32_t part, bool localPositions = false,
                                                         bool publish = true)
    {
        uint32_t off = (DIRECT_RANK_RECORDS || contiguousRows_) ? overrideOff_ : part * this->chunk_;
        uint32_t count = row < this->rows_ && off < this->length_ ?
                             (this->length_ - off < this->chunk_ ? this->length_ - off : this->chunk_) :
                             0;
        if (DIRECT_RANK_RECORDS || contiguousRows_)
            count = overrideCount_;
        const uint32_t sortCount = (DIRECT_RANK_RECORDS || contiguousRows_) ? AlignUp(count, 32U) : this->chunk_;
        if (!DIRECT_RANK_RECORDS && count && cachedScores_ && nativeValues_) {
            auto score = this->template At<float>(this->SCORE_OFFSET * this->chunk_);
            if (!WholeBf16Row || !mappedBf16Scores_) {
                DataCopy(score, this->template At<float>(cachedInputOffset_)[off], sortCount);
            }
            PipeBarrier<PIPE_V>();
            if (!this->descending_) {
                Adds(score.template ReinterpretCast<int32_t>(), score.template ReinterpretCast<int32_t>(),
                     int32_t(-2147483647 - 1), count);
                PipeBarrier<PIPE_V>();
            }
        } else if (count) {
            auto raw = this->template At<uint16_t>();
            // BF16 整行路径的 NaN 检测已将原值放到 arena 首地址。
            if constexpr (!WholeBf16Row) {
                if (!DIRECT_RANK_RECORDS && cachedInput_) {
                    auto cached = this->template At<uint16_t>(cachedInputOffset_)[off];
                    if (rankValues_) {
                        raw = cached;
                    } else {
                        DataCopy(raw, cached, AlignUp(count, DMA_VALUE_ELEMENTS));
                        PipeBarrier<PIPE_V>();
                    }
                } else {
                    DataCopyPad(this->template At<uint16_t>(), this->input_[row * this->length_ + off],
                                {1, count * VALUE_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                    EventSync<HardEvent::MTE2_V>();
                }
            }
            if (DIRECT_RANK_RECORDS || rankValues_) {
                MakeRankScores<WholeBf16Row>(raw, count, sortCount);
            } else if (nativeValues_) {
                auto score = this->template At<float>(this->SCORE_OFFSET * this->chunk_);
                Duplicate(score.template ReinterpretCast<uint32_t>(), uint32_t(0xff800000), sortCount);
                PipeBarrier<PIPE_V>();
                Cast(score, this->template At<T>(), RoundMode::CAST_NONE, count);
                PipeBarrier<PIPE_V>();
                if (!this->descending_) {
                    Adds(score.template ReinterpretCast<int32_t>(), score.template ReinterpretCast<int32_t>(),
                         int32_t(-2147483647 - 1), count);
                    PipeBarrier<PIPE_V>();
                }
            } else {
                this->MakeKeys(count);
                NativeScores(count);
            }
        } else {
            Duplicate(this->template At<float>(this->SCORE_OFFSET * this->chunk_), MERGE_PADDING_SCORE, sortCount);
            PipeBarrier<PIPE_V>();
        }
        // 排序编码生成后，原始输入和键所在区域可复用。
        auto positions = this->template At<int32_t>();
        if (DIRECT_RANK_RECORDS || carryPayload_) {
            if (count != sortCount) {
                Duplicate(positions[sortCount - MERGE_SORT_RUN_ELEMENTS], int32_t(0), MERGE_SORT_RUN_ELEMENTS);
            }
            EventSync<HardEvent::V_MTE2>();
            DataCopyPad(positions, this->inputIndex_[row * this->length_ + off], {1, count * INDEX_BYTES, 0, 0, 0},
                        {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
        } else {
            SeedPositions(positions.template ReinterpretCast<float>(), sortCount);
            PipeBarrier<PIPE_V>();
            Adds(positions.template ReinterpretCast<float>(), positions.template ReinterpretCast<float>(),
                 localPositions ? 0.0f : float(int32_t(off)), sortCount);
            PipeBarrier<PIPE_V>();
            Cast(positions, positions.template ReinterpretCast<float>(), RoundMode::CAST_RINT, sortCount);
            PipeBarrier<PIPE_V>();
        }
        auto ping = this->template At<float>(8 * this->chunk_);
        // Sort32 已消费编码和位置，其 8*N 字节区域可复用为 MrgSort 的另一端；缓冲区共需 16*N 字节。
        auto pong = this->template At<float>();
        for (uint32_t block = 0; block < sortCount / 32; block += 255) {
            const uint32_t remain = sortCount / 32 - block;
            Sort32(ping[GetSortOffset<float>(block * 32)],
                   this->template At<float>(this->SCORE_OFFSET * this->chunk_)[block * 32],
                   positions.template ReinterpretCast<uint32_t>()[block * 32], remain < 255 ? remain : 255);
        }
        PipeBarrier<PIPE_V>();
        uint32_t runs = sortCount / MERGE_SORT_RUN_ELEMENTS, runLength = MERGE_SORT_RUN_ELEMENTS;
        bool inPing = true;
        while (runs > 1) {
            if constexpr (!RankPayload) {
                if (runLength == COMPACT_THREE_WAY_STAGE && this->length_ >= COMPACT_THREE_WAY_FIRST_LENGTH) {
                    MergeCompactRuns(inPing ? pong : ping, inPing ? ping : pong, sortCount);
                    inPing = !inPing;
                    break;
                }
            }
            MergeStage(inPing ? pong : ping, inPing ? ping : pong, sortCount, runLength, runs);
            PipeBarrier<PIPE_V>();
            inPing = !inPing;
            runLength *= MERGE_LIST_COUNT;
            runs = (runs + MERGE_LIST_COUNT - 1) / MERGE_LIST_COUNT;
        }
        if (publish) {
            EventSync<HardEvent::V_MTE3>();
            DataCopy(this->pingGm_[off * MERGE_PROPOSAL_ELEMENTS], inPing ? ping : pong,
                     this->chunk_ * MERGE_PROPOSAL_ELEMENTS);
            PipeBarrier<PIPE_ALL>();
        }
        return inPing ? ping : pong;
    }

    __aicore__ inline void ProcessPackedCooperativeRow(uint64_t row, uint32_t packedBytes, uint32_t prefix)
    {
        if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
            nativeBf16MergeScores_ = prefix != 0;
        }
        // 各核只从 GM 读取自己负责的输入段。
        cachedInput_ = false;
        const uint32_t first = lane_ * span_;
        const uint32_t remaining = this->length_ - first;
        const uint32_t count = remaining < span_ ? remaining : span_;
        nativeValues_ = false;
        rankValues_ = true;
        carryPayload_ = true;
        halfRecords_ = false;
        overrideOff_ = first;
        overrideCount_ = count;
        SortRun(row, lane_);
        SyncAll();
        if (lane_ > (prefix != 0 ? 1U : 0U)) {
            return;
        }

        if (prefix != 0) {
            MergePrefixAndRemainder(row, prefix);
            return;
        }

        // 各核已经发布一段有序记录。合并核可连续搬入整行，再直接解包。
        auto input = this->template At<float>();
        auto output = this->template At<float>(packedBytes);
        DataCopyPad(input, positions_[0], {1, this->length_ * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
        EventSync<HardEvent::MTE2_V>();
        const uint16_t full = static_cast<uint16_t>(span_);
        const uint16_t tail = static_cast<uint16_t>(this->length_ - span_ * (this->fanout_ - 1));
        const uint32_t stride = span_ * MERGE_PROPOSAL_ELEMENTS;
        uint16_t lengths[4] = {full, full, full, tail};
        if (this->fanout_ == 3) {
            lengths[2] = tail;
            lengths[3] = 0;
        }
        const uint32_t fourth = this->fanout_ == 4 ? 3 * stride : 0;
        MrgSortSrcList<float> lists(input, input[stride], input[2 * stride], input[fourth]);
        uint32_t used[4];
        MrgSort<float, false>(output, lists, lengths, used, (1U << this->fanout_) - 1, 1);
        PipeBarrier<PIPE_V>();

        WritePackedOutput(row, 0, this->length_, output);
    }

    template <bool ShortRuns = false>
    __aicore__ inline void MergePrefixAndRemainder(uint64_t row, uint32_t prefix)
    {
        auto records = this->template At<float>();
        LocalTensor<float> lists[4] = {records, records, records, records};
        uint16_t lengths[4] = {};
        uint32_t used[4] = {};
        const uint32_t lanes = ThreePrefix ? THREE_PREFIX_LANES : this->fanout_;
        for (uint32_t p = 0; p < lanes; ++p) {
            lists[p] = records[p * prefix * MERGE_PROPOSAL_ELEMENTS];
            lengths[p] = prefix;
            DataCopyPad(lists[p], positions_[0][p * span_ * MERGE_PROPOSAL_ELEMENTS],
                        {1, prefix * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
        }
        EventSync<HardEvent::MTE2_V>();
        auto output = records[lanes * prefix * MERGE_PROPOSAL_ELEMENTS];
        MrgSortSrcList<float> heads(lists[0], lists[1], lists[2], lists[3]);
        MrgSort<float, true>(output, heads, lengths, used, (1U << lanes) - 1, 1);
        PipeBarrier<PIPE_V>();
        uint32_t written = 0;
        for (uint32_t p = 0; p < lanes; ++p) {
            written += used[p];
        }
        if (lane_ == 0) {
            WritePackedOutput(row, 0, written, output);
            return;
        }

        if constexpr (!ShortRuns) {
            if (ThreePrefix || span_ == NATIVE_MERGE_RUN_ELEMENTS ||
                (RankPayload && span_ > NATIVE_MERGE_RUN_ELEMENTS)) {
                if constexpr (RankPayload && AscendC::IsSameType<T, half>::value) {
                    const bool hasFullRun = used[0] == 0 || used[1] == 0 ||
                                            (this->length_ == lanes * span_ && used[2] == 0);
                    if (lanes == 3 && span_ == NATIVE_MERGE_RUN_ELEMENTS && hasFullRun) {
                        MergeFullRunTail<true>(row, written, used);
                        return;
                    }
                }
                MergeFullRunTail<false>(row, written, used);
                return;
            }
        }
        // 两核得到同一组硬件消费计数。第二核只处理未消费的尾段，直接写到输出后半段。
        EventSync<HardEvent::V_MTE2>();
        uint32_t storage = 0, active = 0;
        constexpr uint32_t alignment = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        for (uint32_t p = 0; p < lanes; ++p) {
            const uint32_t size = p + 1 == lanes ? this->length_ - p * span_ : span_;
            const uint32_t remain = size - used[p];
            if (remain != 0) {
                lists[active] = records[storage * MERGE_PROPOSAL_ELEMENTS];
                lengths[active] = remain;
                DataCopyPad(lists[active], positions_[0][(p * span_ + used[p]) * MERGE_PROPOSAL_ELEMENTS],
                            {1, remain * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                storage += AlignUp(remain, alignment);
                ++active;
            }
        }
        for (uint32_t p = active; p < MERGE_LIST_COUNT; ++p) {
            lists[p] = records;
            lengths[p] = 0;
        }
        output = records[storage * MERGE_PROPOSAL_ELEMENTS];
        EventSync<HardEvent::MTE2_V>();
        MrgSortSrcList<float> tails(lists[0], lists[1], lists[2], lists[3]);
        MrgSort<float, false>(output, tails, lengths, used, (1U << active) - 1, 1);
        PipeBarrier<PIPE_V>();
        WritePackedOutput(row, written, this->length_ - written, output);
    }

    template <bool ReuseWindows>
    __aicore__ inline void MergeFullRunTail(uint64_t row, uint32_t written, const uint32_t prefixUsed[4])
    {
        auto records = this->template At<float>();
        LocalTensor<float> lists[4];
        uint16_t lengths[4] = {};
        uint32_t used[4] = {};
        const uint32_t lanes = ThreePrefix ? THREE_PREFIX_LANES : this->fanout_;
        uint32_t consumed[4] = {};
        uint32_t inputOffsets[4] = {};
        uint32_t retained = 0;
        for (uint32_t p = 0; p < lanes; ++p) {
            consumed[p] = prefixUsed[p];
        }
        constexpr uint32_t alignment = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        while (written < this->length_) {
            EventSync<HardEvent::V_MTE2>();
            uint32_t storage = 0, active = 0, total = 0;
            uint32_t source[4] = {};
            bool allRecords = true;
            for (uint32_t p = 0; p < lanes; ++p) {
                const uint32_t size = p + 1 == lanes ? this->length_ - p * span_ : span_;
                const uint32_t remain = size - consumed[p];
                if (remain != 0) {
                    // 硬件 MrgSort 的单路长度小于 4096。前缀未消费这一路时先留出最后 4 项。
                    constexpr uint32_t maxCount = NATIVE_MERGE_RUN_ELEMENTS - alignment;
                    const uint32_t count = remain < NATIVE_MERGE_RUN_ELEMENTS ? remain : maxCount;
                    allRecords &= count == remain;
                    uint32_t offset = storage;
                    if constexpr (ReuseWindows) {
                        // 保留窗口时仍按有序段编号访问原来的 UB 区间。
                        offset = retained != 0 ? inputOffsets[p] : storage;
                        inputOffsets[p] = offset;
                    }
                    lists[active] = records[offset * MERGE_PROPOSAL_ELEMENTS];
                    source[active] = p;
                    lengths[active++] = count;
                    if (!ReuseWindows || (retained & (1U << p)) == 0) {
                        DataCopyPad(lists[active - 1],
                                    positions_[0][(p * span_ + consumed[p]) * MERGE_PROPOSAL_ELEMENTS],
                                    {1, count * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                    }
                    storage = offset + AlignUp(count, alignment);
                    total += count;
                }
            }
            if constexpr (ReuseWindows) {
                if (active == 1) {
                    // 最后一路已有序，可以直接解包完整余段，含窗口外最多 4 项。
                    const uint32_t p = source[0];
                    const uint32_t size = p + 1 == lanes ? this->length_ - p * span_ : span_;
                    const uint32_t remain = size - consumed[p];
                    if (remain > total) {
                        DataCopyPad(lists[0][total * MERGE_PROPOSAL_ELEMENTS],
                                    positions_[0][(p * span_ + consumed[p] + total) * MERGE_PROPOSAL_ELEMENTS],
                                    {1, (remain - total) * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                    }
                    const uint32_t scratchOffset = (inputOffsets[p] + AlignUp(remain, alignment)) *
                                                   MERGE_PROPOSAL_BYTES;
                    EventSync<HardEvent::MTE2_V>();
                    WritePackedOutput(row, written, remain, lists[0], scratchOffset);
                    return;
                }
            }
            for (uint32_t p = active; p < MERGE_LIST_COUNT; ++p) {
                lists[p] = records;
                lengths[p] = 0;
            }
            const uint32_t unpackBytes = PackedOutputScratchBytes(total);
            const uint32_t inputBytes = storage * MERGE_PROPOSAL_BYTES;
            const uint32_t outputOffset = inputBytes > unpackBytes ? inputBytes : unpackBytes;
            auto output = this->template At<float>(outputOffset);
            EventSync<HardEvent::MTE2_V>();
            MrgSortSrcList<float> tails(lists[0], lists[1], lists[2], lists[3]);
            uint32_t count = total;
            if (active == 1) {
                DataCopy(output, lists[0], AlignUp(total, alignment) * MERGE_PROPOSAL_ELEMENTS);
                consumed[source[0]] += total;
            } else if (allRecords) {
                MrgSort<float, false>(output, tails, lengths, used, (1U << active) - 1, 1);
            } else {
                MrgSort<float, true>(output, tails, lengths, used, (1U << active) - 1, 1);
                count = 0;
                for (uint32_t p = 0; p < active; ++p) {
                    consumed[source[p]] += used[p];
                    count += used[p];
                }
            }
            PipeBarrier<PIPE_V>();
            uint32_t scratchOffset = 0;
            if constexpr (ReuseWindows) {
                retained = 0;
                const uint32_t outputEnd = outputOffset + AlignUp(count, alignment) * MERGE_PROPOSAL_BYTES;
                if (!allRecords && active > 1 && outputEnd + PackedOutputScratchBytes(count) <= arenaBytes_) {
                    for (uint32_t p = 0; p < active; ++p) {
                        if (used[p] == 0) {
                            retained |= 1U << source[p];
                        }
                    }
                    // 将解包区放在有效输出之后，留住未消费的输入窗口。
                    if (retained != 0) {
                        scratchOffset = outputEnd;
                    }
                }
            }
            WritePackedOutput(row, written, count, output, scratchOffset);
            written += count;
        }
    }

    static constexpr uint32_t PACKED_OUTPUT_EMIT = 6144;

    __aicore__ inline static uint32_t PackedOutputScratchBytes(uint32_t count)
    {
        const uint32_t emit = count < PACKED_OUTPUT_EMIT ? count : PACKED_OUTPUT_EMIT;
        return AlignUp(emit, DMA_VALUE_ELEMENTS) * VALUE_BYTES + AlignUp(emit * INDEX_BYTES, UB_BLOCK_BYTES);
    }

    __aicore__ inline void WritePackedOutput(uint64_t row, uint32_t start, uint32_t count, LocalTensor<float> output,
                                             uint32_t scratchOffset = 0)
    {
        const uint32_t emit = count < PACKED_OUTPUT_EMIT ? count : PACKED_OUTPUT_EMIT;
        // 值的尾部补齐到 DMA 块边界供索引区对齐。
        auto values = this->template At<uint16_t>(scratchOffset);
        auto tokens = this->template At<uint32_t>(scratchOffset + AlignUp(emit, DMA_VALUE_ELEMENTS) * VALUE_BYTES);
        for (uint32_t i = 0; i < count; i += emit) {
            const uint32_t rest = count - i;
            const uint32_t size = rest < emit ? rest : emit;
            if (i != 0) {
                EventSync<HardEvent::MTE3_V>();
            }
            UnpackCarriedRecords(values, tokens, output[i * MERGE_PROPOSAL_ELEMENTS], size);
            EventSync<HardEvent::V_MTE3>();
            const uint64_t out = row * this->length_ + start + i;
            DataCopyPad(this->output_[out], values, {1, size * VALUE_BYTES, 0, 0, 0});
            DataCopyPad(this->outputIndex_[out], tokens.template ReinterpretCast<int32_t>(),
                        {1, size * INDEX_BYTES, 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteThreeWholeOutput(uint64_t row, LocalTensor<float> output)
    {
        const uint32_t length = this->length_;
        const uint32_t emit = AlignUp((length + 1) / 2, DMA_VALUE_ELEMENTS);
        const uint32_t scratchBytes = PackedOutputScratchBytes(emit);
        // 归并完成后输入记录可以复用为两份解包区，第二份解包与第一份写回重叠。
        for (uint32_t start = 0; start < length; start += emit) {
            const uint32_t count = start == 0 ? emit : length - start;
            const uint32_t offset = start == 0 ? 0 : scratchBytes;
            auto values = this->template At<uint16_t>(offset);
            auto tokens = this->template At<uint32_t>(offset + emit * VALUE_BYTES);
            UnpackCarriedRecords(values, tokens, output[start * MERGE_PROPOSAL_ELEMENTS], count);
            EventSync<HardEvent::V_MTE3>();
            const uint64_t out = row * length + start;
            DataCopyPad(this->output_[out], values, {1, count * VALUE_BYTES, 0, 0, 0});
            DataCopyPad(this->outputIndex_[out], tokens.template ReinterpretCast<int32_t>(),
                        {1, count * INDEX_BYTES, 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void SortRun(uint64_t row, uint32_t part)
    {
        auto sorted = !DIRECT_RANK_RECORDS && halfRecords_ ? HalfLocalSort(row, part) :
                                                             NativeLocalSort(row, part, false, false);
        EventSync<HardEvent::V_MTE3>();
        if (DIRECT_RANK_RECORDS || contiguousRows_)
            DataCopyPad(positions_[0][2 * overrideOff_], sorted, {1, overrideCount_ * 8, 0, 0, 0});
        else
            DataCopy(positions_[0][2 * part * this->chunk_], sorted, 2 * this->chunk_);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Merge(uint64_t row, uint32_t source, uint32_t start, uint32_t run, uint32_t lists,
                                 bool final)
    {
        const uint32_t end = FourWindow ? this->length_ : (contiguousRows_ ? mergeEnd_ : total_);
        const uint32_t groupCount = FourWindow || end - start < run * lists ? end - start : run * lists;
        const bool useCooperativeWindow = FourWindow ||
                                          (RankPayload && contiguousRows_ && this->fanout_ > 1 && this->rows_ >= 5 &&
                                           this->length_ <= 5 * NATIVE_MERGE_RUN_ELEMENTS);
        constexpr uint32_t maxWindow = 3968; // MrgSort 单路的长度上限为 4095 项。
        const uint32_t windowLimit = NATIVE_MERGE_ARENA_BYTES / (2 * lists * MERGE_PROPOSAL_BYTES) /
                                     SIMD_ALIGN_ELEMENTS * SIMD_ALIGN_ELEMENTS;
        const uint32_t window = !FourWindow && this->fanout_ == 1 ?
                                    2432 :
                                    (useCooperativeWindow ? (windowLimit < maxWindow ? windowLimit : maxWindow) : 2688);
        const uint32_t packedInput = AlignUp(groupCount, UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES) * MERGE_PROPOSAL_BYTES;
        const uint32_t emitAlignment = rankValues_ || halfRecords_ ? UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES :
                                                                     MERGE_SORT_RUN_ELEMENTS;
        const uint32_t packedOutput = AlignUp(groupCount, emitAlignment) * MERGE_PROPOSAL_BYTES;
        const bool packedWholeRow = !FourWindow && useCooperativeWindow && final && groupCount == this->length_ &&
                                    run <= maxWindow &&
                                    groupCount >= (NATIVE_MERGE_RUN_ELEMENTS * 12) / MERGE_PROPOSAL_BYTES &&
                                    packedInput + packedOutput <= arenaBytes_;
        const uint32_t stride = packedWholeRow ? run : window;
        const uint32_t outputOffset = packedWholeRow ? packedInput :
                                                       (useCooperativeWindow ? lists : MERGE_LIST_COUNT) * window *
                                                           MERGE_PROPOSAL_BYTES;
        const uint32_t scratch = !FourWindow && this->fanout_ == 1 ? window * 8 * 8 : 0;
        uint32_t consumed[4] = {0, 0, 0, 0}, written = 0;
        auto v = this->template At<float>();
        auto vo = this->template At<float>(outputOffset);
        const bool fourWayFinalWindow = useCooperativeWindow && final && !packedWholeRow && lists == MERGE_LIST_COUNT;
        const bool canPackTail = !FourWindow && fourWayFinalWindow && this->fanout_ == MERGE_PAIR_LIST_COUNT;
        constexpr uint32_t recordAlignment = UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES;
        // 双核 BF16 和四核末级均可复用未消费的窗口，解包区复用唯一已读完的窗口。
        const bool keepWindows = FourWindow ||
                                 (fourWayFinalWindow && rankValues_ &&
                                  (this->fanout_ == MERGE_LIST_COUNT || (this->fanout_ == MERGE_PAIR_LIST_COUNT &&
                                                                         AscendC::IsSameType<T, bfloat16_t>::value)) &&
                                  NATIVE_MERGE_RUN_ELEMENTS * VALUE_BYTES + window * INDEX_BYTES <=
                                      window * MERGE_PROPOSAL_BYTES);
        uint32_t retainedWindows = 0;
        while (written < groupCount) {
            bool packTail = false;
            if (canPackTail && written != 0 &&
                AlignUp(groupCount - written, emitAlignment) * MERGE_PROPOSAL_BYTES <= arenaBytes_ - outputOffset) {
                uint32_t packedRecords = 0;
                uint32_t longest = 0;
                for (uint32_t p = 0; p < lists; ++p) {
                    const uint32_t length = end - start - p * run < run ? end - start - p * run : run;
                    const uint32_t remain = length - consumed[p];
                    packedRecords += AlignUp(remain, recordAlignment);
                    if (remain > longest)
                        longest = remain;
                }
                // 各路余量共享输入区。整批装下时，用非挂起归并避免重复读取尚未消费的记录。
                packTail = longest > window && longest < NATIVE_MERGE_RUN_ELEMENTS &&
                           packedRecords * MERGE_PROPOSAL_BYTES <= outputOffset;
            }
            uint32_t offsets[4] = {0, 0, 0, 0};
            uint32_t packedOffset = 0;
            uint16_t counts[4] = {0, 0, 0, 0};
            uint32_t ids[4], active = 0;
            bool mergeWholeRuns = true;
            if (packedWholeRow) {
                // 有序段在 GM 中连续。一次搬入后按段首地址构造归并输入。
                DataCopyPad(v, positions_[source][2 * start], {1, groupCount * MERGE_PROPOSAL_BYTES, 0, 0, 0},
                            {false, 0, 0, 0});
            }
            for (uint32_t p = 0; p < lists; ++p) {
                const uint32_t length = end - start - p * run < run ? end - start - p * run : run;
                const uint32_t remain = length - consumed[p];
                if (remain) {
                    counts[active] = packedWholeRow || packTail || remain < window ? remain : window;
                    if (counts[active] < remain)
                        mergeWholeRuns = false;
                    ids[active] = p;
                    offsets[active] = packTail ? packedOffset : (keepWindows ? p : active) * stride;
                    if (!packedWholeRow && (packTail || (retainedWindows & (1U << p)) == 0)) {
                        DataCopyPad(v[offsets[active] * MERGE_PROPOSAL_ELEMENTS],
                                    positions_[source][2 * (start + p * run + consumed[p])],
                                    {1, uint32_t(counts[active]) * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                    }
                    if (packTail)
                        packedOffset += AlignUp(remain, recordAlignment);
                    ++active;
                }
            }
            EventSync<HardEvent::MTE2_V>();
            uint32_t used[4] = {0, 0, 0, 0};
            if (active > 1) {
                const uint32_t first = keepWindows ? offsets[0] * MERGE_PROPOSAL_ELEMENTS : 0;
                const uint32_t second = offsets[1] * MERGE_PROPOSAL_ELEMENTS;
                const uint32_t third = offsets[2] * MERGE_PROPOSAL_ELEMENTS;
                const uint32_t fourth = offsets[3] * MERGE_PROPOSAL_ELEMENTS;
                MrgSortSrcList<float> vl(v[first], v[second], v[third], v[fourth]);
                if (!FourWindow && halfRecords_) {
                    auto h = v.template ReinterpretCast<half>();
                    auto o = vo.template ReinterpretCast<half>();
                    MrgSortSrcList<half> hl(h[first * 2], h[second * 2], h[third * 2], h[fourth * 2]);
                    if (mergeWholeRuns)
                        MrgSort<half, false>(o, hl, counts, used, (1U << active) - 1, 1);
                    else
                        MrgSort<half, true>(o, hl, counts, used, (1U << active) - 1, 1);
                } else {
                    if (mergeWholeRuns)
                        MrgSort<float, false>(vo, vl, counts, used, (1U << active) - 1, 1);
                    else
                        MrgSort<float, true>(vo, vl, counts, used, (1U << active) - 1, 1);
                }
                if (mergeWholeRuns) {
                    // 输入段均已完整搬入 UB，非挂起归并一次消费所有记录。
                    for (uint32_t l = 0; l < active; ++l)
                        used[l] = counts[l];
                }
            } else {
                used[0] = counts[0];
                const uint32_t first = keepWindows ? offsets[0] * MERGE_PROPOSAL_ELEMENTS : 0;
                DataCopy(vo, v[first], AlignUp(uint32_t(counts[0]), 4) * 2);
            }
            PipeBarrier<PIPE_V>();
            uint32_t count = 0;
            for (uint32_t l = 0; l < active; ++l) {
                count += used[l];
                consumed[ids[l]] += used[l];
            }
            uint32_t emitScratch = scratch;
            retainedWindows = 0;
            if (keepWindows && !packTail && !mergeWholeRuns && active > 1 && count <= window) {
                uint32_t untouched = 0;
                uint32_t exhausted = MERGE_LIST_COUNT;
                for (uint32_t l = 0; l < active; ++l) {
                    if (used[l] == 0) {
                        untouched |= 1U << ids[l];
                    } else if (used[l] == count && used[l] == counts[l]) {
                        exhausted = l;
                    }
                }
                if (exhausted != MERGE_LIST_COUNT) {
                    // 用已消费完的唯一窗口解包，其他路未读记录继续留在原输入区。
                    emitScratch = offsets[exhausted] * MERGE_PROPOSAL_BYTES;
                    retainedWindows = untouched;
                }
            }
            uint32_t off = start + written;
            EventSync<HardEvent::V_MTE3>();
            if (!FourWindow &&
                !(contiguousRows_ && final && (nativeValues_ || rankValues_) && (this->fanout_ == 1 || carryPayload_)))
                DataCopyPad(positions_[1 - source][2 * off], vo, {1, count * 8, 0, 0, 0});
            if (FourWindow || (final && (nativeValues_ || rankValues_))) {
                const bool rankWideEmit = rankValues_ && this->fanout_ > 1;
                constexpr uint32_t packedEmit = 6144;
                constexpr uint32_t carriedBytes = INDEX_BYTES + VALUE_BYTES;
                const uint32_t emit = FourWindow ? NATIVE_MERGE_RUN_ELEMENTS :
                                      packedWholeRow && rankWideEmit && outputOffset >= packedEmit * carriedBytes ?
                                                   packedEmit :
                                                   (halfRecords_ || rankWideEmit ? NATIVE_MERGE_RUN_ELEMENTS :
                                                                                   (this->fanout_ == 1 ? 3072 : 2048));
                const uint32_t tokenOffset = emit *
                                             (FourWindow || halfRecords_ || rankValues_ ? VALUE_BYTES : sizeof(float));
                auto token = this->template At<uint32_t>(emitScratch + tokenOffset);
                for (uint32_t at = 0; at < count && off + at < this->length_; at += emit) {
                    uint32_t n = count - at < emit ? count - at : emit;
                    if (this->length_ - off - at < n)
                        n = this->length_ - off - at;
                    uint32_t valueOffset = emitScratch;
                    if (FourWindow || halfRecords_ || rankValues_) {
                        auto value = this->template At<uint16_t>(emitScratch);
                        UnpackCarriedRecords(value, token, vo[2 * at], n);
                        if (!FourWindow && halfRecords_ && !this->descending_)
                            Adds(value.template ReinterpretCast<int16_t>(), value.template ReinterpretCast<int16_t>(),
                                 int16_t(-32768), n);
                    } else {
                        auto value = this->template At<float>(emitScratch);
                        Extract(value, token, vo[2 * at], AlignUp(n, 32) / 32);
                        PipeBarrier<PIPE_V>();
                        if (!this->descending_) {
                            Adds(value.template ReinterpretCast<int32_t>(), value.template ReinterpretCast<int32_t>(),
                                 int32_t(-2147483647 - 1), n);
                            PipeBarrier<PIPE_V>();
                        }
                        valueOffset = emitScratch + tokenOffset + emit * INDEX_BYTES;
                        Cast(this->template At<T>(valueOffset), value, RoundMode::CAST_RINT, n);
                        PipeBarrier<PIPE_V>();
                    }
                    EventSync<HardEvent::V_MTE3>();
                    DataCopyPad(this->output_[row * this->length_ + off + at], this->template At<uint16_t>(valueOffset),
                                {1, n * 2, 0, 0, 0});
                    if (FourWindow || carryPayload_) {
                        DataCopyPad(this->outputIndex_[row * this->length_ + off + at],
                                    token.template ReinterpretCast<int32_t>(), {1, n * INDEX_BYTES, 0, 0, 0});
                    } else if (contiguousRows_ && this->fanout_ == 1) {
                        DataCopyPad(compactRecords_[1 - source][off + at], token, {1, n * 4, 0, 0, 0});
                    }
                    EventSync<HardEvent::MTE3_V>();
                }
            }
            PipeBarrier<PIPE_ALL>();
            written += count;
        }
    }
    // 长行切片需同时检查上下界；N <= 65536 时保留双切片的单次比较路径。
    __aicore__ inline void SliceMask(LocalTensor<uint32_t> positions, LocalTensor<uint8_t> masks, uint32_t base,
                                     uint32_t size, uint32_t count)
    {
        auto upperMask = this->small_.template Get<uint8_t>()[512];
        union {
            uint32_t i;
            float f;
        } lower, upper;
        lower.i = base;
        upper.i = base + size;
        const uint32_t aligned = AlignUp(count, 128);
        Compares<float, uint8_t>(masks, positions.template ReinterpretCast<float>(), lower.f, CMPMODE::GE, aligned);
        Compares<float, uint8_t>(upperMask, positions.template ReinterpretCast<float>(), upper.f, CMPMODE::LT, aligned);
        PipeBarrier<PIPE_V>();
        And(masks.template ReinterpretCast<uint16_t>(), masks.template ReinterpretCast<uint16_t>(),
            upperMask.template ReinterpretCast<uint16_t>(), aligned / 16);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void GatherLongValues(uint64_t row, uint32_t source, uint32_t batch, LocalTensor<int32_t> data,
                                            LocalTensor<float> records, LocalTensor<uint32_t> positions,
                                            LocalTensor<int32_t> result)
    {
        constexpr uint32_t VALUE_SLICE_ELEMENTS = 65536;
        auto offsets = positions.template ReinterpretCast<uint32_t>();
        auto masks = this->small_.template Get<uint8_t>();
        auto partial = records.template ReinterpretCast<half>();
        for (uint32_t base = 0; base < this->length_; base += VALUE_SLICE_ELEMENTS) {
            const uint32_t size = this->length_ - base < VALUE_SLICE_ELEMENTS ? this->length_ - base :
                                                                                VALUE_SLICE_ELEMENTS;
            DataCopyPad(data.template ReinterpretCast<uint16_t>(), this->input_[row * this->length_ + base],
                        {1, size * 2, 0, 0, 0}, {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
            for (uint32_t off = ownedBegin_; off < ownedEnd_; off += batch) {
                const uint32_t n = ownedEnd_ - off < batch ? ownedEnd_ - off : batch;
                DataCopyPad(records, positions_[source][2 * off], {1, n * 8, 0, 0, 0}, {false, 0, 0, 0});
                if (base)
                    DataCopyPad(result.template ReinterpretCast<uint16_t>(), this->output_[row * this->length_ + off],
                                {1, n * 2, 0, 0, 0}, {false, 0, 0, 0});
                EventSync<HardEvent::MTE2_V>();
                if (!base)
                    Duplicate(result.template ReinterpretCast<uint16_t>(), uint16_t(0), n);
                uint64_t selected = 0;
                GatherMask(positions, records.template ReinterpretCast<uint32_t>(), uint8_t(2), true, 2 * n,
                           {1, 1, 0, 0}, selected);
                PipeBarrier<PIPE_V>();
                SliceMask(positions, masks, base, size, n);
                // 掩码屏蔽不属于当前切片的数据；取模保证实际 UB 访问始终位于已分配源区域内。
                ShiftLeft(offsets, positions, uint32_t(16), n);
                PipeBarrier<PIPE_V>();
                ShiftRight(offsets, offsets, uint32_t(15), n);
                PipeBarrier<PIPE_V>();
                Gather(partial, data.template ReinterpretCast<half>(), offsets, 0, n);
                PipeBarrier<PIPE_V>();
                Select(result.template ReinterpretCast<half>(), masks, partial, result.template ReinterpretCast<half>(),
                       SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
                CanonicalizeSortValues<T>(result.template ReinterpretCast<uint16_t>(),
                                          records.template ReinterpretCast<uint16_t>(), masks, n);
                EventSync<HardEvent::V_MTE3>();
                DataCopyPad(this->output_[row * this->length_ + off], result.template ReinterpretCast<uint16_t>(),
                            {1, n * 2, 0, 0, 0});
                PipeBarrier<PIPE_ALL>();
            }
        }
    }

    // 最终归并已输出值和紧凑 INT32 位置，读取调用方索引时无需再预留排序记录区。
    __aicore__ inline void WriteCompactPayload(uint64_t row, uint32_t source)
    {
        const uint32_t sourceBytes = AlignUp(this->length_, DMA_VALUE_ELEMENTS) * INDEX_BYTES;
        uint32_t arenaBytes = NATIVE_MERGE_LOCAL_BYTES_PER_ELEMENT * this->chunk_;
        if (arenaBytes < NATIVE_MERGE_ARENA_BYTES)
            arenaBytes = NATIVE_MERGE_ARENA_BYTES;
        constexpr uint32_t maxVectorElements = UINT8_MAX * FP32_REPEAT_ELEMENTS;
        const uint32_t capacity = (arenaBytes - sourceBytes) / (2 * INDEX_BYTES);
        const uint32_t batch = (capacity < maxVectorElements ? capacity : maxVectorElements) / SIMD_ALIGN_ELEMENTS *
                               SIMD_ALIGN_ELEMENTS;
        auto data = this->template At<int32_t>();
        auto offsets = this->template At<uint32_t>(sourceBytes);
        auto result = this->template At<int32_t>(sourceBytes + batch * INDEX_BYTES);
        DataCopyPad(data, this->inputIndex_[row * this->length_], {1, this->length_ * INDEX_BYTES, 0, 0, 0},
                    {false, 0, 0, 0});
        EventSync<HardEvent::MTE2_V>();
        for (uint32_t off = 0; off < this->length_; off += batch) {
            const uint32_t count = this->length_ - off < batch ? this->length_ - off : batch;
            EventSync<HardEvent::V_MTE2>();
            DataCopyPad(offsets, compactRecords_[source][off], {1, count * INDEX_BYTES, 0, 0, 0}, {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
            ShiftLeft(offsets, offsets, uint32_t(2), count);
            PipeBarrier<PIPE_V>();
            Gather(result, data, offsets, 0, count);
            EventSync<HardEvent::V_MTE3>();
            DataCopyPad(this->outputIndex_[row * this->length_ + off], result, {1, count * INDEX_BYTES, 0, 0, 0});
            EventSync<HardEvent::MTE3_V>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void WriteValues(uint64_t row, uint32_t source)
    {
        if (carryPayload_)
            return;
        uint32_t arenaBytes = NATIVE_MERGE_LOCAL_BYTES_PER_ELEMENT * this->chunk_;
        if (arenaBytes < NATIVE_MERGE_ARENA_BYTES)
            arenaBytes = NATIVE_MERGE_ARENA_BYTES;
        const uint64_t sourceBytes = uint64_t(AlignUp(this->length_, DMA_VALUE_ELEMENTS)) * INDEX_BYTES;
        constexpr uint32_t minimumGatherScratch = 2 * STREAM_MERGE_PAYLOAD_ELEMENTS * INDEX_BYTES;
        // 整行索引和较大的 Gather 批次均能放入 UB 时，直接使用最终归并输出的位置，不受局部排序段长限制。
        if (nativeValues_ && contiguousRows_ && this->fanout_ == 1 &&
            sourceBytes + minimumGatherScratch <= arenaBytes) {
            WriteCompactPayload(row, source);
            return;
        }
        uint32_t sourceLength = AlignUp(this->length_, 16);
        uint32_t capacity = 4 * sourceLength < arenaBytes ? (arenaBytes - 4 * sourceLength) / 16 / 128 * 128 : 0;
        bool single = capacity >= 1024;
        const uint32_t C = single ? (capacity < 3328 ? capacity : 3328) : 3328;
        const uint32_t S = single ? sourceLength : 32768;
        const uint32_t recordOffset = 4 * S, positionOffset = recordOffset + 8 * C;
        const uint32_t resultOffset = positionOffset + 4 * C;
        auto data = this->template At<int32_t>();
        auto records = this->template At<float>(recordOffset);
        auto positions = this->template At<uint32_t>(positionOffset);
        auto offsets = positions.template ReinterpretCast<int32_t>();
        auto result = this->template At<int32_t>(resultOffset);

        auto part = records.template ReinterpretCast<int32_t>();
        auto masks = this->small_.template Get<uint8_t>();
        if (!nativeValues_ && this->length_ > 65536) {
            GatherLongValues(row, source, C, data, records, positions, result);
        } else if (!nativeValues_) {
            DataCopyPad(data.template ReinterpretCast<uint16_t>(), this->input_[row * this->length_],
                        {1, this->length_ * 2, 0, 0, 0}, {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
            for (uint32_t off = ownedBegin_; off < ownedEnd_; off += C) {
                uint32_t n = ownedEnd_ - off < C ? ownedEnd_ - off : C;
                DataCopyPad(records, positions_[source][2 * off], {1, n * 8, 0, 0, 0}, {false, 0, 0, 0});
                EventSync<HardEvent::MTE2_V>();
                uint64_t selected = 0;
                GatherMask(positions, records.template ReinterpretCast<uint32_t>(), uint8_t(2), true, 2 * n,
                           {1, 1, 0, 0}, selected);
                PipeBarrier<PIPE_V>();
                Muls(offsets, positions.template ReinterpretCast<int32_t>(), int32_t(2), n);
                PipeBarrier<PIPE_V>();
                Gather(result.template ReinterpretCast<uint16_t>(), data.template ReinterpretCast<uint16_t>(),
                       offsets.template ReinterpretCast<uint32_t>(), 0, n);
                PipeBarrier<PIPE_V>();
                CanonicalizeSortValues<T>(result.template ReinterpretCast<uint16_t>(),
                                          records.template ReinterpretCast<uint16_t>(), masks, n);
                EventSync<HardEvent::V_MTE3>();
                DataCopyPad(this->output_[row * this->length_ + off], result.template ReinterpretCast<uint16_t>(),
                            {1, n * 2, 0, 0, 0});
                PipeBarrier<PIPE_ALL>();
            }
        }
        // 源切片在处理各输出 tile 时保持驻留，避免逐 tile 重复搬入整块源数据。
        for (uint32_t base = 0; base < this->length_; base += S) {
            uint32_t size = this->length_ - base < S ? this->length_ - base : S;
            DataCopyPad(data, this->inputIndex_[row * this->length_ + base], {1, size * 4, 0, 0, 0}, {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
            for (uint32_t off = ownedBegin_; off < ownedEnd_; off += C) {
                uint32_t n = ownedEnd_ - off < C ? ownedEnd_ - off : C;
                if (contiguousRows_ && nativeValues_ && this->fanout_ == 1)
                    DataCopyPad(positions, compactRecords_[source][off], {1, n * 4, 0, 0, 0}, {false, 0, 0, 0});
                else
                    DataCopyPad(records, positions_[source][2 * off], {1, n * 8, 0, 0, 0}, {false, 0, 0, 0});
                if (base)
                    DataCopyPad(result, this->outputIndex_[row * this->length_ + off], {1, n * 4, 0, 0, 0},
                                {false, 0, 0, 0});
                EventSync<HardEvent::MTE2_V>();
                if (!base)
                    Duplicate(result, int32_t(0), n);
                uint64_t selected = 0;
                if (!(contiguousRows_ && nativeValues_ && this->fanout_ == 1))
                    GatherMask(positions, records.template ReinterpretCast<uint32_t>(), uint8_t(2), true, 2 * n,
                               {1, 1, 0, 0}, selected);
                PipeBarrier<PIPE_V>();
                if (this->length_ <= S) {
                    Muls(offsets, positions.template ReinterpretCast<int32_t>(), int32_t(4), n);
                    PipeBarrier<PIPE_V>();
                    Gather(result, data, offsets.template ReinterpretCast<uint32_t>(), 0, n);
                } else {
                    // 非负 INT32 位置按位解释为 float 后保持大小关系，可直接用于范围比较。
                    if (this->length_ > 2 * S) {
                        SliceMask(positions, masks, base, size, n);
                    } else {
                        union {
                            uint32_t i;
                            float f;
                        } boundary;
                        boundary.i = S;
                        Compares<float, uint8_t>(masks, positions.template ReinterpretCast<float>(), boundary.f,
                                                 base == 0 ? CMPMODE::LT : CMPMODE::GE, AlignUp(n, 128));
                    }
                    // 切片大小 S=32768，局部字节偏移为 (position % S)*4。
                    // 非当前切片的读取仍限定在源缓冲内，由 Select 屏蔽其结果。
                    // 原地转换位置为字节偏移前，须确保 Compare 已读取完位置。
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(offsets.template ReinterpretCast<uint32_t>(), positions, uint32_t(17), n);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(offsets.template ReinterpretCast<uint32_t>(),
                               offsets.template ReinterpretCast<uint32_t>(), uint32_t(15), n);
                    PipeBarrier<PIPE_V>();
                    Gather(part, data, offsets.template ReinterpretCast<uint32_t>(), 0, n);
                    PipeBarrier<PIPE_V>();
                    Select(result.template ReinterpretCast<float>(), masks, part.template ReinterpretCast<float>(),
                           result.template ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                }
                EventSync<HardEvent::V_MTE3>();
                DataCopyPad(this->outputIndex_[row * this->length_ + off], result, {1, n * 4, 0, 0, 0});
                PipeBarrier<PIPE_ALL>();
            }
        }
    }
    TBuf<TPosition::VECCALC> positionSeed_;
    GlobalTensor<float> positions_[2];
    GlobalTensor<uint32_t> compactRecords_[2];
    uint32_t runs_, total_, span_ = 0, rowsPerCore_ = 1, lane_ = 0, groups_ = 1;
    uint32_t ownedBegin_ = 0, ownedEnd_ = 0, mergeEnd_ = 0, overrideOff_ = 0, overrideCount_ = 0;
    uint32_t cachedInputOffset_ = 0;
    // 原生排序编码和有限值路径直接携带原始 INT32 索引；SingleRun 的 NaN 路径仍按位置取回索引。
    bool carryPayload_ = false;
    bool rankValues_ = false;
    bool cachedInput_ = false;
    bool cachedScores_ = false;
    bool mappedBf16Scores_ = false;
    bool contiguousRows_ = false;
    bool halfRecords_ = false, nativeValues_ = false;
    bool nativeBf16MergeScores_ = false;
    bool fineCompact_ = false;
    uint32_t arenaBytes_ = 0;
    bool packedLocalRuns_ = false;
};
} // namespace SortWithIndexA2
#endif
