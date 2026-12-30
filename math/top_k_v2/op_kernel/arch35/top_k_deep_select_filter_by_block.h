/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_FILTER_BY_BLOCK_H
#define TOP_K_DEEP_SELECT_FILTER_BY_BLOCK_H

#include "top_k_deep_select_resident.h"
#include "c_api/asc_simd.h"

namespace topkV2 {
using namespace AscendC;

template <uint32_t K_TIER, bool IS_UPPER, uint32_t ValueBytes>
struct DeepSelectPageConfig {
    static constexpr auto TIER = DeepSelectFilterTier(K_TIER);
    static_assert(TIER.maxK == K_TIER, "unsupported DeepSelect page tier");
    static_assert(ValueBytes == 1 || ValueBytes == 2 || ValueBytes == 4 || ValueBytes == 8);

    // 预热长度以 2048 个元素为单位。后续分块扫描使用 3 个 32 KiB 的环形缓冲槽，
    // 每个槽配有一个数据就绪事件。
    static constexpr uint32_t PAGE_SIZE = 2048;
    static constexpr uint32_t STAGES = 3;
    // 预热页和各输入槽同时占用一个 MTE2_V 事件。
    static constexpr uint32_t MAX_READY_EVENTS = 8;
    static constexpr uint32_t STAGE_BYTES = TOPK_DEEP_SELECT_FILTER_STAGE_BYTES;
    // 环形缓冲区从 128 KiB 偏移处开始；若候选元数据超出该位置，则从元数据末尾开始。
    static constexpr uint32_t MIN_INPUT_OFFSET = 128U * 1024U;
    static constexpr uint32_t MAX_NARROW_BLOCK_ELEMENTS = 16U * 1024U;
    static constexpr uint32_t FILTERED_CAPACITY = IS_UPPER ? TIER.upperExtraCandidates : TIER.lowerExtraCandidates;

    // 对 8 位和 16 位输入，块大小还需考虑每个候选的索引占用两个 16 位字。
    static constexpr uint32_t BLOCK_SIZE = ValueBytes >= sizeof(uint32_t) ? STAGE_BYTES / ValueBytes :
                                                                            MAX_NARROW_BLOCK_ELEMENTS;
    static constexpr uint32_t WARMUP_SIZE = ValueBytes == sizeof(uint64_t) ? BLOCK_SIZE : TIER.warmupPages * PAGE_SIZE;
    static_assert(WARMUP_SIZE <= BLOCK_SIZE && (UINT16_MAX + 1U) % BLOCK_SIZE == 0);
    // 给所有索引加上相同偏移，使同一输入块内的索引具有相同的高 16 位。
    static constexpr uint32_t INDEX_BIAS = BLOCK_SIZE - WARMUP_SIZE;

    // 每个候选数组末尾预留 256 个元素，供整向量加载使用。
    static constexpr uint32_t CANDIDATE_PADDING = ONE_TIMES_B8_NUM;
    static constexpr uint32_t RADIX_BINS = TOPK_DEEP_SELECT_RADIX_BINS;
    // 筛选过程共用 64 个 32 位字作为临时空间，共 256 字节。
    static constexpr uint32_t STATE_WORDS = TOPK_DEEP_SELECT_RADIX_STATE_WORDS;
    // 先追加当前块的候选，再判断是否压缩，因此候选区额外预留一个完整块的容量。
    static constexpr uint32_t CAPACITY = K_TIER + FILTERED_CAPACITY + BLOCK_SIZE;
    static constexpr uint32_t PADDED_CAPACITY = CAPACITY + CANDIDATE_PADDING;
    static constexpr uint32_t SPLIT_INDEX_BYTES = PADDED_CAPACITY * sizeof(uint16_t);
    static constexpr uint32_t LOW_OFFSET = PADDED_CAPACITY * ValueBytes;
    static constexpr uint32_t HIGH_OFFSET = LOW_OFFSET + SPLIT_INDEX_BYTES;
    static constexpr uint32_t HISTOGRAM_OFFSET = HIGH_OFFSET + SPLIT_INDEX_BYTES;
    // 保留原有 UB 偏移；最高字节的 CDF 放在首段，后续各字节的 CDF 在寄存器中重建。
    static constexpr uint32_t HISTOGRAM_BYTES = 2 * RADIX_BINS * sizeof(uint16_t);
    static constexpr uint32_t STATE_OFFSET = HISTOGRAM_OFFSET + HISTOGRAM_BYTES;
    static constexpr uint32_t METADATA_END = STATE_OFFSET + STATE_WORDS * sizeof(uint32_t);
    static constexpr uint32_t INPUT_OFFSET = METADATA_END > MIN_INPUT_OFFSET ? METADATA_END : MIN_INPUT_OFFSET;
    static constexpr uint32_t INPUT_BYTES = STAGES * STAGE_BYTES;
    static constexpr uint32_t UB_BYTES = INPUT_OFFSET + INPUT_BYTES;

    static constexpr uint32_t POSITION_BYTES = K_TIER * sizeof(uint32_t);
    static_assert(WARMUP_SIZE >= K_TIER && BLOCK_SIZE * ValueBytes <= STAGE_BYTES);
    static_assert(STAGES + 1 <= MAX_READY_EVENTS && BLOCK_SIZE % PAGE_SIZE == 0);
    static_assert(POSITION_BYTES <= STAGE_BYTES, "selection positions reuse the consumed stage");
    // 筛选结束后，候选值之后存放排列索引和排序临时区。按 FP32 的最大需求预留两组比较键。
    static constexpr uint32_t KEY_BYTES = ValueBytes == sizeof(uint32_t) ? 2 * POSITION_BYTES : 0;
    static_assert(K_TIER * ValueBytes + POSITION_BYTES + DeepSelectResidentSortTemp(K_TIER) + KEY_BYTES <=
                  INPUT_OFFSET);
    static_assert(UB_BYTES <= TOPK_DEEP_SELECT_UB_BYTES, "DeepSelect UB budget exceeded");
};

template <typename T, typename T_INDEX_TO, uint32_t K_TIER, bool IS_UPPER, bool IS_LARGEST, bool IS_SORT>
class TopKDeepSelectFilterByBlock : public DeepSelectRows<T, T_INDEX_TO> {
    using DeepSelectRows<T, T_INDEX_TO>::args;
    using DeepSelectRows<T, T_INDEX_TO>::pipe_;
    using DeepSelectRows<T, T_INDEX_TO>::tiling;

public:
    __aicore__ inline void Process()
    {
        const uint32_t blockNum = GetBlockNum();
        for (uint64_t rowId = GetBlockIdx(); rowId < tiling->unsortedDimNum; rowId += blockNum) {
            args.rowId = rowId;
            ProcessRow(args, pipe_, 0);
        }
    }

    __aicore__ inline void ProcessRow(const TopKSelectRowArgs<T, T_INDEX_TO>& row, TPipe* pipe, uint32_t indexBase)
    {
        // 完整行和分片共用过滤流程，indexBase 用于还原分片在原始行中的下标。
        args = row;
        pipe_ = pipe;
        InitRow();
        const uint32_t warmupCount = min(uint32_t(args.axisSize), Config::WARMUP_SIZE);
        const uint32_t remaining = args.axisSize - warmupCount;
        const uint32_t blocks = (remaining + Config::BLOCK_SIZE - 1) / Config::BLOCK_SIZE;
        // 先搬入预热页，再让后续分块的搬入与预热筛选重叠。
        const uint32_t activeStages = min(blocks, Config::STAGES);
        InitCandidates(warmupCount, activeStages);
        uint32_t nextBlock = activeStages;
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t stage = block % Config::STAGES;
            WaitFlag<HardEvent::MTE2_V>(inputSlotReady_[stage]);
            // 虚拟块 0 留给带偏移的预热下标，后续输入块从虚拟块 1 开始编号。
            const uint32_t virtualBase = (block + 1) * Config::BLOCK_SIZE;
            const bool isFinal = block + 1 == blocks;
            // 在同一次向量调用中追加候选，并按需筛回前 K 项。
            ScanCandidateBlock(GetInputTile(stage), inputTileCounts_[stage], virtualBase, candidateValuesLocal_,
                               indexLowLocal_, indexHighLocal_, args.k, isFinal, highByteCdfLocal_, scratchLocal_);
            if (nextBlock < blocks) {
                // 预取窗口已满，下一块将覆盖刚处理完的槽。
                SyncVectorToMte2();
                CopyIn(nextBlock++);
            }
        }
        // 每块的就绪信号均已消费，写出阶段可复用输入区。
        for (uint32_t stage = 0; stage < activeStages; ++stage) {
            pipe_->template ReleaseEventID<HardEvent::MTE2_V>(inputSlotReady_[stage]);
        }
        // 末轮已在向量侧收缩至 K 项，直接恢复索引并写出。
        CopyOut(indexBase);
    }

private:
    using Config = DeepSelectPageConfig<K_TIER, IS_UPPER, sizeof(T)>;
    using NarrowRaw = std::conditional_t<sizeof(T) == 1, uint8_t, uint16_t>;
    // 16 位输入直接拆分字节，FP32 的高半字可沿用相同的直方图统计。
    static constexpr bool useHalfwordHistogram = sizeof(T) == 2 || std::is_same_v<T, float>;
    static constexpr bool narrowValues = sizeof(T) <= sizeof(uint16_t);
    static constexpr uint32_t gatherLanes = narrowValues ? VECTOR_B16_LANES : VECTOR_B32_LANES;
    using PageKey = std::conditional_t<sizeof(T) == 8, uint64_t, uint32_t>;

    // 16 位浮点比较完整编码。FP32 两个方向均比较高半字，边界桶留给精筛。
    static constexpr bool useFloatFilter = IsRadixFloat<T>;

    // 分块扫描的融合向量函数共用以下状态字，阈值按原始比较键的顺序保存。
    static constexpr uint32_t PAGE_FILTER_BYTES = 0;
    static constexpr uint32_t PAGE_SELECT_COUNT = 1;
    static constexpr uint32_t PAGE_THRESHOLD_LOW = 2;
    static constexpr uint32_t PAGE_THRESHOLD_HIGH = 3;
    static constexpr uint32_t PAGE_HISTOGRAM_COUNT = 4;
    static constexpr uint32_t PAGE_BOUNDARY_COUNT = 24; // 粗筛时暂存保留数量，压缩前存放边界配额。

    __aicore__ inline void InitRow()
    {
        candidateValuesLocal_ = reinterpret_cast<__ubuf__ T*>(args.ubBase);
        indexLowLocal_ = reinterpret_cast<__ubuf__ uint16_t*>(args.ubBase + Config::LOW_OFFSET);
        indexHighLocal_ = reinterpret_cast<__ubuf__ uint16_t*>(args.ubBase + Config::HIGH_OFFSET);
        highByteCdfLocal_ = reinterpret_cast<__ubuf__ uint16_t*>(args.ubBase + Config::HISTOGRAM_OFFSET);
        scratchLocal_ = reinterpret_cast<__ubuf__ uint32_t*>(args.ubBase + Config::STATE_OFFSET);
        inputGm_.SetGlobalBuffer(args.input + args.rowId * args.axisSize, args.axisSize);
        inputGm_.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }

    __aicore__ inline void InitCandidates(uint32_t count, uint32_t activeStages)
    {
        // 预热区直接搬入候选区，输入槽全部用于后续分块。
        SyncVectorToMte2();
        LocalTensor<T> local(TPosition::VECCALC, reinterpret_cast<uintptr_t>(candidateValuesLocal_), count);
        DataCopyExtParams params{1, typed_detail::CopyBlockBytes<T>(count), 0, 0, 0};
        DataCopyPad(local, inputGm_[0], params, DataCopyPadExtParams<T>{});
        const auto ready = static_cast<event_t>(pipe_->template AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(ready);
        for (uint32_t stage = 0; stage < activeStages; ++stage) {
            inputSlotReady_[stage] = static_cast<event_t>(pipe_->template AllocEventID<HardEvent::MTE2_V>());
            CopyIn(stage);
        }
        WaitFlag<HardEvent::MTE2_V>(ready);
        pipe_->template ReleaseEventID<HardEvent::MTE2_V>(ready);
        // 入选位置暂存在高位索引区尾部，前部留给压缩后的候选，二者不重叠。
        constexpr uint32_t positionOffset = Config::CAPACITY - Config::WARMUP_SIZE;
        static_assert(positionOffset >= K_TIER + Config::FILTERED_CAPACITY);
        auto* positions = indexHighLocal_ + positionOffset;
        SelectWarmupCandidates(candidateValuesLocal_, indexLowLocal_, indexHighLocal_, positions, count, args.k,
                               activeStages == 0, highByteCdfLocal_, scratchLocal_);
    }

    __aicore__ inline void SyncVectorToMte2()
    {
        const auto event = static_cast<event_t>(pipe_->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(event);
        WaitFlag<HardEvent::V_MTE2>(event);
    }

    __aicore__ inline __ubuf__ T* GetInputTile(uint32_t stage)
    {
        return reinterpret_cast<__ubuf__ T*>(args.ubBase + Config::INPUT_OFFSET + stage * Config::STAGE_BYTES);
    }

    __aicore__ inline void CopyIn(uint32_t block)
    {
        const uint32_t stage = block % Config::STAGES;
        const uint32_t start = Config::WARMUP_SIZE + block * Config::BLOCK_SIZE;
        const uint32_t count = min(Config::BLOCK_SIZE, uint32_t(args.axisSize) - start);
        LocalTensor<T> tileLocal(TPosition::VECCALC, reinterpret_cast<uintptr_t>(GetInputTile(stage)), count);
        // 从 GM 向当前 UB 槽搬入一个连续数据块，源端和目的端的块间距均为 0。
        DataCopyExtParams copyParams{1, typed_detail::CopyBlockBytes<T>(count), 0, 0, 0};
        DataCopyPad(tileLocal, inputGm_[start], copyParams, DataCopyPadExtParams<T>{});
        inputTileCounts_[stage] = count;
        SetFlag<HardEvent::MTE2_V>(inputSlotReady_[stage]);
    }

    __aicore__ inline void CopyOut(uint32_t indexBase)
    {
        // 有序输出用槽 2 暂存行内索引，给排序留出槽 0 和槽 1。无序输出直接复用槽 0。
        auto* physical = reinterpret_cast<__ubuf__ uint32_t*>(GetInputTile(IS_SORT ? 2 : 0));
        RestoreIndices(indexLowLocal_, indexHighLocal_, physical, args.k, indexBase);
        __ubuf__ T* outputValues = candidateValuesLocal_;
        __ubuf__ T_INDEX_TO* outputIndices;
        if constexpr (IS_SORT) {
            // 压缩始终保持输入顺序，稳定排序可直接保留同值项的索引顺序。
            static_assert(K_TIER * sizeof(T_INDEX_TO) <= Config::STAGE_BYTES);
            outputValues = GetInputTile(0);
            outputIndices = reinterpret_cast<__ubuf__ T_INDEX_TO*>(GetInputTile(1));
            auto* permutation = reinterpret_cast<__ubuf__ uint32_t*>(candidateValuesLocal_ + K_TIER);
            deep_select_sort::SortCandidateValues<T, T_INDEX_TO, IS_LARGEST>(
                candidateValuesLocal_, physical, outputValues, outputIndices, permutation, K_TIER, args.k);
        } else if constexpr (sizeof(T_INDEX_TO) == sizeof(uint32_t)) {
            // 已恢复的行内索引可直接写回，只有 64 位输出需要扩展。
            outputIndices = reinterpret_cast<__ubuf__ T_INDEX_TO*>(physical);
        } else {
            outputIndices = reinterpret_cast<__ubuf__ T_INDEX_TO*>(args.ubBase + Config::INPUT_OFFSET +
                                                                   Config::POSITION_BYTES);
            typed16::ConvertIndices(physical, outputIndices, args.k);
        }
        auto* valuesGm = args.values + args.rowId * args.k;
        auto* indicesGm = args.indices + args.rowId * args.k;
        typed_detail::CopyOutTopK(valuesGm, indicesGm, outputValues, outputIndices, args.k);
    }

    // 预热、分块扫描和输出阶段的向量入口。
    static __simd_vf__ inline void SelectWarmupCandidates(__ubuf__ T* values, __ubuf__ uint16_t* low,
                                                          __ubuf__ uint16_t* high, __ubuf__ uint16_t* positions,
                                                          uint32_t count, uint32_t k, bool isFinal,
                                                          __ubuf__ uint16_t* highCdf, __ubuf__ uint32_t* state)
    {
        RebuildPageCandidatesInVector<true>(values, low, high, positions, count, k, isFinal, highCdf, state);
    }

    static __simd_vf__ inline void ScanCandidateBlock(__ubuf__ T* input, uint32_t length, uint32_t virtualBase,
                                                      __ubuf__ T* values, __ubuf__ uint16_t* low,
                                                      __ubuf__ uint16_t* high, uint32_t k, bool isFinal,
                                                      __ubuf__ uint16_t* highCdf, __ubuf__ uint32_t* state)
    {
        // 沿用预热或上次重建时的过滤阈值，候选数包含此后追加的元素。
        uint32_t count = state[PAGE_SELECT_COUNT];
        PageKey threshold = state[PAGE_THRESHOLD_LOW];
        if constexpr (sizeof(T) == 8) {
            threshold |= uint64_t(state[PAGE_THRESHOLD_HIGH]) << 32;
        }
        const uint32_t selected = FilterIndices(input, length, threshold, virtualBase, low + count, state);
        GatherAppended(input, low + count, high + count, values + count, selected, virtualBase);
        count += selected;
        if (count >= k + Config::FILTERED_CAPACITY || isFinal) {
            // 当前块已过滤完，复用输入槽暂存入选位置；调用方在 V→MTE2 同步后才会覆盖该槽。
            RebuildPageCandidatesInVector<false>(values, low, high, reinterpret_cast<__ubuf__ uint16_t*>(input), count,
                                                 k, isFinal, highCdf, state);
            return;
        }
        // 暂不重建，只更新候选数，下一块继续使用当前阈值。
        state[PAGE_SELECT_COUNT] = count;
    }

    static __simd_vf__ inline void RestoreIndices(__ubuf__ uint16_t* low, __ubuf__ uint16_t* high,
                                                  __ubuf__ uint32_t* output, uint32_t count, uint32_t indexBase)
    {
        // 高低位交织为两个 32 位向量，扣除预热偏移并加上分片在原始行内的起点。
        // 这里最终通过 32 位加法恢复行内索引，显式保留取模语义，避免无符号下溢直接传播。
        const uint32_t base = indexBase >= Config::INDEX_BIAS ?
                                  indexBase - Config::INDEX_BIAS :
                                  static_cast<uint32_t>(0U - (Config::INDEX_BIAS - indexBase));
        for (uint32_t off = 0; off < count; off += VECTOR_B16_LANES) {
            RegTensor<uint16_t> lowWords;
            RegTensor<uint16_t> highWords;
            RegTensor<uint16_t> first;
            RegTensor<uint16_t> second;
            Reg::LoadAlign(lowWords, low + off);
            Reg::LoadAlign(highWords, high + off);
            Reg::Interleave(first, second, lowWords, highWords);
            uint32_t valid = min(count - off, VECTOR_B16_LANES);
            typed16::WriteIndices(output + off, reinterpret_cast<RegTensor<uint32_t>&>(first), base,
                                  min(valid, VECTOR_B32_LANES));
            if (valid > VECTOR_B32_LANES) {
                typed16::WriteIndices(output + off + VECTOR_B32_LANES, reinterpret_cast<RegTensor<uint32_t>&>(second),
                                      base, valid - VECTOR_B32_LANES);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    // 更新候选直方图，确定边界桶并压缩候选。
    template <bool IS_WARMUP>
    static __simd_callee__ inline void UpdateHighByteCdf(__ubuf__ T* values, uint32_t count, uint32_t k, bool isFinal,
                                                         __ubuf__ uint16_t* highCdf, __ubuf__ uint32_t* state,
                                                         RegTensor<uint16_t>& first, RegTensor<uint16_t>& second)
    {
        auto all16 = Reg::CreateMask<uint16_t>();
        // 预热从空直方图开始，后续只追加新候选。直接在寄存器中查桶，末轮无需写回。
        uint32_t begin = 0;
        if constexpr (IS_WARMUP) {
            Reg::Duplicate(first, uint16_t(0), all16);
            Reg::Duplicate(second, uint16_t(0), all16);
        } else {
            begin = state[PAGE_HISTOGRAM_COUNT];
            Reg::LoadAlign(first, highCdf);
            Reg::LoadAlign(second, highCdf + VECTOR_B16_LANES);
        }
        AccumulatePageCandidateSuffix(values, begin, count, k, first, second);
        if (!isFinal) {
            Reg::StoreAlign(highCdf, first, all16);
            Reg::StoreAlign(highCdf + VECTOR_B16_LANES, second, all16);
        }
    }

    // 两次重建之间，候选值只追加到缓冲区末尾。
    // 上次重建保留的前缀已计入 CDF，因此本次只统计 [begin, count) 内新增的候选值。
    static __simd_callee__ inline void AccumulatePageCandidateSuffix(__ubuf__ T* values, uint32_t begin, uint32_t count,
                                                                     uint32_t k, RegTensor<uint16_t>& h0,
                                                                     RegTensor<uint16_t>& h1)
    {
        if (begin == count) {
            return;
        }
        auto all16 = Reg::CreateMask<uint16_t>();
        if constexpr (useHalfwordHistogram) {
            // 高字节无需匹配前缀，按字节拆分加载，每轮统计 256 个候选。
            RegTensor<uint8_t> unusedPrefix;
            typed16::AccumulateHistogram<T, true, IS_LARGEST>(h0, h1, reinterpret_cast<__ubuf__ uint16_t*>(values),
                                                              count, unusedPrefix, begin);
        } else {
            constexpr uint32_t lanes = VECTOR_B32_LANES;
            const uint32_t start = begin / lanes * lanes;
            auto all32 = Reg::CreateMask<uint32_t>();
            RegTensor<uint32_t> zero;
            RegTensor<uint32_t> lane;
            Reg::Duplicate(zero, 0U, all32);
            Reg::Arange(reinterpret_cast<RegTensor<int32_t>&>(lane), 0);
            uint32_t remaining = count - start;
            for (uint32_t offset = start; offset < count; offset += lanes) {
                auto active = Reg::UpdateMask<uint32_t>(remaining);
                if (offset == start) {
                    MaskReg suffix;
                    Reg::Compares<Reg::DefaultType, CMPMODE::GE>(suffix, lane, begin - start, active);
                    active = suffix;
                }
                RegTensor<uint32_t> key;
                RegTensor<uint32_t> high;
                typed_detail::LoadRankingKeys<T, IS_LARGEST>(values, offset, key, high);
                constexpr int16_t shift = ((sizeof(T) - 1) % 4) * 8;
                radix_select::AccumulateDigit(sizeof(T) == 8 ? high : key, zero, zero, active, shift, h0, h1);
            }
        }
        RegTensor<uint16_t> limit;
        Reg::Duplicate(limit, uint16_t(k + 1), all16);
        Reg::Min(h0, h0, limit, all16);
        Reg::Min(h1, h1, limit, all16);
    }

    template <bool IS_WARMUP>
    static __simd_callee__ inline void RebuildPageCandidatesInVector(
        __ubuf__ T* values, __ubuf__ uint16_t* low, __ubuf__ uint16_t* high, __ubuf__ uint16_t* positions,
        uint32_t count, uint32_t k, bool isFinal, __ubuf__ uint16_t* highCdf, __ubuf__ uint32_t* state)
    {
        // 先确定过滤阈值和边界配额，再按原始顺序压缩候选值及其索引。
        RegTensor<uint16_t> threshold;
        RegTensor<uint16_t> quota;
        const uint32_t keep = FindCandidateThreshold<IS_WARMUP>(values, count, k, isFinal, highCdf, state, threshold,
                                                                quota);
        if constexpr (sizeof(T) == 2) {
            SelectNarrowPositions(values, count, threshold, quota, positions);
        } else {
            uint32_t thresholdHigh = 0;
            if constexpr (sizeof(T) == 8) {
                thresholdHigh = state[PAGE_THRESHOLD_HIGH];
            }
            typed_detail::SelectPositionsInVector<T, IS_LARGEST, uint16_t, false>(
                values, count, state[PAGE_THRESHOLD_LOW], thresholdHigh, state[PAGE_BOUNDARY_COUNT], positions, state);
        }
        CompactCandidates<IS_WARMUP>(values, low, high, positions, keep);
        if (!isFinal) {
            UpdateCandidateState(state, keep);
        }
    }

    static __simd_callee__ inline void SelectNarrowPositions(__ubuf__ T* values, uint32_t count,
                                                             RegTensor<uint16_t>& threshold, RegTensor<uint16_t>& quota,
                                                             __ubuf__ uint16_t* positions)
    {
        // 候选区内的位置和同值计数均可用 16 位表示，每轮筛选 128 项并按原序保留边界值。
        static_assert(Config::CAPACITY <= UINT16_MAX);
        auto all = Reg::CreateMask<uint16_t>();
        RegTensor<uint16_t> lane;
        Reg::Arange(reinterpret_cast<RegTensor<int16_t>&>(lane), int16_t(0));
        EqualQuota<uint16_t> ties;
        ties.Init(ties, quota);
        CompactStream stream;
        stream.Init();
        uint32_t remaining = count;
        for (uint32_t offset = 0; offset < count; offset += VECTOR_B16_LANES) {
            auto active = Reg::UpdateMask<uint16_t>(remaining);
            RegTensor<uint16_t> raw;
            RegTensor<uint16_t> key;
            Reg::LoadAlign(raw, reinterpret_cast<__ubuf__ uint16_t*>(values) + offset);
            typed16::BuildKey16<T>(raw, key, active);
            if constexpr (!IS_LARGEST) {
                Reg::Not(key, key, all);
            }
            typed_detail::SelectPositions16(key, active, threshold, ties, lane, positions, stream);
        }
        stream.Finish(stream, positions);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    template <bool IS_WARMUP>
    static __simd_callee__ inline uint32_t FindCandidateThreshold(__ubuf__ T* values, uint32_t count, uint32_t k,
                                                                  bool isFinal, __ubuf__ uint16_t* highCdf,
                                                                  __ubuf__ uint32_t* state,
                                                                  RegTensor<uint16_t>& threshold,
                                                                  RegTensor<uint16_t>& rank)
    {
        auto all16 = Reg::CreateMask<uint16_t>();
        auto all32 = Reg::CreateMask<uint32_t>();
        RegTensor<uint16_t> first;
        RegTensor<uint16_t> second;
        RegTensor<uint16_t> bucket;
        RegTensor<uint16_t> equal;
        RegTensor<uint32_t> prefix;
        RegTensor<uint32_t> prefixHigh;
        Reg::Duplicate(rank, uint16_t(k), all16);
        Reg::Duplicate(prefix, 0U, all32);
        if constexpr (sizeof(T) == 8) {
            Reg::Duplicate(prefixHigh, 0U, all32);
        }
        UpdateHighByteCdf<IS_WARMUP>(values, count, k, isFinal, highCdf, state, first, second);
        uint32_t keep = k;

        for (int byte = sizeof(T) - 1; byte >= 0; --byte) {
            if (byte != sizeof(T) - 1) {
                BuildPageDigitCdf(values, count, byte, prefix, prefixHigh, first, second);
            }
            FindPageBucket(first, second, rank, bucket, equal);
            AppendBucketToPrefix(bucket, byte, prefix, prefixHigh);
            if constexpr (sizeof(T) == 4) {
                // 中间轮可在高 16 位确定后提前结束，末轮必须精确选出 K 项。
                if (!isFinal && byte == 2 && TryKeepCoarseBucket(equal, rank, prefix, k, state, keep)) {
                    break;
                }
            }
        }
        StoreCandidateThreshold(prefix, prefixHigh, rank, state, threshold, isFinal);
        return keep;
    }

    static __simd_callee__ inline void AppendBucketToPrefix(RegTensor<uint16_t>& bucket, uint32_t byte,
                                                            RegTensor<uint32_t>& prefix,
                                                            RegTensor<uint32_t>& prefixHigh)
    {
        // 桶号占一个字节，64 位排名键的高低两部分分别拼接。
        auto all32 = Reg::CreateMask<uint32_t>();
        RegTensor<uint32_t> digit;
        Reg::UnPack(digit, bucket);
        Reg::ShiftLefts(digit, digit, int16_t((byte % 4) * 8), all32);
        if constexpr (sizeof(T) == 8) {
            if (byte >= 4) {
                Reg::Or(prefixHigh, prefixHigh, digit, all32);
                return;
            }
        }
        Reg::Or(prefix, prefix, digit, all32);
    }

    static __simd_callee__ inline bool TryKeepCoarseBucket(RegTensor<uint16_t>& equal, RegTensor<uint16_t>& rank,
                                                           RegTensor<uint32_t>& prefix, uint32_t k,
                                                           __ubuf__ uint32_t* state, uint32_t& keep)
    {
        // 桶内排名为 rank，只需额外保留 equal - rank 项即可跳过低两个字节。
        auto all16 = Reg::CreateMask<uint16_t>();
        auto firstLane = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
        RegTensor<uint16_t> coarseCount;
        Reg::Sub(coarseCount, equal, rank, all16);
        Reg::Adds(coarseCount, coarseCount, uint16_t(k), all16);
        RegTensor<uint32_t> coarse;
        Reg::UnPack(coarse, coarseCount);
        Reg::StoreAlign(state + PAGE_BOUNDARY_COUNT, coarse, firstLane);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
        const uint32_t coarseKeep = state[PAGE_BOUNDARY_COUNT];
        if (coarseKeep >= k + Config::FILTERED_CAPACITY) {
            return false;
        }
        // 将低 16 位置为全 1，并放宽同值配额，使整个边界桶都能通过筛选。
        auto all32 = Reg::CreateMask<uint32_t>();
        RegTensor<uint32_t> lowBytes;
        Reg::Duplicate(lowBytes, 0xffffU, all32);
        Reg::Or(prefix, prefix, lowBytes, all32);
        rank = equal;
        keep = coarseKeep;
        return true;
    }

    static __simd_callee__ inline void StoreCandidateThreshold(RegTensor<uint32_t>& prefix,
                                                               RegTensor<uint32_t>& prefixHigh,
                                                               RegTensor<uint16_t>& rank, __ubuf__ uint32_t* state,
                                                               RegTensor<uint16_t>& threshold, bool isFinal)
    {
        auto all32 = Reg::CreateMask<uint32_t>();
        auto firstLane = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
        if constexpr (sizeof(T) == 2) {
            // 阈值和同值配额已广播到各通道，压缩阶段直接复用，末轮不再写回阈值。
            auto all16 = Reg::CreateMask<uint16_t>();
            Reg::Pack(threshold, prefix);
            Reg::Duplicate<uint16_t, Reg::HighLowPart::LOWEST>(threshold, threshold, all16);
            Reg::Not(threshold, threshold, all16);
            if (!isFinal) {
                Reg::UnPack(prefix, threshold);
                Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + PAGE_THRESHOLD_LOW, prefix,
                                                                                  firstLane);
            }
            return;
        }
        // 排名键越小越优，取反后得到下一块过滤所用的比较键。
        constexpr uint32_t keyMask = uint32_t(UINT64_MAX >> ((sizeof(uint64_t) - sizeof(T)) * 8));
        RegTensor<uint32_t> mask;
        RegTensor<uint32_t> quota32;
        Reg::Duplicate(mask, keyMask, all32);
        Reg::Xor(prefix, prefix, mask, all32);
        if constexpr (sizeof(T) == 8) {
            Reg::Not(prefixHigh, prefixHigh, all32);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + PAGE_THRESHOLD_HIGH, prefixHigh,
                                                                              firstLane);
        }
        Reg::UnPack(quota32, rank);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + PAGE_THRESHOLD_LOW, prefix,
                                                                          firstLane);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + PAGE_BOUNDARY_COUNT, quota32,
                                                                          firstLane);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    }

    static __simd_callee__ inline void UpdateCandidateState(__ubuf__ uint32_t* state, uint32_t keep)
    {
        // 压缩后所有保留项都已计入最高字节直方图，下一次从 keep 开始追加。
        auto firstLane = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
        RegTensor<uint32_t> metadata;
        Reg::Duplicate(metadata, keep, firstLane);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + PAGE_SELECT_COUNT, metadata,
                                                                          firstLane);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(state + PAGE_HISTOGRAM_COUNT, metadata,
                                                                          firstLane);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    }

    static __simd_callee__ inline void BuildPageDigitCdf(__ubuf__ T* values, uint32_t count, uint32_t byte,
                                                         RegTensor<uint32_t>& prefix, RegTensor<uint32_t>& prefixHigh,
                                                         RegTensor<uint16_t>& first, RegTensor<uint16_t>& second)
    {
        auto all32 = Reg::CreateMask<uint32_t>();
        auto all16 = Reg::CreateMask<uint16_t>();
        Reg::Duplicate(first, uint16_t(0), all16);
        Reg::Duplicate(second, uint16_t(0), all16);
        if constexpr (useHalfwordHistogram) {
            // 仅第二个字节复用高半字直方图，FP32 的低两个字节仍需匹配完整前缀。
            if (sizeof(T) == 2 || byte == 2) {
                RegTensor<uint16_t> prefix16;
                RegTensor<uint8_t> highByte;
                RegTensor<uint32_t> upper;
                Reg::ShiftRights(upper, prefix, int16_t((sizeof(T) - 1) * 8), all32);
                Reg::Pack(prefix16, upper);
                auto all8 = Reg::CreateMask<uint8_t>();
                Reg::Duplicate<uint8_t, Reg::HighLowPart::LOWEST>(
                    highByte, reinterpret_cast<RegTensor<uint8_t>&>(prefix16), all8);
                typed16::AccumulateHistogram<T, false, IS_LARGEST>(
                    first, second, reinterpret_cast<__ubuf__ uint16_t*>(values), count, highByte);
                return;
            }
        }
        RegTensor<uint32_t> prefixMask;
        Reg::Duplicate(prefixMask, 0xffffff00U << ((byte % 4) * 8), all32);
        typed_detail::AccumulateKeyDigit<T, IS_LARGEST>(values, count, byte, prefix, prefixHigh, prefixMask, first,
                                                        second);
    }

    // 在两个寄存器的累计计数中，找到第一个累计计数达到或超过 rank 的桶，并将桶号广播到所有通道。
    // 用该桶与前一桶的累计计数之差得到桶内计数 equal，再从 rank 中减去前一桶的累计计数，得到桶内排名。
    static __simd_callee__ inline void FindPageBucket(RegTensor<uint16_t>& first, RegTensor<uint16_t>& second,
                                                      RegTensor<uint16_t>& rank, RegTensor<uint16_t>& bucket,
                                                      RegTensor<uint16_t>& equal)
    {
        auto all = Reg::CreateMask<uint16_t>();
        radix_select::FindBucket16(first, second, rank, bucket);
        RegTensor<uint16_t> zero;
        Reg::Duplicate(zero, uint16_t(0), all);
        Reg::Gather(bucket, bucket, zero);

        RegTensor<uint16_t> preceding;
        RegTensor<uint16_t> laneMask;
        RegTensor<uint16_t> inHalf;
        RegTensor<uint16_t> atFirst;
        RegTensor<uint16_t> atSecond;
        RegTensor<uint16_t> atBucket;
        RegTensor<uint16_t> before;
        Reg::Duplicate(laneMask, uint16_t(127), all);
        Reg::And(inHalf, bucket, laneMask, all);
        Reg::Gather(atFirst, first, inHalf);
        Reg::Gather(atSecond, second, inHalf);
        MaskReg upper;
        Reg::Compares<uint16_t, CMPMODE::GE>(upper, bucket, uint16_t(VECTOR_B16_LANES), all);
        Reg::Select(atBucket, atSecond, atFirst, upper);

        Reg::Adds(preceding, bucket, uint16_t(-1), all);
        Reg::And(inHalf, preceding, laneMask, all);
        Reg::Gather(atFirst, first, inHalf);
        Reg::Gather(atSecond, second, inHalf);
        Reg::Compares<uint16_t, CMPMODE::GE>(upper, preceding, uint16_t(VECTOR_B16_LANES), all);
        Reg::Select(before, atSecond, atFirst, upper);
        MaskReg firstBucket;
        Reg::Compares<uint16_t, CMPMODE::EQ>(firstBucket, bucket, uint16_t(0), all);
        Reg::Select(before, zero, before, firstBucket);
        Reg::Sub(equal, atBucket, before, all);
        Reg::Sub(rank, rank, before, all);
    }

    // 每组先读取候选值及其索引的高、低 16 位，再将三者连续写回各自数组的前部。
    // 源位置递增且满足 positions[j] >= j，因此写回当前组时不会覆盖后续组的源数据。
    template <bool IS_WARMUP>
    static __simd_callee__ inline void CompactCandidates(__ubuf__ T* values, __ubuf__ uint16_t* low,
                                                         __ubuf__ uint16_t* high, __ubuf__ uint16_t* positions,
                                                         uint32_t count)
    {
        for (uint32_t off = 0; off < count; off += gatherLanes) {
            uint32_t valid = min(count - off, gatherLanes);
            uint32_t remaining = valid;
            auto active16 = Reg::UpdateMask<uint16_t>(remaining);
            RegTensor<uint16_t> positions16;
            RegTensor<uint16_t> indexLow;
            RegTensor<uint16_t> indexHigh;
            Reg::LoadAlign(positions16, positions + off);
            if constexpr (IS_WARMUP) {
                // 预热区连续且位于虚拟块 0，只为入选位置生成索引，高 16 位恒为零。
                Reg::Adds(indexLow, positions16, uint16_t(Config::INDEX_BIAS), active16);
                Reg::Duplicate(indexHigh, uint16_t(0), active16);
            } else {
                Reg::Gather(indexLow, low, positions16, active16);
                Reg::Gather(indexHigh, high, positions16, active16);
            }
            if constexpr (narrowValues) {
                auto* raw = reinterpret_cast<__ubuf__ NarrowRaw*>(values);
                RegTensor<NarrowRaw> selected;
                typed16::GatherNarrowValues(raw, positions16, selected, active16);
                auto valueMask = Reg::UpdateMask<NarrowRaw>(valid);
                Reg::StoreAlign(raw + off, selected, valueMask);
            } else {
                typed_detail::GatherWideValues(values, positions16, values + off, valid);
            }
            Reg::StoreAlign(low + off, indexLow, active16);
            Reg::StoreAlign(high + off, indexHigh, active16);
        }
        // 后续组只读尚未覆盖的位置，整批压缩完成后再同步给下一次读取。
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    // 按阈值过滤输入并追加候选。
    static __simd_callee__ inline uint32_t FilterIndices(__ubuf__ T* input, uint32_t count, PageKey threshold,
                                                         uint32_t base, __ubuf__ uint16_t* low,
                                                         __ubuf__ uint32_t* state)
    {
        // 同一块内的索引高 16 位相同。两种比较方式共用低 16 位压缩流，每块只读取一次计数。
        CompactStream stream;
        stream.Init();
        if constexpr (useFloatFilter) {
            uint16_t upperKey = threshold >> (sizeof(T) == 4 ? 16 : 0);
            if constexpr (!IS_LARGEST) {
                upperKey = static_cast<uint16_t>(~upperKey); // 取最小值时，先还原阈值的自然顺序。
            }
            if (upperKey & 0x8000U) {
                FilterFloatWords<true>(input, count, upperKey, base, low, stream);
            } else {
                FilterFloatWords<false>(input, count, upperKey, base, low, stream);
            }
        } else {
            FilterByKey(input, count, threshold, base, low, stream);
        }
        stream.Finish(stream, low);
        // GetSpr 只能在标量侧调用。向量侧将 AR 写回 UB，按两条过滤路径共用的 16 位下标换算数量。
        asc_storealign_squeeze_status(state + PAGE_FILTER_BYTES);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        return state[PAGE_FILTER_BYTES] / sizeof(uint16_t);
    }

    // 按阈值符号选择比较方式，每轮直接筛选 128 个元素的高 16 位（16 位浮点为完整编码）。
    template <bool POSITIVE>
    static __simd_callee__ inline void FilterFloatWords(__ubuf__ T* input, uint32_t count, uint16_t upperKey,
                                                        uint32_t base, __ubuf__ uint16_t* low, CompactStream& stream)
    {
        const uint16_t cutoff = POSITIVE ? upperKey ^ 0x8000U : static_cast<uint16_t>(~upperKey);
        auto all = Reg::CreateMask<uint16_t>();
        RegTensor<uint16_t> lane;
        Reg::Arange(reinterpret_cast<RegTensor<int16_t>&>(lane), static_cast<int16_t>(base));
        uint32_t remaining = count;
        for (uint32_t i = 0; i < count; i += VECTOR_B16_LANES) {
            auto active = Reg::UpdateMask<uint16_t>(remaining);
            MaskReg keep;
            BuildFloatFilterMask<POSITIVE>(input + i, cutoff, active, keep);
            stream.Append(stream, low, lane, keep);
            Reg::Adds(lane, lane, uint16_t(VECTOR_B16_LANES), all);
        }
    }

    template <bool POSITIVE>
    static __simd_callee__ inline void BuildFloatFilterMask(__ubuf__ T* input, uint16_t cutoff, MaskReg& active,
                                                            MaskReg& keep)
    {
        RegTensor<uint16_t> raw;
        if constexpr (std::is_same_v<T, float>) {
            // 正阈值取最大或负阈值取最小时，边界桶中低半字为零的项排在已有 K 项之后。
            // 高半字向上取整后严格比较，仍会保留同桶内低半字非零的有限值。
            typed16::LoadFloatHighWord<POSITIVE == IS_LARGEST>(reinterpret_cast<__ubuf__ uint16_t*>(input), raw);
        } else {
            Reg::LoadAlign(raw, reinterpret_cast<__ubuf__ uint16_t*>(input));
        }
        if constexpr (POSITIVE) {
            constexpr auto cmp = IS_LARGEST ? CMPMODE::GT : (std::is_same_v<T, float> ? CMPMODE::LE : CMPMODE::LT);
            Reg::Compares<Reg::DefaultType, cmp>(keep, reinterpret_cast<RegTensor<int16_t>&>(raw),
                                                 static_cast<int16_t>(cutoff), active);
        } else {
            constexpr auto cmp = IS_LARGEST ? (std::is_same_v<T, float> ? CMPMODE::LE : CMPMODE::LT) : CMPMODE::GT;
            Reg::Compares<Reg::DefaultType, cmp>(keep, raw, cutoff, active);
        }
    }

    // 通用比较键每轮处理 64 项，压缩前将位置和掩码转换为 16 位。
    static __simd_callee__ inline void FilterByKey(__ubuf__ T* input, uint32_t count, PageKey threshold,
                                                   uint32_t virtualBase, __ubuf__ uint16_t* low, CompactStream& stream)
    {
        auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        RegTensor<uint32_t> lane;
        Reg::Arange(reinterpret_cast<RegTensor<int32_t>&>(lane), 0);
        uint32_t remaining = count;
        for (uint32_t off = 0; off < count; off += VECTOR_B32_LANES) {
            auto active = Reg::UpdateMask<uint32_t>(remaining);
            MaskReg selected;
            BuildKeyFilterMask(input + off, threshold, active, selected);
            RegTensor<uint32_t> position;
            Reg::Adds(position, lane, virtualBase + off, all);
            RegTensor<uint16_t> positions16;
            MaskReg m16;
            Reg::Pack(positions16, position);
            Reg::Pack(m16, selected);
            stream.Append(stream, low, positions16, m16);
        }
    }

    static __simd_callee__ inline void BuildKeyFilterMask(__ubuf__ T* input, PageKey threshold, MaskReg& active,
                                                          MaskReg& selected)
    {
        RegTensor<uint32_t> key;
        RegTensor<uint32_t> high;
        typed_detail::LoadSelectionKeys<T, IS_LARGEST>(input, 0, key, high);
        if constexpr (sizeof(T) == 8) {
            // 64 位键先比较高位，仅在高位相等时比较低位。
            MaskReg equalHigh;
            MaskReg betterLow;
            Reg::Compares<Reg::DefaultType, CMPMODE::GT>(selected, high, uint32_t(threshold >> 32), active);
            Reg::Compares<Reg::DefaultType, CMPMODE::EQ>(equalHigh, high, uint32_t(threshold >> 32), active);
            Reg::Compares<Reg::DefaultType, CMPMODE::GT>(betterLow, key, uint32_t(threshold), equalHigh);
            Reg::Or(selected, selected, betterLow, active);
        } else {
            // 整数使用完整比较键。已保留至少 K 个不低于阈值的候选，后续同键元素无需重复追加。
            Reg::Compares<Reg::DefaultType, CMPMODE::GT>(selected, key, threshold, active);
        }
    }

    static __simd_callee__ inline void GatherAppended(__ubuf__ T* input, __ubuf__ uint16_t* low,
                                                      __ubuf__ uint16_t* high, __ubuf__ T* output, uint32_t count,
                                                      uint32_t virtualBase)
    {
        if (count == 0) {
            return;
        }
        auto all16 = Reg::CreateMask<uint16_t>();
        RegTensor<uint16_t> indexHigh;
        Reg::Duplicate(indexHigh, uint16_t(virtualBase >> 16), all16);
        // 追加起点可能不对齐。窄类型每轮消费完整的下标向量，可跨轮复用加载和写入状态。
        Reg::UnalignRegForLoad lowState;
        Reg::UnalignRegForStore highState;
        Reg::UnalignRegForStore valueState;
        auto* destination = reinterpret_cast<__ubuf__ NarrowRaw*>(output);
        if constexpr (narrowValues) {
            Reg::LoadUnAlignPre(lowState, low);
        }
        uint32_t remaining = count;
        for (uint32_t off = 0; off < count; off += gatherLanes) {
            uint32_t valid = min(count - off, gatherLanes);
            RegTensor<uint16_t> positions;
            if constexpr (narrowValues) {
                Reg::LoadUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(positions, lowState, low, gatherLanes);
                Reg::Adds(positions, positions, uint16_t(0U - virtualBase), all16);
                auto active = Reg::UpdateMask<uint16_t>(remaining);
                RegTensor<NarrowRaw> values;
                typed16::GatherNarrowValues(reinterpret_cast<__ubuf__ NarrowRaw*>(input), positions, values, active);
                Reg::StoreUnAlign(destination, values, valueState, valid);
            } else {
                // 宽类型每轮只使用半个下标向量，按偏移加载。
                Reg::Load(positions, low + off);
                Reg::Adds(positions, positions, uint16_t(0U - virtualBase), all16);
                typed_detail::GatherWideValues(input, positions, output + off, valid);
            }
            Reg::StoreUnAlign(high, indexHigh, highState, valid);
        }
        if constexpr (narrowValues) {
            Reg::StoreUnAlignPost(destination, valueState, 0);
        }
        Reg::StoreUnAlignPost(high, highState, 0);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }

    GlobalTensor<T> inputGm_;
    __ubuf__ T* candidateValuesLocal_ = nullptr;
    __ubuf__ uint16_t* indexLowLocal_ = nullptr;
    __ubuf__ uint16_t* indexHighLocal_ = nullptr;
    __ubuf__ uint16_t* highByteCdfLocal_ = nullptr;
    __ubuf__ uint32_t* scratchLocal_ = nullptr;
    uint32_t inputTileCounts_[Config::STAGES]{};
    event_t inputSlotReady_[Config::STAGES];
};

// 先确定过滤配置，再选择独立行或分片调度。分片只写局部候选，统一使用 Upper。
template <typename T, typename Index, bool IS_LARGEST, bool IS_SORT, bool SHARDED, uint32_t K_TIER>
__aicore__ inline void RunDeepSelectFilterTier(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                               const TopKV2TilingDataSimd& tiling, TPipe& pipe)
{
    if constexpr (SHARDED) {
        using Local = TopKDeepSelectFilterByBlock<T, uint32_t, K_TIER, true, IS_LARGEST, false>;
        RunDeepSelectShards<T, Index, IS_LARGEST, IS_SORT, Local>(x, values, indices, workspace, tiling, pipe);
    } else {
        // 大档分界低于最小准入轴长，所有合法整行都使用 Upper。
        static_assert(page_tier::LARGE.upperAxisPivot < TOPK_DEEP_SELECT_MIN_AXIS);
        if constexpr (K_TIER != page_tier::LARGE.maxK) {
            if (tiling.keyParams0 == 0) {
                using Lower = TopKDeepSelectFilterByBlock<T, Index, K_TIER, false, IS_LARGEST, IS_SORT>;
                return RunDeepSelectOp<Lower>(x, values, indices, workspace, tiling, pipe);
            }
        }
        using Upper = TopKDeepSelectFilterByBlock<T, Index, K_TIER, true, IS_LARGEST, IS_SORT>;
        RunDeepSelectOp<Upper>(x, values, indices, workspace, tiling, pipe);
    }
}

template <typename T, typename Index, bool IS_LARGEST, bool IS_SORT, bool SHARDED = false>
__aicore__ inline void RunDeepSelectFilter(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                           const TopKV2TilingDataSimd& tiling, TPipe& pipe)
{
    using namespace page_tier;
    // 模式 12 的 keyParams1 保存分片策略，模式 15 由 Host 直接传入档位。
    const uint32_t tier = SHARDED ? DeepSelectFilterTier(tiling.topKRealValue).maxK : tiling.keyParams1;
    switch (tier) {
        case SMALL.maxK:
            return RunDeepSelectFilterTier<T, Index, IS_LARGEST, IS_SORT, SHARDED, SMALL.maxK>(x, values, indices,
                                                                                               workspace, tiling, pipe);
        case MEDIUM.maxK:
            return RunDeepSelectFilterTier<T, Index, IS_LARGEST, IS_SORT, SHARDED, MEDIUM.maxK>(
                x, values, indices, workspace, tiling, pipe);
        case LARGE.maxK:
            return RunDeepSelectFilterTier<T, Index, IS_LARGEST, IS_SORT, SHARDED, LARGE.maxK>(x, values, indices,
                                                                                               workspace, tiling, pipe);
        default:
            ascendc_assert(false, "unsupported DeepSelect page tier");
    }
}

} // namespace topkV2

#endif // 头文件保护宏 TOP_K_DEEP_SELECT_FILTER_BY_BLOCK_H
