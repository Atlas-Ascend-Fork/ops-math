/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_RESIDENT_H
#define TOP_K_DEEP_SELECT_RESIDENT_H
#include "top_k_deep_select_common.h"

namespace topkV2 {

// 仅处理调用方传入的一行，复用其 UB 和流水资源，不负责核间调度。
template <typename T, typename T_INDEX_TO, bool IS_LARGEST, bool IS_SORT>
class DeepSelectResidentRow {
    static constexpr uint32_t BYTE_BITS = 8;
    static constexpr uint32_t HALF_ROW_DIVISOR = 2;

public:
    __aicore__ inline void ProcessRow(const TopKSelectRowArgs<T, T_INDEX_TO>& row, AscendC::TPipe* pipe,
                                      uint32_t indexBase = 0, __gm__ uint32_t* candidateIndices = nullptr)
    {
        args = row;
        pipe_ = pipe;
        // 32 位整数分片的值和行内索引在工作区连续存放，合并阶段一次搬入，省去排序后再次等待搬运。
        constexpr bool nativeInt32 = std::is_same_v<T, int32_t> || std::is_same_v<T, uint32_t>;
        const uint32_t inputCount = nativeInt32 && candidateIndices != nullptr ? 2 * args.axisSize : args.axisSize;
        InitRowLayout(inputCount);
        auto* rowInput = args.input + args.rowId * args.axisSize;
        auto* rowValues = args.values + args.rowId * args.k;
        auto* rowIndices = args.indices + args.rowId * args.k;
        typed_detail::CopyInTile(inputLocal_, rowInput, inputCount);
        // 16 位输入或 FP32 排序时，最终入选位置保存在位置区尾部，前部与原输入区合并用作排序工作区。
        auto* positions = positionsLocal_;
        auto* permutation = stateLocal_ + TOPK_DEEP_SELECT_RADIX_STATE_WORDS;
        if constexpr (IS_SORT && (sizeof(T) == sizeof(uint16_t) || std::is_same_v<T, float>)) {
            positions = reinterpret_cast<__ubuf__ uint32_t*>(selectedLocal_) - outputSlots_;
            permutation = reinterpret_cast<__ubuf__ uint32_t*>(inputLocal_ + outputSlots_);
        }
        __ubuf__ T* selected = inputLocal_;
        if (SelectResidentPositions(positions) == SelectionResult::AllKeysEqual) {
            // 64 位键全部相同时直接输出行首 K 项。
            WriteSequentialIndices(selectedIndicesLocal_, args.k, indexBase);
        } else if constexpr (IS_SORT) {
            // 入选位置按行内顺序排列，稳定排序保留同值项的先后顺序。
            typed_detail::GatherValuesByPosition(inputLocal_, positions, selectedLocal_, args.k);
            deep_select_sort::SortCandidateValues<T, T_INDEX_TO, IS_LARGEST>(
                selectedLocal_, positions, inputLocal_, selectedIndicesLocal_, permutation, outputSlots_, args.k);
        } else {
            typed_detail::GatherWide(inputLocal_, positions, selectedLocal_, selectedIndicesLocal_, args.k, indexBase);
            selected = selectedLocal_;
        }

        // 多核分片合并时，候选位置按表原地映射回原始行索引。
        if (candidateIndices != nullptr) {
            auto* mapping = positionsLocal_;
            if constexpr (nativeInt32) {
                mapping = reinterpret_cast<__ubuf__ uint32_t*>(inputLocal_ + args.axisSize);
            } else {
                typed_detail::CopyInTile(mapping, candidateIndices, args.axisSize);
            }
            MapSortedIndices(mapping, selectedIndicesLocal_, selectedIndicesLocal_, args.k);
        }
        typed_detail::CopyOutTopK(rowValues, rowIndices, selected, selectedIndicesLocal_, args.k);
    }

private:
    // PositionsReady 表示 positionsLocal_ 已填好；AllKeysEqual 表示可直接取行首 K 项。
    enum class SelectionResult { PositionsReady, AllKeysEqual };

    __aicore__ inline void InitRowLayout(uint32_t inputCount)
    {
        const uint32_t rowSlots = DeepSelectVectorSlots(args.axisSize);
        outputSlots_ = DeepSelectVectorSlots(args.k);
        inputLocal_ = reinterpret_cast<__ubuf__ T*>(args.ubBase);
        positionsLocal_ = reinterpret_cast<__ubuf__ uint32_t*>(inputLocal_ + DeepSelectVectorSlots(inputCount));
        selectedLocal_ = reinterpret_cast<__ubuf__ T*>(positionsLocal_ + rowSlots);
        selectedIndicesLocal_ = reinterpret_cast<__ubuf__ T_INDEX_TO*>(selectedLocal_ + outputSlots_);
        // 布局与 DeepSelectResidentBytes 的容量计算对应。筛选结束后，排序可复用输入区和位置区。
        auto* histogramBase = reinterpret_cast<__ubuf__ uint32_t*>(selectedIndicesLocal_ + outputSlots_);
        cdfLocal_ = reinterpret_cast<__ubuf__ uint16_t*>(histogramBase);
        stateLocal_ = histogramBase + TOPK_DEEP_SELECT_RADIX_BINS;
        if constexpr (sizeof(T) == 4) {
            compactLocal_ = reinterpret_cast<__ubuf__ T*>(histogramBase + TOPK_RESIDENT_STATE_WORDS);
        }
    }

    __aicore__ inline SelectionResult SelectResidentPositions(__ubuf__ uint32_t*& positions)
    {
        // 每个输入元素占用一个值和一个 32 位位置，能驻留 UB 的行长不超过 16 位索引范围。
        static_assert(TOPK_DEEP_SELECT_UB_BYTES / (sizeof(T) + sizeof(uint32_t)) <= UINT16_MAX);
        using Key = std::conditional_t<sizeof(T) == 8, uint64_t, uint32_t>;
        constexpr Key maxKey = sizeof(T) == 1 ? Key(UINT8_MAX) : sizeof(T) == 2 ? Key(UINT16_MAX) : Key(-1);
        auto* candidates = inputLocal_;
        uint32_t count = args.axisSize, rank = args.k;
        Key prefix = 0, mask = 0;
        int byte = sizeof(T) - 1;
        if constexpr (sizeof(T) == 8) {
            byte = InitWideKeyPrefix(prefix, mask);
            if (byte < 0) {
                return SelectionResult::AllKeysEqual;
            }
        }
        for (; byte >= 0; --byte) {
            // 驻留行按第 K 小的排名键细分，比较方向与分页路径相反。
            BuildRadixHistogram<T, !IS_LARGEST>(candidates, count, cdfLocal_, prefix, mask, byte);
            const auto info = RefineRadixBucket(cdfLocal_, stateLocal_, byte, rank, prefix, mask, pipe_);
            if constexpr (sizeof(T) == 4) {
                // 若边界桶内元素需全部保留，剩余低位无需再细分。
                if (rank == info.through - info.before) {
                    prefix |= ~mask;
                    rank = args.k;
                    break;
                }
                if (byte == sizeof(T) - 1 && TryCompactFirstBucket((~prefix) & mask, info.through)) {
                    candidates = compactLocal_;
                    count = info.through;
                }
            }
            typed_detail::SyncScalarToVector(pipe_);
        }
        const Key threshold = maxKey ^ prefix;
        if constexpr (sizeof(T) == sizeof(uint32_t) && (!IS_SORT || !IsRadixFloat<T>)) {
            // 首轮压缩保留了原始位置，只需在较短的候选序列中筛选并映射。FP32 有序路径需为排序保留位置区尾部。
            if (count < args.axisSize &&
                DeepSelectVectorSlots(count) + outputSlots_ <= DeepSelectVectorSlots(args.axisSize)) {
                auto* offsets = reinterpret_cast<__ubuf__ uint32_t*>(selectedIndicesLocal_);
                typed_detail::SelectPositions<T, IS_LARGEST, uint32_t, false>(candidates, count, uint32_t(threshold), 0,
                                                                              rank, offsets, nullptr);
                positions = positionsLocal_ + DeepSelectVectorSlots(count);
                MapSortedIndices(positionsLocal_, offsets, positions, args.k);
                return SelectionResult::PositionsReady;
            }
        }
        typed_detail::SelectPositions<T, IS_LARGEST, uint32_t, false>(inputLocal_, args.axisSize, uint32_t(threshold),
                                                                      uint32_t(uint64_t(threshold) >> 32), rank,
                                                                      positions, nullptr);
        return SelectionResult::PositionsReady;
    }

    __aicore__ inline int InitWideKeyPrefix(uint64_t& prefix, uint64_t& mask)
    {
        // 跳过整行比较键共有的高位字节。返回首个不同字节的位置，-1 表示整行键相同。
        int byte = sizeof(uint64_t) - 1;
        typed_detail::DeepSelectKeyBounds<T, !IS_LARGEST>(inputLocal_, args.axisSize, stateLocal_);
        typed_detail::SyncVectorToScalar(pipe_);
        const uint64_t base = (uint64_t(stateLocal_[2 * RADIX_STATE_STRIDE]) << 32) | stateLocal_[0];
        const uint64_t last = (uint64_t(stateLocal_[3 * RADIX_STATE_STRIDE]) << 32) | stateLocal_[RADIX_STATE_STRIDE];
        if (base == last) {
            return -1;
        }
        const uint64_t different = base ^ last;
        while ((different >> (byte * BYTE_BITS)) == 0) {
            mask |= uint64_t(UINT8_MAX) << (byte * BYTE_BITS);
            --byte;
        }
        prefix = base & mask;
        typed_detail::SyncScalarToVector(pipe_);
        return byte;
    }

    __aicore__ inline bool TryCompactFirstBucket(uint32_t lower, uint32_t count)
    {
        // 首轮筛选后仅剩不足半行时，压缩候选用于后续直方图统计，原始输入仍用于恢复位置。
        if (lower == 0 || count >= args.axisSize / HALF_ROW_DIVISOR) {
            return false;
        }
        // SelectPositions 使用严格大于比较，阈值减一以包含边界桶。
        typed_detail::SelectPositions<T, IS_LARGEST, uint32_t, false, true>(inputLocal_, args.axisSize, lower - 1, 0, 0,
                                                                            positionsLocal_, nullptr);
        typed_detail::GatherValuesByPosition(inputLocal_, positionsLocal_, compactLocal_, count);
        return true;
    }

    TopKSelectRowArgs<T, T_INDEX_TO> args{};
    TPipe* pipe_ = nullptr;
    uint32_t outputSlots_ = 0;
    __ubuf__ T* inputLocal_ = nullptr;
    __ubuf__ uint32_t* positionsLocal_ = nullptr;
    __ubuf__ T* selectedLocal_ = nullptr;
    __ubuf__ T_INDEX_TO* selectedIndicesLocal_ = nullptr;
    __ubuf__ uint16_t* cdfLocal_ = nullptr;
    __ubuf__ T* compactLocal_ = nullptr;
    __ubuf__ uint32_t* stateLocal_ = nullptr;
};

// 两阶段筛选共用分片布局和合并流程。首轮由调用方选择整片驻留或流式过滤。
template <typename T, typename Index, bool IS_LARGEST, bool IS_SORT, typename LocalSelector>
__aicore__ inline void RunDeepSelectShards(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                           const TopKV2TilingDataSimd& tiling, AscendC::TPipe& pipe)
{
    const uint32_t lanes = tiling.lastDimNeedCore;
    const uint64_t row = AscendC::GetBlockIdx() / lanes;
    const uint32_t lane = AscendC::GetBlockIdx() % lanes;
    const uint32_t n = tiling.lastAxisNum;
    const uint32_t k = tiling.topKRealValue;
    const uint32_t shardK = DeepSelectShardK(k, sizeof(T));
    // 普通分片向下对齐，余量交给末核。Host 保证每片至少有 shardK 项。
    const uint32_t size = DeepSelectCandidateShardSize(n, lanes);
    const uint32_t begin = lane * size;
    const uint32_t count = lane + 1 == lanes ? n - begin : size;
    const auto layout = GetDeepSelectMultiCoreLayout(tiling.unsortedDimNum, k, k, lanes, sizeof(T), sizeof(Index),
                                                     IS_SORT, DeepSelectMultiCoreStrategy::SHARDED);
    auto* scratch = workspace + row * DeepSelectShardRowBytes(shardK, lanes, sizeof(T));
    auto* candidates = reinterpret_cast<__gm__ T*>(scratch);
    auto* positions = reinterpret_cast<__gm__ uint32_t*>(scratch + layout.indicesOffset);
    AscendC::TBuf<AscendC::TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, TOPK_DEEP_SELECT_UB_BYTES);
    auto* ub = reinterpret_cast<__ubuf__ uint8_t*>(buffer.Get<uint8_t>().GetPhyAddr());
    const TopKSelectRowArgs<T, uint32_t> shard{reinterpret_cast<__gm__ T*>(x) + row * n + begin,
                                               candidates + lane * shardK,
                                               positions + lane * shardK,
                                               ub,
                                               count,
                                               shardK,
                                               0};
    LocalSelector local;
    local.ProcessRow(shard, &pipe, begin);

    // 等所有核写回局部候选后，每行首核复用同一块 UB，按原始行内下标合并。
    static constexpr AscendC::SyncAllConfig sync = {PIPE_MTE3, PIPE_MTE2};
    AscendC::SyncAll<true, sync>();
    if (lane == 0) {
        const TopKSelectRowArgs<T, Index> merged{candidates,
                                                 reinterpret_cast<__gm__ T*>(values) + row * k,
                                                 reinterpret_cast<__gm__ Index*>(indices) + row * k,
                                                 ub,
                                                 lanes * shardK,
                                                 k,
                                                 0};
        DeepSelectResidentRow<T, Index, IS_LARGEST, IS_SORT> selector;
        selector.ProcessRow(merged, &pipe, 0, positions);
    }
}

} // namespace topkV2

#endif // TOP_K_DEEP_SELECT_RESIDENT_H
