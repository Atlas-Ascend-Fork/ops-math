/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORT_WITH_INDEX_MERGE_STREAM_NATIVE_ARCH22_H
#define SORT_WITH_INDEX_MERGE_STREAM_NATIVE_ARCH22_H
#include "merge_sort_with_index_base.h"

namespace SortWithIndexA2 {
// 每核独立处理整行，四个有序段通过固定大小的 UB 窗口流式归并，无需 CoRank 或核间同步。
template <typename T>
class MergeSortWithIndexStreamNative : public MergeSortWithIndexBase<T> {
public:
    __aicore__ inline void Process()
    {
        for (uint64_t row = GetBlockIdx(); row < this->rows_; row += GetBlockNum()) {
            CacheScores(row);
            for (uint32_t part = 0; part < STREAM_MERGE_RUNS; ++part) {
                NativeLocalSort(row, part);
            }
            NativeStreamMerge(row);
        }
    }

private:
    __aicore__ inline void CacheScores(uint64_t row)
    {
        const uint32_t n = this->length_;
        const uint32_t total = this->total_;
        auto scores = this->template At<float>(total * sizeof(float));
        if (n < total) {
            const uint32_t start = n / MERGE_SORT_RUN_ELEMENTS * MERGE_SORT_RUN_ELEMENTS;
            Duplicate(scores.template ReinterpretCast<uint32_t>()[start], uint32_t(0xff800000), total - start);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (AscendC::IsSameType<T, half>::value) {
            // 前 4*total 字节分给临时分数、半行原码及绝对值；后 4*total 字节保留整行排序分数。
            const uint32_t halfRow = total / 2;
            auto temp = this->template At<float>();
            auto raw = this->template At<uint16_t>(total * VALUE_BYTES);
            auto magnitude = this->template At<uint16_t>(total * VALUE_BYTES + halfRow * VALUE_BYTES);
            for (uint32_t off = 0; off < n; off += halfRow) {
                const uint32_t count = n - off < halfRow ? n - off : halfRow;
                EventSync<HardEvent::V_MTE2>();
                DataCopyPad(raw, this->input_[row * n + off], {1, count * VALUE_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                EventSync<HardEvent::MTE2_V>();
                PackFp16Scores(raw, magnitude, scores[off], temp, count, true);
            }
        } else {
            auto raw = this->template At<uint16_t>();
            auto nanScores = this->template At<float>();
            auto mask = this->small_.template Get<uint8_t>();
            DataCopyPad(raw, this->input_[row * n], {1, n * VALUE_BYTES, 0, 0, 0}, {false, 0, 0, 0});
            EventSync<HardEvent::MTE2_V>();
            Cast(scores, raw.template ReinterpretCast<T>(), RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            Compare(mask, scores, scores, CMPMODE::EQ, AlignUp(n, SIMD_ALIGN_ELEMENTS));
            PipeBarrier<PIPE_V>();
            auto words = scores.template ReinterpretCast<int32_t>();
            Mins(words, words, int32_t(0x7f7f0001), n);
            Duplicate(nanScores.template ReinterpretCast<uint32_t>(), uint32_t(0x7f7f0080), n);
            PipeBarrier<PIPE_V>();
            Select(scores, mask, scores, nanScores, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void NativeLocalSort(uint64_t row, uint32_t part)
    {
        const uint32_t off = part * this->chunk_;
        const uint32_t count = off < this->length_ ?
                                   (this->length_ - off < this->chunk_ ? this->length_ - off : this->chunk_) :
                                   0;
        auto scores = this->template At<float>(sizeof(float) * this->chunk_);
        auto tokens = this->template At<int32_t>();
        auto ping = this->template At<float>(MERGE_PROPOSAL_BYTES * this->chunk_);
        auto pong = this->template At<float>();
        DataCopy(scores, this->template At<float>(this->total_ * sizeof(float))[off], this->chunk_);
        PipeBarrier<PIPE_V>();
        if (!this->descending_) {
            Adds(scores.template ReinterpretCast<int32_t>(), scores.template ReinterpretCast<int32_t>(),
                 int32_t(-2147483647 - 1), count);
            PipeBarrier<PIPE_V>();
        }
        if (count != this->chunk_) {
            Duplicate(tokens, int32_t(0), this->chunk_);
        }
        EventSync<HardEvent::V_MTE2>();
        DataCopyPad(tokens, this->inputIndex_[row * this->length_ + off], {1, count * INDEX_BYTES, 0, 0, 0},
                    {false, 0, 0, 0});
        EventSync<HardEvent::MTE2_V>();
        Sort32(ping, scores, tokens.template ReinterpretCast<uint32_t>(), this->chunk_ / MERGE_SORT_RUN_ELEMENTS);
        PipeBarrier<PIPE_V>();
        uint32_t runs = this->chunk_ / MERGE_SORT_RUN_ELEMENTS;
        uint32_t runLength = MERGE_SORT_RUN_ELEMENTS;
        bool inPing = true;
        while (runs > 1) {
            MergeStage(inPing ? pong : ping, inPing ? ping : pong, this->chunk_, runLength, runs);
            PipeBarrier<PIPE_V>();
            inPing = !inPing;
            runLength *= MERGE_LIST_COUNT;
            runs = (runs + MERGE_LIST_COUNT - 1) / MERGE_LIST_COUNT;
        }
        EventSync<HardEvent::V_MTE3>();
        DataCopy(this->pingGm_[off * MERGE_PROPOSAL_ELEMENTS], inPing ? ping : pong,
                 this->chunk_ * MERGE_PROPOSAL_ELEMENTS);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void NativeStreamMerge(uint64_t row)
    {
        uint32_t consumed[STREAM_MERGE_RUNS] = {0, 0, 0, 0};
        uint32_t written = 0;
        const uint32_t window = this->chunk_ / 2 < STREAM_MERGE_WINDOW ? this->chunk_ / 2 : STREAM_MERGE_WINDOW;
        const uint32_t outputCapacity = window * STREAM_MERGE_RUNS;
        auto output = this->template At<float>(outputCapacity * MERGE_PROPOSAL_BYTES);
        constexpr uint32_t extractBatch = STREAM_MERGE_PAYLOAD_ELEMENTS / 2;
        auto scores = this->small_.template Get<float>();
        auto positions = this->small_.template Get<uint32_t>()[extractBatch];
        const bool overlapCopy = this->CanOverlapStreamCopy();
        const uint32_t valueOffset = overlapCopy ? this->total_ * MERGE_PROPOSAL_BYTES : 0;
        while (written < this->length_) {
            LocalTensor<float> inputs[MERGE_LIST_COUNT];
            uint16_t counts[MERGE_LIST_COUNT] = {0, 0, 0, 0};
            uint32_t ids[MERGE_LIST_COUNT], active = 0;
            // 值写回使用独立 UB 时，窗口搬入可以与上一批写回重叠。
            if (!overlapCopy) {
                EventSync<HardEvent::MTE3_MTE2>();
            }
            EventSync<HardEvent::V_MTE2>();
            bool whole = true;
            for (uint32_t part = 0; part < STREAM_MERGE_RUNS; ++part) {
                const uint32_t offset = part * this->chunk_;
                const uint32_t length = offset >= this->length_ ?
                                            0 :
                                            (this->length_ - offset < this->chunk_ ? this->length_ - offset :
                                                                                     this->chunk_);
                const uint32_t remaining = length - consumed[part];
                if (remaining) {
                    inputs[active] = this->template At<float>(active * window * MERGE_PROPOSAL_BYTES);
                    counts[active] = remaining < window ? remaining : window;
                    whole = whole && remaining <= window;
                    DataCopyPad(inputs[active],
                                this->pingGm_[(part * this->chunk_ + consumed[part]) * MERGE_PROPOSAL_ELEMENTS],
                                {1, uint32_t(counts[active]) * MERGE_PROPOSAL_BYTES, 0, 0, 0}, {false, 0, 0, 0});
                    ids[active++] = part;
                }
            }
            EventSync<HardEvent::MTE2_V>();
            // 独立写回区不与 MrgSort 的窗口及结果重叠。解包复用索引和值缓冲前再等待写回。
            if (!overlapCopy) {
                EventSync<HardEvent::MTE3_V>();
            }
            uint32_t merged[MERGE_LIST_COUNT] = {0, 0, 0, 0};
            if (active == 1) {
                merged[0] = counts[0];
                DataCopy(output, inputs[0],
                         AlignUp(uint32_t(counts[0]), UB_BLOCK_BYTES / MERGE_PROPOSAL_BYTES) * MERGE_PROPOSAL_ELEMENTS);
            } else {
                for (uint32_t list = active; list < MERGE_LIST_COUNT; ++list) {
                    inputs[list] = inputs[0];
                }
                MrgSortSrcList<float> lists(inputs[0], inputs[1], inputs[2], inputs[3]);
                if (whole) {
                    // 剩余记录均在 UB，直接归并完所有段，避免某一路先空后再回读其它段。
                    MrgSort<float, false>(output, lists, counts, merged, (1U << active) - 1, 1);
                    for (uint32_t i = 0; i < active; ++i)
                        merged[i] = counts[i];
                } else {
                    MrgSort<float, true>(output, lists, counts, merged, (1U << active) - 1, 1);
                }
            }
            uint32_t count = 0;
            for (uint32_t list = 0; list < active; ++list) {
                consumed[ids[list]] += merged[list];
                count += merged[list];
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t begin = 0; begin < count; begin += extractBatch) {
                uint32_t part = count - begin < extractBatch ? count - begin : extractBatch;
                const uint32_t destination = written + begin;
                const uint32_t valid = destination < this->length_ ?
                                           (this->length_ - destination < part ? this->length_ - destination : part) :
                                           0;
                if (valid) {
                    EventSync<HardEvent::MTE3_V>();
                    auto values = this->template At<T>(valueOffset);
                    const auto records = output[begin * MERGE_PROPOSAL_ELEMENTS];
                    if constexpr (AscendC::IsSameType<T, half>::value) {
                        uint64_t selected = 0;
                        GatherMask(values.template ReinterpretCast<uint16_t>(),
                                   records.template ReinterpretCast<uint16_t>(), uint8_t(3), true, 4 * valid,
                                   {1, 1, 0, 0}, selected);
                        PipeBarrier<PIPE_V>();
                        auto signs = positions.template ReinterpretCast<uint16_t>();
                        GatherMask(signs, records.template ReinterpretCast<uint16_t>(), uint8_t(4), true, 4 * valid,
                                   {1, 1, 0, 0}, selected);
                        PipeBarrier<PIPE_V>();
                        ShiftRight(signs, signs, uint16_t(15), valid);
                        PipeBarrier<PIPE_V>();
                        ShiftLeft(signs, signs, uint16_t(15), valid);
                        PipeBarrier<PIPE_V>();
                        if (!this->descending_) {
                            Adds(signs.template ReinterpretCast<int16_t>(), signs.template ReinterpretCast<int16_t>(),
                                 int16_t(-32768), valid);
                            PipeBarrier<PIPE_V>();
                        }
                        auto bits = values.template ReinterpretCast<uint16_t>();
                        Or(bits, bits, signs, valid);
                        PipeBarrier<PIPE_V>();
                        GatherMask(positions, records.template ReinterpretCast<uint32_t>(), uint8_t(2), true, 2 * valid,
                                   {1, 1, 0, 0}, selected);
                    } else {
                        Extract(scores, positions, records,
                                AlignUp(valid, MERGE_SORT_RUN_ELEMENTS) / MERGE_SORT_RUN_ELEMENTS);
                        PipeBarrier<PIPE_V>();
                        if (!this->descending_) {
                            Adds(scores.template ReinterpretCast<int32_t>(), scores.template ReinterpretCast<int32_t>(),
                                 int32_t(-2147483647 - 1), valid);
                            PipeBarrier<PIPE_V>();
                        }
                        // BF16 普通分数低半字为零，两个哨兵的高低半字相加还原正无穷和标准 NaN。
                        auto words = scores.template ReinterpretCast<int32_t>();
                        Muls(words, words, int32_t(65537), valid);
                        PipeBarrier<PIPE_V>();
                        uint64_t selected = 0;
                        GatherMask(values.template ReinterpretCast<uint16_t>(),
                                   scores.template ReinterpretCast<uint16_t>(), uint8_t(2), true, 2 * valid,
                                   {1, 1, 0, 0}, selected);
                    }
                    EventSync<HardEvent::V_MTE3>();
                    DataCopyPad(this->output_[row * this->length_ + destination],
                                values.template ReinterpretCast<uint16_t>(), {1, valid * VALUE_BYTES, 0, 0, 0});
                    DataCopyPad(this->outputIndex_[row * this->length_ + destination],
                                positions.template ReinterpretCast<int32_t>(), {1, valid * INDEX_BYTES, 0, 0, 0});
                }
            }
            written += count;
        }
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace SortWithIndexA2
#endif // SORT_WITH_INDEX_MERGE_STREAM_NATIVE_ARCH22_H
