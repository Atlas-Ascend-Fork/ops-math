/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SORT_WITH_INDEX_MERGE_SINGLE_RUN_ARCH22_H
#define SORT_WITH_INDEX_MERGE_SINGLE_RUN_ARCH22_H

#include "merge_sort_with_index_native.h"

namespace SortWithIndexA2 {
// 整行的两份排序数组均放入 UB。有限值记录直接携带 INT32 索引；
// 含 NaN 时使用可逆键并直接携带 INT32 索引。
template <typename T>
class MergeSortWithIndexSingleRun : public NativeMergeSortWithIndex<T> {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR outputIndex, GM_ADDR workspace,
                                const SortWithIndexTilingDataA2& data)
    {
        NativeMergeSortWithIndex<T>::template Init<false>(x, index, y, outputIndex, workspace, data);
    }

    __aicore__ inline void Process()
    {
        uint32_t remainingRankRows = 0;
        for (uint32_t wave = 0; wave < this->rowsPerCore_; ++wave) {
            const uint64_t row = uint64_t(GetBlockIdx()) * this->rowsPerCore_ + wave;
            if (row >= this->rows_)
                continue;
            constexpr bool wholeBf16Row = AscendC::IsSameType<T, bfloat16_t>::value;
            const bool directRank = remainingRankRows != 0;
            if (directRank)
                --remainingRankRows;
            if (this->fineCompact_ || directRank) {
                this->cachedInput_ = false;
                this->cachedScores_ = false;
                this->nativeValues_ = false;
            } else {
                this->nativeValues_ = this->template UseFiniteValues<wholeBf16Row>(row);
                // 可逆键可处理任意输入。连续处理多行时，遇到 NaN 后用同一表示处理后续三行。
                if (!wholeBf16Row && !this->nativeValues_ && this->rowsPerCore_ >= MERGE_LIST_COUNT &&
                    this->length_ <= STREAM_SINGLE_RUN_AXIS_LIMIT) {
                    remainingRankRows = MERGE_LIST_COUNT - 1;
                }
            }
            this->rankValues_ = !this->nativeValues_;
            this->carryPayload_ = true;
            this->halfRecords_ = this->nativeValues_ && AscendC::IsSameType<T, half>::value;
            this->overrideOff_ = 0;
            this->overrideCount_ = this->length_;
            LocalTensor<float> sorted;
            if constexpr (wholeBf16Row) {
                sorted = this->fineCompact_ || directRank ? this->NativeLocalSort(row, 0, false, false) :
                                                            this->template NativeLocalSort<true>(row, 0, false, false);
            } else {
                sorted = this->halfRecords_ ? this->HalfLocalSort(row, 0) : this->NativeLocalSort(row, 0, false, false);
            }
            if (this->halfRecords_ || this->mappedBf16Scores_ ||
                (this->rankValues_ && this->length_ <= STREAM_SINGLE_RUN_AXIS_LIMIT)) {
                const uint32_t bankBytes = this->chunk_ * MERGE_PROPOSAL_BYTES;
                const uint32_t scratch = sorted.GetPhyAddr() == this->template At<float>().GetPhyAddr() ? bankBytes : 0;
                WriteCarriedRow(row, sorted, scratch);
                continue;
            }
            if (this->length_ > STREAM_SINGLE_RUN_AXIS_LIMIT) {
                WriteCarriedSlices(row, sorted);
                continue;
            }
            auto records = this->template At<float>(this->chunk_ * MERGE_PROPOSAL_BYTES);
            if (sorted.GetPhyAddr() != records.GetPhyAddr()) {
                DataCopy(records, sorted, this->chunk_ * MERGE_PROPOSAL_ELEMENTS);
                PipeBarrier<PIPE_V>();
            }
            WriteCarriedRow(row, records);
        }
    }

private:
    __aicore__ inline void WriteCarriedSlices(uint64_t row, LocalTensor<float> sorted)
    {
        // 解包时读取最后一次归并的结果，另一份排序数组已空闲。
        const uint32_t bankBytes = this->chunk_ * MERGE_PROPOSAL_BYTES;
        const uint32_t scratch = sorted.GetPhyAddr() == this->template At<float>().GetPhyAddr() ? bankBytes : 0;
        const uint32_t emit = this->length_ > COMPACT_MERGE_LIMIT ? 6144 : NATIVE_MERGE_RUN_ELEMENTS;
        auto scores = this->template At<float>(scratch);
        auto tokens = this->template At<uint32_t>(scratch + emit * sizeof(float));
        auto values = this->template At<uint16_t>(scratch + emit * (sizeof(float) + INDEX_BYTES));
        for (uint32_t offset = 0; offset < this->length_; offset += emit) {
            const uint32_t remaining = this->length_ - offset;
            const uint32_t count = remaining < emit ? remaining : emit;
            auto records = sorted[offset * MERGE_PROPOSAL_ELEMENTS];
            if (this->rankValues_) {
                this->UnpackCarriedRecords(values, tokens, records, count);
            } else {
                const uint32_t aligned = AlignUp(count, MERGE_SORT_RUN_ELEMENTS);
                Extract(scores, tokens, records, aligned / MERGE_SORT_RUN_ELEMENTS);
                PipeBarrier<PIPE_V>();
                if (!this->descending_) {
                    Adds(scores.template ReinterpretCast<int32_t>(), scores.template ReinterpretCast<int32_t>(),
                         int32_t(-2147483647 - 1), count);
                    PipeBarrier<PIPE_V>();
                }
                Cast(values.template ReinterpretCast<T>(), scores, RoundMode::CAST_RINT, count);
            }
            EventSync<HardEvent::V_MTE3>();
            const uint64_t out = row * this->length_ + offset;
            DataCopyPad(this->output_[out], values, {1, count * VALUE_BYTES, 0, 0, 0});
            DataCopyPad(this->outputIndex_[out], tokens.template ReinterpretCast<int32_t>(),
                        {1, count * INDEX_BYTES, 0, 0, 0});
            EventSync<HardEvent::MTE3_V>();
        }
    }

    __aicore__ inline void WriteCarriedRow(uint64_t row, LocalTensor<float> records, uint32_t scratch = 0)
    {
        const uint32_t count = this->length_;
        const uint32_t sortCount = AlignUp(count, MERGE_SORT_RUN_ELEMENTS);
        // 空闲的排序数组容纳解包后的 FP32 分数和索引，末尾独立的 2*A 字节保存 BF16 输出。
        auto tokens = this->template At<uint32_t>(scratch + this->chunk_ * VALUE_BYTES);
        auto values = this->template At<uint16_t>(scratch);
        if (this->halfRecords_ || this->rankValues_) {
            this->UnpackCarriedRecords(values, tokens, records, count);
            if (this->halfRecords_ && !this->descending_) {
                Adds(values.template ReinterpretCast<int16_t>(), values.template ReinterpretCast<int16_t>(),
                     int16_t(-32768), count);
                PipeBarrier<PIPE_V>();
            }
        } else {
            auto scores = this->template At<float>(scratch);
            tokens = this->template At<uint32_t>(scratch + this->chunk_ * INDEX_BYTES);
            Extract(scores, tokens, records, sortCount / MERGE_SORT_RUN_ELEMENTS);
            PipeBarrier<PIPE_V>();
            if (!this->descending_) {
                Adds(scores.template ReinterpretCast<int32_t>(), scores.template ReinterpretCast<int32_t>(),
                     int32_t(-2147483647 - 1), count);
                PipeBarrier<PIPE_V>();
            }
            values = this->template At<uint16_t>(this->chunk_ * MERGE_PROPOSAL_BYTES * MERGE_WORKSPACE_BUFFERS);
            if constexpr (AscendC::IsSameType<T, bfloat16_t>::value) {
                if (this->mappedBf16Scores_) {
                    // 普通值的低半字为零；两个哨兵的高低半字相加分别是 0x7f80 和 0x7fff。
                    auto words = scores.template ReinterpretCast<int32_t>();
                    Muls(words, words, int32_t(65537), count);
                    PipeBarrier<PIPE_V>();
                    uint64_t selected = 0;
                    GatherMask(values, scores.template ReinterpretCast<uint16_t>(), uint8_t(2), true, 2 * count,
                               {1, 1, 0, 0}, selected);
                } else {
                    Cast(values.template ReinterpretCast<T>(), scores, RoundMode::CAST_RINT, count);
                }
            } else {
                Cast(values.template ReinterpretCast<T>(), scores, RoundMode::CAST_RINT, count);
            }
            PipeBarrier<PIPE_V>();
        }
        EventSync<HardEvent::V_MTE3>();
        DataCopyPad(this->output_[row * count], values, {1, count * VALUE_BYTES, 0, 0, 0});
        DataCopyPad(this->outputIndex_[row * count], tokens.template ReinterpretCast<int32_t>(),
                    {1, count * INDEX_BYTES, 0, 0, 0});
        PipeBarrier<PIPE_ALL>();
    }
};
} // namespace SortWithIndexA2
#endif // SORT_WITH_INDEX_MERGE_SINGLE_RUN_ARCH22_H
