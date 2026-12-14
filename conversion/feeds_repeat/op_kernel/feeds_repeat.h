/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file feeds_repeat.h
 * \brief
 */
#ifndef FEEDS_REPEAT_H
#define FEEDS_REPEAT_H
#include "kernel_operator.h"

namespace FeedsRepeat {
using namespace AscendC;

template <typename T1, typename T2>
class FeedsRepeatND {
public:
    __aicore__ inline FeedsRepeatND() {}
    __aicore__ inline void Init(GM_ADDR feeds, GM_ADDR feeds_repeat_times, GM_ADDR y,
                                const FeedsRepeatTilingData* __restrict tiling_data);
    __aicore__ inline void Process();

private:
    __aicore__ inline void RepeatTimesCast();
    __aicore__ inline int64_t SumRepeatTimesExact(uint32_t start, uint32_t end);
    __aicore__ inline void ClearOutputSpace();
    __aicore__ inline void ComputeStartDest();
    __aicore__ inline void RepeatSingleRow();
    __aicore__ inline void RepeatMultiRow();

protected:
    TPipe pipe;
    GlobalTensor<T1> feeds_gm;
    GlobalTensor<T2> feeds_repeat_times_gm;
    GlobalTensor<T1> y_gm;

    TQue<QuePosition::VECIN, 1> in_queue;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> in_out_queue;

    TBuf<TPosition::VECCALC> feeds_repeat_times_float_buf;
    TBuf<TPosition::VECCALC> end_sum_buf;
    TBuf<TPosition::VECCALC> end_sum_int64_buf;
    TBuf<TPosition::VECCALC> sum_result_buf;
    TBuf<TPosition::VECCALC> sum_result_int64_buf;

    LocalTensor<T1> row;
    LocalTensor<T2> feeds_repeat_times_ub;
    LocalTensor<float> feeds_repeat_times_float;
    LocalTensor<float> end_sum;
    LocalTensor<float> sum_result;
    LocalTensor<int64_t> end_sum_int64;
    LocalTensor<int64_t> sum_result_int64;

    uint32_t length;
    uint32_t length_aligned;
    uint32_t start_row;
    uint32_t end_row;
    int64_t elem_row;
    int64_t elem_per_loop;
    int64_t core_index;
    int64_t max_core_num;
    int64_t core_per_group = 0;
    int64_t core_moreover = 0;
    int64_t empty_size;
    int64_t row_per_core;
    int64_t row_left;
    int64_t repeat_times = 0;
    int64_t y_start_index = 0;
    int64_t end_index = 0;
    int64_t group_num = 0;
    int64_t group_id = -1;
    int64_t block_in_group = 1;
    int64_t id_in_group = -1;
    int64_t index;
    uint32_t start_aligned;
    int64_t loop_num;
    int64_t loop_left;
    int64_t start_index;
    int64_t elem_loop;
    int64_t left_index;
    const int64_t align_num = 32;
    const int64_t cast_num = 4;
    const float fp32_exact_limit = 16777216.0f;
    bool exact_times = false;

    event_t event_v_to_s;
    event_t event_mte3_to_v;
    DataCopyExtParams copyParams{1, 0, 0, 0, 0};
    DataCopyExtParams copyParams_repeat{1, 0, 0, 0, 0};
    DataCopyExtParams copyParams_left{1, 0, 0, 0, 0};
    DataCopyPadExtParams<T1> padParams{false, 0, 0, 0};
    DataCopyPadExtParams<T2> padParams_repeat{false, 0, 0, 0};
    SumParams sumParams{1, 0, 0};
    SumParams sumParams_total{1, 0, 0};
};

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::Init(GM_ADDR feeds, GM_ADDR feeds_repeat_times, GM_ADDR y,
                                                   const FeedsRepeatTilingData* __restrict tiling_data)
{
    elem_row = tiling_data->elem_row;
    elem_per_loop = tiling_data->elem_per_loop;
    length = tiling_data->length;
    length_aligned = tiling_data->length_aligned;
    max_core_num = tiling_data->max_core_num;
    core_per_group = tiling_data->core_per_group;
    core_moreover = tiling_data->core_moreover;
    empty_size = tiling_data->empty_size;
    row_per_core = tiling_data->row_per_core;
    row_left = tiling_data->row_left;
    core_index = GetBlockIdx();

    feeds_gm.SetGlobalBuffer((__gm__ T1*)feeds);
    feeds_repeat_times_gm.SetGlobalBuffer((__gm__ T2*)feeds_repeat_times);
    y_gm.SetGlobalBuffer((__gm__ T1*)y);

    pipe.InitBuffer(in_out_queue, 2, elem_per_loop * sizeof(T1));
    pipe.InitBuffer(in_queue, 1, length_aligned * sizeof(T2));
    pipe.InitBuffer(feeds_repeat_times_float_buf, length_aligned * sizeof(float));
    pipe.InitBuffer(end_sum_buf, align_num);
    pipe.InitBuffer(end_sum_int64_buf, align_num);
    pipe.InitBuffer(sum_result_buf, align_num);
    pipe.InitBuffer(sum_result_int64_buf, align_num);

    event_mte3_to_v = static_cast<event_t>(pipe.FetchEventID<HardEvent::MTE3_V>());
    event_v_to_s = static_cast<event_t>(pipe.FetchEventID<HardEvent::V_S>());
}

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::RepeatTimesCast()
{
    copyParams_repeat.blockLen = length * (uint32_t)sizeof(T2);
    feeds_repeat_times_ub = in_queue.AllocTensor<T2>();
    DataCopyPad(feeds_repeat_times_ub, feeds_repeat_times_gm, copyParams_repeat, padParams_repeat);
    in_queue.EnQue(feeds_repeat_times_ub);
    feeds_repeat_times_ub = in_queue.DeQue<T2>();
    Cast(feeds_repeat_times_float, feeds_repeat_times_ub, RoundMode::CAST_RINT, length_aligned);
    // feeds_repeat_times 中的负值按 0 处理（与参考实现一致），避免累加行偏移回退
    Maxs(feeds_repeat_times_float, feeds_repeat_times_float, 0.0f, static_cast<int32_t>(length_aligned));
}

template <typename T1, typename T2>
__aicore__ inline int64_t FeedsRepeatND<T1, T2>::SumRepeatTimesExact(uint32_t start, uint32_t end)
{
    // int64 标量精确累加，并按 output_feeds_size 饱和：fp32 累加在 2^24 以上会丢整数位，
    // 此路径用于保证大重复次数下的行偏移精确
    if (empty_size <= 0) {
        return 0;
    }
    int64_t sum = 0;
    for (uint32_t i = start; i < end; i++) {
        int64_t times = static_cast<int64_t>(feeds_repeat_times_ub.GetValue(i));
        if (times <= 0) {
            continue;
        }
        int64_t remain = empty_size - sum;
        if (times >= remain) {
            return empty_size;
        }
        sum += times;
    }
    return sum;
}

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::ClearOutputSpace()
{
    end_sum = end_sum_buf.Get<float>();
    end_sum_int64 = end_sum_int64_buf.Get<int64_t>();
    // 计算清零起始地址
    sumParams_total.inner = length_aligned;
    sumParams_total.n = length;
    Sum(end_sum, feeds_repeat_times_float, sumParams_total);
    SetFlag<HardEvent::V_S>(event_v_to_s);
    WaitFlag<HardEvent::V_S>(event_v_to_s);
    // fp32 仅能精确表示 2^24 以内的整数：总重复次数小于 2^24 时，各元素与所有部分和均可精确表示，
    // fp32 归约结果可信；否则改用 int64 标量累加，避免 16777217 被舍入为 16777216 造成行偏移错位
    exact_times = !(end_sum.GetValue(0) < fp32_exact_limit);
    if (exact_times) {
        end_index = SumRepeatTimesExact(0, length);
    } else {
        Cast(end_sum_int64, end_sum, RoundMode::CAST_RINT, cast_num);
        SetFlag<HardEvent::V_S>(event_v_to_s);
        WaitFlag<HardEvent::V_S>(event_v_to_s);
        end_index += end_sum_int64.GetValue(0);
    }
    // int64 极端重复次数经 float32 归约后可能溢出，且 sum(repeats) 允许大于 output_feeds_size：
    // 将清零起点钳制到 [0, empty_size]，避免负偏移写入或清零范围被放大
    if (end_index < 0) {
        end_index = 0;
    }
    if (end_index > empty_size) {
        end_index = empty_size;
    }
    int64_t empty_rows = empty_size - end_index;
    int64_t empty_per_core = (empty_rows * elem_row) / max_core_num;
    int64_t empty_left = (empty_rows * elem_row) % max_core_num;
    if ((core_index == 0) && ((empty_per_core + empty_left) != 0)) {
        InitOutput<T1>(y_gm[end_index * elem_row], empty_per_core + empty_left, 0);
    }
    if ((core_index != 0) && (empty_per_core != 0)) {
        InitOutput<T1>(y_gm[end_index * elem_row + core_index * empty_per_core + empty_left], empty_per_core, 0);
    }
    SetFlag<HardEvent::MTE3_V>(event_mte3_to_v);
    WaitFlag<HardEvent::MTE3_V>(event_mte3_to_v);
}

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::ComputeStartDest()
{
    sum_result = sum_result_buf.Get<float>();
    sum_result_int64 = sum_result_int64_buf.Get<int64_t>();
    // 计算搬运起始地址
    if (start_row != 0) {
        if (exact_times) {
            y_start_index = SumRepeatTimesExact(0, start_row);
            return;
        }
        sumParams.inner = start_aligned;
        sumParams.n = start_row;
        Sum(sum_result, feeds_repeat_times_float, sumParams);
        Cast(sum_result_int64, sum_result, RoundMode::CAST_RINT, cast_num);
        SetFlag<HardEvent::V_S>(event_v_to_s);
        WaitFlag<HardEvent::V_S>(event_v_to_s);
        y_start_index += sum_result_int64.GetValue(0);
        // fp32 归约溢出防御：与 ClearOutputSpace 的 end_index 保持同一钳制口径
        if (y_start_index < 0) {
            y_start_index = 0;
        }
        if (y_start_index > empty_size) {
            y_start_index = empty_size;
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::RepeatSingleRow()
{
    feeds_repeat_times_float = feeds_repeat_times_float_buf.Get<float>();
    repeat_times = feeds_repeat_times_ub.GetValue(start_row);
    if (repeat_times < 0) {
        repeat_times = 0;
    }
    int64_t repeat_left = repeat_times % block_in_group;
    int64_t repeat_start = id_in_group * (repeat_times / block_in_group) +
                           (id_in_group < repeat_left ? id_in_group : repeat_left);
    int64_t repeat_end = repeat_start + (repeat_times / block_in_group) + (id_in_group < repeat_left ? 1 : 0);
    // 截断：不写入超过 output_feeds_size 的行（sum(repeat) > output_feeds_size 时丢弃超出部分）
    int64_t row_remain = empty_size - y_start_index;
    if (row_remain < 0) {
        row_remain = 0;
    }
    repeat_start = repeat_start < row_remain ? repeat_start : row_remain;
    repeat_end = repeat_end < row_remain ? repeat_end : row_remain;
    // 本核写出份额为空时无需读入 feeds 行
    if (repeat_start >= repeat_end) {
        return;
    }
    for (int64_t j = 0; j < loop_num; j++) {
        row = in_out_queue.AllocTensor<T1>();
        DataCopyPad(row, feeds_gm[start_index + elem_per_loop * j], copyParams, padParams);
        in_out_queue.EnQue<QuePosition::VECIN, QuePosition::VECOUT, T1>(row);
        row = in_out_queue.DeQue<QuePosition::VECIN, QuePosition::VECOUT, T1>();
        for (int64_t k = repeat_start; k < repeat_end; k++) {
            DataCopyPad(y_gm[(y_start_index + k) * elem_row + elem_per_loop * j], row, copyParams);
        }
        in_out_queue.FreeTensor(row);
    }
    if (loop_left != 0) {
        copyParams_left.blockLen = (uint32_t)(loop_left * sizeof(T1));
        row = in_out_queue.AllocTensor<T1>();
        DataCopyPad(row, feeds_gm[left_index], copyParams_left, padParams);
        in_out_queue.EnQue<QuePosition::VECIN, QuePosition::VECOUT, T1>(row);
        row = in_out_queue.DeQue<QuePosition::VECIN, QuePosition::VECOUT, T1>();
        for (int64_t k = repeat_start; k < repeat_end; k++) {
            DataCopyPad(y_gm[(y_start_index + k) * elem_row + elem_loop], row, copyParams_left);
        }
        in_out_queue.FreeTensor(row);
    }
}

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::RepeatMultiRow()
{
    int64_t loop_start;
    for (int64_t i = start_row; i < end_row; i++) {
        loop_start = elem_row * i;
        repeat_times = feeds_repeat_times_ub.GetValue(i);
        if (repeat_times < 0) {
            repeat_times = 0;
        }
        // 截断：不写入超过 output_feeds_size 的行（sum(repeat) > output_feeds_size 时丢弃超出部分）
        int64_t row_remain = empty_size - y_start_index;
        if (row_remain < 0) {
            row_remain = 0;
        }
        int64_t write_times = repeat_times < row_remain ? repeat_times : row_remain;
        for (int64_t j = 0; (j < loop_num) && (write_times > 0); j++) {
            row = in_out_queue.AllocTensor<T1>();
            DataCopyPad(row, feeds_gm[loop_start + elem_per_loop * j], copyParams, padParams);
            in_out_queue.EnQue<QuePosition::VECIN, QuePosition::VECOUT, T1>(row);
            row = in_out_queue.DeQue<QuePosition::VECIN, QuePosition::VECOUT, T1>();
            for (int64_t k = 0; k < write_times; k++) {
                DataCopyPad(y_gm[(y_start_index + k) * elem_row + elem_per_loop * j], row, copyParams);
            }
            in_out_queue.FreeTensor(row);
        }
        if ((loop_left != 0) && (write_times > 0)) {
            copyParams_left.blockLen = (uint32_t)(loop_left * sizeof(T1));
            row = in_out_queue.AllocTensor<T1>();
            DataCopyPad(row, feeds_gm[loop_start + elem_loop], copyParams_left, padParams);
            in_out_queue.EnQue<QuePosition::VECIN, QuePosition::VECOUT, T1>(row);
            row = in_out_queue.DeQue<QuePosition::VECIN, QuePosition::VECOUT, T1>();
            for (int64_t k = 0; k < write_times; k++) {
                DataCopyPad(y_gm[(y_start_index + k) * elem_row + elem_loop], row, copyParams_left);
            }
            in_out_queue.FreeTensor(row);
        }
        // 累加已写入行数；钳制到 empty_size，避免极端重复次数下 int64 溢出或越界
        int64_t row_remain_after = empty_size - y_start_index;
        if (row_remain_after < 0) {
            row_remain_after = 0;
        }
        if (repeat_times >= row_remain_after) {
            y_start_index = empty_size;
        } else {
            y_start_index += repeat_times;
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void FeedsRepeatND<T1, T2>::Process()
{
    if (core_per_group != 0) {
        // 行数大于核数
        group_num = (max_core_num - core_moreover) / core_per_group;
        if (core_index < core_moreover * (core_per_group + 1)) {
            block_in_group = core_per_group + 1;
            group_id = core_index / block_in_group;
            id_in_group = core_index % block_in_group;
        } else {
            block_in_group = core_per_group;
            group_id = (core_index - core_moreover) / core_per_group;
            id_in_group = (core_index - core_moreover) % core_per_group;
        }
    }
    // feeds分核
    index = core_per_group == 0 ? core_index : group_id;
    start_row = index * row_per_core + (index < row_left ? index : row_left);
    end_row = start_row + row_per_core + (index < row_left ? 1 : 0);
    start_aligned = (start_row * sizeof(float) + align_num - 1) / align_num * align_num / sizeof(float);
    // feeds一行拆分
    loop_num = elem_row / elem_per_loop;
    loop_left = elem_row % elem_per_loop;
    start_index = elem_row * start_row;
    elem_loop = elem_per_loop * loop_num;
    left_index = start_index + elem_loop;
    feeds_repeat_times_float = feeds_repeat_times_float_buf.Get<float>();
    RepeatTimesCast();
    ClearOutputSpace();
    ComputeStartDest();
    if (elem_row <= elem_per_loop) {
        copyParams.blockLen = (uint32_t)(elem_row * sizeof(T1));
    } else {
        copyParams.blockLen = (uint32_t)(elem_per_loop * sizeof(T1));
    }
    if (core_per_group != 0) { // 一行多核
        RepeatSingleRow();
    } else { // 一核多行
        RepeatMultiRow();
    }
    in_queue.FreeTensor(feeds_repeat_times_ub);
}

} // namespace FeedsRepeat
#endif // FEEDS_REPEAT_H
