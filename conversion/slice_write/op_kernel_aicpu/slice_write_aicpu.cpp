/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "slice_write_aicpu.h"
#include "aicpu/math_aicpu_register.h"

#include <atomic>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/kernel_util.h"

namespace aicpu {
struct SliceWriteDimensions {
    int64_t x_cols;
    int64_t value_cols;
    int64_t row_count;
};
} // namespace aicpu

namespace {
const char* const kSliceWrite = "SliceWrite";
const uint32_t kInputNum = 3;
const uint32_t kOutputNum = 1;
const int32_t kMinDimNum = 1;
const int32_t kDimNum = 2;
constexpr uint64_t kSerialCopyBytes = 4U * 1024U;

template <typename T>
bool RangeSliceWrite(int64_t start, int64_t end, const aicpu::Tensor* x, const aicpu::Tensor* value, int64_t row_offset,
                     int64_t col_offset, const aicpu::SliceWriteDimensions& dims)
{
    const int64_t value_col_num = dims.value_cols;
    T* value_data = static_cast<T*>(value->GetData());
    int64_t value_offset = start * value_col_num;
    T* value_start = value_data + value_offset;

    const int64_t x_col_num = dims.x_cols;
    T* x_data = static_cast<T*>(x->GetData());
    int64_t x_offset = (row_offset + start) * x_col_num + col_offset;
    T* x_start = x_data + x_offset;
    int64_t x_left_size = static_cast<int64_t>(x->GetDataSize()) - x_offset * static_cast<int64_t>(sizeof(T));
    KERNEL_LOG_INFO("Slice write begin, x data offset[%ld], x col num[%ld], "
                    "value offset[%ld], value col num[%ld], start[%ld], end[%ld]",
                    x_offset, x_col_num, value_offset, value_col_num, start, end);
    for (int64_t i = start; i < end; ++i) {
        auto ret = memcpy_s(x_start, static_cast<size_t>(x_left_size), value_start,
                            static_cast<size_t>(value_col_num) * sizeof(T));
        KERNEL_CHECK_FALSE(ret == EOK, false, "[%s] copy to output failed, output left size [%ld], copy size [%ld].",
                           kSliceWrite, x_left_size, value_col_num * static_cast<int64_t>(sizeof(T)));
        value_start += value_col_num;
        x_start += x_col_num;
        x_left_size -= x_col_num * static_cast<int64_t>(sizeof(T));
    }
    return true;
}

bool CopySliceRange(int64_t start, int64_t end, const aicpu::Tensor* x, const aicpu::Tensor* value, int64_t row_offset,
                    int64_t col_offset, aicpu::DataType x_type, const aicpu::SliceWriteDimensions& dims)
{
    switch (x_type) {
        case aicpu::DT_FLOAT16:
            return RangeSliceWrite<Eigen::half>(start, end, x, value, row_offset, col_offset, dims);
        case aicpu::DT_FLOAT:
            return RangeSliceWrite<float>(start, end, x, value, row_offset, col_offset, dims);
        case aicpu::DT_DOUBLE:
            return RangeSliceWrite<double>(start, end, x, value, row_offset, col_offset, dims);
        case aicpu::DT_INT32:
            return RangeSliceWrite<int32_t>(start, end, x, value, row_offset, col_offset, dims);
        case aicpu::DT_INT64:
            return RangeSliceWrite<int64_t>(start, end, x, value, row_offset, col_offset, dims);
        default:
            KERNEL_LOG_ERROR("Unsupported input x data type[%s].", aicpu::DTypeStr(x_type).c_str());
            return false;
    }
}
} // namespace

namespace aicpu {
bool SliceWriteCpuKernel::CheckValueSupported(const DataType input_x_type) const
{
    switch (input_x_type) {
        case DT_FLOAT16:
        case DT_FLOAT:
        case DT_DOUBLE:
        case DT_INT32:
        case DT_INT64:
            return true;
        default:
            KERNEL_LOG_ERROR("Unsupported input x data type[%s]", DTypeStr(input_x_type).c_str());
            return false;
    }
}

KernelStatus SliceWriteCpuKernel::Check(const Tensor* x, const Tensor* value, int64_t row_offset, int64_t col_offset,
                                        DataType& x_type, SliceWriteDimensions& dims)
{
    x_type = x->GetDataType();
    if (!CheckValueSupported(x_type)) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto value_type = value->GetDataType();
    KERNEL_CHECK_FALSE(value_type == x_type, KERNEL_STATUS_PARAM_INVALID,
                       "Expected input [value] data type [%s] to match input [x], but received [%s].",
                       DTypeStr(x_type).c_str(), DTypeStr(value_type).c_str());

    KERNEL_CHECK_FALSE((row_offset >= 0 && col_offset >= 0), KERNEL_STATUS_PARAM_INVALID,
                       "Input [begin] offsets must be >= 0, row offset[%ld], col offset[%ld].", row_offset, col_offset);

    const auto x_shape = x->GetTensorShape();
    const int32_t rank = x_shape->GetDims();
    KERNEL_CHECK_FALSE((rank >= kMinDimNum && rank <= kDimNum), KERNEL_STATUS_PARAM_INVALID,
                       "Input[x] dims value must be in range [1, 2], but got[%d].", rank);

    const auto value_shape = value->GetTensorShape();
    const int32_t value_rank = value_shape->GetDims();
    KERNEL_CHECK_FALSE((value_rank == rank), KERNEL_STATUS_PARAM_INVALID,
                       "Input [x] dims value[%d] must be equal to input [value] dims value[%d].", rank, value_rank);

    const int32_t col_index = rank - 1;
    const int64_t x_cols = x_shape->GetDimSize(col_index);
    const int64_t value_cols = value_shape->GetDimSize(col_index);
    KERNEL_CHECK_FALSE((value_cols >= 0 && value_cols <= x_cols && col_offset <= x_cols - value_cols),
                       KERNEL_STATUS_PARAM_INVALID, "Column offset [%ld] is outside the input shape.", col_offset);

    dims = {x_cols, value_cols, 1};
    if (rank == kDimNum) {
        const int64_t x_rows = x_shape->GetDimSize(0);
        const int64_t value_rows = value_shape->GetDimSize(0);
        KERNEL_CHECK_FALSE((value_rows >= 0 && value_rows <= x_rows && row_offset <= x_rows - value_rows),
                           KERNEL_STATUS_PARAM_INVALID, "Row offset [%ld] is outside the input shape.", row_offset);
        dims.row_count = value_rows;
    } else {
        KERNEL_CHECK_FALSE((row_offset == 0), KERNEL_STATUS_PARAM_INVALID,
                           "Input [begin] row offset must be 0 for a 1D input, but got[%ld].", row_offset);
    }
    return KERNEL_STATUS_OK;
}

KernelStatus SliceWriteCpuKernel::GetBeginValue(const Tensor* begin, int64_t& row_offset, int64_t& col_offset)
{
    auto begin_data = begin->GetData();
    auto begin_data_type = begin->GetDataType();
    auto shape = begin->GetTensorShape();
    KERNEL_CHECK_FALSE((shape->GetDims() == 1), KERNEL_STATUS_INNER_ERROR,
                       "Input [begin] dims value must be 1, but got[%d].", shape->GetDims());
    auto begin_value_num = shape->NumElements();
    KERNEL_CHECK_FALSE((begin_value_num >= 1 && begin_value_num <= static_cast<int64_t>(kDimNum)),
                       KERNEL_STATUS_INNER_ERROR, "Input [begin] must contain one or two elements, but got [%ld].",
                       begin_value_num);
    if (begin_data_type == DT_INT32) {
        col_offset = static_cast<int32_t*>(begin_data)[begin_value_num - 1];
        if (begin_value_num > 1) {
            row_offset = static_cast<int32_t*>(begin_data)[0];
        }
    } else if (begin_data_type == DT_INT64) {
        col_offset = static_cast<int64_t*>(begin_data)[begin_value_num - 1];
        if (begin_value_num > 1) {
            row_offset = static_cast<int64_t*>(begin_data)[0];
        }
    } else {
        KERNEL_LOG_ERROR("Unsupported input begin data type[%s]", DTypeStr(begin_data_type).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    return KERNEL_STATUS_OK;
}

uint32_t SliceWriteCpuKernel::ValidateInputOutput(CpuKernelContext& ctx, Tensor*& x, Tensor*& begin,
                                                  const Tensor*& value, Tensor*& output)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Check SliceWrite params failed.");
    x = ctx.Input(0);
    begin = ctx.Input(1);
    value = ctx.Input(2);
    output = ctx.Output(0);
    auto x_data = x->GetData();
    auto output_data = output->GetData();
    if (x_data != output_data) {
        KERNEL_LOG_ERROR("Input x and output x must be same tensor");
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

uint32_t SliceWriteCpuKernel::Compute(CpuKernelContext& ctx)
{
    Tensor* x = nullptr;
    Tensor* begin = nullptr;
    const Tensor* value = nullptr;
    Tensor* output = nullptr;
    uint32_t ret = ValidateInputOutput(ctx, x, begin, value, output);
    KERNEL_CHECK_FALSE((ret == static_cast<uint32_t>(KERNEL_STATUS_OK)), ret, "Validate input output failed, ret=[%u].",
                       ret);

    int64_t row_offset = 0;
    int64_t col_offset = 0;
    ret = static_cast<uint32_t>(GetBeginValue(begin, row_offset, col_offset));
    KERNEL_CHECK_FALSE((ret == static_cast<uint32_t>(KERNEL_STATUS_OK)), ret, "Get begin value failed, ret=[%u].", ret);

    auto x_type = DT_UNDEFINED;
    SliceWriteDimensions dims{};
    KERNEL_CHECK_ERROR(static_cast<uint32_t>(Check(x, value, row_offset, col_offset, x_type, dims)));

    const uint64_t copy_bytes = value->GetDataSize();
    if (copy_bytes == 0) {
        return KERNEL_STATUS_OK;
    }
    if (dims.row_count == 1 || copy_bytes <= kSerialCopyBytes) {
        return CopySliceRange(0, dims.row_count, x, value, row_offset, col_offset, x_type, dims) ?
                   KERNEL_STATUS_OK :
                   KERNEL_STATUS_INNER_ERROR;
    }
    std::atomic<bool> shard_ret(true);
    const auto shard_copy = [&](int64_t start, int64_t end) {
        if (!CopySliceRange(start, end, x, value, row_offset, col_offset, x_type, dims)) {
            shard_ret.store(false, std::memory_order_relaxed);
        }
    };
    ret = CpuKernelUtils::ParallelFor(ctx, dims.row_count, 1, shard_copy);
    KERNEL_CHECK_FALSE((ret == static_cast<uint32_t>(KERNEL_STATUS_OK) && shard_ret.load()),
                       static_cast<uint32_t>(KERNEL_STATUS_INNER_ERROR), "ParallelFor failed, ret=[%u].", ret);
    return static_cast<uint32_t>(KERNEL_STATUS_OK);
}

OPS_MATH_REGISTER_CPU_KERNELV2(kSliceWrite, SliceWriteCpuKernel);
} // namespace aicpu
