/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sort_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 1;
constexpr uint32_t OUTPUT_COUNT = 2;
constexpr int64_t PARALLEL_START = 1024;
constexpr int64_t LIMITED_CORE_END = 36 * 1024;
constexpr int64_t SMALL_WORKLOAD_CORES = 4;
constexpr const char* SORT_OP_NAME = "Sort";
constexpr uint32_t INDEX_SLOT = 1;
template <typename T>
uint32_t SortSlices(const CpuKernelContext& ctx, int64_t length, int64_t stride, bool stable, bool descending)
{
    if (length == 0 || stride == 0) {
        return KERNEL_STATUS_OK;
    }
    const auto* inputData = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* outputData = static_cast<T*>(ctx.Output(0)->GetData());
    auto* indices = static_cast<int32_t*>(ctx.Output(INDEX_SLOT)->GetData());
    const auto lines = ctx.Input(0)->NumElements() / length;
    using Entry = std::pair<T, int32_t>;
    const auto compare = [descending](const Entry& left, const Entry& right) {
        const bool leftIsNan = std::isnan(static_cast<double>(left.first));
        const bool rightIsNan = std::isnan(static_cast<double>(right.first));
        if (leftIsNan != rightIsNan) {
            return descending ? leftIsNan : rightIsNan;
        }
        return descending ? left.first > right.first : left.first < right.first;
    };
    const auto work = [inputData, outputData, indices, length, stride, stable, compare](int64_t start, int64_t end) {
        std::vector<Entry> data(length);
        for (int64_t i = start; i < end; ++i) {
            const int64_t base = ((i / stride) * length * stride) + (i % stride);
            for (int32_t j = 0; j < length; ++j) {
                data[j] = {inputData[base + j * stride], j};
            }
            if (stable) {
                std::stable_sort(data.begin(), data.end(), compare);
            } else {
                std::sort(data.begin(), data.end(), compare);
            }
            for (int64_t j = 0; j < length; ++j) {
                outputData[base + j * stride] = data[j].first;
                indices[base + j * stride] = data[j].second;
            }
        }
    };
    if (lines < PARALLEL_START) {
        work(0, lines);
        return KERNEL_STATUS_OK;
    }
    int64_t cores = std::max<int64_t>(1, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
    if (lines <= LIMITED_CORE_END) {
        cores = std::min(cores, SMALL_WORKLOAD_CORES);
    }
    const auto status = CpuKernelUtils::ParallelFor(ctx, lines, std::max<int64_t>(1, lines / cores), work);
    KERNEL_CHECK_FALSE(status == KERNEL_STATUS_OK, status, "[%s] ParallelFor failed with status %u.",
                       ctx.GetOpType().c_str(), status);
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t SortCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }

    const auto shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const int64_t rank = std::max<size_t>(shape.size(), 1);
    int64_t axis = ctx.GetAttr("axis") ? ctx.GetAttr("axis")->GetInt() : -1;
    KERNEL_CHECK_FALSE(axis >= -rank && axis < rank, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] axis=%ld is outside [-%ld, %ld) for x=[%s].", ctx.GetOpType().c_str(), axis, rank, rank,
                       VectorToString(shape).c_str());
    KERNEL_CHECK_FALSE(ctx.Output(0)->GetDataType() == ctx.Input(0)->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "Expected y1 to have x type %d, got %d.", static_cast<int>(ctx.Input(0)->GetDataType()),
                       static_cast<int>(ctx.Output(0)->GetDataType()));
    const auto outputShape = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    const auto indicesShape = ctx.Output(INDEX_SLOT)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(outputShape == shape && indicesShape == shape, KERNEL_STATUS_PARAM_INVALID,
                       "Expected y1 and y2 to match x=[%s], got [%s] and [%s].", VectorToString(shape).c_str(),
                       VectorToString(outputShape).c_str(), VectorToString(indicesShape).c_str());
    KERNEL_CHECK_FALSE(ctx.Output(INDEX_SLOT)->GetDataType() == DT_INT32, KERNEL_STATUS_PARAM_INVALID,
                       "Expected y2 to have type INT32, got %d.",
                       static_cast<int>(ctx.Output(INDEX_SLOT)->GetDataType()));
    if (axis < 0) {
        axis += rank;
    }
    const int64_t length = shape.empty() ? 1 : shape[axis];
    KERNEL_CHECK_FALSE(length >= 0 && length <= INT32_MAX, KERNEL_STATUS_PARAM_INVALID,
                       "Length %ld along axis %ld must be in [0, INT32_MAX].", length, axis);
    int64_t stride = 1;
    for (size_t i = axis + 1; i < shape.size(); ++i) {
        stride *= shape[i];
    }
    const bool stable = ctx.GetAttr("stable") && ctx.GetAttr("stable")->GetBool();
    const bool descending = ctx.GetAttr("descending") && ctx.GetAttr("descending")->GetBool();
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT16:
            return SortSlices<Eigen::half>(ctx, length, stride, stable, descending);
        case DT_FLOAT:
            return SortSlices<float>(ctx, length, stride, stable, descending);
        case DT_INT16:
            return SortSlices<int16_t>(ctx, length, stride, stable, descending);
        case DT_INT8:
            return SortSlices<int8_t>(ctx, length, stride, stable, descending);
        case DT_UINT8:
            return SortSlices<uint8_t>(ctx, length, stride, stable, descending);
        case DT_INT32:
            return SortSlices<int32_t>(ctx, length, stride, stable, descending);
        case DT_INT64:
            return SortSlices<int64_t>(ctx, length, stride, stable, descending);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(SORT_OP_NAME, SortCpuKernel);
} // namespace aicpu
