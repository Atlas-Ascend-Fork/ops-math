/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CUMULATIVE_EXTREMA_H
#define OPS_CUMULATIVE_EXTREMA_H

#include <algorithm>
#include <cmath>
#include <limits>
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace cumulative {
constexpr uint32_t INDICES_OUTPUT = 1;
constexpr int64_t MIN_PARALLEL_LINES = 2;
constexpr int64_t PARALLEL_BYTES = 512 * 1024;

template <typename T, typename Index, typename Compare>
uint32_t Scan(const CpuKernelContext& ctx, int64_t axis, Compare update)
{
    const auto* x = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* y = static_cast<T*>(ctx.Output(0)->GetData());
    auto* indices = static_cast<Index*>(ctx.Output(INDICES_OUTPUT)->GetData());
    const auto dims = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(axis >= 0 && static_cast<size_t>(axis) < dims.size(), KERNEL_STATUS_PARAM_INVALID,
                       "Scan axis %ld is outside rank %zu.", axis, dims.size());
    const int64_t depth = dims[axis];
    const int64_t count = ctx.Input(0)->NumElements();
    if (count == 0) {
        return KERNEL_STATUS_OK;
    }
    KERNEL_CHECK_FALSE(depth <= std::numeric_limits<Index>::max(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Axis %ld has length %ld, exceeding the index type limit %ld. Use INT64 indices.",
                       ctx.GetOpType().c_str(), axis, depth, static_cast<int64_t>(std::numeric_limits<Index>::max()));
    int64_t stride = 1;
    for (size_t i = axis + 1; i < dims.size(); ++i) {
        stride *= dims[i];
    }
    KERNEL_CHECK_FALSE(depth > 0 && stride > 0, KERNEL_STATUS_PARAM_INVALID,
                       "Expected positive scan dimensions, got depth=%ld and stride=%ld on axis %ld.", depth, stride,
                       axis);
    const auto scan = [x, y, indices, depth, stride, update](int64_t start, int64_t end) {
        for (int64_t line = start; line < end; ++line) {
            const int64_t base = ((line / stride) * stride * depth) + (line % stride);
            T best = x[base];
            Index pos = 0;
            for (int64_t k = 0; k < depth; ++k) {
                const auto i = base + k * stride;
                // The most recent equal extremum (or NaN) wins.
                if (update(x[i], best) || std::isnan(static_cast<double>(x[i]))) {
                    best = x[i];
                    pos = static_cast<Index>(k);
                }
                y[i] = best;
                indices[i] = pos;
            }
        }
    };
    const int64_t lines = count / depth;
    if (ctx.Input(0)->GetDataSize() <= PARALLEL_BYTES || lines < MIN_PARALLEL_LINES) {
        scan(0, lines);
        return KERNEL_STATUS_OK;
    }
    const int64_t cores = std::max<int64_t>(1, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
    const auto status = CpuKernelUtils::ParallelFor(ctx, lines, std::max<int64_t>(1, lines / cores), scan);
    KERNEL_CHECK_FALSE(status == KERNEL_STATUS_OK, status, "[%s] ParallelFor failed with status %u.",
                       ctx.GetOpType().c_str(), status);
    return KERNEL_STATUS_OK;
}
template <typename T, typename Compare>
uint32_t Compute(const CpuKernelContext& ctx, int64_t axis, Compare update)
{
    switch (ctx.Output(INDICES_OUTPUT)->GetDataType()) {
        case DT_INT32:
            return Scan<T, int32_t>(ctx, axis, update);
        case DT_INT64:
            return Scan<T, int64_t>(ctx, axis, update);
        default:
            KERNEL_LOG_ERROR("Expected INT32 or INT64 indices, got type %d.",
                             static_cast<int>(ctx.Output(INDICES_OUTPUT)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
} // namespace cumulative
} // namespace aicpu

#endif // OPS_CUMULATIVE_EXTREMA_H
