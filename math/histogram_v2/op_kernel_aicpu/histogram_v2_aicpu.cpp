/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "histogram_v2_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <limits>
#include <type_traits>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 1;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr int32_t MAX_INPUT_RANK = 8;
constexpr int64_t DEFAULT_BINS = 100;
constexpr const char* HISTOGRAM_OP_NAME = "Histogram";
template <typename T>
bool AutoRange(const T* input, int64_t count, double& low, double& high)
{
    low = std::numeric_limits<double>::infinity();
    high = -low;
    for (int64_t i = 0; i < count; ++i) {
        const double value = static_cast<double>(input[i]);
        if (!std::isnan(value)) {
            low = std::min(low, value);
            high = std::max(high, value);
        }
    }
    if (low > high) {
        return false; // All values are NaN, so the histogram stays empty.
    }
    if (low == high && std::isfinite(low)) {
        const double center = low;
        low = center - 1;
        high = center + 1;
        if constexpr (std::is_same_v<T, float>) {
            const auto value = static_cast<float>(center);
            constexpr float infinity = std::numeric_limits<float>::infinity();
            low = std::min(low, static_cast<double>(std::nextafter(value, -infinity)));
            high = std::max(high, static_cast<double>(std::nextafter(value, infinity)));
            // At either finite float limit, reflect the available gap in double precision.
            if (!std::isfinite(low)) {
                low = center - (high - center);
            } else if (!std::isfinite(high)) {
                high = center + (center - low);
            }
        }
    }
    return true;
}

template <typename T>
uint32_t Histogram(const CpuKernelContext& ctx, int64_t bins)
{
    using Out = typename std::conditional<std::is_same<T, Eigen::half>::value, float, T>::type;
    const DataType type = ctx.Input(0)->GetDataType() == DT_FLOAT16 ? DT_FLOAT : ctx.Input(0)->GetDataType();
    KERNEL_CHECK_FALSE(ctx.Output(0)->GetDataType() == type, KERNEL_STATUS_PARAM_INVALID,
                       "Expected output type %d, got %d.", static_cast<int>(type),
                       static_cast<int>(ctx.Output(0)->GetDataType()));
    const auto* inputData = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* binCounts = static_cast<Out*>(ctx.Output(0)->GetData());
    std::fill_n(binCounts, bins, Out(0));
    const int64_t inputCount = ctx.Input(0)->NumElements();
    if (inputCount == 0) {
        return KERNEL_STATUS_OK;
    }
    double low = ctx.GetAttr("min") ? ctx.GetAttr("min")->GetFloat() : 0;
    double high = ctx.GetAttr("max") ? ctx.GetAttr("max")->GetFloat() : 0;
    if (low == high && !AutoRange(inputData, inputCount, low, high)) {
        return KERNEL_STATUS_OK;
    }
    KERNEL_CHECK_FALSE(std::isfinite(low) && std::isfinite(high) && low < high, KERNEL_STATUS_PARAM_INVALID,
                       "Expected finite min < max, got min=%g, max=%g.", low, high);
    for (int64_t i = 0; i < inputCount; ++i) {
        const double value = static_cast<double>(inputData[i]);
        if (value >= low && value <= high) {
            const int64_t bin = static_cast<int64_t>((value - low) * bins / (high - low));
            const int64_t index = std::min(bin, bins - 1);
            if constexpr (std::is_same_v<Out, int32_t>) {
                KERNEL_CHECK_FALSE(binCounts[index] < std::numeric_limits<int32_t>::max(), KERNEL_STATUS_PARAM_INVALID,
                                   "Count for bin %" PRId64 " exceeds INT32_MAX.", index);
            }
            ++binCounts[index];
        }
    }
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t HistogramCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }

    const int32_t rank = ctx.Input(0)->GetTensorShape()->GetDims();
    KERNEL_CHECK_FALSE(rank >= 0 && rank <= MAX_INPUT_RANK, KERNEL_STATUS_PARAM_INVALID,
                       "Expected x rank in [0, %d], got %d.", MAX_INPUT_RANK, rank);
    const auto bins = ctx.GetAttr("bins") ? ctx.GetAttr("bins")->GetInt() : DEFAULT_BINS;
    KERNEL_CHECK_FALSE(bins > 0 && bins <= std::numeric_limits<int32_t>::max() && bins == ctx.Output(0)->NumElements(),
                       KERNEL_STATUS_PARAM_INVALID, "bins=%ld must be a positive INT32 equal to the output length %ld.",
                       bins, ctx.Output(0)->NumElements());
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT16:
            return Histogram<Eigen::half>(ctx, bins);
        case DT_FLOAT:
            return Histogram<float>(ctx, bins);
        case DT_INT32:
            return Histogram<int32_t>(ctx, bins);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(HISTOGRAM_OP_NAME, HistogramCpuKernel);
} // namespace aicpu
