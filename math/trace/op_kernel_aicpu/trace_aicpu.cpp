/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "trace_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <algorithm>
#include <complex>
#include <limits>
#include <type_traits>
#include "utils/eigen_tensor.h"
#include "aicpu/math_aicpu_register.h"
namespace aicpu {
namespace {
constexpr int32_t MATRIX_RANK = 2;
constexpr uint32_t INPUT_COUNT = 1;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr const char* TRACE_OP_NAME = "Trace";
template <typename T, typename Out>
uint32_t Trace(const CpuKernelContext& ctx, DataType dtype)
{
    KERNEL_CHECK_FALSE(ctx.Output(0)->GetDataType() == dtype, KERNEL_STATUS_PARAM_INVALID,
                       "Expected output type %d, got %d.", static_cast<int>(dtype),
                       static_cast<int>(ctx.Output(0)->GetDataType()));
    const auto shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const auto* input = static_cast<const T*>(ctx.Input(0)->GetData());
    // At most INT64_MAX diagonal entries, each at most UINT64_MAX, fit in a signed 128-bit sum.
    using FloatAccumulator = std::conditional_t<std::is_same_v<Out, Eigen::half>, float, Out>;
    using Accumulator = std::conditional_t<std::is_integral_v<Out>, __int128_t, FloatAccumulator>;
    Accumulator sum = static_cast<Accumulator>(0);
    for (int64_t i = 0; i < std::min(shape[0], shape[1]); ++i) {
        sum += static_cast<Accumulator>(input[i * shape[1] + i]);
    }
    if constexpr (std::is_integral_v<Out>) {
        // Preserve the low 64 bits of the canndev result, including for negative signed sums.
        constexpr __int128_t minValue = std::numeric_limits<Out>::min();
        constexpr __int128_t maxValue = std::numeric_limits<Out>::max();
        constexpr __int128_t range = maxValue - minValue + 1;
        sum %= range;
        if (sum > maxValue) {
            sum -= range;
        } else if (sum < minValue) {
            sum += range;
        }
    }
    *static_cast<Out*>(ctx.Output(0)->GetData()) = static_cast<Out>(sum);
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t TraceCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    KERNEL_CHECK_FALSE(ctx.Input(0)->GetTensorShape()->GetDims() == MATRIX_RANK && ctx.Output(0)->NumElements() == 1,
                       KERNEL_STATUS_PARAM_INVALID,
                       "Expected a matrix and scalar output, got input rank %d and %ld output elements.",
                       ctx.Input(0)->GetTensorShape()->GetDims(), ctx.Output(0)->NumElements());
    switch (ctx.Input(0)->GetDataType()) {
        case DT_COMPLEX128:
            return Trace<std::complex<double>, std::complex<double>>(ctx, DT_COMPLEX128);
        case DT_COMPLEX64:
            return Trace<std::complex<float>, std::complex<float>>(ctx, DT_COMPLEX64);
        case DT_DOUBLE:
            return Trace<double, double>(ctx, DT_DOUBLE);
        case DT_FLOAT:
            return Trace<float, float>(ctx, DT_FLOAT);
        case DT_FLOAT16:
            return Trace<Eigen::half, Eigen::half>(ctx, DT_FLOAT16);
        case DT_INT8:
            return Trace<int8_t, int64_t>(ctx, DT_INT64);
        case DT_UINT8:
            return Trace<uint8_t, int64_t>(ctx, DT_INT64);
        case DT_INT16:
            return Trace<int16_t, int64_t>(ctx, DT_INT64);
        case DT_UINT16:
            return Trace<uint16_t, int64_t>(ctx, DT_INT64);
        case DT_INT32:
            return Trace<int32_t, int64_t>(ctx, DT_INT64);
        case DT_UINT32:
            return Trace<uint32_t, int64_t>(ctx, DT_INT64);
        case DT_INT64:
            return Trace<int64_t, int64_t>(ctx, DT_INT64);
        case DT_UINT64:
            return Trace<uint64_t, uint64_t>(ctx, DT_UINT64);
        case DT_BOOL:
            return Trace<bool, int64_t>(ctx, DT_INT64);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(TRACE_OP_NAME, TraceCpuKernel);
} // namespace aicpu
