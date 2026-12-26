/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "round_aicpu.h"

#include <cmath>
#include <limits>
#include <type_traits>

#ifdef __aarch64__
#include <arm_neon.h>
#endif

#include "unsupported/Eigen/CXX11/Tensor"
#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"

namespace {
const char* const kRound = "Round";

template <typename T>
inline T RoundFloating(T x)
{
    T roundval = Eigen::numext::floor(x);
    const T fraction = x - roundval;
    const T point_five = T(0.5);
    if (fraction > point_five) {
        roundval += T(1);
    } else if (fraction == point_five) {
        const T nearest_even_int = roundval - T(2) * Eigen::numext::floor(point_five * x);
        if (nearest_even_int == T(1)) {
            roundval += T(1);
        }
    }
    if (roundval == T(0)) {
        roundval = std::copysign(T(0), x);
    }
    return roundval;
}

inline Eigen::half RoundFloating(Eigen::half x) { return Eigen::half(RoundFloating(static_cast<float>(x))); }

template <typename T>
inline auto ScalarRoundWithDecimals(const T& x, const T& pow_decimals, const bool& neg_flag) -> const T
{
    T roundval = neg_flag ? RoundFloating(x / pow_decimals) : RoundFloating(x * pow_decimals);
    return neg_flag ? roundval * pow_decimals : roundval / pow_decimals;
}

template <typename T>
inline __attribute__((always_inline)) T RoundInteger(T x, T scale, T maxQuotient)
{
    T quotient = x / scale;
    const T remainder = x % scale;
    const T magnitude = remainder < 0 ? -remainder : remainder;
    const T half = scale / 2;
    const bool roundAway = magnitude > half || (magnitude == half && quotient % 2 != 0);
    if (roundAway) {
        if (quotient == maxQuotient || quotient == -maxQuotient) {
            return std::is_same<T, int32_t>::value ? std::numeric_limits<T>::min() : quotient * scale;
        } else {
            quotient += x < 0 ? -1 : 1;
        }
    }
    return quotient * scale;
}
constexpr int64_t kDecimalBase = 10;
constexpr int64_t kTensDecimals = -1;
constexpr int64_t kHundredsDecimals = -2;

#ifdef __aarch64__
// For the two fixed scales, reciprocal rounding preserves exact ties.
inline bool RoundIntegerPair(const int64_t* input, int64_t* output, float64x2_t factor, float64x2_t scale)
{
    constexpr uint64_t exact_limit = uint64_t{1} << 49;
    const int64x2_t data = vld1q_s64(input);
    const auto limit = vdupq_n_s64(static_cast<int64_t>(exact_limit));
    const auto lower_limit = vdupq_n_s64(-static_cast<int64_t>(exact_limit));
    const uint64x2_t out_of_range = vorrq_u64(vcgtq_s64(data, limit), vcltq_s64(data, lower_limit));
    if ((vgetq_lane_u64(out_of_range, 0) | vgetq_lane_u64(out_of_range, 1)) != 0U) {
        return false;
    }
    const float64x2_t rounded = vrndnq_f64(vmulq_f64(vcvtq_f64_s64(data), factor));
    vst1q_s64(output, vcvtq_s64_f64(vmulq_f64(rounded, scale)));
    return true;
}

inline bool RoundIntegerPair(const int32_t* input, int32_t* output, float64x2_t factor, float64x2_t scale)
{
    const int64x2_t data = vmovl_s32(vld1_s32(input));
    const float64x2_t rounded = vrndnq_f64(vmulq_f64(vcvtq_f64_s64(data), factor));
    const int64x2_t result = vcvtq_s64_f64(vmulq_f64(rounded, scale));
    const int64x2_t min_value = vdupq_n_s64(std::numeric_limits<int32_t>::min());
    const int64x2_t max_value = vdupq_n_s64(std::numeric_limits<int32_t>::max());
    const uint64x2_t in_range = vandq_u64(vcgeq_s64(result, min_value), vcleq_s64(result, max_value));
    vst1_s32(output, vmovn_s64(vbslq_s64(in_range, result, min_value)));
    return true;
}

template <typename T, T Scale>
int64_t RoundIntegersVector(const T* input, T* output, int64_t start, int64_t end)
{
    constexpr int64_t lanes = sizeof(int64x2_t) / sizeof(int64_t);
    const float64x2_t factor = vdupq_n_f64(1.0 / static_cast<double>(Scale));
    const float64x2_t scale = vdupq_n_f64(static_cast<double>(Scale));
    while (end - start >= lanes && RoundIntegerPair(input + start, output + start, factor, scale)) {
        start += lanes;
    }
    return start;
}
#endif

template <typename T, T Scale>
uint32_t RoundIntegersFixedScale(aicpu::CpuKernelContext& ctx, const T* input, T* output, int64_t count,
                                 int64_t per_unit_size)
{
    constexpr T max_quotient = std::numeric_limits<T>::max() / Scale;
    const auto work = [input, output](int64_t start, int64_t end) {
#ifdef __aarch64__
        start = RoundIntegersVector<T, Scale>(input, output, start, end);
#endif
        for (int64_t i = start; i < end; ++i) {
            output[i] = RoundInteger(input[i], Scale, max_quotient);
        }
    };
    return aicpu::CpuKernelUtils::ParallelFor(ctx, count, per_unit_size, work);
}

template <typename T>
uint32_t RoundIntegers(aicpu::CpuKernelContext& ctx, const T* input, T* output, int64_t count, int64_t unit,
                       int64_t decimals)
{
    if (decimals == kTensDecimals) {
        return RoundIntegersFixedScale<T, kDecimalBase>(ctx, input, output, count, unit);
    }
    if (decimals == kHundredsDecimals) {
        return RoundIntegersFixedScale<T, kDecimalBase * kDecimalBase>(ctx, input, output, count, unit);
    }
    // Bound the exponent before building the scale, without negating INT64_MIN.
    const bool all_zero = decimals < -std::numeric_limits<T>::digits10;
    T scale = 1;
    for (int64_t d = decimals; !all_zero && d < 0; ++d) {
        scale *= kDecimalBase;
    }
    const T max_quotient = std::numeric_limits<T>::max() / scale;
    const auto work = [input, output, all_zero, scale, max_quotient](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            output[i] = all_zero ? 0 : RoundInteger(input[i], scale, max_quotient);
        }
    };
    return aicpu::CpuKernelUtils::ParallelFor(ctx, count, unit, work);
}

} // namespace

namespace aicpu {
template <typename T>
std::enable_if_t<std::is_integral<T>::value, uint32_t> RangeRound(CpuKernelContext& ctx, const T* input, T* out,
                                                                  int64_t decimals)
{
    const uint32_t cores = std::max(1U, CpuKernelUtils::GetCPUNum(ctx));
    const int64_t count = ctx.Input(0)->NumElements();
    const int64_t unit = CeilMultiple(count, cores);
    if (decimals < 0) {
        return RoundIntegers(ctx, input, out, count, unit, decimals);
    }
    const auto work = [input, out](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            out[i] = input[i];
        }
    };
    return CpuKernelUtils::ParallelFor(ctx, count, unit, work);
}

template <typename T>
std::enable_if_t<!std::is_integral<T>::value, uint32_t> RangeRound(CpuKernelContext& ctx, const T* input, T* out,
                                                                   int64_t decimals)
{
    const int64_t count = ctx.Input(0)->NumElements();
    if (count == 1 && decimals == 0) {
        *out = RoundFloating(*input);
        return KERNEL_STATUS_OK;
    }
    const uint32_t cores = std::max(1U, CpuKernelUtils::GetCPUNum(ctx));
    const int64_t unit = CeilMultiple(count, cores);
    if (decimals == 0) {
        const auto work = [input, out](int64_t start, int64_t end) {
            for (int64_t i = start; i < end; ++i) {
                out[i] = RoundFloating(input[i]);
            }
        };
        return CpuKernelUtils::ParallelFor(ctx, count, unit, work);
    }
    const bool neg_flag = decimals < 0;
    const T pow_decimals = static_cast<T>(std::pow(kDecimalBase, std::abs(static_cast<double>(decimals))));
    const auto work = [input, out, &pow_decimals, neg_flag](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            out[i] = ScalarRoundWithDecimals<T>(input[i], pow_decimals, neg_flag);
        }
    };
    return CpuKernelUtils::ParallelFor(ctx, count, unit, work);
}

bool RoundCpuKernel::CheckSupported(DataType input_type) const
{
    switch (input_type) {
        case DT_FLOAT16:
        case DT_FLOAT:
        case DT_DOUBLE:
        case DT_INT32:
        case DT_INT64:
            return true;
        default:
            KERNEL_LOG_ERROR("Unsupported input data type[%d]", static_cast<int32_t>(input_type));
            return false;
    }
}

uint32_t RoundCpuKernel::Compute(CpuKernelContext& ctx)
{
    Tensor* input_tensor = ctx.Input(0);
    KERNEL_CHECK_NULLPTR(input_tensor, KERNEL_STATUS_PARAM_INVALID, "Get input[0] failed")
    Tensor* output_tensor = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(output_tensor, KERNEL_STATUS_PARAM_INVALID, "Get output[0] failed")
    auto inputdata = input_tensor->GetData();
    KERNEL_CHECK_NULLPTR(inputdata, KERNEL_STATUS_PARAM_INVALID, "Get input[0] data failed")
    auto outputdata = output_tensor->GetData();
    KERNEL_CHECK_NULLPTR(outputdata, KERNEL_STATUS_PARAM_INVALID, "Get output[0] data failed")
    auto decimals_attr = ctx.GetAttr("decimals");
    int64_t decimals = 0;
    if (decimals_attr != nullptr) {
        decimals = decimals_attr->GetInt();
    }
    DataType inputtype = input_tensor->GetDataType();
    if (!CheckSupported(inputtype)) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    uint32_t ret = 0;
    switch (inputtype) {
        case DT_FLOAT16:
            ret = RangeRound(ctx, static_cast<Eigen::half*>(inputdata), static_cast<Eigen::half*>(outputdata),
                             decimals);
            break;
        case DT_FLOAT:
            ret = RangeRound(ctx, static_cast<float*>(inputdata), static_cast<float*>(outputdata), decimals);
            break;
        case DT_DOUBLE:
            ret = RangeRound(ctx, static_cast<double*>(inputdata), static_cast<double*>(outputdata), decimals);
            break;
        case DT_INT32:
            ret = RangeRound(ctx, static_cast<int32_t*>(inputdata), static_cast<int32_t*>(outputdata), decimals);
            break;
        case DT_INT64:
            ret = RangeRound(ctx, static_cast<int64_t*>(inputdata), static_cast<int64_t*>(outputdata), decimals);
            break;
        default:
            KERNEL_LOG_ERROR("Unsupported input data type[%d]", static_cast<int32_t>(inputtype));
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return ret;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kRound, RoundCpuKernel);
} // namespace aicpu
