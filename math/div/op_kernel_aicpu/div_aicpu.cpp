/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "div_aicpu.h"

#include <algorithm>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <complex>
#include <limits>
#include <type_traits>

#include "cmath"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 2;
const char* kDiv = "Div";
constexpr int64_t kParallelDataNum = 2 * 1024;
constexpr int64_t kParallelDataNumMid = 16 * 1024;
constexpr int64_t kParallelDataNumSameShape = 7 * 1024;
constexpr int64_t kParallelDataNumSameShapeMid = 35 * 1024;

constexpr size_t kMaxDivBcastRank = 8;

struct DivBcastPlan {
    size_t rank = 0;
    uint64_t shape[kMaxDivBcastRank] = {};
    uint64_t x_stride[kMaxDivBcastRank] = {};
    uint64_t y_stride[kMaxDivBcastRank] = {};
    uint64_t out_stride[kMaxDivBcastRank] = {};
    uint64_t elements = 0;
};

template <typename T>
T DivideValue(T lhs, T rhs)
{
    if (std::is_integral<T>::value) {
        if (rhs == T(0)) {
            return T(0);
        }
    }
    return lhs / rhs;
}

inline __attribute__((always_inline)) bool InitDivBcastDimensions(const std::vector<int64_t>& x,
                                                                  const std::vector<int64_t>& y, size_t rank,
                                                                  DivBcastPlan& plan, uint64_t& out_size)
{
    uint64_t x_size = 1;
    uint64_t y_size = 1;
    for (size_t i = rank; i > 0; --i) {
        const size_t d = i - 1;
        const int64_t xd = (i > (rank - x.size())) ? x[d - (rank - x.size())] : 1;
        const int64_t yd = (i > (rank - y.size())) ? y[d - (rank - y.size())] : 1;
        if (xd <= 0 || yd <= 0 || (xd != yd && xd != 1 && yd != 1)) {
            return false;
        }
        const uint64_t dim = static_cast<uint64_t>(std::max(xd, yd));
        plan.shape[d] = dim;
        plan.x_stride[d] = ((xd == 1) && (dim != 1)) ? 0 : x_size;
        plan.y_stride[d] = ((yd == 1) && (dim != 1)) ? 0 : y_size;
        if (__builtin_mul_overflow(x_size, static_cast<uint64_t>(xd), &x_size) ||
            __builtin_mul_overflow(y_size, static_cast<uint64_t>(yd), &y_size) ||
            __builtin_mul_overflow(out_size, dim, &out_size) ||
            out_size > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            return false;
        }
    }
    return true;
}

bool BuildDivBcastPlan(const std::vector<int64_t>& x, const std::vector<int64_t>& y, DivBcastPlan& plan)
{
    const size_t rank = std::max(x.size(), y.size());
    if (rank == 0 || rank > kMaxDivBcastRank) {
        return false;
    }
    uint64_t out_size = 1;
    if (!InitDivBcastDimensions(x, y, rank, plan, out_size)) {
        return false;
    }
    size_t n = 1;
    for (size_t d = 1; d < rank; ++d) {
        if ((plan.x_stride[n - 1] == (plan.x_stride[d] * plan.shape[d])) &&
            (plan.y_stride[n - 1] == (plan.y_stride[d] * plan.shape[d]))) {
            plan.shape[n - 1] *= plan.shape[d];
            plan.x_stride[n - 1] = plan.x_stride[d];
            plan.y_stride[n - 1] = plan.y_stride[d];
        } else {
            plan.shape[n] = plan.shape[d];
            plan.x_stride[n] = plan.x_stride[d];
            plan.y_stride[n] = plan.y_stride[d];
            ++n;
        }
    }
    plan.rank = n;
    plan.elements = out_size;
    plan.out_stride[n - 1] = 1;
    for (size_t d = n - 1; d > 0; --d) {
        plan.out_stride[d - 1] = plan.out_stride[d] * plan.shape[d];
    }
    return true;
}

template <typename T>
inline void DivideStrip(const T* x, const T* y, T* output, uint64_t count, uint64_t x_step, uint64_t y_step)
{
    if (x_step == 0) {
        const T value = *x;
        for (uint64_t i = 0; i < count; ++i) {
            output[i] = DivideValue(value, y[i * y_step]);
        }
    } else if (y_step == 0) {
        const T value = *y;
        for (uint64_t i = 0; i < count; ++i) {
            output[i] = DivideValue(x[i * x_step], value);
        }
    } else {
        for (uint64_t i = 0; i < count; ++i) {
            output[i] = DivideValue(x[i * x_step], y[i * y_step]);
        }
    }
}

template <typename T>
void DivideBroadcastRange(const DivBcastPlan& plan, const T* x, const T* y, T* output, uint64_t start, uint64_t end)
{
    uint64_t coords[kMaxDivBcastRank] = {};
    uint64_t x_off = 0;
    uint64_t y_off = 0;
    uint64_t rem = start;
    for (size_t d = 0; d < plan.rank; ++d) {
        coords[d] = rem / plan.out_stride[d];
        rem %= plan.out_stride[d];
        x_off += coords[d] * plan.x_stride[d];
        y_off += coords[d] * plan.y_stride[d];
    }
    const size_t last = plan.rank - 1;
    while (start < end) {
        const uint64_t chunk = std::min(plan.shape[last] - coords[last], end - start);
        DivideStrip(x + x_off, y + y_off, output + start, chunk, plan.x_stride[last], plan.y_stride[last]);
        start += chunk;
        if (start == end) {
            break;
        }
        x_off += chunk * plan.x_stride[last];
        y_off += chunk * plan.y_stride[last];
        coords[last] += chunk;
        for (size_t i = plan.rank; i > 0; --i) {
            const size_t d = i - 1;
            if (coords[d] < plan.shape[d]) {
                break;
            }
            x_off -= coords[d] * plan.x_stride[d];
            y_off -= coords[d] * plan.y_stride[d];
            coords[d] = 0;
            if (d > 0) {
                ++coords[d - 1];
                x_off += plan.x_stride[d - 1];
                y_off += plan.y_stride[d - 1];
            }
        }
    }
}

template <typename T>
typename std::enable_if<std::is_signed<T>::value, bool>::type IsDivOverflow(T lhs, T rhs)
{
    return lhs == std::numeric_limits<T>::min() && rhs == static_cast<T>(-1);
}

template <typename T>
typename std::enable_if<!std::is_signed<T>::value, bool>::type IsDivOverflow(T, T)
{
    return false;
}

template <typename T>
uint32_t CheckDivOverflow(T lhs, T rhs)
{
    if (IsDivOverflow(lhs, rhs)) {
        KERNEL_LOG_ERROR("Division overflow: the minimum signed value %lld cannot be divided by %lld.",
                         static_cast<long long>(lhs), static_cast<long long>(rhs));
        return aicpu::KERNEL_STATUS_INNER_ERROR;
    }
    return aicpu::KERNEL_STATUS_OK;
}

template <typename T>
uint32_t CheckNoBcastDivArgs(aicpu::BcastShapeType type, int64_t data_num, const T* input0, const T* input1)
{
    const int64_t divisor_count = type == aicpu::BcastShapeType::Y_ONE_ELEMENT ? 1 : data_num;
    const T* const divisor_end = input1 + divisor_count;
    if (std::find(input1, divisor_end, static_cast<T>(0)) != divisor_end) {
        KERNEL_LOG_ERROR("Invalid argument: Division by zero.");
        return aicpu::KERNEL_STATUS_INNER_ERROR;
    }
    if (std::is_signed<T>::value) {
        const T minimum = std::numeric_limits<T>::min();
        const T negative_one = static_cast<T>(-1);
        if (type == aicpu::BcastShapeType::X_ONE_ELEMENT) {
            if (input0[0] == minimum && std::find(input1, divisor_end, negative_one) != divisor_end) {
                return CheckDivOverflow(minimum, negative_one);
            }
        } else if (type == aicpu::BcastShapeType::Y_ONE_ELEMENT) {
            if (input1[0] == negative_one && std::find(input0, input0 + data_num, minimum) != input0 + data_num) {
                return CheckDivOverflow(minimum, negative_one);
            }
        } else {
            const T* const end = input0 + data_num;
            for (const T* found = std::find(input0, end, minimum); found != end;
                 found = std::find(found + 1, end, minimum)) {
                if (input1[found - input0] == negative_one) {
                    return CheckDivOverflow(minimum, negative_one);
                }
            }
        }
    }
    return aicpu::KERNEL_STATUS_OK;
}

template <typename T>
bool HasPotentialDivOverflow(const aicpu::CpuKernelContext& ctx, int64_t x_num, int64_t y_num)
{
    if (!std::is_signed<T>::value) {
        return false;
    } else {
        const auto* input0 = static_cast<const T*>(ctx.Input(0)->GetData());
        const auto* input1 = static_cast<const T*>(ctx.Input(1)->GetData());
        return std::find(input0, input0 + x_num, std::numeric_limits<T>::min()) != input0 + x_num &&
               std::find(input1, input1 + y_num, static_cast<T>(-1)) != input1 + y_num;
    }
}

template <typename T>
uint32_t CheckBcastDivOverflow(aicpu::CpuKernelContext& ctx, aicpu::Bcast& bcast, int64_t x_num, int64_t y_num)
{
    if (!HasPotentialDivOverflow<T>(ctx, x_num, y_num)) {
        return aicpu::KERNEL_STATUS_OK;
    }
    auto input0 = static_cast<const T*>(ctx.Input(0)->GetData());
    auto input1 = static_cast<const T*>(ctx.Input(1)->GetData());
    int64_t data_num = ctx.Output(0)->NumElements();
    for (int64_t i = 0; i < data_num; ++i) {
        T lhs = *(input0 + bcast.GetBroadcastXIndex(i));
        T rhs = *(input1 + bcast.GetBroadcastYIndex(i));
        uint32_t result = CheckDivOverflow(lhs, rhs);
        if (result != aicpu::KERNEL_STATUS_OK) {
            return result;
        }
    }
    return aicpu::KERNEL_STATUS_OK;
}

inline aicpu::BcastShapeType GetNoBcastShapeType(int64_t input0_elements_nums, int64_t input1_elements_nums)
{
    return input0_elements_nums == input1_elements_nums ?
               aicpu::BcastShapeType::SAME_SHAPE :
               (input0_elements_nums == 1 ? aicpu::BcastShapeType::X_ONE_ELEMENT :
                                            aicpu::BcastShapeType::Y_ONE_ELEMENT);
}

std::vector<int64_t> GetDivShape(const aicpu::Tensor& tensor, int64_t& element_count)
{
    const auto shape = tensor.GetTensorShape();
    element_count = shape->NumElements();
    return shape->GetDimSizes();
}

inline uint32_t GetDivParallelCoreNum(const aicpu::CpuKernelContext& ctx, int64_t data_num,
                                      int64_t parallel_data_num_mid)
{
    uint32_t min_core_num = 1;
    uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2);
    if (data_num <= parallel_data_num_mid) {
        max_core_num = std::min(max_core_num, 4U);
    }
    if (max_core_num > data_num) {
        max_core_num = data_num;
    }
    return max_core_num;
}

template <typename ComputeFn>
uint32_t RunDivRangeCompute(const aicpu::CpuKernelContext& ctx, int64_t data_num, int64_t parallel_data_num,
                            int64_t parallel_data_num_mid, const ComputeFn& compute)
{
    if (data_num < parallel_data_num) {
        compute(0, data_num);
        return aicpu::KERNEL_STATUS_OK;
    }

    uint32_t max_core_num = GetDivParallelCoreNum(ctx, data_num, parallel_data_num_mid);
    if (max_core_num == 0U) {
        return aicpu::KERNEL_STATUS_PARAM_INVALID;
    }
    const auto work = [&compute](int64_t start, int64_t end) { compute(start, end); };
    return aicpu::CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, work);
}

template <typename T>
uint32_t RunDivBcastPlan(aicpu::CpuKernelContext& ctx, const DivBcastPlan& plan)
{
    const auto* x = static_cast<const T*>(ctx.Input(0)->GetData());
    const auto* y = static_cast<const T*>(ctx.Input(1)->GetData());
    auto* output = static_cast<T*>(ctx.Output(0)->GetData());
    KERNEL_CHECK_FALSE(static_cast<uint64_t>(ctx.Output(0)->NumElements()) == plan.elements,
                       aicpu::KERNEL_STATUS_PARAM_INVALID, "Output element count does not match broadcast.");
    return RunDivRangeCompute(ctx, static_cast<int64_t>(plan.elements), kParallelDataNum, kParallelDataNumMid,
                              [&plan, &x, &y, &output](int64_t start, int64_t end) {
                                  DivideBroadcastRange(plan, x, y, output, static_cast<uint64_t>(start),
                                                       static_cast<uint64_t>(end));
                              });
}

template <typename T, typename LhsGetter, typename RhsGetter>
void ComputeDivRange(int64_t start, int64_t end, T* output, const LhsGetter& lhs_getter, const RhsGetter& rhs_getter)
{
    if (end <= start) {
        return;
    }
    for (uint64_t i = static_cast<uint64_t>(start); i < static_cast<uint64_t>(end); ++i) {
        output[i] = DivideValue(lhs_getter(i), rhs_getter(i));
    }
}

template <typename T>
void DivideByScalar(int64_t start, int64_t end, const T* input, const T* scalar, T* output)
{
    const T divisor = *scalar;
    return ComputeDivRange<T>(
        start, end, output, [input](uint64_t i) { return input[i]; }, [divisor](uint64_t) { return divisor; });
}

void DivideByScalar(int64_t start, int64_t end, const std::complex<float>* input, const std::complex<float>* scalar,
                    std::complex<float>* output)
{
    for (int64_t i = start; i < end; ++i) {
        output[i] = input[i] / scalar[0];
    }
}

template <typename T>
void DivideByScalar(int64_t start, int64_t end, const std::complex<T>* input, const std::complex<T>* scalar,
                    std::complex<T>* output)
{
    if (end <= start) {
        return;
    }
    constexpr uint64_t elements_per_iteration = 2;
    const std::complex<T> divisor = *scalar;
    uint64_t remaining = static_cast<uint64_t>(end) - static_cast<uint64_t>(start);
    input += start;
    output += start;
    while (remaining >= elements_per_iteration) {
        output[0] = input[0] / divisor;
        output[1] = input[1] / divisor;
        input += elements_per_iteration;
        output += elements_per_iteration;
        remaining -= elements_per_iteration;
    }
    if (remaining != 0U) {
        *output = *input / divisor;
    }
}

template <typename T>
bool DivideContiguousHalf(const T*, const T*, T*, int64_t)
{
    return false;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
bool DivideContiguousHalf(const Eigen::half* lhs, const Eigen::half* rhs, Eigen::half* output, int64_t count)
{
    constexpr int64_t lanes = sizeof(float32x4_t) / sizeof(float);
    constexpr uint32_t sign_mask = 0x80000000U;
    constexpr int sign_shift = 16;
    constexpr uint16_t half_quiet_nan = 0x7E00U;
    int64_t i = 0;
    for (; count - i >= lanes; i += lanes) {
        const float32x4_t a = vcvt_f32_f16(vld1_f16(aicpu::PtrToPtr<const Eigen::half, const __fp16>(lhs + i)));
        const float32x4_t b = vcvt_f32_f16(vld1_f16(aicpu::PtrToPtr<const Eigen::half, const __fp16>(rhs + i)));
        const float32x4_t q = vdivq_f32(a, b);
        const uint16x4_t is_nan = vmovn_u32(vmvnq_u32(vceqq_f32(q, q)));
        const uint16x4_t sign = vshrn_n_u32(vandq_u32(vreinterpretq_u32_f32(q), vdupq_n_u32(sign_mask)), sign_shift);
        const uint16x4_t canonical_nan = vorr_u16(sign, vdup_n_u16(half_quiet_nan));
        const uint16x4_t half = vreinterpret_u16_f16(vcvt_f16_f32(q));
        vst1_u16(aicpu::PtrToPtr<Eigen::half, uint16_t>(output + i), vbsl_u16(is_nan, canonical_nan, half));
    }
    for (; i < count; ++i) {
        output[i] = lhs[i] / rhs[i];
    }
    return true;
}
#endif

#define DIV_COMPUTE_CASE_INT(DTYPE, TYPE, CTX)                                 \
    case (DTYPE): {                                                            \
        uint32_t result = DivComputeInt<TYPE>(CTX);                            \
        if (result != KERNEL_STATUS_OK) {                                      \
            KERNEL_LOG_ERROR("Div kernel compute failed, status=%u.", result); \
            return result;                                                     \
        }                                                                      \
        break;                                                                 \
    }

#define DIV_COMPUTE_CASE(DTYPE, TYPE, CTX)                                     \
    case (DTYPE): {                                                            \
        uint32_t result = DivCompute<TYPE>(CTX);                               \
        if (result != KERNEL_STATUS_OK) {                                      \
            KERNEL_LOG_ERROR("Div kernel compute failed, status=%u.", result); \
            return result;                                                     \
        }                                                                      \
        break;                                                                 \
    }
} // namespace

namespace aicpu {
uint32_t DivCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "[%s] check input and output failed.", kDiv);
    bool empty_input = false;
    DataType data_type = DT_UNDEFINED;
    KERNEL_CHECK_ERROR(DivParamCheck(ctx, empty_input, data_type));
    if (empty_input) {
        return KERNEL_STATUS_OK;
    }

    switch (data_type) {
        DIV_COMPUTE_CASE_INT(DT_INT8, int8_t, ctx)
        DIV_COMPUTE_CASE_INT(DT_INT16, int16_t, ctx)
        DIV_COMPUTE_CASE_INT(DT_INT32, int32_t, ctx)
        DIV_COMPUTE_CASE_INT(DT_INT64, int64_t, ctx)
        DIV_COMPUTE_CASE_INT(DT_UINT8, uint8_t, ctx)
        DIV_COMPUTE_CASE_INT(DT_UINT16, uint16_t, ctx)
        DIV_COMPUTE_CASE(DT_FLOAT16, Eigen::half, ctx)
        DIV_COMPUTE_CASE(DT_FLOAT, float, ctx)
        DIV_COMPUTE_CASE(DT_DOUBLE, double, ctx)
        DIV_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, ctx)
        DIV_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, ctx)
        default:
            KERNEL_LOG_ERROR("Div kernel data type [%s] not support.", DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

inline __attribute__((always_inline)) uint32_t DivCpuKernel::DivParamCheck(CpuKernelContext& ctx, bool& empty_input,
                                                                           DataType& data_type)
{
    const Tensor* input_0 = ctx.Input(0);
    const Tensor* input_1 = ctx.Input(1);
    data_type = input_0->GetDataType();
    const DataType input1_type = input_1->GetDataType();
    KERNEL_CHECK_FALSE((data_type == input1_type), KERNEL_STATUS_PARAM_INVALID,
                       "The data type of input0 [%s] must be the same as "
                       "input1 [%s].",
                       DTypeStr(data_type).c_str(), DTypeStr(input1_type).c_str())

    const auto input0_bytes = input_0->GetDataSize();
    const auto input1_bytes = input0_bytes == 0 ? 0 : input_1->GetDataSize();
    empty_input = input0_bytes == 0 || input1_bytes == 0;
    if (empty_input) {
        // NormalCheck has already checked all nonempty tensor buffers.
        return KERNEL_STATUS_OK;
    }
    const Tensor* output = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(input_0->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get data of input [input0] failed.");
    KERNEL_CHECK_NULLPTR(input_1->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get data of input [input1] failed.");
    KERNEL_CHECK_NULLPTR(output->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get data of output [output0] failed.");
    KERNEL_LOG_DEBUG("DivCpuKernel[%s], input0: size[%llu];"
                     "input1: size[%llu], output: size[%llu].",
                     ctx.GetOpType().c_str(), input0_bytes, input1_bytes, output->GetDataSize());

    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t DivCpuKernel::DivParamCheckZero(const T* input1, int64_t input1_elements_nums)
{
    for (int64_t i = 0; i < input1_elements_nums; i++) {
        if (*(input1 + i) == static_cast<T>(0)) {
            KERNEL_LOG_ERROR("Invalid argument: Division by zero.");
            return KERNEL_STATUS_INNER_ERROR;
        }
    }
    return KERNEL_STATUS_OK;
}

/**
special compute is used in the following situations.
1. the shapes of input1 and input2 are the same
2. input1 is a 1D tensor with only one element or input1 is scalar
3. input2 is a 1D tensor with only one element or input2 is scalar
4. the shapes of input1 and input2 are different
*/
template <typename T>
void DivCpuKernel::SpecialCompute(BcastShapeType type, int64_t start, int64_t end, const T* input1, const T* input2,
                                  T* output)
{
    switch (type) {
        case BcastShapeType::SAME_SHAPE:
            if (DivideContiguousHalf(input1 + start, input2 + start, output + start, end - start)) {
                return;
            }
            return ComputeDivRange<T>(
                start, end, output, [input1](uint64_t i) { return input1[i]; },
                [input2](uint64_t i) { return input2[i]; });
        case BcastShapeType::X_ONE_ELEMENT:
            return ComputeDivRange<T>(
                start, end, output, [input1](uint64_t) { return *input1; }, [input2](uint64_t i) { return input2[i]; });
        case BcastShapeType::Y_ONE_ELEMENT:
            return DivideByScalar(start, end, input1, input2, output);
        default:
            KERNEL_LOG_WARN("Invalid type [%d]", static_cast<int32_t>(type));
            break;
    }
}

template <typename T>
uint32_t DivCpuKernel::NoBcastCompute(CpuKernelContext& ctx, BcastShapeType type)
{
    auto in0 = static_cast<T*>(ctx.Input(0)->GetData());
    auto in1 = static_cast<T*>(ctx.Input(1)->GetData());
    auto out = static_cast<T*>(ctx.Output(0)->GetData());
    int64_t data_num = ctx.Output(0)->NumElements();
    return RunDivRangeCompute(
        ctx, data_num, kParallelDataNumSameShape, kParallelDataNumSameShapeMid,
        [type, in0, in1, out](int64_t start, int64_t end) { SpecialCompute<T>(type, start, end, in0, in1, out); });
}

template <typename T>
uint32_t DivCpuKernel::BcastCompute(CpuKernelContext& ctx, Bcast& bcast)
{
    auto in0 = static_cast<T*>(ctx.Input(0)->GetData());
    auto in1 = static_cast<T*>(ctx.Input(1)->GetData());
    auto out = static_cast<T*>(ctx.Output(0)->GetData());
    int64_t data_num = ctx.Output(0)->NumElements();
    return RunDivRangeCompute(
        ctx, data_num, kParallelDataNum, kParallelDataNumMid, [in0, in1, out, &bcast](int64_t start, int64_t end) {
            ComputeDivRange<T>(
                start, end, out, [in0, &bcast](int64_t i) { return in0[bcast.GetBroadcastXIndex(i)]; },
                [in1, &bcast](int64_t i) { return in1[bcast.GetBroadcastYIndex(i)]; });
        });
}

template <typename T>
uint32_t DivCpuKernel::DivComputeInt(CpuKernelContext& ctx)
{
    Tensor* input0_tensor = ctx.Input(0);
    Tensor* input1_tensor = ctx.Input(1);
    int64_t input0_elements_nums = 0;
    int64_t input1_elements_nums = 0;
    auto input0_shape = GetDivShape(*input0_tensor, input0_elements_nums);
    auto input1_shape = GetDivShape(*input1_tensor, input1_elements_nums);
    bool is_need_bcast = (input0_shape == input1_shape) || (input0_elements_nums == 1) || (input1_elements_nums == 1);
    if (is_need_bcast) {
        const auto* in0 = static_cast<const T*>(input0_tensor->GetData());
        const auto* in1 = static_cast<const T*>(input1_tensor->GetData());
        auto* output = static_cast<T*>(ctx.Output(0)->GetData());
        const int64_t data_num = ctx.Output(0)->NumElements();
        KERNEL_CHECK_FALSE(data_num == std::max(input0_elements_nums, input1_elements_nums),
                           KERNEL_STATUS_PARAM_INVALID, "Invalid output element count.");
        const BcastShapeType type = GetNoBcastShapeType(input0_elements_nums, input1_elements_nums);
        uint32_t result = CheckNoBcastDivArgs<T>(type, data_num, in0, in1);
        if (result != KERNEL_STATUS_OK) {
            return result;
        }
        return RunDivRangeCompute(ctx, data_num, kParallelDataNumSameShape, kParallelDataNumSameShapeMid,
                                  [&type, &in0, &in1, &output](int64_t start, int64_t end) {
                                      SpecialCompute<T>(type, start, end, in0, in1, output);
                                  });
    }
    uint32_t result = DivParamCheckZero(static_cast<const T*>(input1_tensor->GetData()), input1_elements_nums);
    if (result != KERNEL_STATUS_OK) {
        return result;
    }

    DivBcastPlan plan;
    const bool has_plan = BuildDivBcastPlan(input0_shape, input1_shape, plan);
    if (has_plan && !HasPotentialDivOverflow<T>(ctx, input0_elements_nums, input1_elements_nums)) {
        return RunDivBcastPlan<T>(ctx, plan);
    }
    Bcast bcast(input0_shape, input1_shape);
    if (!bcast.IsValid()) {
        KERNEL_LOG_ERROR("[%s] broadcast failed.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    result = CheckBcastDivOverflow<T>(ctx, bcast, input0_elements_nums, input1_elements_nums);
    if (result != KERNEL_STATUS_OK) {
        return result;
    }
    return has_plan ? RunDivBcastPlan<T>(ctx, plan) : BcastCompute<T>(ctx, bcast);
}

template <typename T>
uint32_t DivCpuKernel::DivCompute(CpuKernelContext& ctx)
{
    int64_t input0_elements_nums = 0;
    int64_t input1_elements_nums = 0;
    auto input0_shape = GetDivShape(*ctx.Input(0), input0_elements_nums);
    auto input1_shape = GetDivShape(*ctx.Input(1), input1_elements_nums);
    bool is_need_bcast = (input0_shape == input1_shape) || (input0_elements_nums == 1) || (input1_elements_nums == 1);
    if (is_need_bcast) {
        return NoBcastCompute<T>(ctx, GetNoBcastShapeType(input0_elements_nums, input1_elements_nums));
    }

    DivBcastPlan plan;
    if (BuildDivBcastPlan(input0_shape, input1_shape, plan)) {
        return RunDivBcastPlan<T>(ctx, plan);
    }
    Bcast bcast(input0_shape, input1_shape);
    if (!bcast.IsValid()) {
        KERNEL_LOG_ERROR("[%s] broadcast failed.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return BcastCompute<T>(ctx, bcast);
}

REGISTER_CPU_KERNEL(kDiv, DivCpuKernel);
} // namespace aicpu
