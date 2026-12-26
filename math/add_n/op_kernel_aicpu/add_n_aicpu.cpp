/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_n_aicpu.h"

#include <type_traits>
#include <unsupported/Eigen/CXX11/Tensor>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace {
const std::uint32_t kAddNInputNum{static_cast<uint32_t>(aicpu::kDynamicInput)};
const std::uint32_t kAddNOutputNum{1u};
const char* kAddN{"AddN"};
const std::int64_t kAddNParallelNum{16 * 1024};
} // namespace

namespace aicpu {
namespace detail {

template <typename T>
inline std::enable_if_t<std::is_integral<T>::value && std::is_signed<T>::value, T> AddNValue(T x, T y)
{
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(x) + static_cast<U>(y));
}

template <typename T>
inline std::enable_if_t<!std::is_integral<T>::value || !std::is_signed<T>::value, T> AddNValue(T x, T y)
{
    return x + y;
}

template <typename T>
inline std::uint32_t ComputeAddNKernel(const CpuKernelContext& ctx)
{
    const uint32_t input_count = ctx.GetInputsSize();
    auto* output_tensor = ctx.Output(0);
    auto* output = static_cast<T*>(output_tensor->GetData());
    const int64_t total = output_tensor->NumElements();
    KERNEL_CHECK_FALSE(total > 0, KERNEL_STATUS_PARAM_INVALID, "Output element count must be positive.");

    const auto work = [&ctx, output, input_count](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            output[i] = static_cast<T>(0);
        }
        for (uint32_t j = 0; j < input_count; ++j) {
            const auto* data = static_cast<const T*>(ctx.Input(j)->GetData());
            for (int64_t i = begin; i < end; ++i) {
                output[i] = AddNValue(output[i], data[i]);
            }
        }
    };
    if (total <= kAddNParallelNum) {
        work(0, total);
        return KERNEL_STATUS_OK;
    }
    constexpr int64_t reserved_core_count = 2;
    const int64_t cores = static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx));
    const int64_t active_cores = std::min(std::max(int64_t{1}, cores - reserved_core_count), total);
    if (active_cores == 0) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return CpuKernelUtils::ParallelFor(ctx, total, total / active_cores, work);
}

template <typename T>
inline std::uint32_t ComputeAddN(const CpuKernelContext& ctx)
{
    std::uint32_t result{ComputeAddNKernel<T>(ctx)};
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("AddN compute failed.");
    }
    return result;
}

inline std::uint32_t ExtraCheckAddN(const CpuKernelContext& ctx)
{
    if (ctx.Input(0)->GetDataType() != ctx.Output(0)->GetDataType()) {
        KERNEL_LOG_ERROR("The data type of the input [%s] must be the same as the output [%s].",
                         DTypeStr(ctx.Input(0)->GetDataType()).c_str(), DTypeStr(ctx.Output(0)->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    AttrValue* n_ptr = ctx.GetAttr("N");
    KERNEL_CHECK_NULLPTR(n_ptr, KERNEL_STATUS_PARAM_INVALID, "Get attr N failed.");
    std::int64_t per_batch_elements = n_ptr->GetInt();
    std::uint32_t actual_inputs_num = ctx.GetInputsSize();
    KERNEL_CHECK_FALSE((per_batch_elements == static_cast<std::int64_t>(actual_inputs_num)),
                       KERNEL_STATUS_PARAM_INVALID, "Attr N [%ld] does not match actual input number [%u].",
                       per_batch_elements, actual_inputs_num);
    const size_t output_size = ctx.Output(0)->GetDataSize();
    const auto dtype = ctx.Output(0)->GetDataType();
    for (std::uint32_t i = 0; i < actual_inputs_num; ++i) {
        const auto* input = ctx.Input(i);
        KERNEL_CHECK_NULLPTR(input, KERNEL_STATUS_PARAM_INVALID, "Input [%u] is null.", i);
        KERNEL_CHECK_NULLPTR(input->GetData(), KERNEL_STATUS_PARAM_INVALID, "Input [%u] data is null.", i);
        KERNEL_CHECK_FALSE(input->GetDataType() == dtype, KERNEL_STATUS_PARAM_INVALID,
                           "Input [%u] and output data types must match.", i);
        KERNEL_CHECK_FALSE(input->GetDataSize() == output_size, KERNEL_STATUS_PARAM_INVALID,
                           "Input [%u] data size [%lu] must match output size [%lu].", i, ctx.Input(i)->GetDataSize(),
                           output_size);
    }
    return KERNEL_STATUS_OK;
}

inline std::uint32_t CheckAddN(CpuKernelContext& ctx, std::uint32_t inputs_num, std::uint32_t outputs_num)
{
    return NormalCheck(ctx, kAddNInputNum, kAddNOutputNum) ? KERNEL_STATUS_PARAM_INVALID : ExtraCheckAddN(ctx);
}

inline std::uint32_t ComputeAddN(const CpuKernelContext& ctx)
{
    DataType input_type{ctx.Input(0)->GetDataType()};
    switch (input_type) {
        case DT_INT8:
            return ComputeAddN<std::int8_t>(ctx);
        case DT_INT16:
            return ComputeAddN<std::int16_t>(ctx);
        case DT_INT32:
            return ComputeAddN<std::int32_t>(ctx);
        case DT_INT64:
            return ComputeAddN<std::int64_t>(ctx);
        case DT_UINT8:
            return ComputeAddN<std::uint8_t>(ctx);
        case DT_UINT16:
            return ComputeAddN<std::uint16_t>(ctx);
        case DT_UINT32:
            return ComputeAddN<std::uint32_t>(ctx);
        case DT_UINT64:
            return ComputeAddN<std::uint64_t>(ctx);
        case DT_FLOAT16:
            return ComputeAddN<Eigen::half>(ctx);
        case DT_FLOAT:
            return ComputeAddN<std::float_t>(ctx);
        case DT_DOUBLE:
            return ComputeAddN<std::double_t>(ctx);
        case DT_COMPLEX64:
            return ComputeAddN<std::complex<std::float_t>>(ctx);
        case DT_COMPLEX128:
            return ComputeAddN<std::complex<std::double_t>>(ctx);
        default:
            KERNEL_LOG_ERROR("Unsupported input data type [%s].", DTypeStr(input_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

} // namespace detail

std::uint32_t AddNCpuKernel::Compute(CpuKernelContext& ctx)
{
    return detail::CheckAddN(ctx, kAddNInputNum, kAddNOutputNum) ? KERNEL_STATUS_PARAM_INVALID :
                                                                   detail::ComputeAddN(ctx);
}

REGISTER_CPU_KERNEL(kAddN, AddNCpuKernel);
} // namespace aicpu
