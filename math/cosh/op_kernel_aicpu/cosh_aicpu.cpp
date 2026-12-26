/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cosh_aicpu.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>

#include <unsupported/Eigen/CXX11/Tensor>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace {
const std::uint32_t kCoshInputNum{1};
const std::uint32_t kCoshOutputNum{1};
const char* const kCosh{"Cosh"};
const std::int64_t kCoshParallelNum{64 * 1024};
} // namespace

namespace aicpu {
namespace detail {
template <typename T>
inline T ScalarCosh(const T x)
{
    return std::cosh(x);
}

template <>
inline Eigen::half ScalarCosh(const Eigen::half x)
{
    const Eigen::half val{static_cast<Eigen::half>(std::cosh(static_cast<std::float_t>(x)))};
    return Eigen::half_impl::isnan(val) ? Eigen::half{0.0f} : val;
}

template <typename T>
inline std::uint32_t ComputeCoshKernel(const CpuKernelContext& ctx)
{
    auto* input = static_cast<T*>(ctx.Input(0)->GetData());
    auto* output = static_cast<T*>(ctx.Output(0)->GetData());
    const std::int64_t total = ctx.Input(0)->NumElements();
    KERNEL_CHECK_FALSE((total != 0), KERNEL_STATUS_PARAM_INVALID, "The total size of input data is zero, please check");
    auto work = [&input, &output](std::int64_t begin, std::int64_t end) {
        std::transform(input + begin, input + end, output + begin, ScalarCosh<T>);
    };
    if (total <= kCoshParallelNum) {
        work(0, total);
        return KERNEL_STATUS_OK;
    }
    const std::uint32_t cores = aicpu::CpuKernelUtils::GetCPUNum(ctx);
    constexpr int64_t reserved_core_count = 2;
    const int64_t active_cores = std::min(std::max(int64_t{1}, static_cast<int64_t>(cores) - reserved_core_count),
                                          total);
    const int64_t per_unit_size = total / active_cores;
    return aicpu::CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, work);
}

template <typename T>
inline std::uint32_t ComputeCosh(const CpuKernelContext& ctx)
{
    const std::uint32_t result{ComputeCoshKernel<T>(ctx)};
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Cosh compute failed.");
    }
    return result;
}

inline std::uint32_t CheckCosh(CpuKernelContext& ctx, std::uint32_t inputs_num, std::uint32_t outputs_num)
{
    const auto input_count = ctx.GetInputsSize();
    const auto output_count = ctx.GetOutputsSize();
    KERNEL_CHECK_FALSE(input_count == inputs_num && output_count == outputs_num, KERNEL_STATUS_PARAM_INVALID,
                       "Expected %u inputs and %u outputs, but received %u inputs and %u outputs.", inputs_num,
                       outputs_num, input_count, output_count);
    const auto* input = ctx.Input(0);
    const auto* output = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(input, KERNEL_STATUS_PARAM_INVALID, "Get input failed.");
    KERNEL_CHECK_NULLPTR(output, KERNEL_STATUS_PARAM_INVALID, "Get output failed.");
    if (input->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Get input data failed.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (output->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Get output data failed.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (input->GetDataType() != output->GetDataType()) {
        KERNEL_LOG_ERROR("The data type of the input [%s] needs to be the same as the output [%s].",
                         DTypeStr(input->GetDataType()).c_str(), DTypeStr(output->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (input->GetDataSize() != output->GetDataSize()) {
        KERNEL_LOG_ERROR("The data size of the input [%zu bytes] needs to be the same as the output [%zu bytes].",
                         input->GetDataSize(), output->GetDataSize());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto input_shape = input->GetTensorShape();
    const auto output_shape = output->GetTensorShape();
    KERNEL_CHECK_NULLPTR(input_shape, KERNEL_STATUS_PARAM_INVALID, "Get input shape failed.");
    KERNEL_CHECK_NULLPTR(output_shape, KERNEL_STATUS_PARAM_INVALID, "Get output shape failed.");
    const int32_t rank = input_shape->GetDims();
    const int32_t output_rank = output_shape->GetDims();
    KERNEL_CHECK_FALSE(rank == output_rank, KERNEL_STATUS_PARAM_INVALID,
                       "Expected output rank [%d] to match the input, but received [%d].", rank, output_rank);
    for (int32_t i = 0; i < rank; ++i) {
        const auto input_dim = input_shape->GetDimSize(i);
        const auto output_dim = output_shape->GetDimSize(i);
        KERNEL_CHECK_FALSE(input_dim == output_dim, KERNEL_STATUS_PARAM_INVALID,
                           "Expected output dimension [%d] to match input size [%ld], but received [%ld].", i,
                           input_dim, output_dim);
    }
    return KERNEL_STATUS_OK;
}

inline std::uint32_t CoshCompute(const CpuKernelContext& ctx)
{
    const DataType input_type{ctx.Input(0)->GetDataType()};
    switch (input_type) {
        case DT_FLOAT16:
            return ComputeCosh<Eigen::half>(ctx);
        case DT_FLOAT:
            return ComputeCosh<std::float_t>(ctx);
        case DT_DOUBLE:
            return ComputeCosh<std::double_t>(ctx);
        case DT_COMPLEX64:
            return ComputeCosh<std::complex<std::float_t>>(ctx);
        case DT_COMPLEX128:
            return ComputeCosh<std::complex<std::double_t>>(ctx);
        default:
            KERNEL_LOG_ERROR("Unsupported input data type [%s].", DTypeStr(input_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
} // namespace detail

std::uint32_t CoshCpuKernel::Compute(CpuKernelContext& ctx)
{
    return detail::CheckCosh(ctx, kCoshInputNum, kCoshOutputNum) ? KERNEL_STATUS_PARAM_INVALID :
                                                                   detail::CoshCompute(ctx);
}

REGISTER_CPU_KERNEL(kCosh, CoshCpuKernel);
} // namespace aicpu
