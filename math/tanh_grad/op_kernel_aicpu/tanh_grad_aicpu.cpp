/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tanh_grad_aicpu.h"

#include <algorithm>
#include <complex>

#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kTanhGrad = "TanhGrad";
const int64_t kDataFloat16ParallelNum = 4096;
const int64_t kDataComplexParallelNum = 8192;
const int64_t kDataDefaultParallelNum = 32768;

void CopyOutputShape(const aicpu::Tensor& input, aicpu::Tensor& output)
{
    const auto input_shape = input.GetTensorShape();
    const auto output_shape = output.GetTensorShape();
    const int32_t rank = input_shape->GetDims();
    if (rank == output_shape->GetDims()) {
        int32_t dim = 0;
        while (dim < rank && input_shape->GetDimSize(dim) == output_shape->GetDimSize(dim)) {
            ++dim;
        }
        if (dim == rank) {
            return;
        }
    }
    output_shape->SetDimSizes(input_shape->GetDimSizes());
}

template <typename T>
inline void ComputeTanhGradRange(const T* y, const T* dy, T* output, int64_t count)
{
    Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>> array_y(y, count, 1);
    Eigen::Map<const Eigen::Array<T, Eigen::Dynamic, 1>> array_dy(dy, count, 1);
    Eigen::Map<Eigen::Array<T, Eigen::Dynamic, 1>> array_z(output, count, 1);
    array_z = array_dy * (T(1.0) - array_y * array_y);
}

inline void ComputeTanhGradRange(const double* y, const double* dy, double* output, int64_t count)
{
    for (uint64_t i = 0; i < static_cast<uint64_t>(count); ++i) {
        output[i] = dy[i] * (1.0 - y[i] * y[i]);
    }
}
} // namespace

namespace aicpu {
uint32_t TanhGradCpuKernel::Compute(CpuKernelContext& ctx)
{
    if (NormalMathCheck(ctx) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    // Empty tensor: short-circuit before any dispatch / data access (preserve canndev semantics).
    Tensor* input_y = ctx.Input(kFirstInputIndex);
    Tensor* input_dy = ctx.Input(kSecondInputIndex);
    const int64_t y_total = input_y->NumElements();
    const int64_t dy_total = input_dy->NumElements();
    if (y_total == 0 || dy_total == 0) {
        KERNEL_LOG_INFO("[%s] Input is empty tensor.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_OK;
    }
    const int64_t total = std::min(y_total, dy_total);
    KERNEL_CHECK_FALSE(total > 0, KERNEL_STATUS_PARAM_INVALID, "Invalid input element count.");
    uint32_t check_ret = CheckInputs(ctx, total);
    return (check_ret != KERNEL_STATUS_OK) ? check_ret : DispatchCompute(ctx, total);
}

uint32_t TanhGradCpuKernel::CheckInputs(const CpuKernelContext& ctx, int64_t compute_total) const
{
    Tensor* input_y = ctx.Input(kFirstInputIndex);
    Tensor* input_dy = ctx.Input(kSecondInputIndex);
    Tensor* output = ctx.Output(kFirstOutputIndex);
    if (input_dy->GetDataType() != output->GetDataType()) {
        KERNEL_LOG_ERROR("The data type of input y [%s], input dy [%s], output [%s] must be the same type.",
                         DTypeStr(input_y->GetDataType()).c_str(), DTypeStr(input_dy->GetDataType()).c_str(),
                         DTypeStr(output->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    // Preserve canndev semantics: compute uses total=min(y,dy). Guard only against output OOB.
    if (output->NumElements() < compute_total) {
        KERNEL_LOG_ERROR(
            "Output element count [%ld] is smaller than compute range [%ld] (min of input y [%ld] / dy [%ld]).",
            output->NumElements(), compute_total, input_y->NumElements(), input_dy->NumElements());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (input_y->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Get input y data failed.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (input_dy->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Get input dy data failed.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (output->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Get output data failed.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

uint32_t TanhGradCpuKernel::DispatchCompute(const CpuKernelContext& ctx, int64_t total)
{
    Tensor* input_y = ctx.Input(kFirstInputIndex);
    AttrValue* complex_conj_attr = ctx.GetAttr("complex_conj");
    bool complex_conj = (complex_conj_attr == nullptr) ? false : complex_conj_attr->GetBool();
    auto data_type = input_y->GetDataType();
    switch (data_type) {
        case DT_FLOAT16:
            return TanhGradCompute<Eigen::half>(ctx, total);
        case DT_FLOAT:
            return TanhGradCompute<float>(ctx, total);
        case DT_DOUBLE:
            return TanhGradCompute<double>(ctx, total);
        case DT_COMPLEX64:
            return complex_conj ? TanhGradComputeConj<std::complex<std::float_t>>(ctx, total) :
                                  TanhGradCompute<std::complex<std::float_t>>(ctx, total);
        case DT_COMPLEX128:
            return complex_conj ? TanhGradComputeConj<std::complex<std::double_t>>(ctx, total) :
                                  TanhGradCompute<std::complex<std::double_t>>(ctx, total);
        default:
            KERNEL_LOG_ERROR("[%s] Data type of input is not supported, input data type is [%s].",
                             ctx.GetOpType().c_str(), DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t TanhGradCpuKernel::TanhGradComputeConj(const CpuKernelContext& ctx, int64_t total)
{
    T* input_y = static_cast<T*>(ctx.Input(kFirstInputIndex)->GetData());
    T* input_dy = static_cast<T*>(ctx.Input(kSecondInputIndex)->GetData());
    T* output = static_cast<T*>(ctx.Output(kFirstOutputIndex)->GetData());

    auto shard_tanhgrad = [&](size_t begin, size_t end) {
        T one_trans = static_cast<T>(1.0);
        for (size_t i = begin; i < end; i++) {
            output[i] = input_dy[i] * (std::conj(one_trans - input_y[i] * input_y[i]));
        }
    };

    if (total > kDataComplexParallelNum) {
        const auto parallel_for = aicpu::CpuKernelUtils::ParallelFor;
        int64_t cores = aicpu::CpuKernelUtils::GetCPUNum(ctx);
        std::int64_t per_unit_size = total / std::min(std::max(1L, cores - kResvCpuNum), total);
        KERNEL_HANDLE_ERROR(parallel_for(ctx, total, per_unit_size, shard_tanhgrad), "TanhGrad Compute failed.")
        return KERNEL_STATUS_OK;
    }
    shard_tanhgrad(0, total);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t TanhGradCpuKernel::TanhGradCompute(const CpuKernelContext& ctx, int64_t total)
{
    const auto* y_tensor = ctx.Input(kFirstInputIndex);
    const auto* dy_tensor = ctx.Input(kSecondInputIndex);
    auto* out_tensor = ctx.Output(kFirstOutputIndex);
    KERNEL_LOG_INFO(
        "[%s] Input[0] data size is [%lu bytes], input[1] data size is [%lu bytes], output data size is [%lu bytes].",
        ctx.GetOpType().c_str(), y_tensor->GetDataSize(), dy_tensor->GetDataSize(), out_tensor->GetDataSize());

    CopyOutputShape(*y_tensor, *out_tensor);
    auto* input_y = static_cast<T*>(y_tensor->GetData());
    auto* input_dy = static_cast<T*>(dy_tensor->GetData());
    auto* output = static_cast<T*>(out_tensor->GetData());
    constexpr int64_t threshold = std::is_same<T, Eigen::half>::value ? kDataFloat16ParallelNum :
                                  std::is_same<T, std::complex<float>>::value ||
                                          std::is_same<T, std::complex<double>>::value ?
                                                                        kDataComplexParallelNum :
                                                                        kDataDefaultParallelNum;
    if (total > threshold) {
        const auto parallel_for = aicpu::CpuKernelUtils::ParallelFor;
        int64_t cores = aicpu::CpuKernelUtils::GetCPUNum(ctx);
        std::int64_t per_unit_size = total / std::min(std::max(1L, cores - kResvCpuNum), total);
        auto shard_tanhgrad = [&input_y, &input_dy, &output](std::int64_t begin, std::int64_t end) {
            ComputeTanhGradRange(input_y + begin, input_dy + begin, output + begin, end - begin);
        };
        KERNEL_HANDLE_ERROR(parallel_for(ctx, total, per_unit_size, shard_tanhgrad), "TanhGrad Compute failed.")
        return KERNEL_STATUS_OK;
    }
    ComputeTanhGradRange(input_y, input_dy, output, total);
    return KERNEL_STATUS_OK;
}
REGISTER_CPU_KERNEL(kTanhGrad, TanhGradCpuKernel);
} // namespace aicpu
