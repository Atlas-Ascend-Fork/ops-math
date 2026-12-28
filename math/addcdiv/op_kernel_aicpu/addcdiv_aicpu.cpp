/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "addcdiv_aicpu.h"
#include <algorithm>
#include <array>
#include <type_traits>
#include <utility>
#include <vector>
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <limits>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 4;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr int64_t CONTIGUOUS_PARALLEL_START = 7 * 1024;
constexpr int64_t BROADCAST_PARALLEL_START = 2 * 1024;
constexpr int64_t CONTIGUOUS_LIMITED_CORE_END = 35 * 1024;
constexpr int64_t BROADCAST_LIMITED_CORE_END = 16 * 1024;
constexpr int64_t SMALL_WORKLOAD_CORES = 4;
constexpr uint32_t X1_INPUT = 1;
constexpr uint32_t X2_INPUT = 2;
constexpr uint32_t VALUE_INPUT = 3;
constexpr size_t BROADCAST_INPUT_COUNT = 3;

constexpr const char* ADDCDIV_OP_NAME = "Addcdiv";
struct Divide {
    template <typename T>
    T operator()(T dividend, T divisor) const
    {
        return dividend / divisor;
    }
    int64_t operator()(int64_t dividend, int64_t divisor) const
    {
        return (dividend == std::numeric_limits<int64_t>::min() && divisor == -1) ? dividend : dividend / divisor;
    }
};

using Offsets = std::array<int64_t, BROADCAST_INPUT_COUNT>;
struct Broadcast {
    std::vector<int64_t> dims;
    std::vector<Offsets> strides;
    bool sameShape = false;

    bool Init(const CpuKernelContext& ctx)
    {
        dims = ctx.Output(0)->GetTensorShape()->GetDimSizes();
        const std::array<std::vector<int64_t>, BROADCAST_INPUT_COUNT> shapes = {
            ctx.Input(0)->GetTensorShape()->GetDimSizes(), ctx.Input(X1_INPUT)->GetTensorShape()->GetDimSizes(),
            ctx.Input(X2_INPUT)->GetTensorShape()->GetDimSizes()};
        const size_t rank = dims.size();
        if (rank != std::max({shapes[0].size(), shapes[1].size(), shapes[2].size()})) {
            return false;
        }
        sameShape = shapes[0] == dims && shapes[1] == dims && shapes[2] == dims;
        // Align trailing axes. A zero stride reuses one element along a broadcast axis.
        Offsets stride{1, 1, 1};
        strides.resize(rank);
        for (size_t axis = rank; axis > 0; --axis) {
            int64_t dim = 1;
            for (size_t j = 0; j < shapes.size(); ++j) {
                const size_t offset = rank - shapes[j].size();
                const int64_t size = axis <= offset ? 1 : shapes[j][axis - 1 - offset];
                if (size < 0 || (size != 1 && dim != 1 && dim != size)) {
                    return false;
                }
                if (size != 1) {
                    dim = size;
                }
                strides[axis - 1][j] = size == 1 ? 0 : stride[j];
                if (__builtin_mul_overflow(stride[j], size, &stride[j])) {
                    return false;
                }
            }
            if (dim != dims[axis - 1]) {
                return false;
            }
        }
        return true;
    }

    Offsets Locate(int64_t index) const
    {
        if (sameShape) {
            return {index, index, index};
        }
        Offsets offsets{};
        for (size_t axis = dims.size(); axis > 0; --axis) {
            const auto dim = dims[axis - 1];
            if (dim == 0) {
                break;
            }
            const auto coord = index % dim;
            index /= dim;
            for (size_t j = 0; j < offsets.size(); ++j) {
                offsets[j] += coord * strides[axis - 1][j];
            }
        }
        return offsets;
    }
};

template <typename T>
uint32_t Calculate(const CpuKernelContext& ctx)
{
    auto* base = ctx.Input(0);
    auto* x1 = ctx.Input(X1_INPUT);
    auto* x2 = ctx.Input(X2_INPUT);
    auto* value = ctx.Input(VALUE_INPUT);
    auto* output = ctx.Output(0);
    const auto type = base->GetDataType();
    KERNEL_CHECK_FALSE(x1->GetDataType() == type && x2->GetDataType() == type && output->GetDataType() == type &&
                           value->NumElements() == 1 &&
                           (value->GetDataType() == type || value->GetDataType() == DT_INT32),
                       KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Expected matching input and output types and a scalar value of matching type or INT32; "
                       "got input_data=%d, x1=%d, x2=%d, y=%d, value=%d with %ld elements.",
                       ctx.GetOpType().c_str(), static_cast<int>(type), static_cast<int>(x1->GetDataType()),
                       static_cast<int>(x2->GetDataType()), static_cast<int>(output->GetDataType()),
                       static_cast<int>(value->GetDataType()), value->NumElements());
    const T scale = value->GetDataType() == type ? *static_cast<const T*>(value->GetData()) :
                                                   static_cast<T>(*static_cast<const int32_t*>(value->GetData()));
    const auto* input = static_cast<const T*>(base->GetData());
    const auto* x1Data = static_cast<const T*>(x1->GetData());
    const auto* x2Data = static_cast<const T*>(x2->GetData());
    auto* outputData = static_cast<T*>(output->GetData());
    Broadcast broadcast;
    KERNEL_CHECK_FALSE(broadcast.Init(ctx), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Cannot broadcast input_data=[%s], x1=[%s] and x2=[%s] to y=[%s].", ctx.GetOpType().c_str(),
                       VectorToString(base->GetTensorShape()->GetDimSizes()).c_str(),
                       VectorToString(x1->GetTensorShape()->GetDimSizes()).c_str(),
                       VectorToString(x2->GetTensorShape()->GetDimSizes()).c_str(),
                       VectorToString(output->GetTensorShape()->GetDimSizes()).c_str());
    const int64_t count = output->NumElements();
    // Compute integral products and sums modulo the output width without signed overflow.
    using Value = std::conditional_t<std::is_integral<T>::value, uint64_t, T>;
    const bool sameShape = broadcast.sameShape;
    auto work = [input, x1Data, x2Data, outputData, scale, broadcast = std::move(broadcast)](int64_t start,
                                                                                             int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            const auto offsets = broadcast.Locate(i);
            const auto term = Divide{}(x1Data[offsets[1]], x2Data[offsets[2]]);
            outputData[i] = static_cast<T>(static_cast<Value>(input[offsets[0]]) +
                                           static_cast<Value>(scale) * static_cast<Value>(term));
        }
    };
    if (count < (sameShape ? CONTIGUOUS_PARALLEL_START : BROADCAST_PARALLEL_START)) {
        work(0, count);
        return KERNEL_STATUS_OK;
    }
    int64_t cores = std::max<int64_t>(1, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
    if (count <= (sameShape ? CONTIGUOUS_LIMITED_CORE_END : BROADCAST_LIMITED_CORE_END)) {
        cores = std::min(cores, SMALL_WORKLOAD_CORES);
    }
    const auto status = CpuKernelUtils::ParallelFor(ctx, count, std::max<int64_t>(1, count / cores), std::move(work));
    KERNEL_CHECK_FALSE(status == KERNEL_STATUS_OK, status, "[%s] ParallelFor failed with status %u.",
                       ctx.GetOpType().c_str(), status);
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t AddcdivCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    if (ctx.Input(0)->GetDataType() == DT_INT64 && ctx.Input(X2_INPUT)->GetDataType() == DT_INT64 &&
        ctx.Input(X1_INPUT)->GetDataType() == DT_INT64) {
        const auto* denominator = ctx.Input(X2_INPUT);
        const auto* data = static_cast<const int64_t*>(denominator->GetData());
        for (int64_t i = 0; i < denominator->NumElements(); ++i) {
            KERNEL_CHECK_FALSE(data[i] != 0, KERNEL_STATUS_PARAM_INVALID, "x2[%ld] must be nonzero for INT64 division.",
                               i);
        }
    }
    switch (ctx.Input(0)->GetDataType()) {
        case DT_DOUBLE:
            return Calculate<double>(ctx);
        case DT_FLOAT:
            return Calculate<float>(ctx);
        case DT_FLOAT16:
            return Calculate<Eigen::half>(ctx);
        case DT_BFLOAT16:
            return Calculate<Eigen::bfloat16>(ctx);
        case DT_INT64:
            return Calculate<int64_t>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(ADDCDIV_OP_NAME, AddcdivCpuKernel);
} // namespace aicpu
