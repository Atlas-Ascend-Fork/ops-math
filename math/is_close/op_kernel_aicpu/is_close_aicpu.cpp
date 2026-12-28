/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "is_close_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <algorithm>
#include <vector>
#include <cmath>
#include <type_traits>
#include <utility>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 2;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr const char* IS_CLOSE_OP_NAME = "IsClose";
constexpr uint32_t OTHER_INPUT = 1;
constexpr float DEFAULT_RELATIVE_TOLERANCE = 1e-5F;
constexpr float DEFAULT_ABSOLUTE_TOLERANCE = 1e-8F;

constexpr int64_t CONTIGUOUS_PARALLEL_START = 7 * 1024;
constexpr int64_t BROADCAST_PARALLEL_START = 2 * 1024;
constexpr int64_t CONTIGUOUS_LIMITED_CORE_END = 35 * 1024;
constexpr int64_t BROADCAST_LIMITED_CORE_END = 16 * 1024;
constexpr int64_t SMALL_WORKLOAD_CORES = 4;

struct InputOffsets {
    int64_t x;
    int64_t y;
};

struct Broadcast {
    std::vector<int64_t> dims;
    std::vector<InputOffsets> strides;
    bool sameShape = false;

    bool Init(const CpuKernelContext& ctx)
    {
        const auto x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
        const auto y = ctx.Input(OTHER_INPUT)->GetTensorShape()->GetDimSizes();
        dims = ctx.Output(0)->GetTensorShape()->GetDimSizes();
        const size_t rank = dims.size();
        if (rank != std::max(x.size(), y.size())) {
            return false;
        }
        sameShape = x == y;
        strides.resize(rank);
        InputOffsets stride{1, 1};
        for (size_t i = 0; i < rank; ++i) {
            const int64_t dx = i < x.size() ? x[x.size() - 1 - i] : 1;
            const int64_t dy = i < y.size() ? y[y.size() - 1 - i] : 1;
            const size_t axis = rank - 1 - i;
            if (dx < 0 || dy < 0 || (dx != dy && dx != 1 && dy != 1) || dims[axis] != (dx == 1 ? dy : dx)) {
                return false;
            }
            strides[axis] = {dx == 1 ? 0 : stride.x, dy == 1 ? 0 : stride.y};
            if (__builtin_mul_overflow(stride.x, dx, &stride.x) || __builtin_mul_overflow(stride.y, dy, &stride.y)) {
                return false;
            }
        }
        return true;
    }

    InputOffsets Locate(int64_t index) const
    {
        if (sameShape) {
            return {index, index};
        }
        InputOffsets offsets{};
        for (size_t axis = dims.size(); axis > 0; --axis) {
            const auto dim = dims[axis - 1];
            if (dim == 0) {
                break;
            }
            const auto coord = index % dim;
            index /= dim;
            offsets.x += coord * strides[axis - 1].x;
            offsets.y += coord * strides[axis - 1].y;
        }
        return offsets;
    }
};

template <typename T>
std::enable_if_t<std::is_integral<T>::value, double> Distance(T left, T right)
{
    // Subtract before rounding. Unsigned subtraction also covers INT64_MIN to INT64_MAX.
    const uint64_t x = static_cast<uint64_t>(left);
    const uint64_t y = static_cast<uint64_t>(right);
    return static_cast<double>(left < right ? y - x : x - y);
}

template <typename T>
std::enable_if_t<!std::is_integral<T>::value, double> Distance(T left, T right)
{
    return std::abs(static_cast<double>(left) - static_cast<double>(right));
}

template <typename T>
uint32_t Compare(const CpuKernelContext& ctx)
{
    const auto* x = static_cast<const T*>(ctx.Input(0)->GetData());
    const auto* y = static_cast<const T*>(ctx.Input(OTHER_INPUT)->GetData());
    auto* result = static_cast<bool*>(ctx.Output(0)->GetData());
    const float rtol = ctx.GetAttr("rtol") ? ctx.GetAttr("rtol")->GetFloat() : DEFAULT_RELATIVE_TOLERANCE;
    const float atol = ctx.GetAttr("atol") ? ctx.GetAttr("atol")->GetFloat() : DEFAULT_ABSOLUTE_TOLERANCE;
    const bool equalNan = ctx.GetAttr("equal_nan") && ctx.GetAttr("equal_nan")->GetBool();
    Broadcast broadcast;
    KERNEL_CHECK_FALSE(broadcast.Init(ctx), KERNEL_STATUS_PARAM_INVALID,
                       "Cannot broadcast x1=[%s] and x2=[%s] to y=[%s].",
                       VectorToString(ctx.Input(0)->GetTensorShape()->GetDimSizes()).c_str(),
                       VectorToString(ctx.Input(OTHER_INPUT)->GetTensorShape()->GetDimSizes()).c_str(),
                       VectorToString(ctx.Output(0)->GetTensorShape()->GetDimSizes()).c_str());
    const int64_t count = ctx.Output(0)->NumElements();
    const bool sameShape = broadcast.sameShape;
    auto work = [x, y, result, rtol, atol, equalNan, broadcast = std::move(broadcast)](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            const auto offsets = broadcast.Locate(i);
            const T leftValue = x[offsets.x];
            const T rightValue = y[offsets.y];
            const auto diff = Distance(leftValue, rightValue);
            result[i] = leftValue == rightValue ||
                        (equalNan && std::isnan(static_cast<double>(leftValue)) &&
                         std::isnan(static_cast<double>(rightValue))) ||
                        (std::isfinite(diff) && diff <= atol + rtol * std::abs(static_cast<double>(rightValue)));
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
uint32_t IsCloseCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    KERNEL_CHECK_FALSE(
        ctx.Input(0)->GetDataType() == ctx.Input(OTHER_INPUT)->GetDataType() && ctx.Output(0)->GetDataType() == DT_BOOL,
        KERNEL_STATUS_PARAM_INVALID, "Expected matching x1 and x2 types and BOOL output, got x1=%d, x2=%d and y=%d.",
        static_cast<int>(ctx.Input(0)->GetDataType()), static_cast<int>(ctx.Input(OTHER_INPUT)->GetDataType()),
        static_cast<int>(ctx.Output(0)->GetDataType()));
    switch (ctx.Input(0)->GetDataType()) {
        case DT_DOUBLE:
            return Compare<double>(ctx);
        case DT_FLOAT16:
            return Compare<Eigen::half>(ctx);
        case DT_FLOAT:
            return Compare<float>(ctx);
        case DT_INT16:
            return Compare<int16_t>(ctx);
        case DT_INT32:
            return Compare<int32_t>(ctx);
        case DT_INT64:
            return Compare<int64_t>(ctx);
        case DT_INT8:
            return Compare<int8_t>(ctx);
        case DT_UINT16:
            return Compare<uint16_t>(ctx);
        case DT_UINT32:
            return Compare<uint32_t>(ctx);
        case DT_UINT64:
            return Compare<uint64_t>(ctx);
        case DT_UINT8:
            return Compare<uint8_t>(ctx);
        case DT_BOOL:
            return Compare<bool>(ctx);
        case DT_BFLOAT16:
            return Compare<Eigen::bfloat16>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(IS_CLOSE_OP_NAME, IsCloseCpuKernel);
} // namespace aicpu
