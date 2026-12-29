/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from canndev fill_diagonal.cc (Apache License 2.0).
// Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.

#include "fill_diagonal_aicpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include "Eigen/Core"
#include "aicpu/math_aicpu_register.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
constexpr int64_t PARALLEL_THRESHOLD = 512 * 1024;
constexpr size_t MATRIX_RANK = 2;
const char* const FILL_DIAGONAL = "FillDiagonal";

template <typename T>
T ConvertFillValue(float value)
{
    if constexpr (std::is_integral_v<T> && !std::is_same_v<T, bool>) {
        // AICPU converts to a 32-bit or 64-bit integer before narrowing to the output type.
        using Int = std::conditional_t<std::is_unsigned_v<T>, uint32_t, std::common_type_t<T, int32_t>>;
        if (std::isnan(value)) {
            return 0;
        }
        // INT32_MAX and INT64_MAX round up to the next power of two in the float attribute.
        if (value >= static_cast<float>(std::numeric_limits<Int>::max())) {
            return static_cast<T>(std::numeric_limits<Int>::max());
        }
        if (value <= static_cast<float>(std::numeric_limits<Int>::lowest())) {
            return static_cast<T>(std::numeric_limits<Int>::lowest());
        }
        return static_cast<T>(static_cast<Int>(value));
    } else {
        return static_cast<T>(value);
    }
}

template <typename T>
uint32_t FillDiagonal(CpuKernelContext& ctx, int64_t count, int64_t step, int64_t length)
{
    if (count == 0) {
        return KERNEL_STATUS_OK;
    }
    const auto capacity = std::min(ctx.Input(0)->GetDataSize(), ctx.Output(0)->GetDataSize());
    KERNEL_CHECK_FALSE(static_cast<uint64_t>(count) <= capacity / sizeof(T), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Need %lld elements of %zu bytes each, available capacity is %llu bytes.",
                       ctx.GetOpType().c_str(), static_cast<long long>(count), sizeof(T),
                       static_cast<unsigned long long>(capacity));
    const T value = ConvertFillValue<T>(ctx.GetAttr("fill_value")->GetFloat());
    auto src = static_cast<const T*>(ctx.Input(0)->GetData());
    auto dst = static_cast<T*>(ctx.Output(0)->GetData());
    if (src != dst) {
        auto copy = [src, dst](int64_t begin, int64_t end) { std::copy_n(src + begin, end - begin, dst + begin); };
        if (count > PARALLEL_THRESHOLD) {
            const int64_t workers = CpuKernelUtils::GetCPUNum(ctx);
            const int64_t grain = workers == 0 ? count : std::max<int64_t>(1, count / workers);
            KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, count, grain, copy),
                                "[%s] Parallel copy of %lld elements failed.", ctx.GetOpType().c_str(),
                                static_cast<long long>(count));
        } else {
            copy(0, count);
        }
    }
    for (int64_t i = 0; i < length; ++i) {
        dst[i * step] = value;
    }
    return KERNEL_STATUS_OK;
}
} // namespace

uint32_t FillDiagonalCpuKernel::Compute(CpuKernelContext& ctx)
{
    const std::vector<std::string> attrs{"fill_value"};
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, 1, 1, attrs), "[%s] Expected x, y and fill_value.", ctx.GetOpType().c_str());
    auto x = ctx.Input(0);
    auto y = ctx.Output(0);
    const auto dims = x->GetTensorShape()->GetDimSizes();
    const auto outputDims = y->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(dims.size() >= MATRIX_RANK, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Input rank is %zu, expected at least %zu.", ctx.GetOpType().c_str(), dims.size(),
                       MATRIX_RANK);
    KERNEL_CHECK_FALSE(dims == outputDims, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Output shape [%s] must match input shape [%s].", ctx.GetOpType().c_str(),
                       VectorToString(outputDims).c_str(), VectorToString(dims).c_str());
    KERNEL_CHECK_FALSE(x->GetDataType() == y->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Output dtype %s must match input dtype %s.", ctx.GetOpType().c_str(),
                       DTypeStr(y->GetDataType()).c_str(), DTypeStr(x->GetDataType()).c_str());
    const bool matrix = dims.size() == MATRIX_RANK;
    const int64_t height = dims[0];
    const int64_t width = dims[1];
    if (!matrix) {
        KERNEL_CHECK_FALSE(std::all_of(dims.begin(), dims.end(), [height](int64_t dim) { return dim == height; }),
                           KERNEL_STATUS_PARAM_INVALID, "[%s] Expected equal dimensions for rank > 2, got [%s].",
                           ctx.GetOpType().c_str(), VectorToString(dims).c_str());
    }
    int64_t count = 1;
    for (const auto dim : dims) {
        KERNEL_CHECK_FALSE(dim >= 0 && (dim == 0 || count <= std::numeric_limits<int64_t>::max() / dim),
                           KERNEL_STATUS_PARAM_INVALID,
                           "[%s] Shape [%s] contains a negative dimension or exceeds the int64 element limit.",
                           ctx.GetOpType().c_str(), VectorToString(dims).c_str());
        count *= dim;
    }
    int64_t step = 1;
    int64_t length = std::min(height, width);
    if (matrix && height > 1 && width > 0) {
        step = width + 1;
        auto wrap = ctx.GetAttr("wrap");
        if (wrap != nullptr && wrap->GetBool()) {
            length = (count - 1) / step + 1;
        }
    } else if (!matrix && height > 1) {
        // The first and last elements are both on the N-D diagonal.
        const int64_t intervals = height - 1;
        step = (count - 1) / intervals;
    }
    switch (x->GetDataType()) {
        case DT_FLOAT16:
            return FillDiagonal<Eigen::half>(ctx, count, step, length);
        case DT_FLOAT:
            return FillDiagonal<float>(ctx, count, step, length);
        case DT_DOUBLE:
            return FillDiagonal<double>(ctx, count, step, length);
        case DT_INT8:
            return FillDiagonal<int8_t>(ctx, count, step, length);
        case DT_INT16:
            return FillDiagonal<int16_t>(ctx, count, step, length);
        case DT_INT32:
            return FillDiagonal<int32_t>(ctx, count, step, length);
        case DT_INT64:
            return FillDiagonal<int64_t>(ctx, count, step, length);
        case DT_UINT8:
            return FillDiagonal<uint8_t>(ctx, count, step, length);
        case DT_BOOL:
            return FillDiagonal<bool>(ctx, count, step, length);
        case DT_BFLOAT16:
            return FillDiagonal<Eigen::bfloat16>(ctx, count, step, length);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported dtype %s. Expected FLOAT16, FLOAT, DOUBLE, INT8, INT16, INT32, INT64, "
                             "UINT8, BOOL or BFLOAT16.",
                             ctx.GetOpType().c_str(), DTypeStr(x->GetDataType()).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
OPS_MATH_REGISTER_CPU_KERNELV2(FILL_DIAGONAL, FillDiagonalCpuKernel);
} // namespace aicpu
