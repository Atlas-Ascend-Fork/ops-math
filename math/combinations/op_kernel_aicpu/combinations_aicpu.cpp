/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "combinations_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <cinttypes>
#include <complex>
#include <numeric>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr int64_t DEFAULT_SELECTION_LENGTH = 2;
constexpr size_t OUTPUT_RANK = 2;
constexpr uint32_t INPUT_COUNT = 1;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr const char* COMBINATIONS_OP_NAME = "Combinations";
template <typename T>
uint32_t Enumerate(const CpuKernelContext& ctx, int64_t selectionLength, bool repeat)
{
    const auto* inputData = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* outputData = static_cast<T*>(ctx.Output(0)->GetData());
    const int64_t inputLength = ctx.Input(0)->NumElements();
    const int64_t capacity = ctx.Output(0)->NumElements();
    std::vector<int64_t> indices(selectionLength, 0);
    if (!repeat) {
        std::iota(indices.begin(), indices.end(), int64_t{0});
    }
    int64_t written = 0;
    while (true) {
        KERNEL_CHECK_FALSE(capacity - written >= selectionLength, KERNEL_STATUS_PARAM_INVALID,
                           "Output is too small: capacity=%" PRId64 ", written=%" PRId64 ", r=%" PRId64 ".", capacity,
                           written, selectionLength);
        for (auto index : indices) {
            outputData[written++] = inputData[index];
        }
        // Advance the rightmost position that can still leave room for the suffix.
        int64_t pos = selectionLength - 1;
        while (pos >= 0 && indices[pos] == (repeat ? inputLength - 1 : inputLength - selectionLength + pos)) {
            --pos;
        }
        if (pos < 0) {
            break;
        }
        ++indices[pos];
        for (int64_t i = pos + 1; i < selectionLength; ++i) {
            indices[i] = indices[i - 1] + (repeat ? 0 : 1);
        }
    }
    KERNEL_CHECK_FALSE(written == capacity, KERNEL_STATUS_PARAM_INVALID,
                       "Output capacity mismatch: capacity=%" PRId64 ", written=%" PRId64 ", r=%" PRId64 ".", capacity,
                       written, selectionLength);
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t CombinationsCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }

    KERNEL_CHECK_FALSE(
        ctx.Input(0)->GetTensorShape()->GetDims() == 1 && ctx.Input(0)->GetDataType() == ctx.Output(0)->GetDataType(),
        KERNEL_STATUS_PARAM_INVALID,
        "Expected a vector and matching types, got input rank %d, input type %d and output type %d.",
        ctx.Input(0)->GetTensorShape()->GetDims(), static_cast<int>(ctx.Input(0)->GetDataType()),
        static_cast<int>(ctx.Output(0)->GetDataType()));
    const int64_t selectionLength = ctx.GetAttr("r") ? ctx.GetAttr("r")->GetInt() : DEFAULT_SELECTION_LENGTH;
    const bool repeat = ctx.GetAttr("with_replacement") && ctx.GetAttr("with_replacement")->GetBool();
    const auto shape = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(
        selectionLength >= 1 && selectionLength <= ctx.Input(0)->NumElements() && shape.size() == OUTPUT_RANK &&
            shape[1] == selectionLength,
        KERNEL_STATUS_PARAM_INVALID,
        "Expected 1 <= r <= input length and output shape [count, r], got r=%ld, input length=%ld and output [%s].",
        selectionLength, ctx.Input(0)->NumElements(), VectorToString(shape).c_str());
    switch (ctx.Input(0)->GetDataType()) {
        case DT_DOUBLE:
            return Enumerate<double>(ctx, selectionLength, repeat);
        case DT_FLOAT:
            return Enumerate<float>(ctx, selectionLength, repeat);
        case DT_FLOAT16:
            return Enumerate<Eigen::half>(ctx, selectionLength, repeat);
        case DT_INT16:
            return Enumerate<int16_t>(ctx, selectionLength, repeat);
        case DT_INT32:
            return Enumerate<int32_t>(ctx, selectionLength, repeat);
        case DT_INT64:
            return Enumerate<int64_t>(ctx, selectionLength, repeat);
        case DT_INT8:
            return Enumerate<int8_t>(ctx, selectionLength, repeat);
        case DT_UINT16:
            return Enumerate<uint16_t>(ctx, selectionLength, repeat);
        case DT_UINT32:
            return Enumerate<uint32_t>(ctx, selectionLength, repeat);
        case DT_UINT64:
            return Enumerate<uint64_t>(ctx, selectionLength, repeat);
        case DT_UINT8:
            return Enumerate<uint8_t>(ctx, selectionLength, repeat);
        case DT_COMPLEX128:
            return Enumerate<std::complex<double>>(ctx, selectionLength, repeat);
        case DT_COMPLEX64:
            return Enumerate<std::complex<float>>(ctx, selectionLength, repeat);
        case DT_BOOL:
            return Enumerate<bool>(ctx, selectionLength, repeat);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(COMBINATIONS_OP_NAME, CombinationsCpuKernel);
} // namespace aicpu
