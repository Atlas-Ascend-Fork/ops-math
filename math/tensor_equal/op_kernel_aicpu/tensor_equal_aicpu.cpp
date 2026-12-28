/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tensor_equal_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <algorithm>
#include <atomic>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 2;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr int64_t PARALLEL_START = 7 * 1024;
constexpr int64_t LIMITED_CORE_END = 35 * 1024;
constexpr int64_t SMALL_WORKLOAD_CORES = 4;
constexpr const char* TENSOR_EQUAL_OP_NAME = "TensorEqual";
constexpr uint32_t OTHER_INPUT = 1;
template <typename T>
uint32_t Equal(const CpuKernelContext& ctx)
{
    auto* inputX = ctx.Input(0);
    auto* inputY = ctx.Input(OTHER_INPUT);
    auto* result = static_cast<bool*>(ctx.Output(0)->GetData());
    if (inputX->GetTensorShape()->GetDimSizes() != inputY->GetTensorShape()->GetDimSizes()) {
        *result = false;
        return KERNEL_STATUS_OK;
    }
    const auto* leftData = static_cast<const T*>(inputX->GetData());
    const auto* rightData = static_cast<const T*>(inputY->GetData());
    const int64_t count = inputX->NumElements();
    std::atomic<bool> equal{true};
    const auto check = [leftData, rightData, &equal](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            if (leftData[i] != rightData[i]) {
                equal.store(false, std::memory_order_relaxed);
                break;
            }
        }
    };
    if (count < PARALLEL_START) {
        check(0, count);
    } else {
        int64_t cores = std::max<int64_t>(1, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
        if (count <= LIMITED_CORE_END) {
            cores = std::min(cores, SMALL_WORKLOAD_CORES);
        }
        const auto status = CpuKernelUtils::ParallelFor(ctx, count, std::max<int64_t>(1, count / cores), check);
        KERNEL_CHECK_FALSE(status == KERNEL_STATUS_OK, status, "[%s] ParallelFor failed with status %u.",
                           ctx.GetOpType().c_str(), status);
    }
    *result = equal.load(std::memory_order_relaxed);
    return KERNEL_STATUS_OK;
}
} // namespace
uint32_t TensorEqualCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    KERNEL_CHECK_FALSE(
        ctx.Input(0)->GetDataType() == ctx.Input(OTHER_INPUT)->GetDataType() &&
            ctx.Output(0)->GetDataType() == DT_BOOL && ctx.Output(0)->NumElements() == 1,
        KERNEL_STATUS_PARAM_INVALID,
        "Expected matching input types and one BOOL output, got input_x=%d, input_y=%d, output_z=%d with %ld elements.",
        static_cast<int>(ctx.Input(0)->GetDataType()), static_cast<int>(ctx.Input(OTHER_INPUT)->GetDataType()),
        static_cast<int>(ctx.Output(0)->GetDataType()), ctx.Output(0)->NumElements());
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT16:
            return Equal<Eigen::half>(ctx);
        case DT_FLOAT:
            return Equal<float>(ctx);
        case DT_DOUBLE:
            return Equal<double>(ctx);
        case DT_INT64:
            return Equal<int64_t>(ctx);
        case DT_INT32:
            return Equal<int32_t>(ctx);
        case DT_INT16:
            return Equal<int16_t>(ctx);
        case DT_INT8:
            return Equal<int8_t>(ctx);
        case DT_UINT8:
            return Equal<uint8_t>(ctx);
        case DT_UINT16:
            return Equal<uint16_t>(ctx);
        case DT_UINT32:
            return Equal<uint32_t>(ctx);
        case DT_UINT64:
            return Equal<uint64_t>(ctx);
        case DT_BOOL:
            return Equal<bool>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(TENSOR_EQUAL_OP_NAME, TensorEqualCpuKernel);
} // namespace aicpu
