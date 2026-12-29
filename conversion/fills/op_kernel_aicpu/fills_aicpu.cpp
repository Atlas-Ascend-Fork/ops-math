/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from canndev fills.cc (Apache License 2.0).
// Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.

#include "fills_aicpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include "aicpu/math_aicpu_register.h"

namespace aicpu {
namespace {
constexpr double INT64_UPPER_BOUND = 0x1p63;
const uint32_t FILLS_INPUT_NUM = 1;
const uint32_t FILLS_OUTPUT_NUM = 1;
constexpr int64_t MAX_PARALLEL_CORES = 4;
const int64_t PARALLEL_DIVISION = 8 * 1024;
const int64_t PARALLEL_DIVISION_MID = 32 * 1024;
const char* const FILLS = "Fills";

template <class T>
uint32_t GetValueFromVariousTypes(const CpuKernelContext& ctx, T& value)
{
    const float rawValue = ctx.GetAttr("value")->GetFloat();
    const double rawValueDouble = static_cast<double>(rawValue);
    if (rawValueDouble < static_cast<double>(std::numeric_limits<T>::lowest()) ||
        rawValueDouble > static_cast<double>(std::numeric_limits<T>::max())) {
        KERNEL_LOG_ERROR("[%s] value=%f is out of range for %s.", ctx.GetOpType().c_str(), rawValueDouble,
                         DTypeStr(ctx.Input(kFirstInputIndex)->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    // Match AICPU conversion without an undefined floating-to-integer cast.
    if (std::is_integral<T>::value && !std::is_same<T, bool>::value && std::isnan(rawValue)) {
        value = T{0};
    } else if (std::is_same<T, int64_t>::value && rawValueDouble == INT64_UPPER_BOUND) {
        value = std::numeric_limits<T>::max();
    } else {
        value = static_cast<T>(rawValue);
    }
    return KERNEL_STATUS_OK;
}

template <>
uint32_t GetValueFromVariousTypes(const CpuKernelContext& ctx, uint8_t& value)
{
    const float rawValue = ctx.GetAttr("value")->GetFloat();
    const double rawValueDouble = static_cast<double>(rawValue);
    constexpr int32_t uint8Modulus = 256;
    if (rawValueDouble < static_cast<double>(std::numeric_limits<uint8_t>::lowest()) - uint8Modulus ||
        rawValueDouble > static_cast<double>(std::numeric_limits<uint8_t>::max())) {
        KERNEL_LOG_ERROR("[%s] value=%f is out of range for %s.", ctx.GetOpType().c_str(), rawValueDouble,
                         DTypeStr(ctx.Input(kFirstInputIndex)->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    // Preserve the original wraparound for negative values.
    value = std::isnan(rawValue) ? 0 : static_cast<int32_t>(rawValue) % uint8Modulus;
    return KERNEL_STATUS_OK;
}

template <class T>
uint32_t FillsCompute(const CpuKernelContext& ctx)
{
    Tensor* output = ctx.Output(kFirstOutputIndex);
    T value = static_cast<T>(0);
    const auto status = GetValueFromVariousTypes<T>(ctx, value);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    const int64_t count = output->NumElements();
    const auto capacity = output->GetDataSize() / sizeof(T);
    KERNEL_CHECK_FALSE(static_cast<uint64_t>(count) <= capacity, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] y needs %ld elements, capacity is %lu.", ctx.GetOpType().c_str(), count, capacity);
    T* outputPtr = reinterpret_cast<T*>(output->GetData());
    auto fillsShard = [&](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            outputPtr[i] = value;
        }
    };

    if (count >= PARALLEL_DIVISION) {
        const uint32_t cpuNum = CpuKernelUtils::GetCPUNum(ctx);
        const uint32_t available = cpuNum > kResvCpuNum ? cpuNum - kResvCpuNum : 1U;
        int64_t maxCoreNum = std::min<int64_t>(available, count);

        if (count <= PARALLEL_DIVISION_MID) {
            maxCoreNum = std::min<int64_t>(maxCoreNum, MAX_PARALLEL_CORES);
        }
        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, count, count / maxCoreNum, fillsShard),
                            "[%s] ParallelFor failed.", ctx.GetOpType().c_str())
    } else {
        fillsShard(0, count);
    }
    return KERNEL_STATUS_OK;
}

} // namespace

uint32_t FillsCpuKernel::Compute(CpuKernelContext& ctx)
{
    const std::vector<std::string> requiredAttrs = {"value"};
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, FILLS_INPUT_NUM, FILLS_OUTPUT_NUM, requiredAttrs),
                        "[%s] Input, output or attribute check failed.", ctx.GetOpType().c_str());
    Tensor* input = ctx.Input(kFirstInputIndex);
    Tensor* output = ctx.Output(kFirstOutputIndex);
    KERNEL_CHECK_FALSE(input->GetDataType() == output->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Expected matching dtypes, got x=%s and y=%s.", ctx.GetOpType().c_str(),
                       DTypeStr(input->GetDataType()).c_str(), DTypeStr(output->GetDataType()).c_str());
    auto dataType = input->GetDataType();
    switch (dataType) {
        case DT_DOUBLE:
            return FillsCompute<double>(ctx);
        case DT_FLOAT16:
            return FillsCompute<Eigen::half>(ctx);
        case DT_FLOAT:
            return FillsCompute<float>(ctx);
        case DT_INT8:
            return FillsCompute<int8_t>(ctx);
        case DT_INT16:
            return FillsCompute<int16_t>(ctx);
        case DT_INT32:
            return FillsCompute<int32_t>(ctx);
        case DT_INT64:
            return FillsCompute<int64_t>(ctx);
        case DT_UINT8:
            return FillsCompute<uint8_t>(ctx);
        case DT_BOOL:
            return FillsCompute<bool>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported x dtype: %s.", ctx.GetOpType().c_str(), DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(FILLS, FillsCpuKernel);
} // namespace aicpu
