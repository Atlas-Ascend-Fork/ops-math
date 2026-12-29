/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from canndev masked_fill.cc (Apache License 2.0).
// Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.

#include "masked_fill_aicpu.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "utils/bcast.h"
#include "utils/kernel_util.h"
#include "aicpu/math_aicpu_register.h"

namespace aicpu {
namespace {
constexpr double INT64_UPPER_BOUND = 0x1p63;
const uint32_t MASKED_FILL_INPUT_NUM = 3;
const uint32_t MASKED_FILL_OUTPUT_NUM = 1;
const char* const MASKED_FILL = "MaskedFill";
constexpr int64_t MAX_PARALLEL_CORES = 4;
const int64_t PARALLEL_DATA_NUM = 6 * 1024;
const int64_t PARALLEL_DATA_NUM_MID = 33 * 1024;
const int64_t PARALLEL_DATA_NUM_SAME_SHAPE = 7 * 1024;
const int64_t PARALLEL_DATA_NUM_SAME_SHAPE_MID = 35 * 1024;

template <typename T>
uint32_t ReadFillValue(const Tensor* tensor, T& value)
{
    KERNEL_CHECK_FALSE(tensor->NumElements() > 0, KERNEL_STATUS_PARAM_INVALID,
                       "value must contain at least one element.");
    const void* data = tensor->GetData();
    double raw;
    switch (tensor->GetDataType()) {
        case DT_FLOAT16:
            raw = static_cast<float>(*static_cast<const Eigen::half*>(data));
            break;
        case DT_FLOAT:
            raw = *static_cast<const float*>(data);
            break;
        case DT_INT8:
            raw = *static_cast<const int8_t*>(data);
            break;
        case DT_INT32:
            raw = *static_cast<const int32_t*>(data);
            break;
        case DT_INT64:
            raw = static_cast<double>(*static_cast<const int64_t*>(data));
            break;
        default:
            KERNEL_LOG_ERROR("Unsupported value dtype: %s. Expected FLOAT16, FLOAT, INT8, INT32 or INT64.",
                             DTypeStr(tensor->GetDataType()).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (raw < static_cast<double>(std::numeric_limits<T>::lowest()) ||
        raw > static_cast<double>(std::numeric_limits<T>::max())) {
        KERNEL_LOG_ERROR("value=%g is outside the target range [%g, %g].", raw,
                         static_cast<double>(std::numeric_limits<T>::lowest()),
                         static_cast<double>(std::numeric_limits<T>::max()));
        return KERNEL_STATUS_PARAM_INVALID;
    }
    // Match AICPU conversion without an undefined floating-to-integer cast.
    if (std::is_integral<T>::value && std::isnan(raw)) {
        value = T{0};
    } else if (std::is_same<T, int64_t>::value && raw == INT64_UPPER_BOUND) {
        value = std::numeric_limits<T>::max();
    } else {
        value = static_cast<T>(raw);
    }
    return KERNEL_STATUS_OK;
}

template <typename Shard>
uint32_t RunMaskedFill(const CpuKernelContext& ctx, int64_t count, int64_t threshold, int64_t mid, const Shard& shard)
{
    if (count < threshold) {
        shard(0, count);
        return KERNEL_STATUS_OK;
    }
    const uint32_t cpus = CpuKernelUtils::GetCPUNum(ctx);
    int64_t cores = cpus > kResvCpuNum ? cpus - kResvCpuNum : 1U;
    if (count <= mid) {
        cores = std::min<int64_t>(cores, MAX_PARALLEL_CORES);
    }
    cores = std::min(cores, count);
    return CpuKernelUtils::ParallelFor(ctx, count, count / cores, shard);
}

template <typename T>
uint32_t NoBcastCompute(const CpuKernelContext& ctx)
{
    T value{};
    KERNEL_HANDLE_ERROR(ReadFillValue(ctx.Input(kThirdInputIndex), value), "[%s] Failed to convert value to %s.",
                        ctx.GetOpType().c_str(), DTypeStr(ctx.Input(kFirstInputIndex)->GetDataType()).c_str());
    auto xPtr = reinterpret_cast<T*>(ctx.Input(kFirstInputIndex)->GetData());
    auto maskPtr = reinterpret_cast<bool*>(ctx.Input(kSecondInputIndex)->GetData());
    auto yPtr = reinterpret_cast<T*>(ctx.Output(kFirstOutputIndex)->GetData());

    int64_t xCount = ctx.Input(kFirstInputIndex)->NumElements();
    int64_t maskCount = ctx.Input(kSecondInputIndex)->NumElements();
    int64_t count = ctx.Output(kFirstOutputIndex)->NumElements();

    BcastShapeType type;
    if (xCount == maskCount) {
        type = BcastShapeType::SAME_SHAPE;
    } else if (xCount == 1) {
        type = BcastShapeType::X_ONE_ELEMENT;
    } else {
        type = BcastShapeType::Y_ONE_ELEMENT;
    }

    auto shardMaskedFill = [&](int64_t start, int64_t end) {
        switch (type) {
            case BcastShapeType::SAME_SHAPE:
                for (int64_t i = start; i < end; ++i) {
                    yPtr[i] = maskPtr[i] ? value : xPtr[i];
                }
                break;
            case BcastShapeType::X_ONE_ELEMENT:
                for (int64_t i = start; i < end; ++i) {
                    yPtr[i] = maskPtr[i] ? value : xPtr[0];
                }
                break;
            case BcastShapeType::Y_ONE_ELEMENT:
                for (int64_t i = start; i < end; ++i) {
                    yPtr[i] = maskPtr[0] ? value : xPtr[i];
                }
                break;
            default:
                KERNEL_LOG_WARN("Invalid type [%d]", static_cast<int32_t>(type));
                break;
        }
    };
    return RunMaskedFill(ctx, count, PARALLEL_DATA_NUM_SAME_SHAPE, PARALLEL_DATA_NUM_SAME_SHAPE_MID, shardMaskedFill);
}

template <typename T>
uint32_t BcastCompute(const CpuKernelContext& ctx, const Bcast& bcast)
{
    T value{};
    KERNEL_HANDLE_ERROR(ReadFillValue(ctx.Input(kThirdInputIndex), value), "[%s] Failed to convert value to %s.",
                        ctx.GetOpType().c_str(), DTypeStr(ctx.Input(kFirstInputIndex)->GetDataType()).c_str());
    auto xPtr = reinterpret_cast<T*>(ctx.Input(kFirstInputIndex)->GetData());
    auto maskPtr = reinterpret_cast<bool*>(ctx.Input(kSecondInputIndex)->GetData());
    auto yPtr = reinterpret_cast<T*>(ctx.Output(kFirstOutputIndex)->GetData());
    int64_t count = ctx.Output(kFirstOutputIndex)->NumElements();
    auto shardMaskedFill = [&](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            yPtr[i] = maskPtr[bcast.GetBroadcastYIndex(i)] ? value : xPtr[bcast.GetBroadcastXIndex(i)];
        }
    };
    return RunMaskedFill(ctx, count, PARALLEL_DATA_NUM, PARALLEL_DATA_NUM_MID, shardMaskedFill);
}

template <typename T>
uint32_t MaskedFillCompute(const CpuKernelContext& ctx)
{
    auto x = ctx.Input(kFirstInputIndex);
    auto xShape = x->GetTensorShape()->GetDimSizes();
    int64_t xCount = x->NumElements();

    auto mask = ctx.Input(kSecondInputIndex);
    auto maskShape = mask->GetTensorShape()->GetDimSizes();
    int64_t maskCount = mask->NumElements();

    const auto* output = ctx.Output(kFirstOutputIndex);
    const int64_t count = output->NumElements();
    KERNEL_CHECK_FALSE(static_cast<uint64_t>(count) <= output->GetDataSize() / sizeof(T), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Output storage is too small for %ld elements of %zu bytes.", ctx.GetOpType().c_str(),
                       count, sizeof(T));
    if (xShape == maskShape || xCount == 1 || maskCount == 1) {
        KERNEL_CHECK_FALSE(count <= (xCount == 1 ? maskCount : xCount), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] y has %ld elements but x has %ld and mask has %ld.", ctx.GetOpType().c_str(), count,
                           xCount, maskCount);
        return NoBcastCompute<T>(ctx);
    }
    Bcast bcast(xShape, maskShape);
    KERNEL_CHECK_FALSE(bcast.IsValid(), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Cannot broadcast x (rank %zu, %ld elements) and mask (rank %zu, %ld elements).",
                       ctx.GetOpType().c_str(), xShape.size(), xCount, maskShape.size(), maskCount);
    // Check the last index without multiplying dimensions or requiring an exact output shape.
    if (count > 0) {
        int64_t lastIndex = count - 1;
        for (const auto dim : bcast.ResultShape()) {
            KERNEL_CHECK_FALSE(dim > 0, KERNEL_STATUS_PARAM_INVALID,
                               "[%s] Invalid broadcast dimension %ld for %ld output elements.", ctx.GetOpType().c_str(),
                               dim, count);
            lastIndex /= dim;
        }
        KERNEL_CHECK_FALSE(lastIndex == 0, KERNEL_STATUS_PARAM_INVALID,
                           "[%s] y has %ld elements, exceeding the broadcast result.", ctx.GetOpType().c_str(), count);
    }
    return BcastCompute<T>(ctx, bcast);
}
} // namespace

uint32_t MaskedFillCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, MASKED_FILL_INPUT_NUM, MASKED_FILL_OUTPUT_NUM),
                        "[%s] Input or output check failed.", ctx.GetOpType().c_str());
    auto dataType = ctx.Input(kFirstInputIndex)->GetDataType();
    KERNEL_CHECK_FALSE(ctx.Input(kSecondInputIndex)->GetDataType() == DT_BOOL, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Expected BOOL mask, got %s.", ctx.GetOpType().c_str(),
                       DTypeStr(ctx.Input(kSecondInputIndex)->GetDataType()).c_str());
    switch (dataType) {
        case DT_FLOAT16:
            return MaskedFillCompute<Eigen::half>(ctx);
        case DT_FLOAT:
            return MaskedFillCompute<float>(ctx);
        case DT_INT8:
            return MaskedFillCompute<int8_t>(ctx);
        case DT_INT32:
            return MaskedFillCompute<int32_t>(ctx);
        case DT_INT64:
            return MaskedFillCompute<int64_t>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported x dtype %s. Expected FLOAT16, FLOAT, INT8, INT32 or INT64.",
                             ctx.GetOpType().c_str(), DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(MASKED_FILL, MaskedFillCpuKernel);
} // namespace aicpu
