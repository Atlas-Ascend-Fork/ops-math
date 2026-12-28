/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cummax_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <functional>
#include "utils/eigen_tensor.h"
#include "cumulative_extrema.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 1;
constexpr uint32_t OUTPUT_COUNT = 2;
constexpr const char* CUMMAX_OP_NAME = "Cummax";
} // namespace
uint32_t CummaxCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    const auto* attr = ctx.GetAttr("dim");
    KERNEL_CHECK_NULLPTR(attr, KERNEL_STATUS_PARAM_INVALID, "Required attribute dim is missing.");
    const auto shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const int64_t rank = shape.size();
    int64_t axis = attr->GetInt();
    KERNEL_CHECK_FALSE(axis >= -rank && axis < rank, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] dim=%ld is outside [-%ld, %ld) for x=[%s].", ctx.GetOpType().c_str(), axis, rank, rank,
                       VectorToString(shape).c_str());
    KERNEL_CHECK_FALSE(ctx.Output(0)->GetDataType() == ctx.Input(0)->GetDataType(), KERNEL_STATUS_PARAM_INVALID,
                       "Expected y to have x type %d, got %d.", static_cast<int>(ctx.Input(0)->GetDataType()),
                       static_cast<int>(ctx.Output(0)->GetDataType()));
    const auto outputShape = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    const auto indicesShape = ctx.Output(cumulative::INDICES_OUTPUT)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(outputShape == shape && indicesShape == shape, KERNEL_STATUS_PARAM_INVALID,
                       "Expected y and indices to match x=[%s], got [%s] and [%s].", VectorToString(shape).c_str(),
                       VectorToString(outputShape).c_str(), VectorToString(indicesShape).c_str());
    if (axis < 0) {
        axis += rank;
    }
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT:
            return cumulative::Compute<float>(ctx, axis, std::greater_equal<>{});
        case DT_DOUBLE:
            return cumulative::Compute<double>(ctx, axis, std::greater_equal<>{});
        case DT_INT32:
            return cumulative::Compute<int32_t>(ctx, axis, std::greater_equal<>{});
        case DT_UINT8:
            return cumulative::Compute<uint8_t>(ctx, axis, std::greater_equal<>{});
        case DT_INT16:
            return cumulative::Compute<int16_t>(ctx, axis, std::greater_equal<>{});
        case DT_INT8:
            return cumulative::Compute<int8_t>(ctx, axis, std::greater_equal<>{});
        case DT_INT64:
            return cumulative::Compute<int64_t>(ctx, axis, std::greater_equal<>{});
        case DT_UINT16:
            return cumulative::Compute<uint16_t>(ctx, axis, std::greater_equal<>{});
        case DT_FLOAT16:
            return cumulative::Compute<Eigen::half>(ctx, axis, std::greater_equal<>{});
        case DT_UINT32:
            return cumulative::Compute<uint32_t>(ctx, axis, std::greater_equal<>{});
        case DT_UINT64:
            return cumulative::Compute<uint64_t>(ctx, axis, std::greater_equal<>{});
        case DT_BFLOAT16:
            return cumulative::Compute<Eigen::bfloat16>(ctx, axis, std::greater_equal<>{});
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(CUMMAX_OP_NAME, CummaxCpuKernel);
} // namespace aicpu
