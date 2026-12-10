/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "get_dynamic_dims_aicpu.h"

#include <cinttypes>

#include "aicpu/math_aicpu_register.h"
#include "cpu_types.h"
#include "log.h"
#include "securec.h"
#include "status.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t kGetDynamicDimsOutputNum = 1;
constexpr const char* kGetDynamicDims = "GetDynamicDims";
const std::vector<std::string> kDynamicDimsAttr = {"N", "shape_info"};
} // namespace

namespace aicpu {
uint32_t GetDynamicDimsCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(
        NormalCheck(ctx, kDynamicInput, kGetDynamicDimsOutputNum, kDynamicDimsAttr),
        "[%s] Failed to validate dynamic inputs, output count, or required attributes N and shape_info.",
        kGetDynamicDims);

    Tensor* output_tensor = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(output_tensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get output[0] failed.", kGetDynamicDims);
    DataType data_type = output_tensor->GetDataType();
    for (uint32_t i = 0; i < ctx.GetInputsSize(); ++i) {
        Tensor* input_tensor = ctx.Input(i);
        KERNEL_CHECK_NULLPTR(input_tensor, KERNEL_STATUS_PARAM_INVALID, "[%s] get input[%u] failed.", kGetDynamicDims,
                             i);
        KERNEL_CHECK_FALSE((input_tensor->GetDataType() == data_type), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] input[%u] data_type [%s] must be the same as output[0] data_type [%s].",
                           kGetDynamicDims, i, DTypeStr(input_tensor->GetDataType()).c_str(),
                           DTypeStr(data_type).c_str());
    }
    switch (data_type) {
        case DT_INT32:
            return DoCompute<int32_t>(ctx);
        case DT_INT64:
            return DoCompute<int64_t>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] output[0] data_type [%s] must be in {DT_INT32 DT_INT64}.", kGetDynamicDims,
                             DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t GetDynamicDimsCpuKernel::DoCompute(const CpuKernelContext& ctx) const
{
    int64_t count = ctx.GetAttr("N")->GetInt();
    KERNEL_LOG_INFO("[%s] get attr:N [%ld].", kGetDynamicDims, count);

    std::vector<int64_t> shape_info = ctx.GetAttr("shape_info")->GetListInt();
    KERNEL_LOG_INFO("[%s] get attr:shape_info [%s].", kGetDynamicDims, VectorToString(shape_info).c_str());
    std::vector<std::vector<int64_t>> shape_infos;
    KERNEL_HANDLE_ERROR(GetShapeInfos(shape_info, shape_infos), "[%s] get shape infos failed.", kGetDynamicDims);

    uint32_t inputs_size = ctx.GetInputsSize();
    KERNEL_CHECK_FALSE((inputs_size == count), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Input count [%u] does not match attribute N [%" PRId64 "].", kGetDynamicDims, inputs_size,
                       count);
    KERNEL_CHECK_FALSE((inputs_size == shape_infos.size()), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Input count [%u] does not match shape_infos count [%zu].", kGetDynamicDims, inputs_size,
                       shape_infos.size());

    std::vector<std::vector<T>> input_shapes;
    KERNEL_HANDLE_ERROR(GetInputShapes(ctx, input_shapes), "[%s] get input shapes failed.", kGetDynamicDims);

    std::vector<T> dims;
    for (uint32_t i = 0; i < inputs_size; ++i) {
        KERNEL_LOG_INFO("[%s] shape_infos[%u] [%s].", kGetDynamicDims, i, VectorToString(shape_infos[i]).c_str());
        KERNEL_LOG_INFO("[%s] get input[%u]'s shape [%s].", kGetDynamicDims, i,
                        VectorToString(input_shapes[i]).c_str());
        KERNEL_CHECK_FALSE((input_shapes[i].size() == shape_infos[i].size()), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] input[%u] rank [%zu] does not match shape_infos[%u] rank [%zu].", kGetDynamicDims, i,
                           input_shapes[i].size(), i, shape_infos[i].size());

        for (size_t j = 0; j < input_shapes[i].size(); ++j) {
            if (shape_infos[i][j] == -1) {
                dims.push_back(input_shapes[i][j]);
            }
        }
    }
    return FillOutput<T>(ctx, dims);
}

template <typename T>
uint32_t GetDynamicDimsCpuKernel::FillOutput(const CpuKernelContext& ctx, std::vector<T>& dims) const
{
    KERNEL_LOG_INFO("[%s] unknown dims: [%s].", kGetDynamicDims, VectorToString(dims).c_str());

    Tensor* output_tensor = ctx.Output(0);
    void* output_data = output_tensor->GetData();
    uint64_t output_size = output_tensor->GetDataSize();
    KERNEL_CHECK_FALSE((static_cast<size_t>(output_size) >= dims.size() * sizeof(T)), KERNEL_STATUS_INNER_ERROR,
                       "src size %zu can not exceed dst size %lu", dims.size() * sizeof(T), output_size);

    errno_t cpret = memcpy_s(output_data, output_size, dims.data(), dims.size() * sizeof(T));
    KERNEL_CHECK_FALSE((cpret == EOK), KERNEL_STATUS_INNER_ERROR,
                       "[%s] memcpy_s to output failed, destMax [%lu], count [%zu].", kGetDynamicDims, output_size,
                       dims.size() * sizeof(T));
    return KERNEL_STATUS_OK;
}

uint32_t GetDynamicDimsCpuKernel::GetShapeInfos(const std::vector<int64_t>& shape_info,
                                                std::vector<std::vector<int64_t>>& shape_infos) const
{
    for (size_t i = 0; i < shape_info.size();) {
        int64_t rank = shape_info[i++];
        KERNEL_CHECK_FALSE((rank >= 0), KERNEL_STATUS_PARAM_INVALID, "[%s] shape_info rank [%ld] must be non-negative.",
                           kGetDynamicDims, rank);
        KERNEL_CHECK_FALSE((i + static_cast<size_t>(rank) <= shape_info.size()), KERNEL_STATUS_PARAM_INVALID,
                           "[%s] Incomplete shape_info: offset [%zu], total entries [%zu], required dimension entries "
                           "[%" PRId64 "], remaining entries [%zu].",
                           kGetDynamicDims, i, shape_info.size(), rank, shape_info.size() - i);
        std::vector<int64_t> shape;
        for (int64_t j = 0; j < rank; ++j) {
            shape.push_back(shape_info[i++]);
        }
        shape_infos.push_back(std::move(shape));
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t GetDynamicDimsCpuKernel::GetInputShapes(const CpuKernelContext& ctx,
                                                 std::vector<std::vector<T>>& input_shapes) const
{
    for (uint32_t i = 0; i < ctx.GetInputsSize(); ++i) {
        Tensor* input_tensor = ctx.Input(i);
        KERNEL_CHECK_NULLPTR(input_tensor, KERNEL_STATUS_INNER_ERROR,
                             "[%s] Failed to get input[%u] while reading shape values.", kGetDynamicDims, i);
        int64_t input_size = input_tensor->NumElements();
        T* input_data = static_cast<T*>(input_tensor->GetData());
        KERNEL_CHECK_NULLPTR(input_data, KERNEL_STATUS_INNER_ERROR, "[%s] get input[%u] data failed.", kGetDynamicDims,
                             i);
        std::vector<T> input_shape(input_data, input_data + input_size);
        input_shapes.emplace_back(std::move(input_shape));
    }

    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kGetDynamicDims, GetDynamicDimsCpuKernel);
} // namespace aicpu
