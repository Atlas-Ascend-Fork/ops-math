/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "tile_with_axis_aicpu.h"
#include "aicpu/math_aicpu_register.h"

#include <algorithm>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "cpu_kernel_utils.h"
#include "securec.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
constexpr int32_t kBroadcastRank = 2;
constexpr std::size_t kMaxRank = 8;
constexpr uint64_t kMinCopyBytes = 1024;
const char* const kTileWithAxis = "TileWithAxis";

bool GetTileRowBytes(const aicpu::Tensor& input, const aicpu::Tensor& output, int64_t rows, uint64_t tiles,
                     uint64_t& row_bytes)
{
    if (rows == 0) {
        return false;
    }
    const auto row_count = static_cast<uint64_t>(rows);
    const uint64_t input_bytes = input.GetDataSize();
    if (input_bytes % row_count != 0) {
        return false;
    }
    row_bytes = input_bytes / row_count;
    uint64_t expected_bytes = 0;
    return row_bytes > 0 && row_bytes <= SECUREC_MEM_MAX_LEN &&
           !__builtin_mul_overflow(input_bytes, tiles, &expected_bytes) && output.GetDataSize() == expected_bytes;
}

int64_t GetOuterRows(const std::vector<int64_t>& shape, int64_t axis)
{
    int64_t rows = 1;
    for (int64_t i = 0; i < axis; ++i) {
        if (shape[i] <= 0 || __builtin_mul_overflow(rows, shape[i], &rows)) {
            return 0;
        }
    }
    return rows;
}

uint32_t TileRows(const aicpu::Tensor& input, aicpu::Tensor& output, int64_t rows, uint64_t tiles, uint64_t row_bytes)
{
    const auto* src = static_cast<const uint8_t*>(input.GetData());
    auto* dst = static_cast<uint8_t*>(output.GetData());
    uint64_t remaining = output.GetDataSize();
    for (int64_t row = 0; row < rows; ++row) {
        for (uint64_t tile = 0; tile < tiles; ++tile) {
            const uint64_t capacity = std::min(remaining, static_cast<uint64_t>(SECUREC_MEM_MAX_LEN));
            KERNEL_CHECK_FALSE(memcpy_s(dst, capacity, src, row_bytes) == EOK, aicpu::KERNEL_STATUS_INNER_ERROR,
                               "TileWithAxis row copy failed for %lu bytes.", row_bytes);
            dst += row_bytes;
            remaining -= row_bytes;
        }
        src += row_bytes;
    }
    return aicpu::KERNEL_STATUS_OK;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
void TileVectorRows(const aicpu::Tensor& input, aicpu::Tensor& output, int64_t rows, uint64_t tiles)
{
    constexpr auto row_bytes = sizeof(uint8x16_t);
    const auto* src = static_cast<const uint8_t*>(input.GetData());
    auto* dst = static_cast<uint8_t*>(output.GetData());
    for (int64_t row = 0; row < rows; ++row) {
        const uint8x16_t values = vld1q_u8(src);
        for (uint64_t tile = 0; tile < tiles; ++tile) {
            vst1q_u8(dst, values);
            dst += row_bytes;
        }
        src += row_bytes;
    }
}
#endif

uint32_t CopyWholeTensor(const aicpu::Tensor& input, aicpu::Tensor& output)
{
    const uint64_t bytes = output.GetDataSize();
    KERNEL_CHECK_FALSE(bytes == input.GetDataSize() && bytes <= SECUREC_MEM_MAX_LEN, aicpu::KERNEL_STATUS_PARAM_INVALID,
                       "Invalid input or output size for one tile.");
    if (bytes == 0) {
        return aicpu::KERNEL_STATUS_OK;
    }
    KERNEL_CHECK_FALSE(memcpy_s(output.GetData(), bytes, input.GetData(), bytes) == EOK,
                       aicpu::KERNEL_STATUS_INNER_ERROR, "TileWithAxis memcpy failed for %lu bytes.", bytes);
    return aicpu::KERNEL_STATUS_OK;
}
} // namespace
namespace aicpu {
struct TileWithAxisCpuKernel::TileParams {
    const Tensor& input;
    Tensor& output;
    std::vector<int64_t> input_shape;
    std::vector<int64_t> output_shape;
    int64_t axis = 1;
    int64_t tiles = 0;
};

template <typename T, int32_t OPTION>
uint32_t TileWithAxisCpuKernel::TileComputeByAxis(const TileParams& params) const
{
    if (params.tiles == 1) {
        return CopyWholeTensor(params.input, params.output);
    }

    const int64_t input_elements = params.input.GetTensorShape()->NumElements();
    const int64_t output_elements = params.output.GetTensorShape()->NumElements();
    if (input_elements == 0 || output_elements == 0) {
        KERNEL_CHECK_FALSE(input_elements == output_elements, KERNEL_STATUS_PARAM_INVALID,
                           "Empty input must have an empty output.");
        return KERNEL_STATUS_OK;
    }
    const int64_t rows = GetOuterRows(params.input_shape, params.axis);
    if (rows == 0) {
        KERNEL_LOG_ERROR("TileWithAxis input dimensions before the tiled axis are invalid.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    uint64_t row_bytes = 0;
    const auto tiles = static_cast<uint64_t>(params.tiles);
    if (GetTileRowBytes(params.input, params.output, rows, tiles, row_bytes)) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (row_bytes == sizeof(uint8x16_t)) {
            TileVectorRows(params.input, params.output, rows, tiles);
            return KERNEL_STATUS_OK;
        }
#endif
        if (rows == 1 || row_bytes >= kMinCopyBytes) {
            return TileRows(params.input, params.output, rows, tiles, row_bytes);
        }
    }

    // Each row contains the tiled axis and all following dimensions.
    const Eigen::DSizes<Eigen::DenseIndex, kBroadcastRank> in_reshape(input_elements / rows, rows);
    const Eigen::DSizes<Eigen::DenseIndex, kBroadcastRank> out_reshape(output_elements / rows, rows);
    const Eigen::array<Eigen::DenseIndex, kBroadcastRank> bcast{params.tiles, 1};
    Eigen::TensorMap<Eigen::Tensor<T, 1>, OPTION> input0(static_cast<T*>(params.input.GetData()), input_elements);
    Eigen::TensorMap<Eigen::Tensor<T, 1>, OPTION> output0(static_cast<T*>(params.output.GetData()), output_elements);
    output0.reshape(out_reshape) = input0.reshape(in_reshape).broadcast(bcast);

    return KERNEL_STATUS_OK;
}

template <typename T, int32_t OPTION>
uint32_t TileWithAxisCpuKernel::TileComputeInDims(const CpuKernelContext& ctx, const TileParams& params) const
{
    const auto dims = params.output_shape.size();
    if (dims == 0) {
        const T* input0 = static_cast<const T*>(params.input.GetData());
        T* output0 = static_cast<T*>(params.output.GetData());
        KERNEL_CHECK_NULLPTR(input0, KERNEL_STATUS_PARAM_INVALID, "input data is null.");
        KERNEL_CHECK_NULLPTR(output0, KERNEL_STATUS_PARAM_INVALID, "output data is null.");
        *output0 = *input0;
        return KERNEL_STATUS_OK;
    }
    KERNEL_CHECK_FALSE(dims <= kMaxRank, KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Unsupported output rank [%zu]. Expected a rank from 1 through 8.", ctx.GetOpType().c_str(),
                       dims);
    return TileComputeByAxis<T, OPTION>(params);
}

template <typename T>
uint32_t TileWithAxisCpuKernel::TileCompute(const CpuKernelContext& ctx, const TileParams& params) const
{
    if (AddrAlignedCheck(params.input.GetData())) {
        return TileComputeInDims<T, Eigen::Aligned>(ctx, params);
    }
    return TileComputeInDims<T, Eigen::Unaligned>(ctx, params);
}

uint32_t TileWithAxisCpuKernel::TileParaCheck(const CpuKernelContext& ctx, TileParams& params) const
{
    params.input_shape = params.input.GetTensorShape()->GetDimSizes();
    params.output_shape = params.output.GetTensorShape()->GetDimSizes();
    const auto& shape_input = params.input_shape;
    const auto& shape_output = params.output_shape;
    auto& axis = params.axis;

    // Check axis is within input dimensions range (optional parameter)
    AttrValue* axis_attr = ctx.GetAttr("axis");
    if (axis_attr != nullptr) {
        axis = axis_attr->GetInt();
        const auto dims = static_cast<int64_t>(shape_input.size());
        axis = (axis < 0) ? (axis + dims) : axis;
        if (axis < 0 || axis >= dims) {
            KERNEL_LOG_ERROR("TileWithAxis axis[%ld] is invalid.", axis);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    // tiles must be greater than 0 (required parameter)
    AttrValue* tiles_attr = ctx.GetAttr("tiles");
    if (tiles_attr == nullptr) {
        KERNEL_LOG_ERROR("TileWithAxis tiles is null.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    int64_t tiles = tiles_attr->GetInt();
    if (tiles <= 0) {
        KERNEL_LOG_ERROR("TileWithAxis tiles[%ld] is invalid.", tiles);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    // Check output shape on axis equals input shape on axis * tiles.
    if (axis < 0 || axis >= static_cast<int64_t>(shape_input.size()) ||
        axis >= static_cast<int64_t>(shape_output.size())) {
        KERNEL_LOG_ERROR("TileWithAxis axis[%ld] is out of range (input_dims=%zu, output_dims=%zu).", axis,
                         shape_input.size(), shape_output.size());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    KERNEL_CHECK_FALSE(shape_input.size() == shape_output.size(), KERNEL_STATUS_PARAM_INVALID,
                       "Input and output ranks must match.");
    for (size_t i = 0; i < shape_input.size(); ++i) {
        if (i != static_cast<size_t>(axis)) {
            KERNEL_CHECK_FALSE(shape_input[i] == shape_output[i], KERNEL_STATUS_PARAM_INVALID,
                               "Input and output dimensions must match except at axis.");
        }
    }
    int64_t tiled_dimension = 0;
    if (__builtin_mul_overflow(shape_input[axis], tiles, &tiled_dimension) || shape_output[axis] != tiled_dimension) {
        KERNEL_LOG_ERROR("Output dimension %ld must equal input dimension %ld times tiles %ld at axis %ld.",
                         shape_output[axis], shape_input[axis], tiles, axis);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    params.tiles = tiles;
    return KERNEL_STATUS_OK;
}

uint32_t TileWithAxisCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, 1, 1), "TileWithAxis NormalCheck fail.");
    TileParams params{*ctx.Input(kFirstInputIndex), *ctx.Output(kFirstOutputIndex), {}, {}};
    KERNEL_CHECK_ERROR(TileParaCheck(ctx, params));

    const auto data_type = params.input.GetDataType();
    switch (data_type) {
        case DT_FLOAT16:
            return TileCompute<Eigen::half>(ctx, params);
        case DT_FLOAT:
            return TileCompute<float>(ctx, params);
        case DT_INT64:
            return TileCompute<int64_t>(ctx, params);
        case DT_INT32:
            return TileCompute<int32_t>(ctx, params);
        case DT_INT16:
            return TileCompute<int16_t>(ctx, params);
        case DT_INT8:
            return TileCompute<int8_t>(ctx, params);
        case DT_UINT64:
            return TileCompute<uint64_t>(ctx, params);
        case DT_UINT32:
            return TileCompute<uint32_t>(ctx, params);
        case DT_UINT16:
            return TileCompute<uint16_t>(ctx, params);
        case DT_UINT8:
            return TileCompute<uint8_t>(ctx, params);
        default:
            KERNEL_LOG_ERROR("TileWithAxis dtype is invalid.");
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(kTileWithAxis, TileWithAxisCpuKernel);
} // namespace aicpu
