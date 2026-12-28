/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "affine_grid_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <algorithm>
#include <limits>
#include "utils/eigen_tensor.h"
namespace aicpu {
namespace {
constexpr uint32_t INPUT_COUNT = 2;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr int64_t PARALLEL_START = 1024;
constexpr int64_t LIMITED_CORE_END = 3 * 1024;
constexpr int64_t SMALL_WORKLOAD_CORES = 4;
constexpr const char* AFFINE_GRID_OP_NAME = "AffineGrid";
constexpr uint32_t SIZE_INPUT = 1;
constexpr int64_t SIZE_LIMIT = 100000;
constexpr int64_t SPATIAL_START = 2; // Skip batch and channel in output_size.
constexpr int64_t SPATIAL_DIMS_2D = 2;
constexpr int64_t SPATIAL_DIMS_3D = 3;
constexpr size_t THETA_RANK = 3;
constexpr size_t FLAT_GRID_RANK = 3;
constexpr double COORDINATE_SPAN = 2.0;
constexpr double COORDINATE_OFFSET = 1.0;
float Coordinate(int64_t index, int64_t size, bool align)
{
    if (size == 1) {
        return 0.0F;
    }
    const double position = COORDINATE_SPAN * index / (size - 1) - COORDINATE_OFFSET;
    return static_cast<float>(align ? position : (position * (size - 1)) / size);
}
template <typename T>
uint32_t Grid(const CpuKernelContext& ctx, const int32_t* size, int64_t dims, bool align)
{
    const int64_t batches = size[0];
    const int64_t depth = dims == SPATIAL_DIMS_3D ? size[SPATIAL_START] : 1;
    const int64_t height = size[dims];
    const int64_t width = size[dims + 1];
    const auto* theta = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* output = static_cast<T*>(ctx.Output(0)->GetData());
    const auto grid = [theta, output, depth, height, width, dims, align](int64_t start, int64_t end) {
        for (int64_t n = start; n < end; ++n) {
            int64_t offset = n * depth * height * width * dims;
            for (int64_t z = 0; z < depth; ++z) {
                const float gz = Coordinate(z, depth, align);
                for (int64_t y = 0; y < height; ++y) {
                    const float gy = Coordinate(y, height, align);
                    for (int64_t x = 0; x < width; ++x) {
                        const float gx = Coordinate(x, width, align);
                        for (int64_t row = 0; row < dims; ++row) {
                            const auto* thetaRow = theta + (n * dims + row) * (dims + 1);
                            float value = gx * static_cast<float>(thetaRow[0]) + gy * static_cast<float>(thetaRow[1]);
                            if (dims == SPATIAL_DIMS_3D) {
                                value += gz * static_cast<float>(thetaRow[2]);
                            }
                            output[offset++] = static_cast<T>(value + static_cast<float>(thetaRow[dims]));
                        }
                    }
                }
            }
        }
    };
    if (batches < PARALLEL_START) {
        grid(0, batches);
        return KERNEL_STATUS_OK;
    }
    int64_t cores = std::max<int64_t>(1, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
    if (batches <= LIMITED_CORE_END) {
        cores = std::min(cores, SMALL_WORKLOAD_CORES);
    }
    const auto status = CpuKernelUtils::ParallelFor(ctx, batches, std::max<int64_t>(1, batches / cores), grid);
    KERNEL_CHECK_FALSE(status == KERNEL_STATUS_OK, status, "[%s] ParallelFor failed with status %u.",
                       ctx.GetOpType().c_str(), status);
    return KERNEL_STATUS_OK;
}
} // namespace

std::string affine_grid::ValidateInputs(const CpuKernelContext& ctx)
{
    const auto* sizes = ctx.Input(SIZE_INPUT);
    const auto rank = sizes->GetTensorShape()->GetDims();
    const int64_t count = sizes->NumElements();
    if (sizes->GetDataType() != DT_INT32 || rank != 1 ||
        (count != SPATIAL_START + SPATIAL_DIMS_2D && count != SPATIAL_START + SPATIAL_DIMS_3D)) {
        return "Expected output_size to be a rank-1 INT32 tensor with 4 or 5 elements, got dtype=" +
               std::to_string(sizes->GetDataType()) + ", rank=" + std::to_string(rank) +
               ", elements=" + std::to_string(count);
    }
    const auto* size = static_cast<const int32_t*>(sizes->GetData());
    if (size[0] <= 0 || size[0] > SIZE_LIMIT) {
        return "output_size[0]=" + std::to_string(size[0]) + " must be in [1, " + std::to_string(SIZE_LIMIT) + "]";
    }
    const auto dims = count - SPATIAL_START;
    const auto theta = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    if (theta.size() != THETA_RANK || theta[0] != size[0] || theta[1] != dims || theta[2] != dims + 1) {
        return "Expected theta shape [" + std::to_string(size[0]) + ", " + std::to_string(dims) + ", " +
               std::to_string(dims + 1) + "], got [" + VectorToString(theta) + "]";
    }
    if (ctx.Output(0)->GetDataType() != ctx.Input(0)->GetDataType()) {
        return "Grid type " + std::to_string(ctx.Output(0)->GetDataType()) + " must match theta type " +
               std::to_string(ctx.Input(0)->GetDataType());
    }
    const auto shape = ctx.Output(0)->GetTensorShape()->GetDimSizes();
    // aclnn flattens the spatial axes before Reshape. GE supplies the full grid shape.
    const bool flattened = shape.size() == FLAT_GRID_RANK;
    if (!flattened && shape.size() != static_cast<size_t>(count)) {
        return "Expected grid rank " + std::to_string(FLAT_GRID_RANK) + " or " + std::to_string(count) +
               ", got shape [" + VectorToString(shape) + "]";
    }
    if (shape.front() != size[0] || shape.back() != dims) {
        return "Expected grid batch=" + std::to_string(size[0]) + " and last dimension=" + std::to_string(dims) +
               ", got shape [" + VectorToString(shape) + "]";
    }
    int64_t points = 1;
    for (int64_t i = 0; i < dims; ++i) {
        const auto extent = size[i + SPATIAL_START];
        if (extent <= 0 || extent > SIZE_LIMIT) {
            return "output_size[" + std::to_string(i + SPATIAL_START) + "]=" + std::to_string(extent) +
                   " must be in [1, " + std::to_string(SIZE_LIMIT) + "]";
        }
        if (!flattened && shape[i + 1] != extent) {
            return "Expected grid dimension " + std::to_string(i + 1) + " to equal " + std::to_string(extent) +
                   " from output_size, got shape [" + VectorToString(shape) + "]";
        }
        points *= extent;
    }
    if (flattened && shape[1] != points) {
        return "Expected " + std::to_string(points) + " points per batch in the flattened grid, got " +
               std::to_string(shape[1]);
    }
    if (points > std::numeric_limits<int64_t>::max() / size[0] / dims) {
        return "Grid size exceeds INT64 for batch=" + std::to_string(size[0]) + ", points=" + std::to_string(points) +
               ", dimensions=" + std::to_string(dims);
    }
    return {};
}

uint32_t AffineGridCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto status = NormalCheck(ctx, INPUT_COUNT, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    const auto error = affine_grid::ValidateInputs(ctx);
    KERNEL_CHECK_FALSE(error.empty(), KERNEL_STATUS_PARAM_INVALID, "[%s] %s", ctx.GetOpType().c_str(), error.c_str());
    const auto* sizes = ctx.Input(SIZE_INPUT);
    const auto* size = static_cast<const int32_t*>(sizes->GetData());
    const int64_t dims = sizes->NumElements() - SPATIAL_START;
    const bool align = ctx.GetAttr("align_corners") && ctx.GetAttr("align_corners")->GetBool();
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT:
            return Grid<float>(ctx, size, dims, align);
        case DT_FLOAT16:
            return Grid<Eigen::half>(ctx, size, dims, align);
        case DT_BFLOAT16:
            return Grid<Eigen::bfloat16>(ctx, size, dims, align);
        default:
            KERNEL_LOG_ERROR("[%s] Unsupported input type %d.", ctx.GetOpType().c_str(),
                             static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(AFFINE_GRID_OP_NAME, AffineGridCpuKernel);
} // namespace aicpu
