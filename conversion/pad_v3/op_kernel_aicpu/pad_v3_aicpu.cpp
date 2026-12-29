/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pad_v3_aicpu.h"
#include "aicpu/math_aicpu_register.h"
#include "aicpu/pad_v3_utils.h"
#include <complex>

#include <algorithm>
#include <vector>

#include "securec.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
using aicpu::PadV3Utils::NON_SPATIAL_PADS;
using aicpu::PadV3Utils::PADS_PER_AXIS;
constexpr const char* PAD_V3 = "PadV3";
constexpr int64_t CONSTANT_VALUES_INDEX = 2;
constexpr int64_t PAD_LEFT = 0;
constexpr int64_t PAD_TOP = 2;
constexpr int64_t PAD_FRONT = 4;
constexpr int64_t SECOND_SPATIAL_AXIS = 3;
constexpr int64_t THIRD_SPATIAL_AXIS = 4;
constexpr int64_t PENULTIMATE_AXIS_FROM_END = 2;
constexpr int64_t AXES_PER_SWAP = 2;
constexpr int64_t MIN_CORE_NUM = 1;
constexpr int64_t PARALLEL_THRESHOLD = 1024 * 16;
constexpr int64_t MIN_SPATIAL_RANK = 3;
constexpr int64_t MAX_SPATIAL_RANK = 5;
constexpr int64_t PADDING_1D = 2;
constexpr int64_t PADDING_2D = 4;
constexpr int64_t PADDING_3D = 6;

const std::vector<std::string> SUPPORTED_MODES = {aicpu::PadV3Utils::CONSTANT_MODE, aicpu::PadV3Utils::REFLECT_MODE,
                                                  aicpu::PadV3Utils::EDGE_MODE};
using Float16 = Eigen::half;
using BFloat16 = Eigen::bfloat16;

#define PAD_V3_COMPUTE_CASE(DTYPE, TYPE, CTX)                 \
    case (DTYPE): {                                           \
        uint32_t padV3ComputeStatus = DoCompute<TYPE>(CTX);   \
        if (padV3ComputeStatus != KERNEL_STATUS_OK) {         \
            KERNEL_LOG_ERROR("PadV3 kernel compute failed."); \
            return padV3ComputeStatus;                        \
        }                                                     \
        break;                                                \
    }
} // namespace

namespace aicpu {
uint32_t PadV3CpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto* x = ctx.Input(0);
    const auto* paddings = ctx.Input(1);
    const auto* y = ctx.Output(0);
    KERNEL_CHECK_FALSE(x && x->GetTensorShape() && x->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get input x failed");
    KERNEL_CHECK_FALSE(paddings && paddings->GetTensorShape() && paddings->GetData(), KERNEL_STATUS_PARAM_INVALID,
                       "Get input paddings failed");
    KERNEL_CHECK_FALSE(y && y->GetTensorShape() && y->GetData(), KERNEL_STATUS_PARAM_INVALID, "Get output y failed");
    KERNEL_HANDLE_ERROR(CheckAndInitParams(ctx), "PadV3 check and init params failed.");
    auto paddingsType = paddings->GetDataType();
    if (paddingsType == DT_INT32) {
        KERNEL_CHECK_FALSE((GetPaddingsAndSetOutputShape<int32_t>(ctx) == KERNEL_STATUS_OK),
                           KERNEL_STATUS_PARAM_INVALID, "Get paddings and set output shape failed.");
    } else if (paddingsType == DT_INT64) {
        KERNEL_CHECK_FALSE((GetPaddingsAndSetOutputShape<int64_t>(ctx) == KERNEL_STATUS_OK),
                           KERNEL_STATUS_PARAM_INVALID, "Get paddings and set output shape failed.");
    } else {
        KERNEL_LOG_ERROR("PadV3 paddings data type [%s] not support.", DTypeStr(paddingsType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto dataType = ctx.Input(0)->GetDataType();
    switch (dataType) {
        PAD_V3_COMPUTE_CASE(DT_BOOL, bool, ctx)
        PAD_V3_COMPUTE_CASE(DT_INT8, int8_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_INT16, int16_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_INT32, int32_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_INT64, int64_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
        PAD_V3_COMPUTE_CASE(DT_BFLOAT16, BFloat16, ctx)
        PAD_V3_COMPUTE_CASE(DT_FLOAT16, Float16, ctx)
        PAD_V3_COMPUTE_CASE(DT_FLOAT, float, ctx)
        PAD_V3_COMPUTE_CASE(DT_DOUBLE, double, ctx)
        PAD_V3_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, ctx)
        PAD_V3_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, ctx)
        default:
            KERNEL_LOG_ERROR("PadV3 kernel data type [%s] not support.", DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

int64_t PadV3CpuKernel::EdgeIndexCalculate(int64_t padValue, int64_t position, int64_t inputExtent, int64_t outputStart,
                                           int64_t inputStart)
{
    __int128 mappedIndex;
    if (position < padValue) {
        mappedIndex = padValue;
    } else if (position >= padValue && position < static_cast<__int128>(inputExtent) + padValue) {
        mappedIndex = position;
    } else {
        mappedIndex = static_cast<__int128>(inputExtent) + padValue - 1;
    }
    mappedIndex = mappedIndex - outputStart + inputStart;
    return static_cast<int64_t>(mappedIndex);
}

template <typename T>
uint32_t PadV3CpuKernel::EdgeCompute1D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t inputWidth = inputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t outputWidth = outputShape_.end()[-1];
    int64_t padLeft = paddings_[PAD_LEFT];
    int64_t inputStartWidth = std::max(int64_t(0), -padLeft);
    int64_t outputStartWidth = std::max(int64_t(0), padLeft);
    int64_t mappedWidth;
    for (int64_t j = 0; j < outputWidth; ++j) {
        mappedWidth = EdgeIndexCalculate(padLeft, j, inputWidth, outputStartWidth, inputStartWidth);
        T* dstPtr = output + sliceIndex * outputWidth + j;
        const T* srcPtr = input + sliceIndex * inputWidth + mappedWidth;
        *dstPtr = *srcPtr;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::EdgeCompute2D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t padLeft = paddings_[PAD_LEFT];
    int64_t padTop = paddings_[PAD_TOP];
    int64_t inputHeight = inputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t inputWidth = inputShape_[SECOND_SPATIAL_AXIS];
    const int64_t outputHeight = outputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    const int64_t outputWidth = outputShape_[SECOND_SPATIAL_AXIS];
    int64_t inputStartWidth = std::max(int64_t(0), -padLeft);
    int64_t inputStartHeight = std::max(int64_t(0), -padTop);
    int64_t outputStartWidth = std::max(int64_t(0), padLeft);
    int64_t outputStartHeight = std::max(int64_t(0), padTop);
    int64_t mappedWidth;
    int64_t mappedHeight;
    for (int64_t i = 0; i < outputHeight; ++i) {
        for (int64_t j = 0; j < outputWidth; ++j) {
            mappedWidth = EdgeIndexCalculate(padLeft, j, inputWidth, outputStartWidth, inputStartWidth);
            mappedHeight = EdgeIndexCalculate(padTop, i, inputHeight, outputStartHeight, inputStartHeight);
            T* dstPtr = output + sliceIndex * outputWidth * outputHeight + i * outputWidth + j;
            const T* srcPtr = input + sliceIndex * inputWidth * inputHeight + mappedHeight * inputWidth + mappedWidth;
            *dstPtr = *srcPtr;
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::EdgeCompute3D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t padLeft = paddings_[PAD_LEFT];
    int64_t padTop = paddings_[PAD_TOP];
    int64_t padFront = paddings_[PAD_FRONT];
    int64_t inputDepth = inputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t inputHeight = inputShape_[SECOND_SPATIAL_AXIS];
    int64_t inputWidth = inputShape_[THIRD_SPATIAL_AXIS];
    int64_t outputDepth = outputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t outputHeight = outputShape_[SECOND_SPATIAL_AXIS];
    int64_t outputWidth = outputShape_[THIRD_SPATIAL_AXIS];
    int64_t inputStartWidth = std::max(int64_t(0), -padLeft);
    int64_t inputStartHeight = std::max(int64_t(0), -padTop);
    int64_t inputStartDepth = std::max(int64_t(0), -padFront);
    int64_t outputStartWidth = std::max(int64_t(0), padLeft);
    int64_t outputStartHeight = std::max(int64_t(0), padTop);
    int64_t outputStartDepth = std::max(int64_t(0), padFront);
    int64_t mappedWidth;
    int64_t mappedHeight;
    int64_t mappedDepth;
    for (int64_t k = 0; k < outputDepth; ++k) {
        for (int64_t j = 0; j < outputHeight; ++j) {
            for (int64_t i = 0; i < outputWidth; ++i) {
                mappedWidth = EdgeIndexCalculate(padLeft, i, inputWidth, outputStartWidth, inputStartWidth);
                mappedHeight = EdgeIndexCalculate(padTop, j, inputHeight, outputStartHeight, inputStartHeight);
                mappedDepth = EdgeIndexCalculate(padFront, k, inputDepth, outputStartDepth, inputStartDepth);
                T* dstPtr = output + sliceIndex * outputWidth * outputHeight * outputDepth +
                            k * outputWidth * outputHeight + j * outputWidth + i;
                const T* srcPtr = input + sliceIndex * inputWidth * inputHeight * inputDepth +
                                  mappedDepth * inputWidth * inputHeight + mappedHeight * inputWidth + mappedWidth;
                *dstPtr = *srcPtr;
            }
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::EdgeModeCompute(const CpuKernelContext& ctx, int64_t sliceIndex)
{
    auto input = reinterpret_cast<const T*>(ctx.Input(0)->GetData());
    auto output = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    if (paddingCount_ == PADDING_1D) {
        EdgeCompute1D<T>(input, output, sliceIndex);
    } else if (paddingCount_ == PADDING_2D) {
        EdgeCompute2D<T>(input, output, sliceIndex);
    } else if (paddingCount_ == PADDING_3D) {
        EdgeCompute3D<T>(input, output, sliceIndex);
    }
    return KERNEL_STATUS_OK;
}

int64_t PadV3CpuKernel::ReflectIndexCalculate(int64_t padValue, int64_t position, int64_t inputExtent,
                                              int64_t outputStart, int64_t inputStart)
{
    __int128 mappedIndex;
    if (position < padValue) {
        mappedIndex = static_cast<__int128>(padValue) + padValue - position;
    } else if (position >= padValue && position < static_cast<__int128>(inputExtent) + padValue) {
        mappedIndex = position;
    } else {
        mappedIndex = (static_cast<__int128>(inputExtent) + padValue - 1) +
                      (static_cast<__int128>(inputExtent) + padValue - 1) - position;
    }
    mappedIndex = mappedIndex - outputStart + inputStart;
    return static_cast<int64_t>(mappedIndex);
}

template <typename T>
uint32_t PadV3CpuKernel::ReflectCompute1D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t inputWidth = inputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t outputWidth = outputShape_.end()[-1];
    int64_t padLeft = paddings_[PAD_LEFT];
    int64_t inputStartWidth = std::max(int64_t(0), -padLeft);
    int64_t outputStartWidth = std::max(int64_t(0), padLeft);
    int64_t mappedWidth;
    for (int64_t j = 0; j < outputWidth; ++j) {
        mappedWidth = ReflectIndexCalculate(padLeft, j, inputWidth, outputStartWidth, inputStartWidth);
        T* dstPtr = output + sliceIndex * outputWidth + j;
        const T* srcPtr = input + sliceIndex * inputWidth + mappedWidth;
        *dstPtr = *srcPtr;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::ReflectCompute2D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t padLeft = paddings_[PAD_LEFT];
    int64_t padTop = paddings_[PAD_TOP];
    int64_t inputHeight = inputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t inputWidth = inputShape_[SECOND_SPATIAL_AXIS];
    const int64_t outputHeight = outputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    const int64_t outputWidth = outputShape_[SECOND_SPATIAL_AXIS];
    int64_t inputStartWidth = std::max(int64_t(0), -padLeft);
    int64_t inputStartHeight = std::max(int64_t(0), -padTop);
    int64_t outputStartWidth = std::max(int64_t(0), padLeft);
    int64_t outputStartHeight = std::max(int64_t(0), padTop);
    int64_t mappedWidth;
    int64_t mappedHeight;
    for (int64_t i = 0; i < outputHeight; ++i) {
        for (int64_t j = 0; j < outputWidth; ++j) {
            mappedWidth = ReflectIndexCalculate(padLeft, j, inputWidth, outputStartWidth, inputStartWidth);
            mappedHeight = ReflectIndexCalculate(padTop, i, inputHeight, outputStartHeight, inputStartHeight);
            T* dstPtr = output + sliceIndex * outputWidth * outputHeight + i * outputWidth + j;
            const T* srcPtr = input + sliceIndex * inputWidth * inputHeight + mappedHeight * inputWidth + mappedWidth;
            *dstPtr = *srcPtr;
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::ReflectCompute3D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t padLeft = paddings_[PAD_LEFT];
    int64_t padTop = paddings_[PAD_TOP];
    int64_t padFront = paddings_[PAD_FRONT];
    int64_t inputDepth = inputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t inputHeight = inputShape_[SECOND_SPATIAL_AXIS];
    int64_t inputWidth = inputShape_[THIRD_SPATIAL_AXIS];
    int64_t outputDepth = outputShape_[PadV3Utils::FIRST_SPATIAL_AXIS];
    int64_t outputHeight = outputShape_[SECOND_SPATIAL_AXIS];
    int64_t outputWidth = outputShape_[THIRD_SPATIAL_AXIS];
    int64_t inputStartWidth = std::max(int64_t(0), -padLeft);
    int64_t inputStartHeight = std::max(int64_t(0), -padTop);
    int64_t inputStartDepth = std::max(int64_t(0), -padFront);
    int64_t outputStartWidth = std::max(int64_t(0), padLeft);
    int64_t outputStartHeight = std::max(int64_t(0), padTop);
    int64_t outputStartDepth = std::max(int64_t(0), padFront);
    int64_t mappedWidth;
    int64_t mappedHeight;
    int64_t mappedDepth;
    for (int64_t k = 0; k < outputDepth; ++k) {
        for (int64_t j = 0; j < outputHeight; ++j) {
            for (int64_t i = 0; i < outputWidth; ++i) {
                mappedWidth = ReflectIndexCalculate(padLeft, i, inputWidth, outputStartWidth, inputStartWidth);
                mappedHeight = ReflectIndexCalculate(padTop, j, inputHeight, outputStartHeight, inputStartHeight);
                mappedDepth = ReflectIndexCalculate(padFront, k, inputDepth, outputStartDepth, inputStartDepth);
                T* dstPtr = output + sliceIndex * outputWidth * outputHeight * outputDepth +
                            k * outputWidth * outputHeight + j * outputWidth + i;
                const T* srcPtr = input + sliceIndex * inputWidth * inputHeight * inputDepth +
                                  mappedDepth * inputWidth * inputHeight + mappedHeight * inputWidth + mappedWidth;
                *dstPtr = *srcPtr;
            }
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::ReflectModeCompute(const CpuKernelContext& ctx, int64_t sliceIndex)
{
    auto input = reinterpret_cast<const T*>(ctx.Input(0)->GetData());
    auto output = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    if (paddingCount_ == PADDING_1D) {
        ReflectCompute1D<T>(input, output, sliceIndex);
    } else if (paddingCount_ == PADDING_2D) {
        ReflectCompute2D<T>(input, output, sliceIndex);
    } else if (paddingCount_ == PADDING_3D) {
        ReflectCompute3D<T>(input, output, sliceIndex);
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::ConstantModeCompute(const CpuKernelContext& ctx, T constantValues)
{
    KERNEL_LOG_DEBUG("ConstantModeCompute");
    auto inputPtr = reinterpret_cast<const T*>(ctx.Input(0)->GetData());
    auto outputPtr = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    int64_t outputCount = ctx.Output(0)->NumElements();
    int64_t inputCount = 1;
    std::vector<int64_t> inputStrides(inputRank_, 0);
    std::vector<int64_t> outputStrides(inputRank_, 0);
    inputStrides[inputRank_ - 1] = 1;
    outputStrides[inputRank_ - 1] = 1;
    for (int64_t i = inputRank_ - 1; i >= 1; --i) {
        inputStrides[i - 1] = inputStrides[i] * inputShape_[i];
        outputStrides[i - 1] = outputStrides[i] * outputShape_[i];
    }

    std::vector<int64_t> offsets(inputRank_, 0);
    std::vector<int64_t> extents(inputRank_, 0);
    for (int64_t i = inputRank_ - 1; i >= 0; --i) {
        extents[i] = inputShape_[i];
        if (paddings_[i * PADS_PER_AXIS] < 0) {
            extents[i] += paddings_[i * PADS_PER_AXIS];
            offsets[i] = -paddings_[i * PADS_PER_AXIS];
            paddings_[i * PADS_PER_AXIS] = 0;
        }
        if (paddings_[i * PADS_PER_AXIS + 1] < 0) {
            extents[i] += paddings_[i * PADS_PER_AXIS + 1];
            paddings_[i * PADS_PER_AXIS + 1] = 0;
        }
        inputShape_[i] = extents[i];
        inputCount *= inputShape_[i];
    }

    // Fill the output with the constant value.
    for (int64_t i = 0; i < outputCount; ++i) {
        *(outputPtr + i) = constantValues;
    }

    // Copy the valid range directly for a one-dimensional input.
    if (inputRank_ == 1) {
        for (int64_t i = 0; i < inputCount; ++i) {
            *(outputPtr + paddings_[0] + i) = *(inputPtr + offsets[0] + i);
        }
        return KERNEL_STATUS_OK;
    }

    // Compute the output offset increments for each dimension.
    std::vector<int64_t> inputOffsetStep(inputRank_, 0);
    std::vector<int64_t> outputOffsetStep(inputRank_, 0);
    inputOffsetStep[inputRank_ - 1] = outputStrides[inputRank_ - 1] * paddings_[PADS_PER_AXIS * (inputRank_ - 1)];
    outputOffsetStep[inputRank_ - 1] = outputStrides[inputRank_ - 1] * paddings_[PADS_PER_AXIS * (inputRank_ - 1) + 1];
    for (int64_t i = inputRank_ - 1; i >= 1; --i) {
        inputOffsetStep[i - 1] = inputOffsetStep[i] + outputStrides[i - 1] * paddings_[PADS_PER_AXIS * (i - 1)];
        outputOffsetStep[i - 1] = outputOffsetStep[i] + outputStrides[i - 1] * paddings_[PADS_PER_AXIS * (i - 1) + 1];
    }

    int64_t outputOffset = inputOffsetStep[0];
    std::vector<int64_t> position(inputRank_ - 1, 0);
    int64_t innerSize = inputShape_[inputRank_ - 1];
    if (inputCount == 0) {
        return KERNEL_STATUS_OK;
    }
    int64_t blockCount = inputCount / innerSize; // Each block spans the innermost dimension.

    for (int64_t block = 0; block < blockCount; ++block) {
        // Locate the start of this block in the input.
        int64_t srcBase = 0;
        for (int64_t d = 0; d < inputRank_ - 1; ++d) {
            srcBase += (offsets[d] + position[d]) * inputStrides[d];
        }

        // Copy the innermost row.
        for (int64_t i = 0; i < innerSize; ++i) {
            int64_t srcIndex = srcBase + (offsets[inputRank_ - 1] + i) * inputStrides[inputRank_ - 1];
            *(outputPtr + outputOffset + i) = *(inputPtr + srcIndex);
        }

        // Advance the coordinates of the outer dimensions.
        position[inputRank_ - PENULTIMATE_AXIS_FROM_END] += 1;
        int64_t carryDim = inputRank_ - 1;
        for (int64_t i = inputRank_ - PENULTIMATE_AXIS_FROM_END; i >= 0; --i) {
            if (i > 0 && position[i] >= inputShape_[i]) {
                position[i] -= inputShape_[i];
                position[i - 1] += 1;
                carryDim = i;
            } else {
                break;
            }
        }
        // Advance the output offset.
        outputOffset += inputOffsetStep[carryDim] + outputOffsetStep[carryDim] + innerSize;
    }

    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::DoCompute(const CpuKernelContext& ctx)
{
    if (mode_ == PadV3Utils::CONSTANT_MODE) {
        T constantValues = static_cast<T>(0);
        if (ctx.Input(CONSTANT_VALUES_INDEX) != nullptr) {
            const auto* value = ctx.Input(CONSTANT_VALUES_INDEX);
            KERNEL_CHECK_FALSE(value->GetData() && value->GetDataSize() >= sizeof(T), KERNEL_STATUS_PARAM_INVALID,
                               "Missing constant value");
            const auto ret = memcpy_s(&constantValues, sizeof(constantValues), value->GetData(), sizeof(T));
            KERNEL_CHECK_FALSE(ret == EOK, KERNEL_STATUS_INNER_ERROR, "Copy constant value failed, ret=%d", ret);
        } else {
            KERNEL_LOG_DEBUG("Get attr [constant_values] failed, use default value [0]");
        }
        for (int64_t i = 0; i < inputRank_ / AXES_PER_SWAP; ++i) {
            int64_t padBefore = paddings_[i * PADS_PER_AXIS];
            int64_t padAfter = paddings_[i * PADS_PER_AXIS + 1];
            paddings_[i * PADS_PER_AXIS] = paddings_[PADS_PER_AXIS * (inputRank_ - i - 1)];
            paddings_[i * PADS_PER_AXIS + 1] = paddings_[PADS_PER_AXIS * (inputRank_ - i - 1) + 1];
            paddings_[PADS_PER_AXIS * (inputRank_ - i - 1)] = padBefore;
            paddings_[PADS_PER_AXIS * (inputRank_ - i - 1) + 1] = padAfter;
        }
        return ConstantModeCompute<T>(ctx, constantValues);
    } else if (mode_ == PadV3Utils::REFLECT_MODE) {
        auto computeReflectShard = [&](int64_t start, int64_t end) {
            for (int64_t sliceIndex = start; sliceIndex < end; sliceIndex++) {
                ReflectModeCompute<T>(ctx, sliceIndex);
            }
        };
        const int64_t sliceCount = parallelSliceNum_;
        const bool enableParallel = sliceCount > PARALLEL_THRESHOLD;
        if (enableParallel) {
            const int64_t maxCoreNum = std::max(static_cast<int64_t>(MIN_CORE_NUM),
                                                static_cast<int64_t>(aicpu::CpuKernelUtils::GetCPUNum(ctx)));
            const int64_t perUnitSize = sliceCount / std::min(sliceCount, maxCoreNum);
            KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, sliceCount, perUnitSize, computeReflectShard),
                                "PadV3 Compute failed.");
        } else {
            computeReflectShard(0, sliceCount);
        }
    } else if (mode_ == PadV3Utils::EDGE_MODE) {
        auto computeEdgeShard = [&](int64_t start, int64_t end) {
            for (int64_t sliceIndex = start; sliceIndex < end; sliceIndex++) {
                EdgeModeCompute<T>(ctx, sliceIndex);
            }
        };
        const int64_t sliceCount = parallelSliceNum_;
        const bool enableParallel = sliceCount > PARALLEL_THRESHOLD;
        if (enableParallel) {
            const int64_t maxCoreNum = std::max(static_cast<int64_t>(MIN_CORE_NUM),
                                                static_cast<int64_t>(aicpu::CpuKernelUtils::GetCPUNum(ctx)));
            const int64_t perUnitSize = sliceCount / std::min(sliceCount, maxCoreNum);
            KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, sliceCount, perUnitSize, computeEdgeShard),
                                "PadV3 Compute failed.");
        } else {
            computeEdgeShard(0, sliceCount);
        }
    }
    return KERNEL_STATUS_OK;
}

uint32_t PadV3CpuKernel::CheckAndInitParams(const CpuKernelContext& ctx)
{
    if (ctx.GetAttr(PadV3Utils::MODE_ATTR) == nullptr) {
        mode_ = PadV3Utils::CONSTANT_MODE;
        KERNEL_LOG_DEBUG("Get attr [mode] failed, use default value [constant]");
    } else {
        mode_ = ctx.GetAttr(PadV3Utils::MODE_ATTR)->GetString();
        const bool isModeAvailable = std::find(SUPPORTED_MODES.begin(), SUPPORTED_MODES.end(), mode_) !=
                                     SUPPORTED_MODES.end();
        if (isModeAvailable == false) {
            KERNEL_LOG_ERROR("Attr [mode] must be included in [constant, reflect, edge], but got "
                             "[%s]",
                             mode_.c_str());
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    auto layout = ctx.GetAttr(PadV3Utils::PADDINGS_CONTIGUOUS_ATTR);
    if (!layout) {
        layout = ctx.GetAttr(PadV3Utils::ACLNN_PADDINGS_CONTIGUOUS_ATTR);
    }
    paddingsContiguous_ = layout == nullptr || layout->GetBool();
    if (ctx.Input(0)->GetDataType() != ctx.Output(0)->GetDataType()) {
        KERNEL_LOG_ERROR("Tensor y dtype[%s] must be same with x dtype[%s]",
                         DTypeStr(ctx.Output(0)->GetDataType()).c_str(), DTypeStr(ctx.Input(0)->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    inputRank_ = ctx.Input(0)->GetTensorShape()->GetDims();
    KERNEL_CHECK_FALSE(inputRank_ > 0 && (mode_ == PadV3Utils::CONSTANT_MODE ||
                                          (inputRank_ >= MIN_SPATIAL_RANK && inputRank_ <= MAX_SPATIAL_RANK)),
                       KERNEL_STATUS_PARAM_INVALID, "Invalid input rank");
    const std::vector<int64_t> paddingsShape = ctx.Input(1)->GetTensorShape()->GetDimSizes();
    paddingCount_ = ctx.Input(1)->NumElements();
    KERNEL_CHECK_FALSE(paddingsShape.size() == 1 && paddingCount_ == inputRank_ * PADS_PER_AXIS,
                       KERNEL_STATUS_PARAM_INVALID, "Paddings shape is not supported");
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3CpuKernel::GetPaddingsAndSetOutputShape(CpuKernelContext& ctx)
{
    auto paddingsPtr = reinterpret_cast<const T*>(ctx.Input(1)->GetData());
    paddings_ = std::vector<int64_t>(inputRank_ * PADS_PER_AXIS, 0);
    for (int64_t i = 0; i < paddingCount_; i += PADS_PER_AXIS) {
        paddings_[i] = static_cast<int64_t>(paddingsPtr[paddingCount_ - i - PADS_PER_AXIS]);
        paddings_[i + 1] = static_cast<int64_t>(paddingsPtr[paddingCount_ - i - 1]);
    }
    if (mode_ == PadV3Utils::EDGE_MODE || mode_ == PadV3Utils::REFLECT_MODE) {
        KERNEL_CHECK_FALSE(paddingCount_ >= NON_SPATIAL_PADS, KERNEL_STATUS_PARAM_INVALID,
                           "Missing batch or channel axis");
        paddingCount_ -= NON_SPATIAL_PADS;
    }
    inputShape_ = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    if (!paddingsContiguous_) {
        std::vector<int64_t> paddingBuffer = std::vector<int64_t>(inputRank_ * PADS_PER_AXIS, 0);
        for (int64_t i = 0; i < paddingCount_; ++i) {
            paddingBuffer[i] = static_cast<int64_t>(paddingsPtr[i]);
        }
        for (int64_t i = 0; i < paddingCount_; ++i) {
            if (i % PADS_PER_AXIS == 0) {
                paddings_[i] = paddingBuffer[i / PADS_PER_AXIS];
            } else {
                paddings_[i] = paddingBuffer[(i + paddingCount_) / PADS_PER_AXIS];
            }
        }
        for (int64_t i = 0; i < inputRank_ / AXES_PER_SWAP; ++i) {
            int64_t padBefore = paddings_[i * PADS_PER_AXIS];
            int64_t padAfter = paddings_[i * PADS_PER_AXIS + 1];
            paddings_[i * PADS_PER_AXIS] = paddings_[PADS_PER_AXIS * (inputRank_ - i - 1)];
            paddings_[i * PADS_PER_AXIS + 1] = paddings_[PADS_PER_AXIS * (inputRank_ - i - 1) + 1];
            paddings_[PADS_PER_AXIS * (inputRank_ - i - 1)] = padBefore;
            paddings_[PADS_PER_AXIS * (inputRank_ - i - 1) + 1] = padAfter;
        }
    }
    outputShape_ = inputShape_;
    parallelSliceNum_ = 1;
    for (int64_t i = 0; i < inputRank_ - paddingCount_ / PADS_PER_AXIS; ++i) {
        KERNEL_CHECK_FALSE(!__builtin_mul_overflow(parallelSliceNum_, inputShape_[i], &parallelSliceNum_),
                           KERNEL_STATUS_PARAM_INVALID, "Slice count overflow");
    }
    int64_t elements = parallelSliceNum_;
    for (int64_t i = 0; i < paddingCount_ / PADS_PER_AXIS; ++i) {
        auto& dim = outputShape_[inputRank_ - i - 1];
        const auto left = paddings_[i * PADS_PER_AXIS];
        const auto right = paddings_[i * PADS_PER_AXIS + 1];
        const auto extent = static_cast<__int128>(dim) + left + right;
        KERNEL_CHECK_FALSE((dim > 0 || (dim == 0 && mode_ == PadV3Utils::CONSTANT_MODE)) && left >= -dim &&
                               right >= -dim && extent > 0 && extent <= INT64_MAX,
                           KERNEL_STATUS_PARAM_INVALID, "Invalid padded dimension");
        if (mode_ == PadV3Utils::REFLECT_MODE) {
            KERNEL_CHECK_FALSE(dim > std::max(left, right), KERNEL_STATUS_PARAM_INVALID,
                               "Padding size should be less than the corresponding input dimension");
        }
        dim = static_cast<int64_t>(extent);
        KERNEL_CHECK_FALSE(!__builtin_mul_overflow(elements, dim, &elements), KERNEL_STATUS_PARAM_INVALID,
                           "Invalid output size");
    }
    const auto bytes = GetSizeByDataType(ctx.Output(0)->GetDataType());
    KERNEL_CHECK_FALSE(bytes > 0 && static_cast<uint64_t>(elements) <= ctx.Output(0)->GetDataSize() / bytes,
                       KERNEL_STATUS_PARAM_INVALID, "Output buffer is too small");
    if (outputShape_ != ctx.Output(0)->GetTensorShape()->GetDimSizes()) {
        ctx.Output(0)->GetTensorShape()->SetDimSizes(outputShape_);
        KERNEL_LOG_DEBUG("Set output tensor shape success, num elements:[%lu]",
                         static_cast<uint64_t>(ctx.Output(0)->NumElements()));
    } else {
        KERNEL_LOG_DEBUG("Output tensor is a const tensor, num elements:[%lu]",
                         static_cast<uint64_t>(ctx.Output(0)->NumElements()));
    }
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(PAD_V3, PadV3CpuKernel);
} // namespace aicpu
