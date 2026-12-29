/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "pad_v3_grad_aicpu.h"
#include "aicpu/math_aicpu_register.h"
#include "aicpu/pad_v3_utils.h"
#include <complex>
#include <type_traits>

#include <algorithm>
#include <vector>

#include "securec.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
using aicpu::PadV3Utils::NON_SPATIAL_PADS;
using aicpu::PadV3Utils::PADS_PER_AXIS;
template <typename T>
typename std::enable_if<std::is_integral<T>::value>::type Accumulate(T& dst, T src)
{
    // Match the device's fixed-width sum without signed overflow.
    (void)__builtin_add_overflow(dst, src, &dst);
}

template <typename T>
typename std::enable_if<!std::is_integral<T>::value>::type Accumulate(T& dst, T src)
{
    dst += src;
}

constexpr const char* PAD_V3_GRAD = "PadV3Grad";
constexpr uint32_t INPUT_NUM = 2;
constexpr uint32_t OUTPUT_NUM = 1;
constexpr int64_t PARALLEL_THRESHOLD = 1024 * 64;
constexpr int64_t PADDING_3D = 6;
constexpr int64_t PADDING_2D = 4;
constexpr int64_t PADDING_1D = 2;
constexpr int64_t PAD_LEFT = 0;
constexpr int64_t PAD_RIGHT = 1;
constexpr int64_t PAD_TOP = 2;
constexpr int64_t PAD_BOTTOM = 3;
constexpr int64_t PAD_FRONT = 4;
constexpr int64_t WIDTH_DIM = 1;
constexpr int64_t HEIGHT_DIM = 2;
constexpr int64_t DEPTH_DIM = 3;
constexpr int64_t MIN_SPATIAL_RANK = 3;
constexpr int64_t INPUT_RANK_4D = 4;
constexpr int64_t MAX_SPATIAL_RANK = 5;
constexpr int64_t MAX_BATCH_BYTES = 4294967295;

const std::vector<std::string> SUPPORTED_MODES = {aicpu::PadV3Utils::REFLECT_MODE, aicpu::PadV3Utils::EDGE_MODE};
using Float16 = Eigen::half;

#define PAD_V3_GRAD_READ_PADDINGS(DTYPE, TYPE, CTX)                                                                  \
    case (DTYPE): {                                                                                                  \
        uint32_t padV3GradReadStatus = ParsePaddings<TYPE>(CTX);                                                     \
        uint32_t padV3GradShapeStatus = padV3GradReadStatus == KERNEL_STATUS_OK ? InferAndValidateOutputShape(CTX) : \
                                                                                  padV3GradReadStatus;               \
        if (padV3GradShapeStatus != KERNEL_STATUS_OK) {                                                              \
            KERNEL_LOG_ERROR("PadV3Grad kernel compute failed.");                                                    \
            return padV3GradShapeStatus;                                                                             \
        }                                                                                                            \
        break;                                                                                                       \
    }

#define PAD_V3_GRAD_COMPUTE_CASE(DTYPE, TYPE, CTX)                     \
    case (DTYPE): {                                                    \
        uint32_t padV3GradComputeStatus = PadV3GradCompute<TYPE>(CTX); \
        if (padV3GradComputeStatus != KERNEL_STATUS_OK) {              \
            KERNEL_LOG_ERROR("PadV3Grad kernel compute failed.");      \
            return padV3GradComputeStatus;                             \
        }                                                              \
        break;                                                         \
    }
} // namespace

namespace aicpu {
uint32_t PadV3GradCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, INPUT_NUM, OUTPUT_NUM), "PadV3Grad check failed.");
    KERNEL_HANDLE_ERROR(PadV3GradCheck(ctx), "PadV3Grad check params failed.");
    auto paddingsType = ctx.Input(1)->GetDataType();
    switch (paddingsType) {
        PAD_V3_GRAD_READ_PADDINGS(DT_INT32, int32_t, ctx)
        PAD_V3_GRAD_READ_PADDINGS(DT_INT64, int64_t, ctx)
        default:
            KERNEL_LOG_ERROR("PadV3Grad paddings data type [%s] not support.", DTypeStr(paddingsType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }

    auto dataType = ctx.Output(0)->GetDataType();
    switch (dataType) {
        PAD_V3_GRAD_COMPUTE_CASE(DT_INT8, int8_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_INT16, int16_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_INT32, int32_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_INT64, int64_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_UINT8, uint8_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_UINT16, uint16_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_UINT32, uint32_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_UINT64, uint64_t, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_FLOAT16, Float16, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_FLOAT, float, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_DOUBLE, double, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, ctx)
        PAD_V3_GRAD_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, ctx)
        default:
            KERNEL_LOG_ERROR("PadV3Grad kernel data type [%s] not support.", DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

uint32_t PadV3GradCpuKernel::PadV3GradCheck(const CpuKernelContext& ctx)
{
    auto layout = ctx.GetAttr(PadV3Utils::PADDINGS_CONTIGUOUS_ATTR);
    if (!layout) {
        layout = ctx.GetAttr(PadV3Utils::ACLNN_PADDINGS_CONTIGUOUS_ATTR);
    }
    paddingsContiguous_ = layout == nullptr || layout->GetBool();
    if (ctx.GetAttr(PadV3Utils::MODE_ATTR) == nullptr) {
        mode_ = PadV3Utils::REFLECT_MODE;
        KERNEL_LOG_DEBUG("Get attr [mode] failed, use default value [reflect]");
    } else {
        mode_ = ctx.GetAttr(PadV3Utils::MODE_ATTR)->GetString();
        const bool isModeAvailable = std::find(SUPPORTED_MODES.begin(), SUPPORTED_MODES.end(), mode_) !=
                                     SUPPORTED_MODES.end();
        if (isModeAvailable == false) {
            KERNEL_LOG_ERROR("Attr [mode] must be included in [reflect, edge], but got [%s]", mode_.c_str());
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    if (ctx.Input(0)->GetDataType() != ctx.Output(0)->GetDataType()) {
        KERNEL_LOG_ERROR("Tensor y dtype[%s] must be same with x dtype[%s]",
                         DTypeStr(ctx.Output(0)->GetDataType()).c_str(), DTypeStr(ctx.Input(0)->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    const std::vector<int64_t> paddingsShape = ctx.Input(1)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(
        paddingsShape.size() == 1 &&
            (paddingsShape[0] == PADDING_3D + NON_SPATIAL_PADS || paddingsShape[0] == PADDING_2D + NON_SPATIAL_PADS ||
             paddingsShape[0] == PADDING_1D + NON_SPATIAL_PADS || paddingsShape[0] == 1),
        KERNEL_STATUS_PARAM_INVALID, "Paddings shape is not supported");
    KERNEL_CHECK_FALSE(ctx.Input(0)->GetTensorShape()->GetDims() >= MIN_SPATIAL_RANK, KERNEL_STATUS_PARAM_INVALID,
                       "Dims of tensor x should be greater than or equal to 3");
    KERNEL_CHECK_FALSE(ctx.Input(0)->GetTensorShape()->GetDims() <= MAX_SPATIAL_RANK, KERNEL_STATUS_PARAM_INVALID,
                       "Only 3D, 4D, 5D padding with non-constant padding are "
                       "supported for now");

    const int64_t inputRank = ctx.Input(0)->GetTensorShape()->GetDims();
    const int64_t paddingCount = ctx.Input(1)->NumElements();
    KERNEL_CHECK_FALSE(paddingCount % PADS_PER_AXIS == 0 || paddingCount == 1, KERNEL_STATUS_PARAM_INVALID,
                       "Padding length must be divisible by 2");

    if (inputRank == MIN_SPATIAL_RANK) {
        KERNEL_CHECK_FALSE(paddingCount == PADDING_1D + NON_SPATIAL_PADS || paddingCount == 1,
                           KERNEL_STATUS_PARAM_INVALID, "3D tensors expect 6 values for padding");
    } else if (inputRank == INPUT_RANK_4D) {
        KERNEL_CHECK_FALSE(paddingCount == PADDING_2D + NON_SPATIAL_PADS || paddingCount == 1,
                           KERNEL_STATUS_PARAM_INVALID, "4D tensors expect 8 values for padding");
    } else if (inputRank == MAX_SPATIAL_RANK) {
        KERNEL_CHECK_FALSE(paddingCount == PADDING_3D + NON_SPATIAL_PADS || paddingCount == 1,
                           KERNEL_STATUS_PARAM_INVALID, "5D tensors expect 10 values for padding");
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3GradCpuKernel::ParsePaddings(const CpuKernelContext& ctx)
{
    paddingCount_ = ctx.Input(1)->NumElements();
    inputRank_ = ctx.Input(0)->GetTensorShape()->GetDims();
    const std::vector<int64_t> inputShape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    auto paddingsPtr = reinterpret_cast<const T*>(ctx.Input(1)->GetData());
    paddings_ = std::vector<int64_t>(inputRank_ * PADS_PER_AXIS, 0);

    if (paddingCount_ == 1) {
        paddingCount_ = PADS_PER_AXIS * (inputRank_ - PadV3Utils::FIRST_SPATIAL_AXIS);
        std::fill_n(paddings_.begin(), paddingCount_, paddingsPtr[0]);
    } else {
        for (int64_t i = 0; i < paddingCount_; i += PADS_PER_AXIS) {
            paddings_[i] = paddingsPtr[paddingCount_ - i - PADS_PER_AXIS];
            paddings_[i + 1] = paddingsPtr[paddingCount_ - i - 1];
        }
        paddingCount_ -= NON_SPATIAL_PADS;
    }
    KERNEL_CHECK_FALSE(!__builtin_mul_overflow(inputShape[0], inputShape[1], &parallelSliceNum_),
                       KERNEL_STATUS_PARAM_INVALID, "Slice count overflow");

    if (paddingsContiguous_ || ctx.Input(1)->NumElements() == 1) {
        return KERNEL_STATUS_OK;
    }

    // Legacy split layout stores the low sides before the high sides.
    if (paddingCount_ == PADDING_3D) {
        const auto paddingBuffer = paddings_;
        constexpr int64_t spatialRank = PADDING_3D / PADS_PER_AXIS;
        paddings_[PAD_RIGHT] = paddingBuffer[spatialRank];
        paddings_[PAD_TOP] = paddingBuffer[1];
        paddings_[PAD_BOTTOM] = paddingBuffer[spatialRank + 1];
        paddings_[PAD_FRONT] = paddingBuffer[spatialRank - 1];
    }

    if (paddingCount_ == PADDING_2D) {
        std::swap(paddings_[PAD_RIGHT], paddings_[PAD_TOP]);
    }
    return KERNEL_STATUS_OK;
}

uint32_t PadV3GradCpuKernel::InferAndValidateOutputShape(CpuKernelContext& ctx)
{
    std::vector<int64_t> outputShape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    // The original kernel infers the last three dimensions even for 3D and 4D inputs.
    for (int64_t i = 0; i < PADDING_3D; i += PADS_PER_AXIS) {
        auto& dim = outputShape[inputRank_ - 1 - i / PADS_PER_AXIS];
        // The start offset negates the padding before each axis.
        KERNEL_CHECK_FALSE(paddings_[i] != INT64_MIN, KERNEL_STATUS_PARAM_INVALID, "Cannot negate padding at index %ld",
                           i);
        const auto extent = static_cast<__int128>(dim) - paddings_[i] - paddings_[i + 1];
        KERNEL_CHECK_FALSE(extent > 0 && extent <= INT64_MAX, KERNEL_STATUS_PARAM_INVALID,
                           "Invalid gradient dimension");
        dim = static_cast<int64_t>(extent);
        // Reflection at either boundary must map to a valid destination index.
        KERNEL_CHECK_FALSE(
            i >= paddingCount_ || mode_ != PadV3Utils::REFLECT_MODE || std::max(paddings_[i], paddings_[i + 1]) < dim,
            KERNEL_STATUS_PARAM_INVALID, "Reflection index out of bounds");
    }
    // The compute loop writes one spatial slice per input batch and channel.
    int64_t elements;
    KERNEL_CHECK_FALSE(
        !__builtin_mul_overflow(outputShape[0], outputShape[1], &elements) && elements >= parallelSliceNum_,
        KERNEL_STATUS_PARAM_INVALID, "Insufficient output slices");
    for (int64_t i = PadV3Utils::FIRST_SPATIAL_AXIS; i < inputRank_; ++i) {
        KERNEL_CHECK_FALSE(!__builtin_mul_overflow(elements, outputShape[i], &elements), KERNEL_STATUS_PARAM_INVALID,
                           "Invalid output size");
    }
    const auto bytes = GetSizeByDataType(ctx.Output(0)->GetDataType());
    KERNEL_CHECK_FALSE(bytes > 0 && static_cast<uint64_t>(elements) <= ctx.Output(0)->GetDataSize() / bytes,
                       KERNEL_STATUS_PARAM_INVALID, "Output buffer is too small");
    if (outputShape != ctx.Output(0)->GetTensorShape()->GetDimSizes()) {
        ctx.Output(0)->GetTensorShape()->SetDimSizes(outputShape);
        KERNEL_LOG_DEBUG("Set output tensor shape success, num elements:[%lu]",
                         static_cast<uint64_t>(ctx.Output(0)->NumElements()));
    } else {
        KERNEL_LOG_DEBUG("Output tensor is a const tensor, num elements:[%lu]",
                         static_cast<uint64_t>(ctx.Output(0)->NumElements()));
    }
    const std::string layoutName = paddingsContiguous_ ? std::string("True") : std::string("False");
    KERNEL_LOG_DEBUG("PadV3GradCpuKernel[%s], x: size[%lu] dtype[%s], "
                     "paddings: size[%lu] dtype[%s], y: size[%lu] dtype[%s], mode: [%s], "
                     "padding_contiguous: [%s].",
                     ctx.GetOpType().c_str(), ctx.Input(0)->GetDataSize(),
                     DTypeStr(ctx.Input(0)->GetDataType()).c_str(), ctx.Input(1)->GetDataSize(),
                     DTypeStr(ctx.Input(1)->GetDataType()).c_str(), ctx.Output(0)->GetDataSize(),
                     DTypeStr(ctx.Output(0)->GetDataType()).c_str(), mode_.c_str(), layoutName.c_str());
    return KERNEL_STATUS_OK;
}

int64_t PadV3GradCpuKernel::IndexCalculate(int64_t padValue, int64_t position, int64_t outputExtent,
                                           int64_t outputStart, int64_t inputStart)
{
    __int128 mappedIndex = 0;
    if (position < padValue) {
        if (mode_ == PadV3Utils::REFLECT_MODE) {
            mappedIndex = static_cast<__int128>(padValue) + padValue - position;
        } else if (mode_ == PadV3Utils::EDGE_MODE) {
            mappedIndex = padValue;
        }
    } else if (position >= padValue && position < static_cast<__int128>(outputExtent) + padValue) {
        mappedIndex = position;
    } else {
        if (mode_ == PadV3Utils::REFLECT_MODE) {
            mappedIndex = (static_cast<__int128>(outputExtent) + padValue - 1) +
                          (static_cast<__int128>(outputExtent) + padValue - 1) - position;
        } else if (mode_ == PadV3Utils::EDGE_MODE) {
            mappedIndex = static_cast<__int128>(outputExtent) + padValue - 1;
        }
    }
    mappedIndex = mappedIndex - outputStart + inputStart;
    return static_cast<int64_t>(mappedIndex);
}

template <typename T>
uint32_t PadV3GradCpuKernel::ComputeByRank(const T* input, T* output, int64_t sliceIndex)
{
    if (paddingCount_ == PADDING_1D) {
        PadV3GradCompute1D<T>(input, output, sliceIndex);
    } else if (paddingCount_ == PADDING_2D) {
        for (int64_t i = 0; i < inputHeight_; i++) {
            PadV3GradCompute2D<T>(input, output, sliceIndex, i);
        }
    } else if (paddingCount_ == PADDING_3D) {
        for (int64_t z = 0; z < inputDepth_; z++) {
            PadV3GradCompute3D<T>(input, output, sliceIndex, z);
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3GradCpuKernel::PadV3GradCompute1D(const T* input, T* output, int64_t sliceIndex)
{
    int64_t mappedWidth;
    for (int64_t j = 0; j < inputWidth_; j++) {
        mappedWidth = IndexCalculate(padLeft_, j, outputWidth_, outputStartWidth_, inputStartWidth_);
        const T* srcPtr = input + sliceIndex * inputWidth_ + j;
        T* dstPtr = output + sliceIndex * outputWidth_ + mappedWidth;
        Accumulate(*dstPtr, *srcPtr);
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3GradCpuKernel::PadV3GradCompute2D(const T* input, T* output, int64_t sliceIndex, int64_t i)
{
    int64_t mappedWidth;
    int64_t mappedHeight;
    for (int64_t j = 0; j < inputWidth_; j++) {
        mappedWidth = IndexCalculate(padLeft_, j, outputWidth_, outputStartWidth_, inputStartWidth_);
        mappedHeight = IndexCalculate(padTop_, i, outputHeight_, outputStartHeight_, inputStartHeight_);
        const T* srcPtr = input + sliceIndex * inputWidth_ * inputHeight_ + i * inputWidth_ + j;
        T* dstPtr = output + sliceIndex * outputWidth_ * outputHeight_ + mappedHeight * outputWidth_ + mappedWidth;
        Accumulate(*dstPtr, *srcPtr);
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3GradCpuKernel::PadV3GradCompute3D(const T* input, T* output, int64_t sliceIndex, int64_t z)
{
    int64_t mappedWidth;
    int64_t mappedHeight;
    int64_t mappedDepth;
    for (int64_t i = 0; i < inputHeight_; i++) {
        for (int64_t j = 0; j < inputWidth_; j++) {
            mappedWidth = IndexCalculate(padLeft_, j, outputWidth_, outputStartWidth_, inputStartWidth_);
            mappedHeight = IndexCalculate(padTop_, i, outputHeight_, outputStartHeight_, inputStartHeight_);
            mappedDepth = IndexCalculate(padFront_, z, outputDepth_, outputStartDepth_, inputStartDepth_);
            const T* srcPtr = input + sliceIndex * inputWidth_ * inputHeight_ * inputDepth_ +
                              z * inputWidth_ * inputHeight_ + i * inputWidth_ + j;
            T* dstPtr = output + sliceIndex * outputWidth_ * outputHeight_ * outputDepth_ +
                        mappedDepth * outputWidth_ * outputHeight_ + mappedHeight * outputWidth_ + mappedWidth;
            Accumulate(*dstPtr, *srcPtr);
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t PadV3GradCpuKernel::PadV3GradCompute(const CpuKernelContext& ctx)
{
    const std::vector<int64_t> inputShape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    std::vector<int64_t> outputShape = ctx.Output(0)->GetTensorShape()->GetDimSizes();

    const int64_t outputCount = ctx.Output(0)->NumElements();
    if (outputCount == 0) {
        return KERNEL_STATUS_OK;
    }
    const T* input = reinterpret_cast<const T*>(ctx.Input(0)->GetData());
    T* output = reinterpret_cast<T*>(ctx.Output(0)->GetData());

    outputWidth_ = outputShape.end()[-WIDTH_DIM];
    outputHeight_ = outputShape.end()[-HEIGHT_DIM];
    outputDepth_ = outputShape.end()[-DEPTH_DIM];
    inputWidth_ = inputShape.end()[-WIDTH_DIM];
    inputHeight_ = inputShape.end()[-HEIGHT_DIM];
    inputDepth_ = inputShape.end()[-DEPTH_DIM];
    inputStartWidth_ = std::max(int64_t(0), -paddings_[PAD_LEFT]);
    inputStartHeight_ = std::max(int64_t(0), -paddings_[PAD_TOP]);
    inputStartDepth_ = std::max(int64_t(0), -paddings_[PAD_FRONT]);
    outputStartWidth_ = std::max(int64_t(0), paddings_[PAD_LEFT]);
    outputStartHeight_ = std::max(int64_t(0), paddings_[PAD_TOP]);
    outputStartDepth_ = std::max(int64_t(0), paddings_[PAD_FRONT]);
    padLeft_ = paddings_[PAD_LEFT];
    padTop_ = paddings_[PAD_TOP];
    padFront_ = paddings_[PAD_FRONT];

    constexpr int64_t batchDivisor = 40;
    int64_t batchData = MAX_BATCH_BYTES / batchDivisor;
    int64_t loopBatch = (outputCount - 1) / batchData + 1;
    for (int64_t i = 0; i < loopBatch; i++) {
        auto start = output + i * batchData;
        auto dataSize = batchData;
        if (i == loopBatch - 1) {
            dataSize = outputCount - i * batchData;
        }
        auto ret = memset_s(start, sizeof(T) * dataSize, 0, sizeof(T) * dataSize);
        if (ret != EOK) {
            KERNEL_LOG_ERROR("memset_s error, ret=%d", ret);
            return KERNEL_STATUS_INNER_ERROR;
        }
    }

    auto computeGradShard = [&](int64_t start, int64_t end) {
        for (int64_t sliceIndex = start; sliceIndex < end; sliceIndex++) {
            ComputeByRank<T>(input, output, sliceIndex);
        }
    };
    const int64_t sliceCount = parallelSliceNum_;
    const bool enableParallel = parallelSliceNum_ > PARALLEL_THRESHOLD;
    if (enableParallel) {
        uint32_t minCoreNum = 1;
        uint32_t maxCoreNum = std::max(minCoreNum,
                                       std::max(kResvCpuNum, aicpu::CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
        KERNEL_HANDLE_ERROR(
            CpuKernelUtils::ParallelFor(ctx, sliceCount, sliceCount / std::min<int64_t>(sliceCount, maxCoreNum),
                                        computeGradShard),
            "PadV3Grad Compute failed.");
    } else {
        for (int64_t sliceIndex = 0; sliceIndex < sliceCount; sliceIndex++) {
            ComputeByRank<T>(input, output, sliceIndex);
        }
    }
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(PAD_V3_GRAD, PadV3GradCpuKernel);
} // namespace aicpu
