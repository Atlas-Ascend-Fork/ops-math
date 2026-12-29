/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "view_copy_aicpu.h"

#include <algorithm>
#include <atomic>
#include <complex>
#include <numeric>

#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include "aicpu/math_aicpu_register.h"

namespace {
constexpr uint32_t INPUT_NUM = 8;
constexpr uint32_t OUTPUT_NUM = 1;
constexpr uint32_t DST_IDX = 0;
constexpr uint32_t DST_SIZE_IDX = 1;
constexpr uint32_t DST_STRIDE_IDX = 2;
constexpr uint32_t DST_STORAGE_OFFSET_IDX = 3;
constexpr uint32_t SRC_IDX = 4;
constexpr uint32_t SRC_SIZE_IDX = 5;
constexpr uint32_t SRC_STRIDE_IDX = 6;
constexpr uint32_t SRC_STORAGE_OFFSET_IDX = 7;
constexpr int32_t PARALLEL_DATA_NUM = 100;
constexpr int32_t IDX_FUSED_SRC_DIM = 0;
constexpr int32_t IDX_FUSED_DST_DIM = 1;
constexpr int32_t IDX_FUSED_DATA_NUM = 2;
constexpr int32_t IDX_PARALLEL_START = 0;
constexpr int32_t IDX_PARALLEL_END = 1;
constexpr const char* VIEW_COPY = "ViewCopy";

const std::vector<std::string> INPUT_NAMES = {"dst", "dst_size", "dst_stride", "dst_storage_offset",
                                              "src", "src_size", "src_stride", "src_storage_offset"};

bool HasDisjointWrites(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides)
{
    std::vector<size_t> axes(shape.size());
    std::iota(axes.begin(), axes.end(), size_t{0});
    std::sort(axes.begin(), axes.end(), [&](size_t a, size_t b) { return strides[a] < strides[b]; });

    // Each new stride must separate the entire span of all smaller strides, including fused axes.
    int64_t span = 0;
    for (auto axis : axes) {
        if (shape[axis] == 1) {
            continue;
        }
        int64_t delta;
        if (strides[axis] <= span || __builtin_mul_overflow(shape[axis] - 1, strides[axis], &delta) ||
            __builtin_add_overflow(span, delta, &span)) {
            return false;
        }
    }
    return true;
}
} // namespace

namespace aicpu {
bool ViewCopyCpuKernel::CheckParamsValid(const CpuKernelContext& ctx)
{
    const auto bytes = GetSizeByDataType(ctx.Input(DST_IDX)->GetDataType());
    if (srcSize_.size() > dstSize_.size() || bytes <= 0) {
        return false;
    }
    int64_t dstDataSize = static_cast<int64_t>(dstSize_.size()) - 1;
    int64_t srcDataSize = static_cast<int64_t>(srcSize_.size()) - 1;
    while (dstDataSize >= 0 && srcDataSize >= 0) {
        if (dstSize_[dstDataSize] != srcSize_[srcDataSize] && srcSize_[srcDataSize] != 1) {
            KERNEL_LOG_ERROR("The size of [dst][%ld] must match the size of [src][%ld].", dstSize_[dstDataSize],
                             srcSize_[srcDataSize]);
            return false;
        }
        dstDataSize--;
        srcDataSize--;
    }

    dstStorageNum_ = ctx.Input(DST_IDX)->NumElements();
    srcStorageNum_ = ctx.Input(SRC_IDX)->NumElements();
    // Offsets are measured in destination elements.
    srcStorageNum_ = std::min<int64_t>(srcStorageNum_, ctx.Input(SRC_IDX)->GetDataSize() / bytes);
    const bool empty = std::find(dstSize_.begin(), dstSize_.end(), 0) != dstSize_.end();
    if (empty) {
        return dstStorageOffset_ >= 0 && dstStorageOffset_ < std::max<int64_t>(dstStorageNum_, 1) &&
               srcStorageOffset_ >= 0 && srcStorageOffset_ < std::max<int64_t>(srcStorageNum_, 1);
    }
    int64_t count = 1;
    for (auto dim : dstSize_) {
        if (dim <= 0 || __builtin_mul_overflow(count, dim, &count)) {
            return false;
        }
    }
    return srcStorageOffset_ >= 0 && srcStorageOffset_ < srcStorageNum_ && dstStorageOffset_ >= 0 &&
           dstStorageOffset_ < dstStorageNum_;
}

uint32_t ViewCopyCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, INPUT_NUM, OUTPUT_NUM), "Copyview check input or output is failed.");

    auto srcSizeDims = ctx.Input(SRC_SIZE_IDX)->NumElements();
    KERNEL_CHECK_FALSE(BuildTensor(ctx, SRC_SIZE_IDX, srcSize_, srcSizeDims), KERNEL_STATUS_PARAM_INVALID,
                       "src_size is invalid, please check.")
    int64_t srcStrideDims = ctx.Input(SRC_STRIDE_IDX)->NumElements();
    KERNEL_CHECK_FALSE(BuildTensor(ctx, SRC_STRIDE_IDX, srcStride_, srcStrideDims), KERNEL_STATUS_PARAM_INVALID,
                       "src_stride is invalid, please check.")
    auto dstSizeDims = ctx.Input(DST_SIZE_IDX)->NumElements();
    KERNEL_CHECK_FALSE(BuildTensor(ctx, DST_SIZE_IDX, dstSize_, dstSizeDims), KERNEL_STATUS_PARAM_INVALID,
                       "dst_size is invalid, please check.")
    int64_t dstStrideDims = ctx.Input(DST_STRIDE_IDX)->NumElements();
    KERNEL_CHECK_FALSE(BuildTensor(ctx, DST_STRIDE_IDX, dstStride_, dstStrideDims), KERNEL_STATUS_PARAM_INVALID,
                       "dst_stride is invalid, please check.")
    KERNEL_CHECK_FALSE(BuildTensor(ctx, DST_STORAGE_OFFSET_IDX, dstStorageOffset_), KERNEL_STATUS_PARAM_INVALID,
                       "dst_storage_offset is invalid, please check.")
    KERNEL_CHECK_FALSE(BuildTensor(ctx, SRC_STORAGE_OFFSET_IDX, srcStorageOffset_), KERNEL_STATUS_PARAM_INVALID,
                       "src_storage_offset is invalid, please check.")

    KERNEL_CHECK_FALSE((dstSizeDims == dstStrideDims), KERNEL_STATUS_PARAM_INVALID,
                       "The dim of dst_size[%ld] need be equal to the dim of dst_stride[%ld].", dstSizeDims,
                       dstStrideDims)
    KERNEL_CHECK_FALSE((srcSizeDims == srcStrideDims), KERNEL_STATUS_PARAM_INVALID,
                       "The dim of src_size[%ld] need be equal to the dim of src_stride[%ld].", srcSizeDims,
                       srcStrideDims)
    KERNEL_CHECK_FALSE(CheckParamsValid(ctx), KERNEL_STATUS_PARAM_INVALID, "input num is invalid, please check.")

    DataType dataType = DataType(ctx.Input(DST_IDX)->GetDataType());
    switch (dataType) {
        case DT_INT8:
            return ViewCopyCompute<int8_t>(ctx);
        case DT_UINT8:
            return ViewCopyCompute<uint8_t>(ctx);
        case DT_INT16:
            return ViewCopyCompute<int16_t>(ctx);
        case DT_UINT16:
            return ViewCopyCompute<uint16_t>(ctx);
        case DT_INT32:
            return ViewCopyCompute<int32_t>(ctx);
        case DT_UINT32:
            return ViewCopyCompute<uint32_t>(ctx);
        case DT_INT64:
            return ViewCopyCompute<int64_t>(ctx);
        case DT_UINT64:
            return ViewCopyCompute<uint64_t>(ctx);
        case DT_BOOL:
            return ViewCopyCompute<bool>(ctx);
        case DT_FLOAT16:
            return ViewCopyCompute<Eigen::half>(ctx);
        case DT_FLOAT:
            return ViewCopyCompute<float>(ctx);
        case DT_DOUBLE:
            return ViewCopyCompute<double>(ctx);
        case DT_BFLOAT16:
            return ViewCopyCompute<Eigen::bfloat16>(ctx);
        case DT_COMPLEX64:
            return ViewCopyCompute<std::complex<float>>(ctx);
        case DT_COMPLEX128:
            return ViewCopyCompute<std::complex<double>>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] kernel data type [%s] not support.", VIEW_COPY, DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

// Fuse trailing dimensions that are contiguous in both views.
void ViewCopyCpuKernel::FindContiguousAxis(int64_t& fusedAxisNum, int64_t& contiguousDataNum,
                                           bool& isSrcContiguous) const
{
    int64_t dstOriginalDim = dstSize_.size();
    std::vector<int64_t> dstSizeStride = CalcIndexStride(dstSize_, dstOriginalDim);
    int64_t srcOriginalDim = srcSize_.size();
    std::vector<int64_t> srcSizeStride = CalcIndexStride(srcSize_, srcOriginalDim);
    int64_t srcAxisIndex = srcOriginalDim - 1;
    int64_t dstAxisIndex = dstOriginalDim - 1;
    while (srcAxisIndex >= 0 && dstAxisIndex >= 0 && srcSize_[srcAxisIndex] == dstSize_[dstAxisIndex] &&
           srcSizeStride[srcAxisIndex] == dstSizeStride[dstAxisIndex] &&
           srcSizeStride[srcAxisIndex] == srcStride_[srcAxisIndex] &&
           dstSizeStride[dstAxisIndex] == dstStride_[dstAxisIndex]) {
        contiguousDataNum *= dstSize_[dstAxisIndex];
        srcAxisIndex--;
        dstAxisIndex--;
        fusedAxisNum++;
    }

    if (srcOriginalDim == dstOriginalDim && fusedAxisNum == 0) {
        isSrcContiguous = true;
        for (int64_t i = 0; i < srcOriginalDim; i++) {
            if (srcSizeStride[i] != srcStride_[i] || srcSize_[i] != dstSize_[i]) {
                isSrcContiguous = false;
                break;
            }
        }
    }

    KERNEL_LOG_DEBUG("fused_axis_num:%ld, contiguous_data_num:%ld, is_src_contiguous:%d", fusedAxisNum,
                     contiguousDataNum, isSrcContiguous);
    return;
}

// Convert coordinates to a linear offset.
inline int64_t ViewCopyCpuKernel::CalcFlattenIndex(const std::vector<int64_t>& indexStride,
                                                   const std::vector<int64_t>& originalIndex, int64_t dimNum,
                                                   int64_t offset) const
{
    int64_t flattenIndex = offset;
    for (int64_t i = 0; i < dimNum; i++) {
        int64_t delta;
        if (__builtin_mul_overflow(indexStride[i], originalIndex[i], &delta) ||
            __builtin_add_overflow(flattenIndex, delta, &flattenIndex)) {
            return -1;
        }
    }
    return flattenIndex;
}

template <typename T>
bool ViewCopyCpuKernel::SrcContiguousCompute(const T* src, T* dst, const std::vector<int64_t>& fusedInfo,
                                             const std::vector<int64_t>& dstIndexStride,
                                             const std::vector<int64_t>& parallelInfo)
{
    int64_t start = parallelInfo[IDX_PARALLEL_START];
    int64_t end = parallelInfo[IDX_PARALLEL_END];
    int64_t fusedDstDim = fusedInfo[IDX_FUSED_DST_DIM];

    std::vector<int64_t> dstIndex(fusedDstDim, 0);
    if (!CalcIndexInfo(start, dstIndexStride, dstIndex)) {
        KERNEL_LOG_ERROR("Invalid dst index stride[%s], please check.", VectorToString(dstIndexStride).c_str());
        return false;
    }

    if (end > srcStorageNum_ - srcStorageOffset_) {
        return false;
    }
    const T* srcTmp = src + srcStorageOffset_ + start;
    T* dstTmp = nullptr;
    int64_t flattenDstIndex = 0;
    for (int64_t i = start; i < end; i++) {
        flattenDstIndex = CalcFlattenIndex(dstStride_, dstIndex, fusedDstDim, dstStorageOffset_);
        if (flattenDstIndex >= dstStorageNum_ || flattenDstIndex < 0) {
            KERNEL_LOG_ERROR("dst_index:[%ld], dst_range:[0, %ld].", flattenDstIndex, dstStorageNum_);
            return false;
        }
        dstTmp = dst + flattenDstIndex;
        *dstTmp = *srcTmp;
        srcTmp++;
        Carry(dstIndex, dstSize_, fusedDstDim);
    }
    return true;
}

template <typename T>
bool ViewCopyCpuKernel::SubContiguousCompute(const T* src, T* dst, const std::vector<int64_t>& fusedInfo,
                                             const std::vector<int64_t>& dstIndexStride,
                                             const std::vector<int64_t>& parallelInfo)
{
    int64_t start = parallelInfo[IDX_PARALLEL_START];
    int64_t end = parallelInfo[IDX_PARALLEL_END];
    int64_t fusedSrcDim = fusedInfo[IDX_FUSED_SRC_DIM];
    int64_t fusedDstDim = fusedInfo[IDX_FUSED_DST_DIM];
    int64_t fusedDataNum = fusedInfo[IDX_FUSED_DATA_NUM];
    int64_t srcOffsetUpper = srcStorageNum_ - fusedDataNum;
    int64_t dstOffsetUpper = dstStorageNum_ - fusedDataNum;
    int64_t diffDim = fusedDstDim - fusedSrcDim;

    std::vector<int64_t> dstIndex(fusedDstDim, 0);
    if (!CalcIndexInfo(start, dstIndexStride, dstIndex)) {
        KERNEL_LOG_ERROR("Invalid dst index stride[%s], please check.", VectorToString(dstIndexStride).c_str());
        return false;
    }

    std::vector<int64_t> srcIndex(fusedSrcDim, 0);
    for (int64_t i = start; i < end; i++) {
        int64_t count = diffDim;
        for (int64_t k = 0; k < fusedSrcDim; k++) {
            srcIndex[k] = dstIndex[count];
            count++;
        }

        int64_t flattenSrcIndex = CalcFlattenIndex(srcStride_, srcIndex, fusedSrcDim, srcStorageOffset_);
        int64_t flattenDstIndex = CalcFlattenIndex(dstStride_, dstIndex, fusedDstDim, dstStorageOffset_);
        if (flattenSrcIndex > srcOffsetUpper || flattenDstIndex > dstOffsetUpper || flattenSrcIndex < 0 ||
            flattenDstIndex < 0) {
            KERNEL_LOG_ERROR("src_index:[%ld], src_range:[0, %ld]. dst_index:[%ld], dst_range:[0, %ld].",
                             flattenSrcIndex, srcOffsetUpper, flattenDstIndex, dstOffsetUpper);
            return false;
        }
        T* dstTmp = dst + flattenDstIndex;
        const T* srcTmp = src + flattenSrcIndex;
        for (int64_t k = 0; k < fusedDataNum; k++) {
            dstTmp[k] = srcTmp[k];
        }
        Carry(dstIndex, dstSize_, fusedDstDim);
    }
    return true;
}

template <typename T>
uint32_t ViewCopyCpuKernel::ViewCopyCompute(const CpuKernelContext& ctx)
{
    if (std::find(dstSize_.begin(), dstSize_.end(), 0) != dstSize_.end()) {
        return KERNEL_STATUS_OK;
    }
    int64_t fusedAxisNum = 0;
    int64_t contiguousDataNum = 1;
    bool isSrcContiguous = false;
    FindContiguousAxis(fusedAxisNum, contiguousDataNum, isSrcContiguous);
    UpdateBroadcastStride(srcSize_, srcStride_);

    int64_t fusedDstDim = dstSize_.size() - fusedAxisNum;
    int64_t fusedSrcDim = srcSize_.size() - fusedAxisNum;
    std::vector<int64_t> dstIndexStride = CalcIndexStride(dstSize_, fusedDstDim);

    std::vector<int64_t> fusedInfo = {fusedSrcDim, fusedDstDim, contiguousDataNum};
    T* dst = reinterpret_cast<T*>(ctx.Input(DST_IDX)->GetData());
    const T* src = reinterpret_cast<const T*>(ctx.Input(SRC_IDX)->GetData());
    std::atomic<bool> taskFlag(true);
    auto work = [=, &taskFlag](int64_t start, int64_t end) {
        std::vector<int64_t> parallelInfo = {start, end};
        bool resultValid = false;
        if (isSrcContiguous) {
            resultValid = SrcContiguousCompute<T>(src, dst, fusedInfo, dstIndexStride, parallelInfo);
        } else {
            resultValid = SubContiguousCompute<T>(src, dst, fusedInfo, dstIndexStride, parallelInfo);
        }
        if (!resultValid) {
            taskFlag.store(false);
        }
    };

    const int perUnitSize = (contiguousDataNum >= PARALLEL_DATA_NUM) ? 1 : PARALLEL_DATA_NUM;
    int64_t totalNum = 1;
    for (int64_t i = 0; i < fusedDstDim; i++) {
        totalNum *= dstSize_[i];
    }
    if (!HasDisjointWrites(dstSize_, dstStride_)) {
        work(0, totalNum);
    } else {
        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, totalNum, perUnitSize, work),
                            "viewcopy calculate failed.");
    }

    if (!taskFlag.load()) {
        KERNEL_LOG_ERROR("Invalid array. please check.");
        KERNEL_LOG_ERROR("src_size[%s], src_stride[%s], dst_size[%s], dst_stride[%s].",
                         VectorToString(srcSize_).c_str(), VectorToString(srcStride_).c_str(),
                         VectorToString(dstSize_).c_str(), VectorToString(dstStride_).c_str());
        return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
    }
    return KERNEL_STATUS_OK;
}

void ViewCopyCpuKernel::UpdateBroadcastStride(const std::vector<int64_t>& dataSize,
                                              std::vector<int64_t>& dataStride) const
{
    // Broadcast axes use a zero stride.
    for (size_t i = 0; i < dataSize.size(); ++i) {
        if (dataSize[i] == 1) {
            dataStride[i] = 0;
        }
    }
    KERNEL_LOG_DEBUG("src_size[%s], new src_stride[%s].", VectorToString(dataSize).c_str(),
                     VectorToString(dataStride).c_str());
    return;
}

bool ViewCopyCpuKernel::CalcIndexInfo(int64_t flattenIndex, const std::vector<int64_t>& indexStride,
                                      std::vector<int64_t>& originalIndex) const
{
    int64_t dimNum = indexStride.size();
    if (dimNum == 0) {
        return true;
    }
    for (int64_t i = 0; i < dimNum - 1; i++) {
        if (indexStride[i] == 0) {
            return false;
        }
        originalIndex[i] = flattenIndex / indexStride[i];
        flattenIndex = flattenIndex % indexStride[i];
    }
    originalIndex[dimNum - 1] = flattenIndex;
    return true;
}

std::vector<int64_t> ViewCopyCpuKernel::CalcIndexStride(const std::vector<int64_t>& shape, int64_t dim) const
{
    std::vector<int64_t> stride(dim, 1);
    for (int64_t i = dim - 1; i > 0; i--) {
        stride[i - 1] = stride[i] * shape[i];
    }
    return stride;
}

bool ViewCopyCpuKernel::BuildTensor(const CpuKernelContext& ctx, int64_t num, std::vector<int64_t>& temporaryVector,
                                    int64_t dataSize)
{
    if (dataSize < 0) {
        return false;
    }
    temporaryVector.resize(dataSize);
    DataType dataType = DataType(ctx.Input(num)->GetDataType());
    if (dataType == DT_INT32) {
        auto data = reinterpret_cast<int32_t*>(ctx.Input(num)->GetData());
        for (int64_t i = 0; i < dataSize; i++) {
            temporaryVector[i] = static_cast<int64_t>(data[i]);
        }
    } else if (dataType == DT_INT64) {
        auto data = reinterpret_cast<int64_t*>(ctx.Input(num)->GetData());
        for (int64_t i = 0; i < dataSize; i++) {
            temporaryVector[i] = data[i];
        }
    } else {
        KERNEL_LOG_ERROR("[%s] data type [%s] not support.", INPUT_NAMES[num].c_str(), DTypeStr(dataType).c_str());
        return false;
    }
    KERNEL_LOG_DEBUG("[%s] value is [%s].", INPUT_NAMES[num].c_str(), VectorToString(temporaryVector).c_str());
    return true;
}

bool ViewCopyCpuKernel::BuildTensor(const CpuKernelContext& ctx, int64_t num, int64_t& value)
{
    if (ctx.Input(num)->NumElements() < 1 || ctx.Input(num)->GetData() == nullptr) {
        return false;
    }
    DataType dataType = DataType(ctx.Input(num)->GetDataType());
    if (dataType == DT_INT32) {
        auto data = reinterpret_cast<int32_t*>(ctx.Input(num)->GetData());
        value = static_cast<int64_t>(data[0]);
    } else if (dataType == DT_INT64) {
        auto data = reinterpret_cast<int64_t*>(ctx.Input(num)->GetData());
        value = data[0];
    } else {
        KERNEL_LOG_ERROR("[%s] data type [%s] not support.", INPUT_NAMES[num].c_str(), DTypeStr(dataType).c_str());
        return false;
    }
    KERNEL_LOG_DEBUG("[%s] value is [%ld].", INPUT_NAMES[num].c_str(), value);
    return true;
}

inline void ViewCopyCpuKernel::Carry(std::vector<int64_t>& position, const std::vector<int64_t>& shape,
                                     int64_t dimNum) const
{
    constexpr int64_t carryIndex = 1;
    for (int64_t i = dimNum - 1; i >= 0; i--) {
        position[i] = carryIndex + position[i];
        if (position[i] < shape[i]) {
            break;
        } else {
            position[i] = position[i] - shape[i];
        }
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(VIEW_COPY, ViewCopyCpuKernel);
} // namespace aicpu
