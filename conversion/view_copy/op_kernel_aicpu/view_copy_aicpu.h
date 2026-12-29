/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_VIEW_COPY_H
#define AICPU_KERNELS_NORMALIZED_VIEW_COPY_H

#include <vector>
#include "cpu_kernel.h"

namespace aicpu {
class ViewCopyCpuKernel : public CpuKernel {
public:
    ViewCopyCpuKernel() = default;
    ~ViewCopyCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t ViewCopyCompute(const CpuKernelContext& ctx);
    template <typename T>
    bool SubContiguousCompute(const T* src, T* dst, const std::vector<int64_t>& fusedInfo,
                              const std::vector<int64_t>& dstIndexStride, const std::vector<int64_t>& parallelInfo);
    template <typename T>
    bool SrcContiguousCompute(const T* src, T* dst, const std::vector<int64_t>& fusedInfo,
                              const std::vector<int64_t>& dstIndexStride, const std::vector<int64_t>& parallelInfo);
    bool CheckParamsValid(const CpuKernelContext& ctx);
    bool BuildTensor(const CpuKernelContext& ctx, int64_t num, std::vector<int64_t>& temporaryVector, int64_t dataSize);
    bool BuildTensor(const CpuKernelContext& ctx, int64_t num, int64_t& value);
    inline bool CalcIndexInfo(int64_t flattenIndex, const std::vector<int64_t>& indexStride,
                              std::vector<int64_t>& originalIndex) const;
    std::vector<int64_t> CalcIndexStride(const std::vector<int64_t>& shape, int64_t dim) const;
    int64_t CalcFlattenIndex(const std::vector<int64_t>& indexStride, const std::vector<int64_t>& originalIndex,
                             int64_t dimNum, int64_t offset) const;
    inline void Carry(std::vector<int64_t>& position, const std::vector<int64_t>& shape, int64_t dimNum) const;
    void FindContiguousAxis(int64_t& fusedAxisNum, int64_t& contiguousDataNum, bool& isSrcContiguous) const;
    void UpdateBroadcastStride(const std::vector<int64_t>& dataSize, std::vector<int64_t>& dataStride) const;

    std::vector<int64_t> srcSize_ = {};
    std::vector<int64_t> srcStride_ = {};
    std::vector<int64_t> dstSize_ = {};
    std::vector<int64_t> dstStride_ = {};
    int64_t dstStorageOffset_ = 0;
    int64_t srcStorageOffset_ = 0;
    int64_t dstStorageNum_ = 0;
    int64_t srcStorageNum_ = 0;
};
} // namespace aicpu
#endif // AICPU_KERNELS_NORMALIZED_VIEW_COPY_H
