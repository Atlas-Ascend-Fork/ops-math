/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_PAD_V3_GRAD_H_
#define AICPU_KERNELS_NORMALIZED_PAD_V3_GRAD_H_

#include <string>
#include <vector>
#include "cpu_kernel.h"

namespace aicpu {
class PadV3GradCpuKernel : public CpuKernel {
public:
    PadV3GradCpuKernel() = default;
    ~PadV3GradCpuKernel() override = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    bool paddingsContiguous_ = true;
    std::string mode_;
    std::vector<int64_t> paddings_;
    int64_t outputWidth_;
    int64_t outputHeight_;
    int64_t outputDepth_;
    int64_t inputWidth_;
    int64_t inputHeight_;
    int64_t inputDepth_;
    int64_t inputStartWidth_;
    int64_t inputStartHeight_;
    int64_t inputStartDepth_;
    int64_t outputStartWidth_;
    int64_t outputStartHeight_;
    int64_t outputStartDepth_;
    int64_t padLeft_;
    int64_t padTop_;
    int64_t padFront_;
    int64_t parallelSliceNum_;
    int64_t paddingCount_;
    int64_t inputRank_;
    uint32_t PadV3GradCheck(const CpuKernelContext& ctx);

    template <typename T>
    uint32_t PadV3GradCompute(const CpuKernelContext& ctx);

    template <typename T>
    uint32_t PadV3GradCompute1D(const T* input, T* output, int64_t sliceIndex);

    template <typename T>
    uint32_t PadV3GradCompute2D(const T* input, T* output, int64_t sliceIndex, int64_t i);

    template <typename T>
    uint32_t PadV3GradCompute3D(const T* input, T* output, int64_t sliceIndex, int64_t z);

    template <typename T>
    uint32_t ComputeByRank(const T* input, T* output, int64_t sliceIndex);

    int64_t IndexCalculate(int64_t padValue, int64_t position, int64_t outputExtent, int64_t outputStart,
                           int64_t inputStart);

    template <typename T>
    uint32_t ParsePaddings(const CpuKernelContext& ctx);

    uint32_t InferAndValidateOutputShape(CpuKernelContext& ctx);
};
} // namespace aicpu
#endif
