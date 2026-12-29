/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_PAD_V3_H_
#define AICPU_KERNELS_NORMALIZED_PAD_V3_H_

#include <string>
#include <vector>
#include "cpu_kernel.h"

namespace aicpu {
class PadV3CpuKernel : public CpuKernel {
public:
    PadV3CpuKernel() = default;
    ~PadV3CpuKernel() override = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    std::vector<int64_t> paddings_;
    std::vector<int64_t> inputShape_;
    std::vector<int64_t> outputShape_;
    std::string mode_;
    bool paddingsContiguous_;
    int64_t inputRank_{0};
    int64_t paddingCount_{0};
    int64_t parallelSliceNum_{1};

    uint32_t CheckAndInitParams(const CpuKernelContext& ctx);

    template <typename T>
    uint32_t GetPaddingsAndSetOutputShape(CpuKernelContext& ctx);

    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx);

    template <typename T>
    uint32_t EdgeModeCompute(const CpuKernelContext& ctx, int64_t sliceIndex);

    template <typename T>
    uint32_t EdgeCompute3D(const T* input, T* output, int64_t sliceIndex);

    template <typename T>
    uint32_t EdgeCompute2D(const T* input, T* output, int64_t sliceIndex);

    template <typename T>
    uint32_t EdgeCompute1D(const T* input, T* output, int64_t sliceIndex);

    int64_t EdgeIndexCalculate(int64_t padValue, int64_t position, int64_t inputExtent, int64_t outputStart,
                               int64_t inputStart);

    template <typename T>
    uint32_t ReflectModeCompute(const CpuKernelContext& ctx, int64_t sliceIndex);

    template <typename T>
    uint32_t ReflectCompute3D(const T* input, T* output, int64_t sliceIndex);

    template <typename T>
    uint32_t ReflectCompute2D(const T* input, T* output, int64_t sliceIndex);

    template <typename T>
    uint32_t ReflectCompute1D(const T* input, T* output, int64_t sliceIndex);

    int64_t ReflectIndexCalculate(int64_t padValue, int64_t position, int64_t inputExtent, int64_t outputStart,
                                  int64_t inputStart);

    template <typename T>
    uint32_t ConstantModeCompute(const CpuKernelContext& ctx, T constantValues);
};
} // namespace aicpu
#endif
