/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_MULTINOMIAL_WITH_REPLACEMENT_H
#define AICPU_KERNELS_NORMALIZED_MULTINOMIAL_WITH_REPLACEMENT_H

#include <cstdint>

#include "cpu_kernel.h"
#include "utils/status.h"

namespace aicpu {
class MultinomialWithReplacementCpuKernel : public CpuKernel {
public:
    ~MultinomialWithReplacementCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    void MultinomialWithReplacementCompute(const CpuKernelContext& ctx, int64_t start, int64_t end, T* randomData,
                                           bool& isFailed);

    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx, Tensor* input, Tensor* output);

    template <typename T>
    uint32_t ParaCompute(const CpuKernelContext& ctx, T* randomData);

    template <typename T>
    uint32_t TrueCompute(const CpuKernelContext& ctx, int64_t numSamples, int64_t i, T* randomData, int64_t* curOut);

    template <typename T>
    uint32_t FalseCompute(const CpuKernelContext& ctx, int64_t numSamples, int64_t i, T* randomData, int64_t* curOut);

    int64_t batchSize_ = 0;
    int64_t numClasses_ = 0;
    int64_t seed_ = -1;
    int64_t offset_ = 0;
};
} // namespace aicpu
#endif
