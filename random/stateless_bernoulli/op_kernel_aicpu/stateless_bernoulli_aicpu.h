/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_STATELESS_BERNOULLI_H
#define AICPU_KERNELS_NORMALIZED_STATELESS_BERNOULLI_H
#define EIGEN_USE_THREADS
#define EIGEN_USE_SIMPLE_THREAD_POOL

#include <cstdint>

#include "cpu_kernel.h"
#include "utils/status.h"

namespace aicpu {
class RandomBernoulliCpuKernel : public CpuKernel {
public:
    ~RandomBernoulliCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    /**
     * @brief generate data
     * @param ctx cpu kernel context
     * @param input prob input data
     * @param output output data
     */
    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx, const Tensor* input, Tensor* output);

    /**
     * @brief Select the Bernoulli distribution by output dtype and sample
     */
    template <typename T, typename OutputType>
    uint32_t DistComputeByOutputType(const CpuKernelContext& ctx, const T* inputData, int64_t inputSize, int64_t seed,
                                     int64_t offset, OutputType* outputData, int64_t outputSize);
};
} // namespace aicpu
#endif
