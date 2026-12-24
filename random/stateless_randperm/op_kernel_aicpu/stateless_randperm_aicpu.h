/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_STATELESS_RANDPERM_H
#define AICPU_KERNELS_NORMALIZED_STATELESS_RANDPERM_H
#define EIGEN_USE_THREADS
#define EIGEN_USE_SIMPLE_THREAD_POOL

#include <cstdint>

#include "cpu_kernel.h"
#include "utils/status.h"

namespace aicpu {
class StatelessRandpermCpuKernel : public CpuKernel {
public:
    ~StatelessRandpermCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    // Validate the inputs and attributes
    uint32_t StatelessRandpermCheck(CpuKernelContext& ctx);

    template <typename T>
    uint32_t Generate(CpuKernelContext& ctx, Tensor* output);

    template <typename T>
    uint32_t ComputeAndCheck(CpuKernelContext& ctx, Tensor* output);

    uint32_t Fp16Generate(CpuKernelContext& ctx, Tensor* output);
    uint32_t BF16Generate(CpuKernelContext& ctx, Tensor* output);
    static uint64_t New64();
};
} // namespace aicpu
#endif
