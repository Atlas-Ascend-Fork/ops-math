/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "poisson_aicpu.h"

#include <cmath>
#include <cstdlib>

#include "Eigen/Core"
#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kInputNum = 1;
const uint32_t kOutputNum = 1;
const char* const kPoisson = "Poisson";
} // namespace

namespace aicpu {
template <typename T>
uint32_t PoissonCpuKernel::PoissonCompute(const CpuKernelContext& ctx)
{
    auto inputX = ctx.Input(0);
    auto inputData = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto outputData = reinterpret_cast<T*>(ctx.Output(0)->GetData());
    int64_t finalSeed = 0;
    auto attrSeed = ctx.GetAttr("seed");
    if (attrSeed != nullptr) {
        finalSeed = attrSeed->GetInt();
    }
    srand(static_cast<uint64_t>(finalSeed));

    // Knuth sampling: multiply uniform random values until the product is below exp(-rate).
    for (uint32_t j = 0; j < inputX->NumElements(); j++) {
        T sampleCount = static_cast<T>(0);
        T product = static_cast<T>(1.0);
        T rate = *(inputData + j);
        T threshold = exp(-rate);

        while (product >= threshold) {
            T uniformValue = static_cast<T>(rand()) / static_cast<T>(RAND_MAX);
            product *= uniformValue;
            sampleCount += static_cast<T>(1);
        }
        *(outputData + j) = static_cast<T>(sampleCount - static_cast<T>(1));
    }
    return KERNEL_STATUS_OK;
}

uint32_t PoissonCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Poisson Check input and output failed.");
    KERNEL_HANDLE_ERROR(PoissonParamCheck(ctx), "Poisson check params failed.");
    auto dataType = ctx.Input(0)->GetDataType();
    switch (dataType) {
        case DT_FLOAT16:
            return ComputeAndCheck<Eigen::half>(ctx);
        case DT_FLOAT:
            return ComputeAndCheck<float>(ctx);
        default:
            KERNEL_LOG_ERROR("Poisson kernel data type [%s] not support.", DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t PoissonCpuKernel::ComputeAndCheck(const CpuKernelContext& ctx)
{
    uint32_t result = PoissonCompute<T>(ctx);
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Poisson kernel compute failed.");
    }
    return result;
}

uint32_t PoissonCpuKernel::PoissonParamCheck(const CpuKernelContext& ctx)
{
    DataType xType = ctx.Input(0)->GetDataType();
    KERNEL_CHECK_FALSE((xType == DT_FLOAT || xType == DT_FLOAT16), KERNEL_STATUS_PARAM_INVALID,
                       "The data type of [x] need be DT_FLOAT or DT_FLOAT16.");
    auto input0DataSize = ctx.Input(0)->GetDataSize();
    auto outputDataSize = ctx.Output(0)->GetDataSize();
    KERNEL_CHECK_FALSE((input0DataSize == outputDataSize), KERNEL_STATUS_PARAM_INVALID,
                       "The data size of input0 [%ld] need be same with output0 [%ld].", input0DataSize,
                       outputDataSize);
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kPoisson, PoissonCpuKernel);
} // namespace aicpu
