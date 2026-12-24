/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exponential_aicpu.h"

#include "Eigen/Core"
#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kInputNum = 1;
const uint32_t kOutputNum = 1;
const char* const kExponential = "Exponential";
} // namespace

namespace aicpu {
uint32_t ExponentialCpuKernel::Compute(CpuKernelContext& ctx)
{
    // Check params.
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Exponential check input and output number failed.");

    Tensor* inputTensor = ctx.Input(0);
    auto dataType = inputTensor->GetDataType();

    Tensor* outputTensor = ctx.Output(0);

    AttrValue* attrSeed = ctx.GetAttr("seed");
    seed_ = (attrSeed == nullptr) ? 0 : (attrSeed->GetInt());

    AttrValue* attrLambda = ctx.GetAttr("lambda");
    lambda_ = (attrLambda == nullptr) ? 1.0 : (attrLambda->GetFloat());
    KERNEL_CHECK_FALSE((lambda_ > 0), KERNEL_STATUS_PARAM_INVALID,
                       "The value of lambda must be greater than 0, but got: [%f]", lambda_);

    if (dataType != outputTensor->GetDataType()) {
        KERNEL_LOG_ERROR("Exponential kernel data type need be same, input_data_dtype is [%s], "
                         "output_data_type is [%s]. Support data_types: DT_FLOAT16, DT_FLOAT, DT_DOUBLE.",
                         DTypeStr(dataType).c_str(), DTypeStr(outputTensor->GetDataType()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    // Choose random data generation function according to dataType.
    switch (dataType) {
        case DT_FLOAT16:
            return ComputeAndCheck<Eigen::half>(ctx);
        case DT_FLOAT:
            return ComputeAndCheck<float>(ctx);
        case DT_DOUBLE:
            return ComputeAndCheck<double>(ctx);
        default:
            KERNEL_LOG_ERROR("Exponential kernel data type [%s] not support. "
                             "Support data_types: DT_FLOAT16, DT_FLOAT, DT_DOUBLE.",
                             DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t ExponentialCpuKernel::ComputeAndCheck(const CpuKernelContext& ctx)
{
    uint32_t result = ExponentialCompute<T>(ctx);
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("Exponential kernel compute failed.");
    }
    return result;
}

template <typename T>
uint32_t ExponentialCpuKernel::ExponentialCompute(const CpuKernelContext& ctx)
{
    auto inputX = ctx.Input(0);
    auto outputTensor = ctx.Output(0);

    Eigen::Tensor<T, 1> eigenInputX(inputX->GetTensorShape()->NumElements());
    eigenInputX.setConstant(static_cast<T>(1.0));

    Eigen::Tensor<T, 1> eigenInputLambda(inputX->GetTensorShape()->NumElements());
    eigenInputLambda.setConstant(static_cast<T>(lambda_));

    Eigen::TensorMap<Eigen::Tensor<T, 1>> eigenOutput(static_cast<T*>(outputTensor->GetData()),
                                                      outputTensor->GetTensorShape()->NumElements());

    Eigen::Tensor<T, 1> eigenRandom(outputTensor->GetTensorShape()->NumElements());

    eigenRandom = eigenOutput.random(Eigen::internal::UniformRandomGenerator<T>(seed_));

    eigenOutput = -(eigenInputX - eigenRandom).log() / eigenInputLambda;

    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kExponential, ExponentialCpuKernel);
} // namespace aicpu
