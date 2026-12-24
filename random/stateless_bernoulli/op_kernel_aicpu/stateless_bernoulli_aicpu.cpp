/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stateless_bernoulli_aicpu.h"

#include <random>

#include "../../../common/inc/aicpu/philox_random_dist.h"
#include "../../../common/inc/aicpu/random_distributions.h"
#include "aicpu/math_aicpu_register.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kRandomBernoulli = "StatelessBernoulli";
const int32_t kInputProbIndex = 1;
const int32_t kInputSeedIndex = 2;
const int32_t kInputOffsetIndex = 3;
const int64_t kParallelLimit = 1;
} // namespace

namespace aicpu {
uint32_t RandomBernoulliCpuKernel::Compute(CpuKernelContext& ctx)
{
    Tensor* probTensor = ctx.Input(kInputProbIndex);
    KERNEL_CHECK_NULLPTR(probTensor, KERNEL_STATUS_PARAM_INVALID, "Get input failed");
    Tensor* outputTensor = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(outputTensor, KERNEL_STATUS_PARAM_INVALID, "Get output failed");

    auto probDataType = probTensor->GetDataType();
    uint32_t status = KERNEL_STATUS_OK;

    // Choose random data generation function according to dataType.
    switch (probDataType) {
        case DT_FLOAT16:
            status = DoCompute<Eigen::half>(ctx, probTensor, outputTensor);
            break;
        case DT_FLOAT:
            status = DoCompute<float>(ctx, probTensor, outputTensor);
            break;
        case DT_DOUBLE:
            status = DoCompute<double>(ctx, probTensor, outputTensor);
            break;
        case DT_BFLOAT16:
            status = DoCompute<Eigen::bfloat16>(ctx, probTensor, outputTensor);
            break;
        default:
            KERNEL_LOG_ERROR("StatelessBernoulli kernel data type [%u] not support.", probDataType);
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return status;
}

template <typename T, typename OutputType>
uint32_t RandomBernoulliCpuKernel::DistComputeByOutputType(const CpuKernelContext& ctx, const T* inputData,
                                                           int64_t inputSize, int64_t seed, int64_t offset,
                                                           OutputType* outputData, int64_t outputSize)
{
    if (inputSize > 1) {
        random::PhiloxRandomDist<random::BernoulliTensorDistribution<PhiloxRandom, OutputType, T>> philoxRandomDist(
            seed, offset, kParallelLimit);
        return philoxRandomDist.DistCompute(ctx, inputData, outputData, inputSize, outputSize);
    }
    random::PhiloxRandomDist<random::BernoulliScalarDistribution<PhiloxRandom, OutputType, T>> philoxRandomDist(
        seed, offset, kParallelLimit);
    return philoxRandomDist.DistCompute(ctx, inputData, outputData, inputSize, outputSize);
}

template <typename T>
uint32_t RandomBernoulliCpuKernel::DoCompute(const CpuKernelContext& ctx, const Tensor* input, Tensor* output)
{
    Tensor* seedTensor = ctx.Input(kInputSeedIndex);
    KERNEL_CHECK_NULLPTR(seedTensor, KERNEL_STATUS_PARAM_INVALID, "Get input failed");
    Tensor* offsetTensor = ctx.Input(kInputOffsetIndex);
    KERNEL_CHECK_NULLPTR(offsetTensor, KERNEL_STATUS_PARAM_INVALID, "Get input failed");
    auto seedDataType = seedTensor->GetDataType();
    auto offsetDataType = offsetTensor->GetDataType();

    int64_t seed = -1;
    int64_t offset = 0;

    if (seedDataType != DT_INT64) {
        KERNEL_LOG_ERROR("Data type not support[%s].", DTypeStr(seedDataType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    seed = *(static_cast<int64_t*>(seedTensor->GetData()));

    if (offsetDataType != DT_INT64) {
        KERNEL_LOG_ERROR("Data type not support[%s].", DTypeStr(offsetDataType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    offset = *(static_cast<int64_t*>(offsetTensor->GetData()));

    if (seed == -1 && offset == 0) {
        seed = static_cast<int64_t>(random::New64());
        offset = static_cast<int64_t>(random::New64());
    }

    auto inputSize = input->NumElements();
    const T* inputData = reinterpret_cast<const T*>(input->GetData());
    auto outputSize = output->NumElements();
    DataType outputDtype = DT_FLOAT; // Default output dtype.
    AttrValue* dtypeAttr = ctx.GetAttr("dtype");
    if (dtypeAttr != nullptr) {
        outputDtype = static_cast<DataType>(dtypeAttr->GetDataType());
    }

    // Choose random data generation function according to outputDtype.
    switch (outputDtype) {
        case DT_INT8:
            return DistComputeByOutputType<T, int8_t>(ctx, inputData, inputSize, seed, offset,
                                                      reinterpret_cast<int8_t*>(output->GetData()), outputSize);
        case DT_UINT8:
            return DistComputeByOutputType<T, uint8_t>(ctx, inputData, inputSize, seed, offset,
                                                       reinterpret_cast<uint8_t*>(output->GetData()), outputSize);
        case DT_INT16:
            return DistComputeByOutputType<T, int16_t>(ctx, inputData, inputSize, seed, offset,
                                                       reinterpret_cast<int16_t*>(output->GetData()), outputSize);
        case DT_UINT16:
            return DistComputeByOutputType<T, uint16_t>(ctx, inputData, inputSize, seed, offset,
                                                        reinterpret_cast<uint16_t*>(output->GetData()), outputSize);
        case DT_INT32:
            return DistComputeByOutputType<T, int32_t>(ctx, inputData, inputSize, seed, offset,
                                                       reinterpret_cast<int32_t*>(output->GetData()), outputSize);
        case DT_UINT32:
            return DistComputeByOutputType<T, uint32_t>(ctx, inputData, inputSize, seed, offset,
                                                        reinterpret_cast<uint32_t*>(output->GetData()), outputSize);
        case DT_INT64:
            return DistComputeByOutputType<T, int64_t>(ctx, inputData, inputSize, seed, offset,
                                                       reinterpret_cast<int64_t*>(output->GetData()), outputSize);
        case DT_UINT64:
            return DistComputeByOutputType<T, uint64_t>(ctx, inputData, inputSize, seed, offset,
                                                        reinterpret_cast<uint64_t*>(output->GetData()), outputSize);
        case DT_BOOL:
            return DistComputeByOutputType<T, bool>(ctx, inputData, inputSize, seed, offset,
                                                    reinterpret_cast<bool*>(output->GetData()), outputSize);
        case DT_FLOAT16:
            return DistComputeByOutputType<T, Eigen::half>(
                ctx, inputData, inputSize, seed, offset, reinterpret_cast<Eigen::half*>(output->GetData()), outputSize);
        case DT_FLOAT:
            return DistComputeByOutputType<T, float>(ctx, inputData, inputSize, seed, offset,
                                                     reinterpret_cast<float*>(output->GetData()), outputSize);
        case DT_DOUBLE:
            return DistComputeByOutputType<T, double>(ctx, inputData, inputSize, seed, offset,
                                                      reinterpret_cast<double*>(output->GetData()), outputSize);
        case DT_BFLOAT16:
            return DistComputeByOutputType<T, Eigen::bfloat16>(ctx, inputData, inputSize, seed, offset,
                                                               reinterpret_cast<Eigen::bfloat16*>(output->GetData()),
                                                               outputSize);
        default:
            KERNEL_LOG_ERROR("StatelessBernoulli kernel data type [%d] not support.", static_cast<int>(outputDtype));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_MATH_REGISTER_CPU_KERNELV2(kRandomBernoulli, RandomBernoulliCpuKernel);
} // namespace aicpu
