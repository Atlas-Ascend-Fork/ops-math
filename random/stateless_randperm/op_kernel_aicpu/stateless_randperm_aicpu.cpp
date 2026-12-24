/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stateless_randperm_aicpu.h"

#include <algorithm>
#include <limits>
#include <random>
#include <vector>

#include "Eigen/Core"
#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* const kStatelessRandperm = "StatelessRandperm";
const int32_t kInputNIndex = 0;
const int32_t kInputSeedIndex = 1;
const int32_t kInputOffsetIndex = 2;
constexpr int64_t kParallelDataNums = 7 * 1024;

std::mt19937_64* InitRngWithRandomSeed()
{
    std::random_device device("/dev/urandom");
    return new std::mt19937_64(device());
}
} // namespace

namespace aicpu {
uint32_t StatelessRandpermCpuKernel::Compute(CpuKernelContext& ctx)
{
    // Validate the attributes.
    KERNEL_HANDLE_ERROR(StatelessRandpermCheck(ctx), "[%s] check params failed.", kStatelessRandperm);
    DataType dataType = DT_INT64; // Default data type.
    AttrValue* dtypeAttr = ctx.GetAttr("dtype");
    if (dtypeAttr != nullptr) {
        dataType = static_cast<DataType>(dtypeAttr->GetDataType());
    }
    Tensor* output = ctx.Output(0);
    KERNEL_CHECK_NULLPTR(output, KERNEL_STATUS_PARAM_INVALID, "Get output failed");
    // Choose random data generation function according to dataType.
    switch (dataType) {
        case DT_INT64:
            return ComputeAndCheck<int64_t>(ctx, output);
        case DT_DOUBLE:
            return ComputeAndCheck<double>(ctx, output);
        case DT_FLOAT:
            return ComputeAndCheck<float>(ctx, output);
        case DT_INT32:
            return ComputeAndCheck<int32_t>(ctx, output);
        case DT_INT16:
            return ComputeAndCheck<int16_t>(ctx, output);
        case DT_INT8:
            return ComputeAndCheck<int8_t>(ctx, output);
        case DT_UINT8:
            return ComputeAndCheck<uint8_t>(ctx, output);
        case DT_FLOAT16: {
            uint32_t result = Fp16Generate(ctx, output);
            if (result != KERNEL_STATUS_OK) {
                KERNEL_LOG_ERROR("StatelessRandperm kernel compute failed.");
            }
            return result;
        }
        case DT_BFLOAT16: {
            uint32_t result = BF16Generate(ctx, output);
            if (result != KERNEL_STATUS_OK) {
                KERNEL_LOG_ERROR("StatelessRandperm kernel compute failed.");
            }
            return result;
        }
        default:
            KERNEL_LOG_ERROR("StatelessRandperm kernel data type [%u] not support.", dataType);
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t StatelessRandpermCpuKernel::ComputeAndCheck(CpuKernelContext& ctx, Tensor* output)
{
    uint32_t result = Generate<T>(ctx, output);
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("StatelessRandperm kernel compute failed.");
    }
    return result;
}

// Validate the n input and the layout attribute.
uint32_t StatelessRandpermCpuKernel::StatelessRandpermCheck(CpuKernelContext& ctx)
{
    Tensor* nTensor = ctx.Input(kInputNIndex);
    KERNEL_CHECK_NULLPTR(nTensor, KERNEL_STATUS_PARAM_INVALID, "Get n input failed");
    int64_t nData = *(static_cast<int64_t*>(nTensor->GetData()));
    KERNEL_CHECK_FALSE((nData >= 0), KERNEL_STATUS_PARAM_INVALID, "Input [n] data must >= 0.");
    AttrValue* layoutAttr = ctx.GetAttr("layout");
    if (layoutAttr != nullptr) {
        int64_t layout = layoutAttr->GetInt();
        KERNEL_CHECK_FALSE((layout >= 0), KERNEL_STATUS_PARAM_INVALID, "Attr [layout] data must be positive or 0.");
    }
    return KERNEL_STATUS_OK;
}

template <typename T1>
uint32_t StatelessRandpermCpuKernel::Generate(CpuKernelContext& ctx, Tensor* output)
{
    auto outputNums = ctx.Output(0)->NumElements();
    auto outputData = reinterpret_cast<T1*>(output->GetData());
    auto maxData = std::numeric_limits<T1>::max();
    Tensor* nTensor = ctx.Input(kInputNIndex);
    KERNEL_CHECK_NULLPTR(nTensor, KERNEL_STATUS_PARAM_INVALID, "Get n input failed");
    Tensor* seedTensor = ctx.Input(kInputSeedIndex);
    KERNEL_CHECK_NULLPTR(seedTensor, KERNEL_STATUS_PARAM_INVALID, "Get seed input failed");
    Tensor* offsetTensor = ctx.Input(kInputOffsetIndex);
    KERNEL_CHECK_NULLPTR(offsetTensor, KERNEL_STATUS_PARAM_INVALID, "Get offset input failed");
    auto seedDataType = seedTensor->GetDataType();
    auto offsetDataType = offsetTensor->GetDataType();
    int64_t seed = -1;
    int64_t offset = 0;
    std::random_device randomDevice;
    if (seedDataType != DT_INT64) {
        KERNEL_LOG_ERROR("Data type of seed not support[%s].", DTypeStr(seedDataType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    int64_t nData = *(static_cast<int64_t*>(nTensor->GetData()));
    seed = *(static_cast<int64_t*>(seedTensor->GetData()));
    if (offsetDataType != DT_INT64) {
        KERNEL_LOG_ERROR("Data type of offset not support[%s].", DTypeStr(offsetDataType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    offset = *(static_cast<int64_t*>(offsetTensor->GetData()));
    if (seed == -1 && offset == 0) {
        seed = static_cast<int64_t>(StatelessRandpermCpuKernel::New64());
        offset = static_cast<int64_t>(StatelessRandpermCpuKernel::New64());
    }
    int64_t finalSeed = (offset != 0) ? offset : ((seed != -1) ? seed : static_cast<int64_t>(randomDevice()));
    std::vector<T1> permutation;
    std::mt19937_64 generator(finalSeed);
    if (nData <= maxData) {
        for (int64_t i = 0; i < nData; i++) {
            permutation.push_back(static_cast<T1>(i));
        }
        std::shuffle(permutation.begin(), permutation.end(), generator);
        if (outputNums <= kParallelDataNums) {
            for (int64_t j = 0; j < outputNums; j++) {
                *(outputData + j) = permutation.at(j);
            }
        } else {
            uint32_t minCoreNum = 1;
            int64_t maxCoreNum = std::max(minCoreNum, CpuKernelUtils::GetCPUNum(ctx));
            if (maxCoreNum > outputNums) {
                maxCoreNum = outputNums;
            }
            auto shardStatelessRandperm = [&](size_t start, size_t end) {
                for (size_t j = start; j < end; j++) {
                    *(outputData + j) = permutation[j];
                }
            };
            KERNEL_HANDLE_ERROR(
                CpuKernelUtils::ParallelFor(ctx, outputNums, outputNums / maxCoreNum, shardStatelessRandperm),
                "Randperm compute failed.");
        }
    }
    return KERNEL_STATUS_OK;
}

uint64_t StatelessRandpermCpuKernel::New64()
{
    static std::mt19937_64* const rng = InitRngWithRandomSeed();
    return (*rng)();
}

uint32_t StatelessRandpermCpuKernel::Fp16Generate(CpuKernelContext& ctx, Tensor* output)
{
    auto outputNums = ctx.Output(0)->NumElements();
    auto outputData = reinterpret_cast<Eigen::half*>(output->GetData());
    Tensor* nTensor = ctx.Input(kInputNIndex);
    KERNEL_CHECK_NULLPTR(nTensor, KERNEL_STATUS_PARAM_INVALID, "Get n input failed");
    Tensor* seedTensor = ctx.Input(kInputSeedIndex);
    KERNEL_CHECK_NULLPTR(seedTensor, KERNEL_STATUS_PARAM_INVALID, "Get seed input failed");
    Tensor* offsetTensor = ctx.Input(kInputOffsetIndex);
    KERNEL_CHECK_NULLPTR(offsetTensor, KERNEL_STATUS_PARAM_INVALID, "Get offset input failed");
    int64_t seed = -1;
    int64_t offset = 0;
    std::random_device randomDevice;
    int64_t nData = *(static_cast<int64_t*>(nTensor->GetData()));
    seed = *(static_cast<int64_t*>(seedTensor->GetData()));
    offset = *(static_cast<int64_t*>(offsetTensor->GetData()));
    // The canndev source expression (seed != 0 || seed != -1) is always true; keep the original semantics:
    // use offset when it is non-zero, otherwise use seed.
    int64_t finalSeed = (offset != 0) ? offset :
                                        ((seed != 0 || seed != -1) ? seed : static_cast<int64_t>(randomDevice()));
    std::mt19937_64 generator(finalSeed);
    std::vector<float> permutation;
    for (int64_t i = 0; i < nData; i++) {
        permutation.push_back(static_cast<float>(i));
    }
    std::shuffle(permutation.begin(), permutation.end(), generator);
    for (int64_t j = 0; j < outputNums; j++) {
        *(outputData + j) = static_cast<Eigen::half>(permutation[j]);
    }
    return KERNEL_STATUS_OK;
}

uint32_t StatelessRandpermCpuKernel::BF16Generate(CpuKernelContext& ctx, Tensor* output)
{
    auto outputNums = ctx.Output(0)->NumElements();
    auto outputData = reinterpret_cast<Eigen::bfloat16*>(output->GetData());
    Tensor* nTensor = ctx.Input(kInputNIndex);
    KERNEL_CHECK_NULLPTR(nTensor, KERNEL_STATUS_PARAM_INVALID, "Get n input failed");
    Tensor* seedTensor = ctx.Input(kInputSeedIndex);
    KERNEL_CHECK_NULLPTR(seedTensor, KERNEL_STATUS_PARAM_INVALID, "Get seed input failed");
    Tensor* offsetTensor = ctx.Input(kInputOffsetIndex);
    KERNEL_CHECK_NULLPTR(offsetTensor, KERNEL_STATUS_PARAM_INVALID, "Get offset input failed");
    int64_t seed = -1;
    int64_t offset = 0;
    std::random_device randomDevice;
    int64_t nData = *(static_cast<int64_t*>(nTensor->GetData()));
    seed = *(static_cast<int64_t*>(seedTensor->GetData()));
    offset = *(static_cast<int64_t*>(offsetTensor->GetData()));
    // The canndev source expression (seed != 0 || seed != -1) is always true; keep the original semantics:
    // use offset when it is non-zero, otherwise use seed.
    int64_t finalSeed = (offset != 0) ? offset :
                                        ((seed != 0 || seed != -1) ? seed : static_cast<int64_t>(randomDevice()));
    std::mt19937_64 generator(finalSeed);
    std::vector<float> permutation;
    for (int64_t i = 0; i < nData; i++) {
        permutation.push_back(static_cast<float>(i));
    }
    std::shuffle(permutation.begin(), permutation.end(), generator);
    for (int64_t j = 0; j < outputNums; j++) {
        *(outputData + j) = static_cast<Eigen::bfloat16>(permutation[j]);
    }
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kStatelessRandperm, StatelessRandpermCpuKernel);
} // namespace aicpu
