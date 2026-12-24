/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "multinomial_alias_draw_aicpu.h"

#include <cstdlib>

#include "aicpu/math_aicpu_register.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 2;
const int32_t kRemainder = 10000;
const double kRandomDivisor = 10000.0;
const char* const kMultinomialAliasDraw = "MultinomialAliasDraw";
} // namespace

namespace aicpu {
uint32_t MultinomialAliasDrawCpuKernel::Compute(CpuKernelContext& ctx)
{
    // Check params.
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                        "MultinomialAliasDraw check input and output number failed.");
    KERNEL_HANDLE_ERROR(MultinomialAliasDrawParamCheck(ctx), "MultinomialAliasDraw check params failed.");
    auto dataType = ctx.Input(0)->GetDataType();
    switch (dataType) {
        case DT_FLOAT:
            return ComputeAndCheck<float>(ctx);
        case DT_DOUBLE:
            return ComputeAndCheck<double>(ctx);
        default:
            KERNEL_LOG_ERROR("MultinomialAliasDraw kernel data type [%s] not support.", DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t MultinomialAliasDrawCpuKernel::ComputeAndCheck(const CpuKernelContext& ctx)
{
    uint32_t result = MultinomialAliasDrawCompute<T>(ctx);
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("MultinomialAliasDraw kernel compute failed.");
    }
    return result;
}

uint32_t MultinomialAliasDrawCpuKernel::MultinomialAliasDrawParamCheck(const CpuKernelContext& ctx)
{
    // The non-null of input and output has been verified in NormalCheck.
    Tensor* q = ctx.Input(0);
    Tensor* j = ctx.Input(1);
    Tensor* y = ctx.Output(0);
    AttrValue* numSamplesAttr = ctx.GetAttr("num_samples");
    auto numSamples = (numSamplesAttr == nullptr) ? -1 : (numSamplesAttr->GetInt());
    DataType qType = q->GetDataType();
    DataType jType = j->GetDataType();
    KERNEL_CHECK_FALSE((qType == DT_FLOAT || qType == DT_DOUBLE), KERNEL_STATUS_PARAM_INVALID,
                       "The data type of q need be DT_FLOAT or DT_DOUBLE.");
    KERNEL_CHECK_FALSE((jType == DT_INT64), KERNEL_STATUS_PARAM_INVALID, "The data type of j need be DT_INT64.");
    KERNEL_CHECK_FALSE((numSamples > 0), KERNEL_STATUS_PARAM_INVALID,
                       "The number of num_samples should be greater than 0.");
    auto inputQShape = q->GetTensorShape();
    KERNEL_CHECK_FALSE(inputQShape->GetDims() == 1, KERNEL_STATUS_PARAM_INVALID, "Input q must be 1D.");
    auto inputJShape = j->GetTensorShape();
    KERNEL_CHECK_FALSE(inputJShape->GetDims() == 1, KERNEL_STATUS_PARAM_INVALID, "Input j must be 1D.");
    int64_t dataQNum = ctx.Input(0)->NumElements();
    int64_t dataJNum = ctx.Input(1)->NumElements();
    KERNEL_CHECK_FALSE((dataQNum == dataJNum), KERNEL_STATUS_PARAM_INVALID,
                       "The input data number of j need be equal to data number q.");
    KERNEL_CHECK_FALSE((dataQNum > 0), KERNEL_STATUS_PARAM_INVALID, "The number of q elements must not be 0.");
    KERNEL_LOG_DEBUG("MultinomialAliasDrawCpuKernel[%s], input0: size[%lu];"
                     "input1: size[%lu], output: size[%lu]",
                     ctx.GetOpType().c_str(), q->GetDataSize(), j->GetDataSize(), y->GetDataSize());
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t MultinomialAliasDrawCpuKernel::MultinomialAliasDrawCompute(const CpuKernelContext& ctx)
{
    int64_t dataNum = ctx.Input(0)->NumElements();
    auto qData = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    auto jData = reinterpret_cast<int64_t*>(ctx.Input(1)->GetData());
    int numSamples = static_cast<int>(ctx.GetAttr("num_samples")->GetInt());
    AttrValue* seedAttr = ctx.GetAttr("seed");
    int64_t seed = (seedAttr == nullptr) ? 0 : (seedAttr->GetInt());
    auto outputData = reinterpret_cast<int64_t*>(ctx.Output(0)->GetData());
    srand(static_cast<uint64_t>(seed));
    for (int i = 0; i < numSamples; i++) {
        int classIndex = static_cast<int>(rand() % dataNum);
        double uniformValue = (rand() % kRemainder) / kRandomDivisor;
        if (uniformValue < *(qData + classIndex)) {
            *(outputData + i) = classIndex;
        } else {
            *(outputData + i) = *(jData + classIndex);
        }
    }
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kMultinomialAliasDraw, MultinomialAliasDrawCpuKernel);
} // namespace aicpu
