/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "multinomial_alias_setup_aicpu.h"

#include <stack>

#include "aicpu/math_aicpu_register.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 2;
const uint32_t kInputNum = 1;
const char* const kMultinomialAliasSetup = "MultinomialAliasSetup";
const double kZero = 0.;
} // namespace

namespace aicpu {
uint32_t MultinomialAliasSetupCpuKernel::Compute(CpuKernelContext& ctx)
{
    // Check params.
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum),
                        "MultinomialAliasSetup check input and output number failed.");
    KERNEL_HANDLE_ERROR(MultinomialAliasSetupParamCheck(ctx), "MultinomialAliasSetup check params failed.");
    auto dataType = ctx.Input(0)->GetDataType();
    switch (dataType) {
        case DT_FLOAT:
            return ComputeAndCheck<float>(ctx);
        case DT_DOUBLE:
            return ComputeAndCheck<double>(ctx);
        default:
            KERNEL_LOG_ERROR("MultinomialAliasSetup kernel data type [%s] not support.", DTypeStr(dataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t MultinomialAliasSetupCpuKernel::ComputeAndCheck(const CpuKernelContext& ctx)
{
    uint32_t result = MultinomialAliasSetupCompute<T>(ctx);
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("MultinomialAliasSetup kernel compute failed.");
    }
    return result;
}

uint32_t MultinomialAliasSetupCpuKernel::MultinomialAliasSetupParamCheck(const CpuKernelContext& ctx)
{
    // The non-null of input and output has been verified in NormalCheck.
    Tensor* probs = ctx.Input(0);
    auto probsShape = probs->GetTensorShape();
    KERNEL_CHECK_FALSE(probsShape->GetDims() == 1, KERNEL_STATUS_PARAM_INVALID, "Input must be 1D.");
    DataType probsType = probs->GetDataType();
    KERNEL_CHECK_FALSE((probsType == DT_FLOAT || probsType == DT_DOUBLE), KERNEL_STATUS_PARAM_INVALID,
                       "The data type of probs need be DT_FLOAT or DT_DOUBLE.");
    int64_t dataNum = ctx.Input(0)->NumElements();
    if (probsType == DT_DOUBLE) {
        auto probsData = reinterpret_cast<double*>(ctx.Input(0)->GetData());
        for (int64_t i = 0; i < dataNum; i++) {
            KERNEL_CHECK_FALSE((*(probsData + i)) >= kZero, KERNEL_STATUS_PARAM_INVALID,
                               "probs[%ld] must be at least more than 0.", i);
        }
    } else {
        auto probsData = reinterpret_cast<float*>(ctx.Input(0)->GetData());
        for (int64_t i = 0; i < dataNum; i++) {
            KERNEL_CHECK_FALSE((*(probsData + i)) >= kZero, KERNEL_STATUS_PARAM_INVALID,
                               "probs[%ld] must be at least more than 0.", i);
        }
    }
    KERNEL_LOG_DEBUG("MultinomialAliasSetupCpuKernel[%s], probs: size[%ld];", ctx.GetOpType().c_str(), dataNum);
    return KERNEL_STATUS_OK;
}

template <typename T>
void MultinomialAliasSetupCpuKernel::MultinomialAliasSetupCal(const CpuKernelContext& ctx, std::vector<T>& accept,
                                                              std::vector<int64_t>& alias, double& maxValue)
{
    int64_t dataNum = ctx.Input(0)->NumElements();
    std::vector<T> areaRatio;
    std::stack<int64_t> large;
    std::stack<int64_t> small;
    int64_t largeIndex = -1;
    int64_t smallIndex = -1;

    auto probsData = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    for (int64_t i = 0; i < dataNum; i++) {
        areaRatio.push_back((*(probsData + i)) * dataNum);
    }
    for (int64_t i = 0; i < dataNum; i++) {
        if (areaRatio[i] > 1.0) {
            large.push(i);
        } else {
            small.push(i);
        }
    }
    while (!large.empty() && !small.empty()) {
        smallIndex = small.top();
        small.pop();
        largeIndex = large.top();
        large.pop();
        accept[smallIndex] = areaRatio[smallIndex];
        alias[smallIndex] = largeIndex;
        areaRatio[largeIndex] = areaRatio[largeIndex] + areaRatio[smallIndex] - 1;
        if (areaRatio[largeIndex] < 1) {
            small.push(largeIndex);
        } else {
            large.push(largeIndex);
        }
    }
    while (!large.empty()) {
        largeIndex = large.top();
        large.pop();
        if (areaRatio[largeIndex] > maxValue) {
            maxValue = areaRatio[largeIndex];
        }
        accept[largeIndex] = 1;
    }
    while (!small.empty()) {
        smallIndex = small.top();
        small.pop();
        accept[smallIndex] = 1;
    }
}

template <typename T>
uint32_t MultinomialAliasSetupCpuKernel::MultinomialAliasSetupCompute(const CpuKernelContext& ctx)
{
    int64_t dataNum = ctx.Input(0)->NumElements();
    auto outJ = reinterpret_cast<int64_t*>(ctx.Output(0)->GetData());
    auto outQ = reinterpret_cast<T*>(ctx.Output(1)->GetData());
    std::vector<T> accept(dataNum, -1);
    std::vector<int64_t> alias(dataNum, -1);
    double maxValue = -1;
    MultinomialAliasSetupCal(ctx, accept, alias, maxValue);
    if (maxValue > 1) {
        for (int64_t i = 0; i < dataNum; i++) {
            if (accept[i] < 1) {
                accept[i] /= static_cast<T>(maxValue);
            }
            *(outJ + i) = alias[i];
            *(outQ + i) = accept[i];
        }
    } else {
        for (int64_t i = 0; i < dataNum; i++) {
            *(outJ + i) = alias[i];
            *(outQ + i) = accept[i];
        }
    }
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kMultinomialAliasSetup, MultinomialAliasSetupCpuKernel);
} // namespace aicpu
