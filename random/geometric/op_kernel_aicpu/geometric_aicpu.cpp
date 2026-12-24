/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "geometric_aicpu.h"

#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "Eigen/Core"
#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kInputNum = 1;
const uint32_t kOutputNum = 1;
const char* const kGeometric = "Geometric";
const double kPAttrDefault = 0.5;
} // namespace

namespace aicpu {
template <typename T>
uint32_t GeometricCpuKernel::DoCompute(const CpuKernelContext& ctx)
{
    auto inputTensor = ctx.Input(0);
    auto inputTensorShape = inputTensor->GetTensorShape();
    auto outputTensor = ctx.Output(0);
    auto outputY = reinterpret_cast<T*>(outputTensor->GetData());
    AttrValue* pAttr = ctx.GetAttr("p");
    p_ = (pAttr == nullptr) ? static_cast<float>(kPAttrDefault) : (pAttr->GetFloat());
    // Read the seed attribute declared in the proto, defaulting to 0 when absent.
    AttrValue* seedAttr = ctx.GetAttr("seed");
    seed_ = (seedAttr == nullptr) ? 0 : (seedAttr->GetInt());
    srand(static_cast<uint32_t>(seed_));
    KERNEL_LOG_DEBUG("%s Attr[p] value[%f]", kGeometric, p_);
    std::vector<int64_t> xDimSize;
    for (int32_t j = 0; j < inputTensorShape->GetDims(); j++) {
        xDimSize.push_back(inputTensorShape->GetDimSize(j));
    }
    int64_t xDataSize = 1;
    for (size_t j = 0; j < xDimSize.size(); j++) {
        xDataSize *= xDimSize[j];
    }
    // Compute 1 - p_ in double precision to avoid rounding 1 - p_ to 1 in float and rejecting a valid small p.
    const double logOneMinusP = std::log1p(-static_cast<double>(p_));
    // Defensive guard: log1p is 0 when p_ is 0, avoiding division by zero (ExtraParamCheck already ensures p_ > 0).
    if (logOneMinusP == 0) {
        KERNEL_LOG_ERROR("The value of p is too small to sample, but got: [%f]", p_);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    for (int64_t j = 0; j < xDataSize; j++) {
        double pV = static_cast<double>(rand()) / static_cast<double>(RAND_MAX);
        long sampleValue = static_cast<int>(std::log(1 - pV) / logOneMinusP) + 1;
        *(outputY + j) = static_cast<T>(sampleValue);
    }
    return KERNEL_STATUS_OK;
}

uint32_t GeometricCpuKernel::Compute(CpuKernelContext& ctx)
{
    std::vector<std::string> attrNames = {"p"};
    uint32_t result = KERNEL_STATUS_OK;
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum, attrNames), "Geometric check params failed.");
    KERNEL_HANDLE_ERROR(ExtraParamCheck(ctx), "Geometric check params failed.");
    DataType inputDataType = ctx.Input(0)->GetDataType();
    KERNEL_LOG_DEBUG("%s op input[x] data type is [%s].", kGeometric, DTypeStr(inputDataType).c_str());
    switch (inputDataType) {
        case DT_FLOAT16:
            result = DoCompute<Eigen::half>(ctx);
            break;
        case DT_FLOAT:
            result = DoCompute<float>(ctx);
            break;
        default:
            KERNEL_LOG_ERROR("Geometric kernel data type [%s] not support.", DTypeStr(inputDataType).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
    if (result != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

uint32_t GeometricCpuKernel::ExtraParamCheck(const CpuKernelContext& ctx)
{
    DataType xType = ctx.Input(0)->GetDataType();
    KERNEL_CHECK_FALSE((xType == DT_FLOAT || xType == DT_FLOAT16), KERNEL_STATUS_PARAM_INVALID,
                       "The data type of [x] need be DT_FLOAT or DT_FLOAT16.");
    AttrValue* pAttr = ctx.GetAttr("p");
    p_ = (pAttr == nullptr) ? static_cast<float>(kPAttrDefault) : (pAttr->GetFloat());
    KERNEL_CHECK_FALSE((p_ < 1 && p_ > 0), KERNEL_STATUS_PARAM_INVALID,
                       "The value of p must be in the range of(0, 1), but got: [%f]", p_);
    auto input0DataSize = ctx.Input(0)->GetDataSize();
    auto outputDataSize = ctx.Output(0)->GetDataSize();
    KERNEL_CHECK_FALSE((input0DataSize == outputDataSize), KERNEL_STATUS_PARAM_INVALID,
                       "The data size of input0 [%ld] need be same with output0 [%ld].", input0DataSize,
                       outputDataSize);
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kGeometric, GeometricCpuKernel);
} // namespace aicpu
