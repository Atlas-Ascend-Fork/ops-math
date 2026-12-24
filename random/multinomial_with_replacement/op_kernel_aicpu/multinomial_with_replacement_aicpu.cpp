/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "multinomial_with_replacement_aicpu.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "../../../common/inc/aicpu/philox_random_dist.h"
#include "../../../common/inc/aicpu/random_distributions.h"
#include "aicpu/math_aicpu_register.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const uint32_t kOutputNum = 1;
const uint32_t kInputNum = 3;
const char* const kMultinomialWithReplacement = "MultinomialWithReplacement";
const int32_t kInputSeedIndex = 1;
const int32_t kInputOffsetIndex = 2;
const int64_t kParallelDataNum = 100;
const int64_t kParallelDataNumMid = 200;
const int64_t kParallelLimit = 7 * 1024;
const double kEpsilon = std::numeric_limits<double>::epsilon();
const double kEnlargementRatio = 10;
} // namespace

namespace aicpu {
uint32_t MultinomialWithReplacementCpuKernel::Compute(CpuKernelContext& ctx)
{
    std::vector<std::string> attrNames = {"numsamples"};
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum, attrNames),
                        "MultinomialWithReplacement check input and output number failed.");
    Tensor* inputTensor = ctx.Input(0);
    Tensor* outputTensor = ctx.Output(0);
    auto inputDataType = inputTensor->GetDataType();
    uint32_t status = KERNEL_STATUS_OK;

    // Choose random data generation function according to dataType.
    switch (inputDataType) {
        case DT_FLOAT16:
            status = DoCompute<Eigen::half>(ctx, inputTensor, outputTensor);
            break;
        case DT_FLOAT:
            status = DoCompute<float>(ctx, inputTensor, outputTensor);
            break;
        case DT_DOUBLE:
            status = DoCompute<double>(ctx, inputTensor, outputTensor);
            break;
        case DT_BFLOAT16:
            status = DoCompute<Eigen::bfloat16>(ctx, inputTensor, outputTensor);
            break;
        default:
            KERNEL_LOG_ERROR("MultinomialWithReplacement kernel data type [%u] not support.", inputDataType);
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return status;
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::DoCompute(const CpuKernelContext& ctx, Tensor* input, Tensor* output)
{
    auto shape = input->GetTensorShape();
    auto dimNum = shape->GetDims();
    if (dimNum == 1) {
        batchSize_ = 1;
        numClasses_ = input->GetTensorShape()->GetDimSize(0);
    } else {
        numClasses_ = input->GetTensorShape()->GetDimSize(1);
        batchSize_ = input->GetTensorShape()->GetDimSize(0);
    }
    auto weights = reinterpret_cast<T*>(ctx.Input(0)->GetData());
    int64_t inputElementsNums = input->NumElements();
    for (int64_t i = 0; i < inputElementsNums; i++) {
        KERNEL_CHECK_FALSE((*(weights + i) >= static_cast<T>(0.0)), KERNEL_STATUS_PARAM_INVALID, "input must >= 0");
    }
    Tensor* seedTensor = ctx.Input(kInputSeedIndex);
    Tensor* offsetTensor = ctx.Input(kInputOffsetIndex);
    auto seedDataType = seedTensor->GetDataType();
    auto offsetDataType = offsetTensor->GetDataType();
    seed_ = -1;
    offset_ = 0;

    AttrValue* numsamplesAttr = ctx.GetAttr("numsamples");
    int64_t numSamples = numsamplesAttr->GetInt();
    AttrValue* replacementAttr = ctx.GetAttr("replacement");
    bool useReplacement = (replacementAttr == nullptr) ? false : (replacementAttr->GetBool());
    KERNEL_CHECK_FALSE((numSamples >= 0), KERNEL_STATUS_PARAM_INVALID,
                       "numsamples should be nonnegative, but got [%ld].", numSamples);
    KERNEL_CHECK_FALSE((numSamples <= numClasses_ || useReplacement), KERNEL_STATUS_PARAM_INVALID,
                       "the value of numsamples[%ld] must less or equal to the value of num_classes[%ld]", numSamples,
                       numClasses_);
    if (seedDataType != DT_INT64) {
        KERNEL_LOG_ERROR("Data type not support[%s].", DTypeStr(seedDataType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    seed_ = *(static_cast<int64_t*>(seedTensor->GetData()));
    if (offsetDataType != DT_INT64) {
        KERNEL_LOG_ERROR("Data type not support[%s].", DTypeStr(offsetDataType).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    offset_ = *(static_cast<int64_t*>(offsetTensor->GetData()));
    if (seed_ == -1 && offset_ == 0) {
        seed_ = static_cast<int64_t>(random::New64());
        offset_ = static_cast<int64_t>(random::New64());
    }

    int64_t inputSize = input->NumElements();
    T* inputData = reinterpret_cast<T*>(input->GetData());
    int64_t outputSize = output->NumElements();
    double minValue = std::numeric_limits<double>::min();
    for (int64_t i = 0; i < batchSize_; i++) {
        double weightSum = 0;
        auto rowStart = inputData + i * numClasses_;
        for (int64_t j = 0; j < numClasses_; ++j) {
            weightSum += static_cast<double>(*(rowStart + j));
        }
        KERNEL_CHECK_FALSE((weightSum > minValue), KERNEL_STATUS_PARAM_INVALID, "summary of input must > 0");
    }
    std::vector<T> randomData(outputSize);

    random::PhiloxRandomDist<random::UniformDistribution<PhiloxRandom, T>> philoxRandomDist(seed_, offset_,
                                                                                            kParallelLimit);
    philoxRandomDist.DistCompute(ctx, inputData, randomData.data(), inputSize, outputSize);
    auto result = ParaCompute<T>(ctx, randomData.data());
    if (result != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
        KERNEL_LOG_ERROR("do compute failed.");
        return KERNEL_STATUS_INNER_ERROR;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::ParaCompute(const CpuKernelContext& ctx, T* randomData)
{
    bool isFailed = false;
    if (batchSize_ >= kParallelDataNum) {
        uint32_t minCoreNum = 1;
        int64_t maxCoreNum = std::max(minCoreNum, CpuKernelUtils::GetCPUNum(ctx) - kResvCpuNum);

        if (batchSize_ <= kParallelDataNumMid) {
            maxCoreNum = std::min(maxCoreNum, static_cast<int64_t>(4)); // up to 4 cpu cores
        }

        if (maxCoreNum > batchSize_) {
            maxCoreNum = batchSize_;
        }

        auto shardUniform = [&](int64_t start, int64_t end) {
            MultinomialWithReplacementCompute<T>(ctx, start, end, randomData, isFailed);
        };

        KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, batchSize_, batchSize_ / maxCoreNum, shardUniform),
                            "MultinomialWithReplacement Compute failed.");
    } else {
        MultinomialWithReplacementCompute<T>(ctx, 0, batchSize_, randomData, isFailed);
    }
    if (isFailed) {
        return KERNEL_STATUS_INNER_ERROR;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
void MultinomialWithReplacementCpuKernel::MultinomialWithReplacementCompute(const CpuKernelContext& ctx, int64_t start,
                                                                            int64_t end, T* randomData, bool& isFailed)
{
    AttrValue* numsamplesAttr = ctx.GetAttr("numsamples");
    int64_t numSamples = numsamplesAttr->GetInt();
    AttrValue* replacementAttr = ctx.GetAttr("replacement");
    // Defensive enhancement: treat a missing attribute as the proto default false to avoid a null-pointer dereference.
    bool useReplacement = (replacementAttr == nullptr) ? false : (replacementAttr->GetBool());
    Tensor* outputTensor = ctx.Output(0);
    auto outputData = reinterpret_cast<int64_t*>(outputTensor->GetData());
    uint32_t result = static_cast<uint32_t>(KERNEL_STATUS_OK);
    if (useReplacement == true) {
        for (int64_t i = start; i < end; i++) {
            auto curOut = outputData + i * numSamples;
            result = TrueCompute<T>(ctx, numSamples, i, randomData, curOut);
            if (result != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
                isFailed = true;
                return;
            }
        }
    } else {
        for (int64_t i = start; i < end; i++) {
            auto curOut = outputData + i * numSamples;
            result = FalseCompute<T>(ctx, numSamples, i, randomData, curOut);
            if (result != static_cast<uint32_t>(KERNEL_STATUS_OK)) {
                isFailed = true;
                return;
            }
        }
    }
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::TrueCompute(const CpuKernelContext& ctx, int64_t numSamples, int64_t i,
                                                          T* randomData, int64_t* curOut)
{
    Tensor* inputTensor = ctx.Input(0);
    auto inputData = reinterpret_cast<T*>(inputTensor->GetData());
    std::unique_ptr<double[]> cumulativeDistribution(new (std::nothrow) double[numClasses_]);
    KERNEL_CHECK_NULLPTR(cumulativeDistribution, KERNEL_STATUS_INNER_ERROR,
                         "DoCompute: new cumulative_distribution_function failed");
    double runningTotal = 0;
    auto rowStart = inputData + i * numClasses_;
    auto randomValues = randomData + i * numSamples;
    for (int64_t j = 0; j < numClasses_; ++j) {
        cumulativeDistribution[j] = static_cast<double>(*(rowStart + j));
    }
    for (int64_t j = 0; j < numClasses_; ++j) {
        if (cumulativeDistribution[j] != 0.0) {
            runningTotal += cumulativeDistribution[j];
            cumulativeDistribution[j] = runningTotal;
        }
    }
    for (int64_t j = 0; j < numSamples; j++) {
        double randomValue = static_cast<double>(*(randomValues + j));
        double target = randomValue * runningTotal;
        double searchBound = runningTotal;
        double* upperBound = &searchBound;
        for (int64_t k = 0; k < numClasses_; k++) {
            if (cumulativeDistribution[k] >= target && cumulativeDistribution[k] <= *upperBound) {
                *upperBound = cumulativeDistribution[k];
            }
        }
        for (int64_t k = 0; k < numClasses_; k++) {
            if (*upperBound == cumulativeDistribution[k]) {
                *curOut = k;
                break;
            }
        }
        curOut = curOut + 1;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t MultinomialWithReplacementCpuKernel::FalseCompute(const CpuKernelContext& ctx, int64_t numSamples, int64_t i,
                                                           T* randomData, int64_t* curOut)
{
    std::unique_ptr<double[]> cumulativeDistribution(new (std::nothrow) double[numClasses_]);
    KERNEL_CHECK_NULLPTR(cumulativeDistribution, KERNEL_STATUS_INNER_ERROR,
                         "DoCompute: new cumulative_distribution_function failed");
    std::unique_ptr<T[]> weight(new (std::nothrow) T[numClasses_]);
    KERNEL_CHECK_NULLPTR(weight, KERNEL_STATUS_INNER_ERROR, "DoCompute: new weight failed");
    Tensor* inputTensor = ctx.Input(0);
    auto inputData = reinterpret_cast<T*>(inputTensor->GetData());
    auto rowStart = inputData + i * numClasses_;
    auto randomValues = randomData + i * numSamples;
    double runningTotal = 0;
    int64_t zeroCount = 0;
    std::unique_ptr<int64_t[]> zeroIndices(new (std::nothrow) int64_t[numClasses_]);
    KERNEL_CHECK_NULLPTR(zeroIndices, KERNEL_STATUS_INNER_ERROR, "DoCompute: new zero_data failed");
    for (int64_t j = 0; j < numClasses_; ++j) {
        cumulativeDistribution[j] = static_cast<double>(*(rowStart + j));
        weight[j] = *(rowStart + j);
    }
    for (int64_t j = 0; j < numClasses_; ++j) {
        if (cumulativeDistribution[j] != 0.0) {
            runningTotal += cumulativeDistribution[j];
            cumulativeDistribution[j] = runningTotal;
        } else {
            zeroIndices[zeroCount] = j;
            zeroCount = zeroCount + 1;
        }
    }
    for (int64_t j = 0; j < numSamples; j++) {
        double randomValue = static_cast<double>(*(randomValues + j));
        double target = randomValue * runningTotal;
        if (std::abs(target) < kEnlargementRatio * kEpsilon) {
            target = kEnlargementRatio * kEpsilon;
        }
        double searchBound = runningTotal;
        double* upperBound = &searchBound;
        if (j < numClasses_ - zeroCount) {
            for (int64_t k = 0; k < numClasses_; k++) {
                if (cumulativeDistribution[k] >= target && cumulativeDistribution[k] <= *upperBound) {
                    *upperBound = cumulativeDistribution[k];
                }
            }
            for (int64_t k = 0; k < numClasses_; k++) {
                if (*upperBound == cumulativeDistribution[k]) {
                    *curOut = k;
                    break;
                }
            }
            int64_t chosenIndex = *curOut;
            weight[chosenIndex] = static_cast<T>(0.0);
            runningTotal = 0.0;
            for (int64_t t = 0; t < numClasses_; t++) {
                cumulativeDistribution[t] = static_cast<double>(weight[t]);
            }
            for (int64_t t = 0; t < numClasses_; t++) {
                if (cumulativeDistribution[t] != 0.0) {
                    runningTotal += cumulativeDistribution[t];
                    cumulativeDistribution[t] = runningTotal;
                }
            }
            curOut = curOut + 1;
        } else {
            *curOut = zeroIndices[j - numClasses_ + zeroCount];
            curOut = curOut + 1;
        }
    }
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kMultinomialWithReplacement, MultinomialWithReplacementCpuKernel);
} // namespace aicpu
