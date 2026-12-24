/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * The code snippet comes from Huawei's open-source Ascend project, the original license notice is kept below.
 */
/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2021. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#ifndef AI_CPU_PHILOX_RANDOM_DIS_H
#define AI_CPU_PHILOX_RANDOM_DIS_H

#include <algorithm>
#include "random_utils.h"
#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "kernel_util.h"
#include "philox_random.h"
namespace aicpu {
namespace random {
template <class Distribution, typename T1, typename T2>
void FillTaskScalarInput(Distribution dist, PhiloxRandom gen, T1* input, T2* output, int64_t outputSize,
                         int32_t groupSize, bool* ptrFlag, int64_t startGroup, int64_t limitGroup)
{
    gen.Skip(static_cast<uint64_t>(startGroup));
    int64_t offset = startGroup * groupSize;
    int64_t fullGroup = std::min(limitGroup, outputSize / groupSize);
    for (int64_t index = startGroup; index < fullGroup; index++) {
        dist(&gen, input, output + offset, groupSize, ptrFlag);
        offset += groupSize;
    }
    if (fullGroup < limitGroup) {
        int64_t remainingSize = outputSize - fullGroup * groupSize;
        dist(&gen, input, output + offset, remainingSize, ptrFlag);
    }
}

template <class Distribution, typename T1, typename T2>
void FillTaskTensorInput(Distribution dist, PhiloxRandom gen, T1* input, T2* output, int64_t outputSize,
                         int32_t groupSize, bool* ptrFlag, int64_t startGroup, int64_t limitGroup)
{
    gen.Skip(static_cast<uint64_t>(startGroup));
    int64_t offset = startGroup * groupSize;
    int64_t fullGroup = std::min(limitGroup, outputSize / groupSize);
    for (int64_t index = startGroup; index < fullGroup; index++) {
        dist(&gen, input + offset, output + offset, groupSize, ptrFlag);
        offset += groupSize;
    }
    if (fullGroup < limitGroup) {
        int64_t remainingSize = outputSize - fullGroup * groupSize;
        dist(&gen, input + offset, output + offset, remainingSize, ptrFlag);
    }
}

template <typename Distribution>
class PhiloxRandomDist {
public:
    PhiloxRandomDist(int64_t seed, int64_t offset, int64_t parallelLimit) : generator_(seed, offset)
    {
        parallelDataNumSameShape_ = parallelLimit;
    }

    PhiloxRandomDist(PhiloxRandom::ResultType& counter, PhiloxRandom::Key& key, int64_t parallelLimit)
        : generator_(counter, key)
    {
        parallelDataNumSameShape_ = parallelLimit;
    }

    template <typename T1, typename T2>
    uint32_t DistCompute(const CpuKernelContext& ctx, T1* input, T2* output, int64_t inputSize, int64_t outputSize)
    {
        auto groupSize = Distribution::kResultElementCount;
        if (groupSize <= 0) {
            KERNEL_LOG_ERROR("groupSize must be greater than 0, but got [%ld].", static_cast<int64_t>(groupSize));
            return static_cast<uint32_t>(KERNEL_STATUS_PARAM_INVALID);
        }
        auto groupCount = (outputSize + groupSize - 1) / groupSize;
        auto gen = generator_;
        bool invalidFlag = true;
        bool* ptrFlag = &invalidFlag;

        if (input == nullptr || inputSize <= 1) {
            if (outputSize >= parallelDataNumSameShape_) {
                uint32_t minCoreNum = 1;
                uint32_t validAicpuNum = CpuKernelUtils::GetCPUNum(ctx);
                if (validAicpuNum > kResvCpuNum) {
                    validAicpuNum -= kResvCpuNum;
                }
                int64_t maxCoreNum = std::max(minCoreNum, validAicpuNum);
                auto shard = [&gen, outputSize, groupSize, input, output, ptrFlag](int64_t startGroup,
                                                                                   int64_t limitGroup) {
                    FillTaskScalarInput(Distribution(), gen, input, output, outputSize, groupSize, ptrFlag, startGroup,
                                        limitGroup);
                };

                KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, groupCount, groupCount / maxCoreNum, shard),
                                    "PhiloxRandomDist parallelFor failed.");
            } else {
                FillTaskScalarInput(Distribution(), gen, input, output, outputSize, groupSize, ptrFlag, 0, groupCount);
            }
        } else {
            if (outputSize >= parallelDataNumSameShape_) {
                uint32_t minCoreNum = 1;
                uint32_t validAicpuNum = CpuKernelUtils::GetCPUNum(ctx);
                if (validAicpuNum > kResvCpuNum) {
                    validAicpuNum -= kResvCpuNum;
                }
                int64_t maxCoreNum = std::max(minCoreNum, validAicpuNum);
                auto shard = [&gen, outputSize, groupSize, input, output, ptrFlag](int64_t startGroup,
                                                                                   int64_t limitGroup) {
                    FillTaskTensorInput(Distribution(), gen, input, output, outputSize, groupSize, ptrFlag, startGroup,
                                        limitGroup);
                };

                KERNEL_HANDLE_ERROR(CpuKernelUtils::ParallelFor(ctx, groupCount, groupCount / maxCoreNum, shard),
                                    "PhiloxRandomDist parallelFor failed.");
            } else {
                FillTaskTensorInput(Distribution(), gen, input, output, outputSize, groupSize, ptrFlag, 0, groupCount);
            }
        }

        if (invalidFlag == false) {
            KERNEL_LOG_ERROR("input prob is invalid, must be in [0, 1]");
            return KERNEL_STATUS_PARAM_INVALID;
        }

        return KERNEL_STATUS_OK;
    }

private:
    int64_t parallelDataNumSameShape_;
    PhiloxRandom generator_;
};
} // namespace random
} // namespace aicpu
#endif
