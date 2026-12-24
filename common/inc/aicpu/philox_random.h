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
 * Copyright (c) Huawei Technologies Co., Ltd. 2020-2021. All rights reserved.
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

#ifndef AICPU_AICPU_DEVICE_CPU_KERNELS_UTILS_PHILOX_RANDOM_H
#define AICPU_AICPU_DEVICE_CPU_KERNELS_UTILS_PHILOX_RANDOM_H

#include <stdint.h>
#include "utils/status.h"

constexpr uint32_t kNumberOne = 1U;
constexpr uint32_t kNumberTwo = 2U;
constexpr uint32_t kNumberThree = 3U;
constexpr uint32_t kNumberNine = 9U;
constexpr uint32_t kNumberThirtyTwo = 32U;
template <typename T, int ElementCount>
class Array {
public:
    static constexpr int kElementCount = ElementCount;
    Array()
    {
        for (int i = 0; i < ElementCount; ++i) {
            data_[i] = T(0);
        }
    }

    const T& operator[](int index) const { return data_[index]; }

    T& operator[](int index) { return data_[index]; }

    size_t size() const { return ElementCount; }

private:
    T data_[ElementCount];
};

class PhiloxRandom {
public:
    using ResultElementType = uint32_t;
    using ResultType = Array<uint32_t, 4>;
    static constexpr int kElementCost = 10;
    static constexpr int kResultElementCount = 4;
    using Key = Array<uint32_t, 2>;

    PhiloxRandom() {}

    PhiloxRandom(int64_t seed, uint64_t offset)
    {
        const uint32_t seedLowIndex = 0;
        const uint32_t seedHighIndex = kNumberOne;
        const uint32_t offsetLowIndex = kNumberTwo;
        const uint32_t offsetHighIndex = kNumberThree;
        key_[seedLowIndex] = static_cast<uint32_t>(seed);
        key_[seedHighIndex] = static_cast<uint32_t>(seed >> kNumberThirtyTwo);
        count_[offsetLowIndex] = static_cast<uint32_t>(offset);
        count_[offsetHighIndex] = static_cast<uint32_t>(offset >> kNumberThirtyTwo);
    }

    PhiloxRandom(const ResultType& count, const Key& key) : count_(count), key_(key) {}

    ResultType const& count() const { return count_; }

    Key const& key() const { return key_; }

    void Skip(uint64_t count)
    {
        const uint32_t countLo = static_cast<uint32_t>(count);
        uint32_t countHi = static_cast<uint32_t>(count >> kNumberThirtyTwo);

        count_[0] += countLo;
        if (count_[0] < countLo) {
            ++countHi;
        }

        count_[kNumberOne] += countHi;
        if (count_[kNumberOne] < countHi) {
            if (++count_[kNumberTwo] == 0) {
                ++count_[kNumberThree];
            }
        }
    }

    ResultType operator()()
    {
        ResultType count = count_;
        Key key = key_;

        for (uint32_t i = 0; i < kNumberNine; i++) {
            count = ComputeSingleRound(count, key);
            RaiseKey(&key);
        }
        count = ComputeSingleRound(count, key);
        SkipOne();
        return count;
    }

private:
    static constexpr uint32_t kPhiloxW32A = 0x9E3779B9;
    static constexpr uint32_t kPhiloxW32B = 0xBB67AE85;
    static constexpr uint32_t kPhiloxM4x32A = 0xD2511F53;
    static constexpr uint32_t kPhiloxM4x32B = 0xCD9E8D57;

    void SkipOne() noexcept
    {
        ++count_[0];
        if (count_[0] != 0)
            return;

        ++count_[kNumberOne];
        if (count_[kNumberOne] != 0)
            return;

        ++count_[kNumberTwo];
        if (count_[kNumberTwo] != 0)
            return;

        ++count_[kNumberThree];
    }

    static void MultiplyHighLow(uint32_t a, uint32_t b, uint32_t* resultLow, uint32_t* resultHigh)
    {
        const uint64_t product = static_cast<uint64_t>(a) * b;
        *resultLow = static_cast<uint32_t>(product);
        *resultHigh = static_cast<uint32_t>(product >> kNumberThirtyTwo);
    }

    static ResultType ComputeSingleRound(const ResultType& count, const Key& key)
    {
        uint32_t lo0;
        uint32_t hi0;
        MultiplyHighLow(kPhiloxM4x32A, count[0], &lo0, &hi0);

        uint32_t lo1;
        uint32_t hi1;
        MultiplyHighLow(kPhiloxM4x32B, count[kNumberTwo], &lo1, &hi1);

        ResultType resultType;
        resultType[0] = hi1 ^ count[kNumberOne] ^ key[0];
        resultType[kNumberOne] = lo1;
        resultType[kNumberTwo] = hi0 ^ count[kNumberThree] ^ key[kNumberOne];
        resultType[kNumberThree] = lo0;
        return resultType;
    }

    void RaiseKey(Key* key)
    {
        (*key)[0] += kPhiloxW32A;
        (*key)[kNumberOne] += kPhiloxW32B;
    }

private:
    ResultType count_;
    Key key_;
};
#endif // AICPU_AICPU_DEVICE_CPU_KERNELS_UTILS_PHILOX_RANDOM_H
