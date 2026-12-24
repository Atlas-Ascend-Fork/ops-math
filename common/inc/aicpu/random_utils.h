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
 * Copyright 2021 Jilin University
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

#ifndef AI_CPU_RANDOM_UTILS_H_
#define AI_CPU_RANDOM_UTILS_H_
#include <securec.h>

#include <cstdint>
#include <random>

#include "unsupported/Eigen/CXX11/Tensor"
#include "utils/log.h"
#include "philox_random.h"

namespace aicpu {
namespace random {
inline std::mt19937_64* InitRngWithRandomSeed()
{
    std::random_device device("/dev/urandom");
    return new std::mt19937_64(device());
}

// Return a 64-bit random value. Different sequences are generated
// in different processes.
inline uint64_t New64()
{
    static std::mt19937_64* const rng = InitRngWithRandomSeed();
    return (*rng)();
}

inline float Uint32ToFloat(const uint32_t& x)
{
    const uint32_t man = x & 0x7fffffu; // 23 bit mantissa
    const uint32_t exp = static_cast<uint32_t>(127);
    const uint32_t val = (exp << 23) | man;
    float result;
    auto ret = memcpy_s(&result, sizeof(val), &val, sizeof(val));
    if (ret != EOK) {
        KERNEL_LOG_ERROR("Memcpy failed for Uint32ToFloat.");
    }
    return result - 1.0f;
}

inline double Uint64ToDouble(const uint32_t& x0, const uint32_t& x1)
{
    const uint32_t mhi = x0 & 0xfffffu;                            // upper 20 bits of mantissa
    const uint32_t mlo = x1;                                       // lower 32 bits of mantissa
    const uint64_t man = (static_cast<uint64_t>(mhi) << 32) | mlo; // mantissa
    const uint64_t exp = static_cast<uint64_t>(1023);
    const uint64_t val = (exp << 52) | man;
    double result;
    auto ret = memcpy_s(&result, sizeof(val), &val, sizeof(val));
    if (ret != EOK) {
        KERNEL_LOG_ERROR("Memcpy failed for Uint64ToDouble.");
    }
    return result - 1.0;
}

inline Eigen::half Uint16ToHalf(uint16_t x)
{
    const uint16_t man = x & 0x3ffu; // 10 bit mantissa
    const uint16_t exp = static_cast<uint16_t>(15);
    const uint16_t val = (exp << 10) | man;

    // Eigen::half result = Eigen::numext::bit_cast<Eigen::half>(val);
    Eigen::half result = Eigen::half(Eigen::half_impl::raw_uint16_to_half(val));
    return result - Eigen::half(1.0);
}

// This function implements the Box-Muller transform:
inline void BoxMullerFloat(const uint32_t& x0, const uint32_t& x1, float* f0, float* f1)
{
    const float eps = 1.0e-7f;
    float u1 = Uint32ToFloat(x0);
    if (u1 < eps) {
        u1 = eps;
    }
    float v1 = static_cast<float>(2.0f * M_PI * Uint32ToFloat(x1));
    float u2 = Eigen::numext::sqrt(-2.0f * Eigen::numext::log(u1));
    *f0 = Eigen::numext::sin(v1);
    *f1 = Eigen::numext::cos(v1);
    *f0 *= u2;
    *f1 *= u2;
}

// This function implements the Box-Muller transform:
inline void BoxMullerDouble(const uint32_t& x0, const uint32_t& x1, const uint32_t& x2, const uint32_t& x3, double* d0,
                            double* d1)
{
    const double eps = 1.0e-7;
    double u1 = Uint64ToDouble(x0, x1);
    if (u1 < eps) {
        u1 = eps;
    }
    double v1 = 2 * M_PI * Uint64ToDouble(x2, x3);
    double u2 = Eigen::numext::sqrt(-2.0 * Eigen::numext::log(u1));
    *d0 = Eigen::numext::sin(v1);
    *d1 = Eigen::numext::cos(v1);
    *d0 *= u2;
    *d1 *= u2;
}
} // namespace random
} // namespace aicpu

#endif
