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
 * Copyright (c) Huawei Technologies Co., Ltd. 2021-2022. All rights reserved.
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

#ifndef AI_CPU_RANDOM_DISTRIBUTIONS_H
#define AI_CPU_RANDOM_DISTRIBUTIONS_H

#include <securec.h>
#include <string.h>
#include <cmath>
#include "random_utils.h"
#include "philox_random.h"
#include "unsupported/Eigen/CXX11/Tensor"

namespace aicpu {
namespace random {
/* A class that generates unit normal distribution random numbers from the
 underlying random integer generator.
 Arguments:
   Generator: a generator type that returns a number of uint32 upon each
              each invocation. It needs to define kResultElementCount for the
              sample count for each invocation, and ResultType for actual
              returned sample type.
   RealInputType: the data type of the real numbers that will be returned by the
             distribution. This could be either half or float or double for
             now.
 This class is meant to be implemented through specialization. The default
 is not defined by design. */
template <class Generator, typename RealType>
class NormalDistribution;

// Exactly like the float version, except that we convert to half afterwards;
// There's nothing to gain from working in half internally.
template <class Generator>
class NormalDistribution<Generator, Eigen::half> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::half, kResultElementCount>;

    void operator()(Generator* gen, const Eigen::half* input, Eigen::half* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            BoxMullerFloat(sample[i], sample[i + 1], &f[0], &f[1]);
            output[i] = static_cast<Eigen::half>(f[0]);
            count++;
            if (count == size) {
                return;
            }
            output[i + 1] = static_cast<Eigen::half>(f[1]);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator>
class NormalDistribution<Generator, float> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<float, kResultElementCount>;

    void operator()(Generator* gen, const float* input, float* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            BoxMullerFloat(sample[i], sample[i + 1], &f[0], &f[1]);
            output[i] = f[0];
            count++;
            if (count == size) {
                return;
            }
            output[i + 1] = f[1];
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator>
class NormalDistribution<Generator, double> {
public:
    // The number of elements that will be returned.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount / 2;
    using ResultType = Array<double, kResultElementCount>;

    void operator()(Generator* gen, const double* input, double* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        double f[2];
        int count = 0;
        typename Generator::ResultType sample = (*gen)();
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            const int i2 = 2 * i;
            // For the double type, the algorithm requires four inputs and produces two outputs.
            BoxMullerDouble(sample[i2], sample[i2 + 1], sample[i2 + 2], sample[i2 + 3], &f[0], &f[1]);
            output[i] = f[0];
            count++;
            if (count == size) {
                return;
            }
            output[i + 1] = f[1];
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

/* A class that generates unit tensor inut bernoulli distribution random numbers from the
 underlying random integer generator.
 Arguments:
   Generator: a generator type that returns a number of uint32 upon each
              each invocation. It needs to define kResultElementCount for the
              sample count for each invocation, and ResultType for actual
              returned sample type.
   RealInputType: the data type of the real numbers that will be returned by the
             distribution. This could be either half or float or double for
             now.
 This class is meant to be implemented through specialization. The default
 is not defined by design. */
template <class Generator, typename UnrealOutputType, typename RealInputType>
class BernoulliTensorDistribution;

// Exactly like the float version, except that we convert to half afterwards;
// There's nothing to gain from working in half internally.
template <class Generator, typename UnrealOutputType>
class BernoulliTensorDistribution<Generator, UnrealOutputType, Eigen::half> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::half, kResultElementCount>;

    void operator()(Generator* gen, const Eigen::half* input, UnrealOutputType* output, const int64_t& size,
                    bool* ptrFlag)
    {
        const float epsilon = 1.0e-7f;
        const Eigen::half probUpLimit = static_cast<Eigen::half>(1.0);
        const Eigen::half probDownLimit = static_cast<Eigen::half>(0.0);
        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            f[0] = Uint32ToFloat(sample[i]);
            if (f[0] < epsilon) {
                if (f[0] - 0.0f < epsilon) {
                    f[0] = 1.0f;
                } else {
                    f[0] = epsilon;
                }
            }
            if (input[i] > probUpLimit || input[i] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(f[0] <= static_cast<float>(input[i]));
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            if (f[1] < epsilon) {
                if (f[1] - 0.0f < epsilon) {
                    f[1] = 1.0f;
                } else {
                    f[1] = epsilon;
                }
            }
            if (input[i + 1] > probUpLimit || input[i + 1] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i + 1] = static_cast<UnrealOutputType>(f[1] <= static_cast<float>(input[i + 1]));
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator, typename UnrealOutputType>
class BernoulliTensorDistribution<Generator, UnrealOutputType, Eigen::bfloat16> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::bfloat16, kResultElementCount>;

    void operator()(Generator* gen, const Eigen::bfloat16* input, UnrealOutputType* output, const int64_t& size,
                    bool* ptrFlag)
    {
        const float epsilon = 1.0e-7f;
        const Eigen::bfloat16 probUpLimit = static_cast<Eigen::bfloat16>(1.0);
        const Eigen::bfloat16 probDownLimit = static_cast<Eigen::bfloat16>(0.0);
        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            f[0] = Uint32ToFloat(sample[i]);
            if (f[0] < epsilon) {
                if (f[0] - 0.0f < epsilon) {
                    f[0] = 1.0f;
                } else {
                    f[0] = epsilon;
                }
            }
            if (input[i] > probUpLimit || input[i] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(f[0] <= static_cast<float>(input[i]));
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            if (f[1] < epsilon) {
                if (f[1] - 0.0f < epsilon) {
                    f[1] = 1.0f;
                } else {
                    f[1] = epsilon;
                }
            }
            if (input[i + 1] > probUpLimit || input[i + 1] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i + 1] = static_cast<UnrealOutputType>(f[1] <= static_cast<float>(input[i + 1]));
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator, typename UnrealOutputType>
class BernoulliTensorDistribution<Generator, UnrealOutputType, float> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<float, kResultElementCount>;

    void operator()(Generator* gen, const float* input, UnrealOutputType* output, const int64_t& size, bool* ptrFlag)
    {
        const float epsilon = 1.0e-7f;
        const float probUpLimit = 1.0;
        const float probDownLimit = 0.0;
        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            f[0] = Uint32ToFloat(sample[i]);
            if (f[0] < epsilon) {
                if (f[0] - 0.0f < epsilon) {
                    f[0] = 1.0f;
                } else {
                    f[0] = epsilon;
                }
            }
            if (input[i] > probUpLimit || input[i] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(f[0] <= input[i]);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            if (f[1] < epsilon) {
                if (f[1] - 0.0f < epsilon) {
                    f[1] = 1.0f;
                } else {
                    f[1] = epsilon;
                }
            }
            if (input[i + 1] > probUpLimit || input[i + 1] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i + 1] = static_cast<UnrealOutputType>(f[1] <= input[i + 1]);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator, typename UnrealOutputType>
class BernoulliTensorDistribution<Generator, UnrealOutputType, double> {
public:
    // The number of elements that will be returned.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount / 2;
    using ResultType = Array<double, kResultElementCount>;

    void operator()(Generator* gen, const double* input, UnrealOutputType* output, const int64_t& size, bool* ptrFlag)
    {
        const double epsilon = 1.0e-7f;
        const double epsilonZero = 1.0e-9f;
        const double probUpLimit = 1.0;
        const double probDownLimit = 0.0;
        typename Generator::ResultType sample = (*gen)();
        double f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            const int i2 = 2 * i;
            // For the double type, the algorithm requires four inputs and produces two outputs.
            f[0] = Uint64ToDouble(sample[i2], sample[i2 + 1]);
            if (f[0] < epsilon) {
                if (f[0] - 0.0f < epsilonZero) {
                    f[0] = 1.0f;
                } else {
                    f[0] = epsilon;
                }
            }
            if (input[i] > probUpLimit || input[i] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(f[0] <= input[i]);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint64ToDouble(sample[i2 + 2], sample[i2 + 3]);
            if (f[1] < epsilon) {
                if (f[1] - 0.0f < epsilonZero) {
                    f[1] = 1.0f;
                } else {
                    f[1] = epsilon;
                }
            }
            if (input[i + 1] > probUpLimit || input[i + 1] < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i + 1] = static_cast<UnrealOutputType>(f[1] <= input[i + 1]);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

/* A class that generates unit scalar inut bernoulli distribution random numbers from the
 underlying random integer generator.
 Arguments:
   Generator: a generator type that returns a number of uint32 upon each
              each invocation. It needs to define kResultElementCount for the
              sample count for each invocation, and ResultType for actual
              returned sample type.
   RealInputType: the data type of the real numbers that will be returned by the
             distribution. This could be either half or float or double for
             now.
 This class is meant to be implemented through specialization. The default
 is not defined by design. */
template <class Generator, typename UnrealOutputType, typename RealInputType>
class BernoulliScalarDistribution;

// Exactly like the float version, except that we convert to half afterwards;
// There's nothing to gain from working in half internally.
template <class Generator, typename UnrealOutputType>
class BernoulliScalarDistribution<Generator, UnrealOutputType, Eigen::half> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::half, kResultElementCount>;

    void operator()(Generator* gen, const Eigen::half* input, UnrealOutputType* output, const int64_t& size,
                    bool* ptrFlag)
    {
        const float epsilon = 1.0e-7f;
        const Eigen::half probUpLimit = static_cast<Eigen::half>(1.0);
        const Eigen::half probDownLimit = static_cast<Eigen::half>(0.0);
        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            f[0] = Uint32ToFloat(sample[i]);
            if (f[0] < epsilon) {
                f[0] = epsilon;
            }
            if (*input > probUpLimit || *input < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(static_cast<Eigen::half>(f[0]) <= *input);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            if (f[1] < epsilon) {
                f[1] = epsilon;
            }
            output[i + 1] = static_cast<UnrealOutputType>(static_cast<Eigen::half>(f[1]) <= *input);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator, typename UnrealOutputType>
class BernoulliScalarDistribution<Generator, UnrealOutputType, Eigen::bfloat16> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::bfloat16, kResultElementCount>;

    void operator()(Generator* gen, const Eigen::bfloat16* input, UnrealOutputType* output, const int64_t& size,
                    bool* ptrFlag)
    {
        const float epsilon = 1.0e-7f;
        const Eigen::bfloat16 probUpLimit = static_cast<Eigen::bfloat16>(1.0);
        const Eigen::bfloat16 probDownLimit = static_cast<Eigen::bfloat16>(0.0);
        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            f[0] = Uint32ToFloat(sample[i]);
            if (f[0] < epsilon) {
                f[0] = epsilon;
            }
            if (*input > probUpLimit || *input < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(static_cast<Eigen::bfloat16>(f[0]) <= *input);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            if (f[1] < epsilon) {
                f[1] = epsilon;
            }
            output[i + 1] = static_cast<UnrealOutputType>(static_cast<Eigen::half>(f[1]) <= *input);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator, typename UnrealOutputType>
class BernoulliScalarDistribution<Generator, UnrealOutputType, float> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<float, kResultElementCount>;

    void operator()(Generator* gen, const float* input, UnrealOutputType* output, const int64_t& size, bool* ptrFlag)
    {
        const float epsilon = 1.0e-7f;
        const float probUpLimit = 1.0;
        const float probDownLimit = 0.0;
        typename Generator::ResultType sample = (*gen)();
        float f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            f[0] = Uint32ToFloat(sample[i]);
            if (f[0] < epsilon) {
                f[0] = epsilon;
            }
            if (*input > probUpLimit || *input < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(f[0] <= *input);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            if (f[1] < epsilon) {
                f[1] = epsilon;
            }
            output[i + 1] = static_cast<UnrealOutputType>(f[1] <= *input);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator, typename UnrealOutputType>
class BernoulliScalarDistribution<Generator, UnrealOutputType, double> {
public:
    // The number of elements that will be returned.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount / 2;
    using ResultType = Array<double, kResultElementCount>;

    void operator()(Generator* gen, const double* input, UnrealOutputType* output, const int64_t& size, bool* ptrFlag)
    {
        const double epsilon = 1.0e-7f;
        const double probUpLimit = 1.0;
        const double probDownLimit = 0.0;
        typename Generator::ResultType sample = (*gen)();
        double f[2];
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += 2) {
            const int i2 = 2 * i;
            // For the double type, the algorithm requires four inputs and produces two outputs.
            f[0] = Uint64ToDouble(sample[i2], sample[i2 + 1]);
            if (f[0] < epsilon) {
                f[0] = epsilon;
            }
            if (*input > probUpLimit || *input < probDownLimit) {
                *ptrFlag = false;
                return;
            }
            output[i] = static_cast<UnrealOutputType>(f[0] <= *input);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint64ToDouble(sample[i2 + 2], sample[i2 + 3]);
            if (f[1] < epsilon) {
                f[1] = epsilon;
            }
            output[i + 1] = static_cast<UnrealOutputType>(f[1] <= *input);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};
/* A class that generates unit tensor inut uniform distribution random numbers from the
 underlying random integer generator.
 This class is meant to be implemented through specialization. The default
 is not defined by design. */
template <class Generator, typename RealType>
class UniformDistribution;

// Exactly like the float version, except that we convert to half afterwards;
// There's nothing to gain from working in half internally.
template <class Generator>
class UniformDistribution<Generator, Eigen::half> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::half, kResultElementCount>;

    void operator()(Generator* gen, Eigen::half* input, Eigen::half* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        typename Generator::ResultType sample = (*gen)();
        float f[2];
        const int two = 2;
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += two) {
            f[0] = Uint32ToFloat(sample[i]);
            output[i] = static_cast<Eigen::half>(f[0]);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            output[i + 1] = static_cast<Eigen::half>(f[1]);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator>
class UniformDistribution<Generator, float> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<float, kResultElementCount>;

    void operator()(Generator* gen, float* input, float* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        typename Generator::ResultType sample = (*gen)();
        float f[2];
        const int two = 2;
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += two) {
            f[0] = Uint32ToFloat(sample[i]);
            output[i] = f[0];
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            output[i + 1] = f[1];
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator>
class UniformDistribution<Generator, double> {
public:
    // The number of elements that will be returned.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount / 2;
    using ResultType = Array<double, kResultElementCount>;

    void operator()(Generator* gen, double* input, double* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        double f[2];
        const int two = 2;
        const int three = 3;
        int count = 0;
        typename Generator::ResultType sample = (*gen)();
        for (int32_t i = 0; i < kResultElementCount; i += two) {
            const int i2 = 2 * i;
            // For the double type, the algorithm requires four inputs and produces two outputs.
            f[0] = Uint64ToDouble(sample[i2], sample[i2 + 1]);
            output[i] = f[0];
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint64ToDouble(sample[i2 + two], sample[i2 + three]);
            output[i + 1] = f[1];
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class Generator>
class UniformDistribution<Generator, Eigen::bfloat16> {
public:
    // The number of elements that will be returned. Default value is 4 for Philox.
    static constexpr int32_t kResultElementCount = Generator::kResultElementCount;
    using ResultType = Array<Eigen::bfloat16, kResultElementCount>;

    void operator()(Generator* gen, Eigen::bfloat16* input, Eigen::bfloat16* output, const int64_t& size, bool* ptrFlag)
    {
        (void)input;
        (void)ptrFlag;

        typename Generator::ResultType sample = (*gen)();
        float f[2];
        const int two = 2;
        int count = 0;
        for (int32_t i = 0; i < kResultElementCount; i += two) {
            f[0] = Uint32ToFloat(sample[i]);
            output[i] = static_cast<Eigen::bfloat16>(f[0]);
            count++;
            if (count == size) {
                return;
            }
            f[1] = Uint32ToFloat(sample[i + 1]);
            output[i + 1] = static_cast<Eigen::bfloat16>(f[1]);
            count++;
            if (count == size) {
                return;
            }
        }
    }
};

template <class SingleSampleGenerator, typename RealType>
class TruncatedNormalDistribution;

// A class that adapts the underlying native multiple samples to return a single
// sample at a time.
template <class Generator>
class SingleSampleAdapter {
public:
    // The number of elements that will be returned by the underlying generator.
    static constexpr int kCountNativeElement = Generator::kResultElementCount;
    typedef typename Generator::ResultElementType ResultType;
    typedef typename Generator::ResultElementType ResultElementType;

    explicit SingleSampleAdapter(Generator* gen) : generator_(gen), resultIndexUsed_(Generator::kResultElementCount) {}

    ResultType operator()()
    {
        if (resultIndexUsed_ == Generator::kResultElementCount) {
            unusedResults_ = (*generator_)();
            resultIndexUsed_ = 0;
        }
        return unusedResults_[resultIndexUsed_++];
    }

    void Skip(uint64_t skipsNums)
    {
        if (skipsNums == 0) {
            return;
        }
        int unusedResultsNum = kCountNativeElement - resultIndexUsed_;
        if (static_cast<int>(skipsNums) <= unusedResultsNum) {
            resultIndexUsed_ += skipsNums;
            return;
        }
        skipsNums -= unusedResultsNum;
        resultIndexUsed_ = kCountNativeElement;
        SkipFromGenerator(skipsNums / kCountNativeElement);
        skipsNums = skipsNums % kCountNativeElement;
        if (skipsNums != 0) {
            unusedResults_ = (*generator_)();
            resultIndexUsed_ = skipsNums;
        }
    }

private:
    void SkipFromGenerator(uint64_t skipsNums)
    {
        while (skipsNums != 0) {
            skipsNums--;
            (*generator_)();
        }
    }

    Generator* generator_;
    typename Generator::ResultType unusedResults_;
    int resultIndexUsed_;
};

template <class SingleSampleGenerator>
class TruncatedNormalDistribution<SingleSampleGenerator, Eigen::half> {
public:
    const float kTruncateValue = 2.0f;
    static constexpr int kResultElementCount = SingleSampleGenerator::kCountNativeElement;

    typedef Array<Eigen::half, kResultElementCount> ResultType;
    typedef Eigen::half ResultElementType;

    ResultType operator()(SingleSampleGenerator* gen)
    {
        ResultType resultsType;
        int index = 0;
        while (true) {
            const uint32_t x0 = (*gen)();
            const uint32_t x1 = (*gen)();
            float fl[2];
            BoxMullerFloat(x0, x1, &fl[0], &fl[1]);

            if (Eigen::numext::abs(fl[0]) < kTruncateValue) {
                resultsType[index++] = Eigen::half(fl[0]);
                if (index >= kResultElementCount) {
                    return resultsType;
                }
            }
            if (Eigen::numext::abs(fl[1]) < kTruncateValue) {
                resultsType[index++] = Eigen::half(fl[1]);
                if (index >= kResultElementCount) {
                    return resultsType;
                }
            }
        }
    }
};

// Partial specialization for float.
template <class SingleSampleGenerator>
class TruncatedNormalDistribution<SingleSampleGenerator, float> {
public:
    // The number of elements that will be returned.
    static constexpr int kResultElementCount = SingleSampleGenerator::kCountNativeElement;
    // The threshold where the normal distribution is truncated.
    const float kTruncateValue = 2.0f;

    typedef Array<float, kResultElementCount> ResultType;
    typedef float ResultElementType;

    ResultType operator()(SingleSampleGenerator* gen)
    {
        ResultType resultsType;
        int index = 0;
        while (true) {
            // Repeatedly take samples from the normal distribution, until we have
            // the desired number of elements that fall within the pre-defined cutoff
            // threshold.
            const uint32_t x0 = (*gen)();
            const uint32_t x1 = (*gen)();
            float fl[2];
            BoxMullerFloat(x0, x1, &fl[0], &fl[1]);

            if (Eigen::numext::abs(fl[0]) < kTruncateValue) {
                resultsType[index++] = fl[0];
                if (index >= kResultElementCount) {
                    return resultsType;
                }
            }
            if (Eigen::numext::abs(fl[1]) < kTruncateValue) {
                resultsType[index++] = fl[1];
                if (index >= kResultElementCount) {
                    return resultsType;
                }
            }
        }
    }
};

// Partial specialization for double.
template <class SingleSampleGenerator>
class TruncatedNormalDistribution<SingleSampleGenerator, double> {
public:
    // The number of elements that will be returned.
    static constexpr int kResultElementCount = (SingleSampleGenerator::kCountNativeElement > 1) ?
                                                   SingleSampleGenerator::kCountNativeElement / 2 :
                                                   1;
    typedef Array<double, kResultElementCount> ResultType;
    typedef double ResultElementType;
    const double kTruncateValue = 2.0;

    ResultType operator()(SingleSampleGenerator* gen)
    {
        ResultType resultsType;
        int index = 0;
        while (true) {
            const uint32_t x0 = (*gen)();
            const uint32_t x1 = (*gen)();
            const uint32_t x2 = (*gen)();
            const uint32_t x3 = (*gen)();
            double dl[2];
            BoxMullerDouble(x0, x1, x2, x3, &dl[0], &dl[1]);

            if (Eigen::numext::abs(dl[0]) < kTruncateValue) {
                resultsType[index++] = dl[0];
                if (index >= kResultElementCount) {
                    return resultsType;
                }
            }
            if (Eigen::numext::abs(dl[1]) < kTruncateValue) {
                resultsType[index++] = dl[1];
                if (index >= kResultElementCount) {
                    return resultsType;
                }
            }
        }
    }
};
} // namespace random
} // namespace aicpu

#endif
