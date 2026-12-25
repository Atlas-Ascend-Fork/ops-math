/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef EXPERIMENTAL_MATH_CDIST_GRAD_UTILS_H
#define EXPERIMENTAL_MATH_CDIST_GRAD_UTILS_H

#include <cmath>

namespace cdist_grad {
// A2/A3 use -1 to represent the infinity norm. Match the tolerance of aclnnCdistBackward.
inline bool IsInfNormAlias(float p)
{
    constexpr float EPS = 1e-6f;
    return std::fabs(p + 1.0f) < EPS;
}

inline bool IsValidP(float p) { return !std::isnan(p) && (p >= 0.0f || IsInfNormAlias(p)); }
} // namespace cdist_grad

#endif // EXPERIMENTAL_MATH_CDIST_GRAD_UTILS_H
