/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// Adapted from canndev masked_fill.h (Apache License 2.0).
// Copyright (c) Huawei Technologies Co., Ltd. 2022. All rights reserved.

#ifndef OPS_MATH_MASKED_FILL_AICPU_H_
#define OPS_MATH_MASKED_FILL_AICPU_H_

#include "cpu_kernel.h"

namespace aicpu {
class MaskedFillCpuKernel : public CpuKernel {
public:
    ~MaskedFillCpuKernel() override = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;
};
} // namespace aicpu
#endif // OPS_MATH_MASKED_FILL_AICPU_H_
