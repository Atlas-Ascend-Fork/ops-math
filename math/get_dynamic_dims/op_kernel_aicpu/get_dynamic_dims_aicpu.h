/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_GET_DYNAMIC_DIMS_H_
#define AICPU_KERNELS_NORMALIZED_GET_DYNAMIC_DIMS_H_

#include <vector>

#include "cpu_kernel.h"

namespace aicpu {
class GetDynamicDimsCpuKernel : public CpuKernel {
public:
    ~GetDynamicDimsCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t DoCompute(const CpuKernelContext& ctx) const;

    template <typename T>
    uint32_t FillOutput(const CpuKernelContext& ctx, std::vector<T>& dims) const;

    uint32_t GetShapeInfos(const std::vector<int64_t>& shape_info,
                           std::vector<std::vector<int64_t>>& shape_infos) const;

    template <typename T>
    uint32_t GetInputShapes(const CpuKernelContext& ctx, std::vector<std::vector<T>>& input_shapes) const;
};
} // namespace aicpu
#endif // AICPU_KERNELS_NORMALIZED_GET_DYNAMIC_DIMS_H_
