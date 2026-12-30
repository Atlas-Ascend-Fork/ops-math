/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file sim_thread_exponential_simd_tiling_arch35.h
 * \brief Tiling class declaration for SimThreadExponential (arch35, SIMD)
 */

#ifndef SIM_THREAD_EXPONENTIAL_SIMD_TILING_ARCH35_H
#define SIM_THREAD_EXPONENTIAL_SIMD_TILING_ARCH35_H

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/sim_thread_exponential_tiling_data_arch35.h"
#include "../../../random_common/op_host/arch35/random_simd_tiling_arch35.h"

namespace optiling {

class SimThreadExponentialSimdTiling
    : public RandomSimdTilingBase<SimThreadExponentialSimdTiling, SimThreadExponentialSimdTilingData> {
public:
    using RandomBase = RandomSimdTilingBase<SimThreadExponentialSimdTiling, SimThreadExponentialSimdTilingData>;

    explicit SimThreadExponentialSimdTiling(gert::TilingContext* context);

    ge::graphStatus FillOpTilingData();
    uint64_t CalcTilingKey() const;
    uint64_t CalcWorkspaceSize() const { return 0; }

private:
    static RandomSimdTilingConfig BuildOpConfig(gert::TilingContext* context);
    static constexpr uint64_t TILING_KEY_FP16 = 1;
    static constexpr uint64_t TILING_KEY_BF16 = 2;
    static constexpr uint64_t TILING_KEY_FP32 = 3;
    uint64_t dtypeKey_ = TILING_KEY_FP32;
};

} // namespace optiling

#endif // SIM_THREAD_EXPONENTIAL_SIMD_TILING_ARCH35_H
