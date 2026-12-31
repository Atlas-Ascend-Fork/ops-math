/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file stateless_random_simd_tiling_data_arch35.h
 * \brief StatelessRandom 仅在公共调度字段上追加取值区间。
 */
#ifndef STATELESS_RANDOM_SIMD_TILING_DATA_ARCH35_H
#define STATELESS_RANDOM_SIMD_TILING_DATA_ARCH35_H

#include <cstdint>
#include <sstream>
#if __has_include("../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h")
#include "../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h"
#else
#include "../../random_common/arch35/random_simd_tiling_data_arch35.h"
#endif

class StatelessRandomSimdTilingData : public RandomSimdTilingDataBase {
public:
    int64_t from = 0;
    uint64_t range = 0;

    std::string DumpTilingInfo() const
    {
        std::ostringstream info;
        info << RandomSimdTilingDataBase::DumpTilingInfo() << ", from: " << from << ", range: " << range;
        return info.str();
    }
};

#endif // STATELESS_RANDOM_SIMD_TILING_DATA_ARCH35_H
