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
 * \file stateless_normal_simd_tiling_data_arch35.h
 * \brief StatelessNormal 仅下发公共调度字段，分块表由 kernel 重建。
 */
#ifndef STATELESS_NORMAL_SIMD_TILING_DATA_ARCH35_H
#define STATELESS_NORMAL_SIMD_TILING_DATA_ARCH35_H

#include <cstdint>
#if __has_include("../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h")
#include "../../../random_common/op_kernel/arch35/random_simd_tiling_data_arch35.h"
#else
#include "../../random_common/arch35/random_simd_tiling_data_arch35.h"
#endif

class StatelessNormalSimdTilingData : public RandomSimdTilingDataBase {};

#endif // STATELESS_NORMAL_SIMD_TILING_DATA_ARCH35_H
