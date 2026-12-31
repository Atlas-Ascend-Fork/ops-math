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
 * \file stateless_random_tiling_arch35.h
 * \brief StatelessRandom SIMD tiling：复用公共分块，按取值范围确定每轮输出数。
 */
#ifndef STATELESS_RANDOM_TILING_ARCH35_H
#define STATELESS_RANDOM_TILING_ARCH35_H

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/stateless_random_simd_tiling_data_arch35.h"
#include "../../../random_common/op_host/arch35/random_simd_tiling_arch35.h"

#define STATELESS_RANDOM_TILING_KEY 100

namespace optiling {

class StatelessRandomTiling : public RandomSimdTilingBase<StatelessRandomTiling, StatelessRandomSimdTilingData> {
public:
    using RandomBase = RandomSimdTilingBase<StatelessRandomTiling, StatelessRandomSimdTilingData>;

    explicit StatelessRandomTiling(gert::TilingContext* context);

    ge::graphStatus FillOpTilingData();
    uint64_t CalcTilingKey() const { return STATELESS_RANDOM_TILING_KEY; }
    uint64_t CalcWorkspaceSize() const { return 0; }

private:
    static RandomSimdTilingConfig BuildOpConfig(gert::TilingContext* context);
};

} // namespace optiling

#endif // STATELESS_RANDOM_TILING_ARCH35_H
