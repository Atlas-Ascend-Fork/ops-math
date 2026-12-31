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
 * \file stateless_normal_tiling_arch35.h
 * \brief StatelessNormal SIMD tiling：算子标量均由 kernel 从 GM 读取。
 */
#ifndef STATELESS_NORMAL_TILING_ARCH35_H
#define STATELESS_NORMAL_TILING_ARCH35_H

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/stateless_normal_simd_tiling_data_arch35.h"
#include "../../../random_common/op_host/arch35/random_simd_tiling_arch35.h"

#define STATELESS_NORMAL_SIMD_TILING_KEY 100

namespace optiling {

class StatelessNormalTiling : public RandomSimdTilingBase<StatelessNormalTiling, StatelessNormalSimdTilingData> {
public:
    using RandomBase = RandomSimdTilingBase<StatelessNormalTiling, StatelessNormalSimdTilingData>;

    explicit StatelessNormalTiling(gert::TilingContext* context);

    ge::graphStatus FillOpTilingData() { return ge::GRAPH_SUCCESS; }
    uint64_t CalcTilingKey() const { return STATELESS_NORMAL_SIMD_TILING_KEY; }
    uint64_t CalcWorkspaceSize() const { return 0; }

private:
    static RandomSimdTilingConfig BuildOpConfig(gert::TilingContext* context);
};

} // namespace optiling

#endif // STATELESS_NORMAL_TILING_ARCH35_H
