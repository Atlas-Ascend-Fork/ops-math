/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file drop_out_v3_tiling_arch35.h
 * \brief DropOutV3 SIMD tiling：继承 CRTP tiling 公共基类，
 *        基础调度由 config（outSizeofT/outputSize/vec/ubBuffers 描述表）驱动；
 *        子类实现必选钩子：FillOpTilingData（prob）/ CalcTilingKey / CalcWorkspaceSize。
 */
#ifndef AIR_CXX_RUNTIME_V2_OP_IMPL_DROP_OUT_V3_H_
#define AIR_CXX_RUNTIME_V2_OP_IMPL_DROP_OUT_V3_H_

#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "../../op_kernel/arch35/drop_out_v3_tiling_data_arch35.h"
#include "../../../random_common/op_host/arch35/random_simd_tiling_arch35.h"

namespace optiling {

class DropOutV3Tiling : public RandomSimdTilingBase<DropOutV3Tiling, DropOutV3SimdTilingData> {
public:
    using RandomBase = RandomSimdTilingBase<DropOutV3Tiling, DropOutV3SimdTilingData>;

    explicit DropOutV3Tiling(gert::TilingContext* context) : RandomSimdTilingBase(context, BuildOpConfig(context)) {}

    // —— 必选钩子（基类无默认，漏实现 = 编译错）——

    // 算子语义参数：prob = 1 - p（host 读 p tensor [0] 并校验）
    ge::graphStatus FillOpTilingData();

    // tilingKey 编码
    uint64_t CalcTilingKey() const { return DROP_OUT_V3_TILING_KEY; }

    // workspace 不使用
    uint64_t CalcWorkspaceSize() const { return 0; }

private:
    static RandomSimdTilingConfig BuildOpConfig(gert::TilingContext* context);

    static constexpr uint64_t DROP_OUT_V3_TILING_KEY = 100;
};

} // namespace optiling
#endif // AIR_CXX_RUNTIME_V2_OP_IMPL_DROP_OUT_V3_H_
