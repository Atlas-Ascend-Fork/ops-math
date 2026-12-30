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
 * \file stateless_exponential_tiling_arch35.cpp
 * \brief Tiling registration and routing for StatelessExponential operator.
 */
#include "log/log.h"
#include "register/op_def_registry.h"
#include "../../../random_common/op_host/arch35/random_tiling_base.h"
#include "stateless_exponential_simd_tiling_arch35.h"

namespace optiling {
static constexpr uint16_t INPUT_IDX_SEED = 1;
static constexpr uint16_t INPUT_IDX_OFFSET = 2;

static ge::graphStatus Tiling4StatelessExponentialArch35(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4StatelessExponential running tiling.");
    StatelessExponentialSimdTiling tilingObj(context);
    return tilingObj.DoTiling();
}

ge::graphStatus TilingPrepare4StatelessExponentialArch35(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessExponential");
}

IMPL_OP_OPTILING(StatelessExponential)
    .Tiling(Tiling4StatelessExponentialArch35)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessExponentialArch35)
    .TilingInputsDataDependency({INPUT_IDX_SEED, INPUT_IDX_OFFSET});
} // namespace optiling
