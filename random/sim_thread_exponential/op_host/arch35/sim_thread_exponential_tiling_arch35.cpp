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
 * \file sim_thread_exponential_tiling_arch35.cpp
 * \brief Tiling implementation for sim_thread_exponential operator
 */
#include "log/log.h"
#include "register/op_def_registry.h"
#include "../../../random_common/op_host/arch35/random_tiling_base.h"
#include "sim_thread_exponential_simd_tiling_arch35.h"

namespace optiling {

static ge::graphStatus Tiling4SimThreadExponentialArch35(gert::TilingContext* context)
{
    SimThreadExponentialSimdTiling tilingObj(context);
    return tilingObj.DoTiling();
}

ge::graphStatus TilingPrepare4SimThreadExponentialArch35(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "SimThreadExponential");
}

IMPL_OP_OPTILING(SimThreadExponential)
    .Tiling(Tiling4SimThreadExponentialArch35)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4SimThreadExponentialArch35)
    .TilingInputsDataDependency({});
} // namespace optiling
