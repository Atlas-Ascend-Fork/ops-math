/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file drop_out_do_mask_tiling.cpp
 * \brief
 */
#include "drop_out_do_mask_tiling.h"
#include "drop_out_do_mask_tiling_arch35.h"
#include <string>

namespace optiling {
// min num
const int64_t CORE_MINEST_NUM = 256;
// ub tiling: mask = x / 8
const int64_t EIGHT_NUM = 8;
// ub tiling for float16 and float32: x + x / 8
const int64_t NINE_NUM = 9;
// ub tiling for bfloat16: x + 2x + x / 8
const int64_t TWENTY_FIVE_NUM = 25;

ge::graphStatus DropOutDoMaskTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "DropOutDoMaskTiling started");
    auto compileInfo = context->GetCompileInfo<DropOutDoMaskCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    return DropOutDoMaskTilingForAscendC(context);
}

ge::graphStatus TilingPrepareDropOutDoMaskForAscendC(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepareDropOutDoMaskForAscendC entering.");
    auto compileInfo = context->GetCompiledInfo<DropOutDoMaskCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((compileInfo->coreNum <= 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "coreNum",
                                                      std::to_string(compileInfo->coreNum).c_str(),
                                                      "Failed to get core num, coreNum must be greater than 0"),
                return ge::GRAPH_FAILED);
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = static_cast<int64_t>(ubSize);
    OP_CHECK_IF((compileInfo->ubSize <= 0),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ubSize",
                                                      std::to_string(compileInfo->ubSize).c_str(),
                                                      "Failed to get ub size (bytes), ubSize must be greater than 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForDropOutDoMask(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "TilingPrepareForDropOutDoMask started");
    auto compileInfo = context->GetCompiledInfo<DropOutDoMaskCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    return TilingPrepareDropOutDoMaskForAscendC(context);
}

// register tiling interface of the DropOutDoMask op.
IMPL_OP_OPTILING(DropOutDoMask)
    .Tiling(DropOutDoMaskTilingFunc)
    .TilingParse<DropOutDoMaskCompileInfo>(TilingPrepareForDropOutDoMask);
} // namespace optiling
