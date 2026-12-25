/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file histogram_v2_tiling.cpp
 * \brief
 */
#include "histogram_v2_tiling_common.h"
#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "op_host/math_tiling_templates_registry.h"

namespace optiling {

ge::graphStatus TilingHistogramV2(gert::TilingContext* context)
{
    constexpr size_t inputCount = 3;
    constexpr size_t maxRank = 8;
    for (size_t inputIndex = 0; inputIndex < inputCount; ++inputIndex) {
        const auto* shape = context->GetInputShape(inputIndex);
        OP_CHECK_NULL_WITH_CONTEXT(context, shape);
        const auto rank = shape->GetOriginShape().GetDimNum();
        OP_CHECK_IF(
            rank > maxRank,
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), ("input[" + std::to_string(inputIndex) + "]").c_str(),
                                         std::to_string(rank).c_str(), "in [0, 8]"),
            return ge::GRAPH_FAILED);
    }
    return Ops::Math::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForHistogramV2(gert::TilingParseContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For HistogramV2 start.");
    auto compileInfo = context->GetCompiledInfo<HistogramV2CompileInfo>();
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "platformInfo");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context->GetNodeName(), "total_core_num is %d.", compileInfo->totalCoreNum);
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = static_cast<int64_t>(ubSizePlatForm);
    OP_CHECK_IF((compileInfo->ubSizePlatForm <= 0), OP_LOGE(context->GetNodeName(), "Failed to get ub size."),
                return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "ub_size_platform is %lu.", compileInfo->ubSizePlatForm);
    compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context->GetNodeName(), "sysWorkspaceSize is %ld.", compileInfo->sysWorkspaceSize);
    compileInfo->npuArch = ascendcPlatform.GetCurNpuArch();
    OP_LOGD(context->GetNodeName(), "npu_arch is %d.", static_cast<int32_t>(compileInfo->npuArch));
    uint64_t totalUbSize = 0;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, totalUbSize);
    OP_LOGD(context->GetNodeName(), "total_ub_size is %lu.", totalUbSize);
    OP_LOGD(context->GetNodeName(), "Tiling Prepare For HistogramV2 end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(HistogramV2)
    .Tiling(TilingHistogramV2)
    .TilingParse<HistogramV2CompileInfo>(TilingPrepareForHistogramV2);
} // namespace optiling
