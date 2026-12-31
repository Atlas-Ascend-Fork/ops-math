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
 * \file stateless_normal_tiling_arch35.cpp
 * \brief StatelessNormal SIMD tiling：公共基类负责非连续分片与大张量分块。
 */

#include "stateless_normal_tiling_arch35.h"

namespace optiling {

namespace {
constexpr uint16_t INPUT_IDX_SHAPE = 0;
constexpr uint16_t INPUT_IDX_SEED = 1;
constexpr uint16_t INPUT_IDX_OFFSET = 2;
constexpr uint16_t INPUT_IDX_MEAN = 3;
constexpr uint16_t INPUT_IDX_STDEV = 4;
constexpr uint16_t OUTPUT_IDX_Y = 0;

constexpr int64_t DEFAULT_SIZEOF_FLOAT = 4; // dtype 获取失败时的字节兜底（与 sizeof(float) 一致）

} // namespace

RandomSimdTilingConfig StatelessNormalTiling::BuildOpConfig(gert::TilingContext* context)
{
    RandomSimdTilingConfig config;

    int64_t outputSize = -1;
    auto outputShape = context->GetOutputShape(OUTPUT_IDX_Y);
    if (outputShape != nullptr) {
        outputSize = outputShape->GetStorageShape().GetShapeSize();
    }
    int64_t outSizeofT = DEFAULT_SIZEOF_FLOAT;
    auto outputDesc = context->GetOutputDesc(OUTPUT_IDX_Y);
    if (outputDesc != nullptr) {
        outSizeofT = static_cast<int64_t>(ge::GetSizeByDataType(outputDesc->GetDataType()));
    }

    config.outputSize = outputSize;
    config.outSizeofT = outSizeofT;
    config.vec = 1;
    config.enableSplitBlocks = true;

    config.inputCheckRules = {{INPUT_IDX_SHAPE, {{ge::DT_INT64}, -1, {1}, nullptr}},
                              {INPUT_IDX_SEED, {{ge::DT_INT64}, 1, {}, nullptr}},
                              {INPUT_IDX_OFFSET, {{ge::DT_INT64}, -1, {}, nullptr}},
                              {INPUT_IDX_MEAN, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {}, nullptr}},
                              {INPUT_IDX_STDEV, {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16}, -1, {}, nullptr}}};
    config.outputCheckRules = {
        {OUTPUT_IDX_Y, {{ge::DT_FLOAT, ge::DT_BF16, ge::DT_FLOAT16}, -1, {0, 1, 2, 3, 4, 5, 6, 7, 8}, nullptr}}};

    return config;
}

StatelessNormalTiling::StatelessNormalTiling(gert::TilingContext* context) : RandomBase(context, BuildOpConfig(context))
{}

static ge::graphStatus TilingPrepare4StatelessNormalTiling(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessNormal");
}

static ge::graphStatus TilingStatelessNormal(gert::TilingContext* tilingContext)
{
    OP_LOGD(tilingContext, "Entering TilingStatelessNormal");
    StatelessNormalTiling tilingObj(tilingContext);
    return tilingObj.DoTiling();
}

IMPL_OP_OPTILING(StatelessNormal)
    .Tiling(TilingStatelessNormal)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessNormalTiling);

} // namespace optiling
