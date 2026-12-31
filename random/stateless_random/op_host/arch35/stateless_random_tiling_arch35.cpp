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
 * \file stateless_random_tiling_arch35.cpp
 * \brief StatelessRandom 使用公共非连续分片，按取值范围选择单字或双字消费。
 */

#include "stateless_random_tiling_arch35.h"
#include <limits>
#include <string>

namespace optiling {

namespace {
constexpr uint16_t INPUT_IDX_SHAPE = 0;
constexpr uint16_t INPUT_IDX_SEED = 1;
constexpr uint16_t INPUT_IDX_OFFSET = 2;
constexpr uint16_t INPUT_IDX_FROM = 3;
constexpr uint16_t INPUT_IDX_TO = 4;
constexpr uint16_t OUTPUT_IDX_Y = 0;

constexpr int64_t DEFAULT_SIZEOF_FLOAT = 4; // dtype 获取失败时的字节兜底（与 sizeof(float) 一致）

constexpr int64_t RAND_INT64_THRESHOLD = 268435456LL; // 2^28
constexpr int32_t FLOAT16_DIGITS = 11;
constexpr int32_t BF16_DIGITS = 8;

void GetMinAndMaxByDtype(ge::DataType dtype, int64_t& dtypeMin, int64_t& dtypeMax)
{
    switch (dtype) {
        case ge::DT_INT8:
            dtypeMin = static_cast<int64_t>(std::numeric_limits<int8_t>::min());
            dtypeMax = static_cast<int64_t>(std::numeric_limits<int8_t>::max());
            break;
        case ge::DT_UINT8:
            dtypeMin = static_cast<int64_t>(std::numeric_limits<uint8_t>::min());
            dtypeMax = static_cast<int64_t>(std::numeric_limits<uint8_t>::max());
            break;
        case ge::DT_INT16:
            dtypeMin = static_cast<int64_t>(std::numeric_limits<int16_t>::min());
            dtypeMax = static_cast<int64_t>(std::numeric_limits<int16_t>::max());
            break;
        case ge::DT_INT32:
            dtypeMin = static_cast<int64_t>(std::numeric_limits<int32_t>::min());
            dtypeMax = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
            break;
        case ge::DT_INT64:
            dtypeMin = static_cast<int64_t>(std::numeric_limits<int64_t>::min());
            dtypeMax = static_cast<int64_t>(std::numeric_limits<int64_t>::max());
            break;
        case ge::DT_FLOAT:
            dtypeMin = -(1L << std::numeric_limits<float>::digits);
            dtypeMax = (1L << std::numeric_limits<float>::digits);
            break;
        case ge::DT_FLOAT16:
            dtypeMin = -(1L << FLOAT16_DIGITS);
            dtypeMax = (1L << FLOAT16_DIGITS);
            break;
        case ge::DT_BF16:
            dtypeMin = -(1L << BF16_DIGITS);
            dtypeMax = (1L << BF16_DIGITS);
            break;
        case ge::DT_BOOL:
            dtypeMin = 0;
            dtypeMax = 1;
            break;
        default:
            dtypeMin = 0;
            dtypeMax = 0;
            break;
    }
}

bool NeedRand64Mode(gert::TilingContext* context, ge::DataType outputDtype)
{
    auto fromTensor = context->GetOptionalInputTensor(INPUT_IDX_FROM);
    auto toTensor = context->GetOptionalInputTensor(INPUT_IDX_TO);
    if (fromTensor == nullptr && toTensor == nullptr) {
        return outputDtype == ge::DT_INT64;
    }

    int64_t from = 0;
    uint64_t range = 0;
    if (fromTensor != nullptr) {
        auto fromData = fromTensor->GetData<int64_t>();
        if (fromData == nullptr) {
            return false;
        }
        from = fromData[0];
    }
    if (toTensor != nullptr) {
        auto toData = toTensor->GetData<int64_t>();
        if (toData == nullptr || from >= toData[0]) {
            return false;
        }
        range = static_cast<uint64_t>(toData[0]) - static_cast<uint64_t>(from);
    } else {
        int64_t dtypeMin = 0;
        int64_t dtypeMax = 0;
        GetMinAndMaxByDtype(outputDtype, dtypeMin, dtypeMax);
        if (from > dtypeMax) {
            return false;
        }
        range = static_cast<uint64_t>(dtypeMax) + 1 - static_cast<uint64_t>(from);
    }
    return range == 0 || range >= static_cast<uint64_t>(RAND_INT64_THRESHOLD);
}

} // namespace

RandomSimdTilingConfig StatelessRandomTiling::BuildOpConfig(gert::TilingContext* context)
{
    RandomSimdTilingConfig config;

    int64_t outputSize = -1;
    auto outputShape = context->GetOutputShape(OUTPUT_IDX_Y);
    if (outputShape != nullptr) {
        outputSize = outputShape->GetStorageShape().GetShapeSize();
    }
    int64_t outSizeofT = DEFAULT_SIZEOF_FLOAT;
    ge::DataType outputDtype = ge::DT_FLOAT;
    auto outputDesc = context->GetOutputDesc(OUTPUT_IDX_Y);
    if (outputDesc != nullptr) {
        outputDtype = outputDesc->GetDataType();
        outSizeofT = static_cast<int64_t>(ge::GetSizeByDataType(outputDtype));
    }

    config.outputSize = outputSize;
    config.outSizeofT = outSizeofT;
    config.vec = 1;
    config.enableSplitBlocks = true;
    config.rand64Mode = NeedRand64Mode(context, outputDtype);

    config.inputCheckRules = {{INPUT_IDX_SHAPE, {{ge::DT_INT64}, -1, {1}, nullptr}},
                              {INPUT_IDX_SEED, {{ge::DT_INT64}, 1, {}, nullptr}},
                              {INPUT_IDX_OFFSET, {{ge::DT_INT64}, 1, {}, nullptr}}};
    config.outputCheckRules = {{OUTPUT_IDX_Y,
                                {{ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT64, ge::DT_INT32, ge::DT_INT16,
                                  ge::DT_INT8, ge::DT_UINT8, ge::DT_BOOL},
                                 -1,
                                 {0, 1, 2, 3, 4, 5, 6, 7, 8},
                                 nullptr}}};

    return config;
}

StatelessRandomTiling::StatelessRandomTiling(gert::TilingContext* context) : RandomBase(context, BuildOpConfig(context))
{}

ge::graphStatus StatelessRandomTiling::FillOpTilingData()
{
    auto outputDesc = context_->GetOutputDesc(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    auto outputDtype = outputDesc->GetDataType();

    auto fromTensor = context_->GetOptionalInputTensor(INPUT_IDX_FROM);
    auto toTensor = context_->GetOptionalInputTensor(INPUT_IDX_TO);

    int64_t dtypeMin = 0;
    int64_t dtypeMax = 0;
    int64_t from = 0;
    uint64_t range = 0;
    if (fromTensor != nullptr) {
        auto fromData = fromTensor->GetData<int64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, fromData);
        from = fromData[0];
    }
    if (toTensor != nullptr) {
        auto toData = toTensor->GetData<int64_t>();
        OP_CHECK_NULL_WITH_CONTEXT(context_, toData);
        if (from >= toData[0]) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(context_->GetNodeName(), "from, to",
                                                   (std::to_string(from) + ", " + std::to_string(toData[0])).c_str(),
                                                   "from must be less than to");
            return ge::GRAPH_FAILED;
        }
        range = static_cast<uint64_t>(toData[0]) - static_cast<uint64_t>(from);
    } else {
        GetMinAndMaxByDtype(outputDtype, dtypeMin, dtypeMax);
        if (from > dtypeMax) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context_->GetNodeName(), "from", std::to_string(from).c_str(),
                ("from exceeds the default upper bound " + std::to_string(dtypeMax) + " for output dtype " +
                 std::to_string(static_cast<int32_t>(outputDtype)))
                    .c_str());
            return ge::GRAPH_FAILED;
        }
        range = static_cast<uint64_t>(dtypeMax) + 1 - static_cast<uint64_t>(from);
    }
    tilingData_.from = from;
    tilingData_.range = range;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4StatelessRandom(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4StatelessRandom running stateless_random tiling.");
    StatelessRandomTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepare4StatelessRandom(gert::TilingParseContext* context)
{
    return RandomTilingParseArch35(context, "StatelessRandom");
}

IMPL_OP_OPTILING(StatelessRandom)
    .Tiling(Tiling4StatelessRandom)
    .TilingParse<RandomOperatorCompileInfo>(TilingPrepare4StatelessRandom)
    .TilingInputsDataDependency({INPUT_IDX_FROM, INPUT_IDX_TO});

} // namespace optiling
