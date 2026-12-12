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
 * \file segsum_tiling_arch35.cpp
 * \brief arch35 / Ascend950 tiling implementation for Segsum.
 */
#include <algorithm>
#include "segsum_tiling_arch35.h"
#include "../../op_kernel/arch35/segsum_struct.h"
#include "log/log.h"

namespace optiling {

using namespace SegsumArch35;

namespace {
constexpr int64_t UNKNOWN_RANK_DIM = -2;
constexpr uint8_t BYTE_LEN_4 = 4;
constexpr uint8_t BYTE_LEN_2 = 2;
constexpr int32_t BLOCK = 32;
constexpr uint64_t RESERVED_UB = 1024;
constexpr uint32_t STRIPE_TILING_KEY = 0;
constexpr uint32_t ROW_BLOCK_TILING_KEY = 1;
constexpr int32_t SEGSUM_MIN_DIM_NUM = 3;
constexpr int32_t SEGSUM_MAX_DIM_NUM = 4;
} // namespace

uint8_t SegsumTilingArch35::GetDataTypeSize() const
{
    switch (dataType) {
        case ge::DT_FLOAT:
            return BYTE_LEN_4;
        case ge::DT_FLOAT16:
            return BYTE_LEN_2;
        case ge::DT_BF16:
            return BYTE_LEN_2;
        default:
            return BYTE_LEN_4;
    }
}

// Declared domain (docs/aclnnExpSegsum.md): x rank is 3~4, y rank = x rank + 1 with y's last
// dim repeating x's last dim. The aclnn gate enforces it; the tiling entry is independently
// callable and must not index dim -1 (rank 0) or plan against a mismatched y.
ge::graphStatus SegsumTilingArch35::CheckShapeRelation(const gert::Shape& inputShape) const
{
    const int32_t inputDim = static_cast<int32_t>(inputShape.GetDimNum());
    if (inputDim < SEGSUM_MIN_DIM_NUM || inputDim > SEGSUM_MAX_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(tilingContext->GetNodeName(), "x", std::to_string(inputDim),
                                                 "The dim num of x must be 3 or 4.");
        return ge::GRAPH_FAILED;
    }
    auto srcOutputShape = tilingContext->GetOutputShape(0);
    OP_CHECK_IF(srcOutputShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "y"),
                return ge::GRAPH_FAILED);
    auto outputShape = srcOutputShape->GetOriginShape();
    const int32_t outputDim = static_cast<int32_t>(outputShape.GetDimNum());
    bool relationValid = (outputDim == inputDim + 1);
    for (int32_t i = 0; relationValid && i < outputDim; i++) {
        const int32_t inputIdx = (i == outputDim - 1) ? inputDim - 1 : i;
        relationValid = (outputShape.GetDim(i) == inputShape.GetDim(inputIdx));
    }
    if (!relationValid) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            tilingContext->GetNodeName(), "x, y",
            Ops::Base::ToString(inputShape) + ", " + Ops::Base::ToString(outputShape),
            "The dim num of y must be x's dim num + 1, and y's dims must equal "
            "x's dims with the last dim repeating x's last dim.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SegsumTilingArch35::ParseInputAttrs()
{
    auto srcInputShape = tilingContext->GetInputShape(0);
    OP_CHECK_IF(srcInputShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    auto inputShape = srcInputShape->GetOriginShape();
    OP_CHECK_IF(CheckShapeRelation(inputShape) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext->GetNodeName(), "Segsum arch35 CheckShapeRelation failed"),
                return ge::GRAPH_FAILED);
    // 静态契约：不支持动态 rank（-2）与动态 shape（-1），干净拒绝而非带脏 tiling data 上板
    int32_t inputDim = static_cast<int32_t>(inputShape.GetDimNum());
    OP_CHECK_IF(inputDim == 1 && inputShape.GetDim(0) == UNKNOWN_RANK_DIM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(tilingContext->GetNodeName(), "x", "unknown rank",
                                                         "dynamic rank (-2) is not supported"),
                return ge::GRAPH_FAILED);
    for (int32_t i = 0; i < inputDim; ++i) {
        OP_CHECK_IF(inputShape.GetDim(i) < 0,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                        tilingContext->GetNodeName(), "x", std::to_string(inputShape.GetDim(i)).c_str(),
                        "dynamic shape (-1) is not supported and static dims must be non-negative"),
                    return ge::GRAPH_FAILED);
    }
    for (int32_t i = 0; i < inputDim - 1; i++) {
        batches *= inputShape.GetDim(i);
    }
    tailDimLength = inputShape.GetDim(inputDim - 1);

    auto inputDesc = tilingContext->GetInputDesc(0);
    OP_CHECK_IF(inputDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    dataType = inputDesc->GetDataType();
    return ge::GRAPH_SUCCESS;
}

void SegsumTilingArch35::GetNeedCoreNum(uint32_t coreNumPlatform)
{
    averageBatches = CeilA2B(batches, static_cast<int64_t>(coreNumPlatform));
    needCoreNum = static_cast<uint32_t>(CeilA2B(batches, averageBatches));
}

void SegsumTilingArch35::GetTilingKey(uint64_t ubSizePlatform)
{
    const int64_t dataTypeSize = static_cast<int64_t>(GetDataTypeSize());
    const int64_t blockElement = BLOCK / dataTypeSize;
    const bool isFloat = (dataTypeSize == BYTE_LEN_4);
    rowLen = CeilA2B(tailDimLength, blockElement) * blockElement;

    const int64_t ubAvailable = static_cast<int64_t>(ubSizePlatform - RESERVED_UB);
    // All buffers coexist: input/output in T and, for narrow T, their FP32 views.
    // Multiples of 64 sequences keep every UB buffer and core output boundary aligned.
    constexpr int64_t batchAlign = 64;
    constexpr int64_t minBatch = 256;
    constexpr int64_t maxBatch = 1024;
    constexpr int64_t maxFillBatch = 32768;
    // Choose packed sequences when the peak live buffers can hold at least one batch tile.
    // Divide before comparing to avoid forming length squared for large fallback inputs.
    const int64_t packedScalarBytes = dataTypeSize + (isFloat ? 0 : BYTE_LEN_4);
    const int64_t packedElementBudget = ubAvailable / (minBatch * packedScalarBytes);
    const bool packedFits = tailDimLength == 1 ||
                            (tailDimLength > 1 && packedElementBudget / tailDimLength > tailDimLength);
    if (packedFits && averageBatches >= minBatch) {
        const int64_t bytesPerBatch = tailDimLength == 1 ? dataTypeSize :
                                                           (tailDimLength + tailDimLength * tailDimLength) *
                                                               (dataTypeSize + (isFloat ? 0 : BYTE_LEN_4));
        const int64_t workLimit = CeilA2B(averageBatches, batchAlign) * batchAlign;
        int64_t batchTile = std::min(ubAvailable / bytesPerBatch, workLimit);
        batchTile = std::min(batchTile, tailDimLength == 1 ? maxFillBatch : maxBatch);
        batchTile = batchTile / batchAlign * batchAlign;
        if (batchTile >= minBatch) {
            averageBatches = CeilA2B(averageBatches, blockElement) * blockElement;
            needCoreNum = static_cast<uint32_t>(CeilA2B(batches, averageBatches));
            // Normal row blocks have rowNum <= length; larger values encode a packed tile.
            rowNum = batchTile * tailDimLength;
            stripeLen = 0;
            tilingKey = ROW_BLOCK_TILING_KEY;
            return;
        }
    }
    // TilingKey 1: x row (plus its fp32 view for non-float dtypes) and the fp32 carry are resident,
    // each extra row costs one fp32 accumulator plus its output buffer (for float the exp buffer
    // doubles as the output buffer).
    const int64_t fixedBytes = rowLen * (dataTypeSize + BYTE_LEN_4 + (isFloat ? 0 : BYTE_LEN_4));
    const int64_t bytesPerRow = rowLen * (BYTE_LEN_4 + BYTE_LEN_4 + (isFloat ? 0 : dataTypeSize));
    if (ubAvailable > fixedBytes && bytesPerRow > 0) {
        rowNum = (ubAvailable - fixedBytes) / bytesPerRow;
    } else {
        rowNum = 0;
    }
    if (rowNum >= 1) {
        rowNum = std::min(rowNum, tailDimLength);
        stripeLen = 0;
        tilingKey = ROW_BLOCK_TILING_KEY;
        return;
    }

    // TilingKey 0: a single row does not fit, split the columns into stripes; every stripe owns
    // its own fp32 carry, and x is streamed in fixed chunks because only one scalar is needed.
    const int64_t chunkBytes = SEGSUM_X_CHUNK_ARCH35 * (dataTypeSize + (isFloat ? 0 : BYTE_LEN_4));
    const int64_t bytesPerColumn = BYTE_LEN_4 + BYTE_LEN_4 + BYTE_LEN_4 + (isFloat ? 0 : dataTypeSize);
    stripeLen = (ubAvailable - chunkBytes) / bytesPerColumn / blockElement * blockElement;
    stripeLen = std::max(stripeLen, blockElement);
    stripeLen = std::min(stripeLen, rowLen);
    rowNum = 0;
    tilingKey = STRIPE_TILING_KEY;
}

void SegsumTilingArch35::FillTilingData(SegsumTilingDataArch35* tiling) const
{
    tiling->needCoreNum = static_cast<int64_t>(needCoreNum);
    tiling->batches = batches;
    tiling->tailDimLength = tailDimLength;
    tiling->averageBatches = averageBatches;
    tiling->rowLen = rowLen;
    tiling->rowNum = rowNum;
    tiling->stripeLen = stripeLen;
}

ge::graphStatus SegsumTilingArch35::RunTiling()
{
    OP_CHECK_IF(ParseInputAttrs() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(tilingContext->GetNodeName(), "Segsum arch35 ParseInputAttrs failed"),
                return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfoPtr = tilingContext->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(tilingContext, "Segsum platform information is unavailable."),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint32_t coreNumPlatform = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF((static_cast<int32_t>(coreNumPlatform) <= 0),
                OP_LOGE(tilingContext->GetNodeName(), "Expected a positive platform AIV core count, but got %u.",
                        coreNumPlatform),
                return ge::GRAPH_FAILED);
    uint64_t ubSizePlatform = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
    OP_CHECK_IF((ubSizePlatform <= RESERVED_UB),
                OP_LOGE(tilingContext, "Segsum platform UB has %lu bytes and must exceed the %lu-byte reservation.",
                        ubSizePlatform, static_cast<uint64_t>(RESERVED_UB)),
                return ge::GRAPH_FAILED);

    if (batches == 0 || tailDimLength == 0) {
        // Runtime requires a non-zero block dimension even when there is nothing to compute.
        needCoreNum = 1;
        averageBatches = 0;
        rowLen = 0;
        rowNum = 0;
        stripeLen = 0;
        tilingKey = ROW_BLOCK_TILING_KEY;
    } else {
        GetNeedCoreNum(coreNumPlatform);
        GetTilingKey(ubSizePlatform);
    }

    auto tiling = tilingContext->GetTilingData<SegsumTilingDataArch35>();
    OP_CHECK_IF(tiling == nullptr,
                OP_LOGE(tilingContext, "Segsum tiling data buffer is unavailable. Required size is %zu bytes.",
                        sizeof(SegsumTilingDataArch35)),
                return ge::GRAPH_FAILED);
    *tiling = SegsumTilingDataArch35{};
    FillTilingData(tiling);

    const auto blockStatus = tilingContext->SetBlockDim(needCoreNum);
    OP_CHECK_IF(blockStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext, "Segsum SetBlockDim(%u) failed with status %u.", needCoreNum, blockStatus),
                return blockStatus);
    const uint64_t encodedKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(tilingKey));
    const auto keyStatus = tilingContext->SetTilingKey(encodedKey);
    OP_CHECK_IF(keyStatus != ge::GRAPH_SUCCESS,
                OP_LOGE(tilingContext, "Segsum SetTilingKey(%lu) failed with status %u.", encodedKey, keyStatus),
                return keyStatus);

    size_t sysWsSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* workspaces = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE(tilingContext, "Segsum tiling workspace size slot 0 is unavailable."),
                return ge::GRAPH_FAILED);
    workspaces[0] = sysWsSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4SegsumArch35(gert::TilingContext* context)
{
    SegsumTilingArch35 tilingObject(context);
    return tilingObject.RunTiling();
}

static ge::graphStatus TilingPrepare4SegsumArch35([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Segsum).Tiling(Tiling4SegsumArch35).TilingParse<SegsumCompileInfoArch35>(TilingPrepare4SegsumArch35);
} // namespace optiling
