/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "experimental/math/pdist/op_kernel/pdist_tiling_data.h"
#include "experimental/math/pdist/op_kernel/pdist_tiling_key.h"
#include "experimental/math/pdist/op_kernel/pdist_constants.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace optiling {

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr size_t WORKSPACE_NUM = 1;
constexpr uint32_t PDIST_UB_ALIGN_BYTES = 32U;
constexpr uint32_t PDIST_BITS_PER_BYTE = 8U;
constexpr uint32_t PDIST_MASK_ALIGN = 64U;
constexpr uint32_t PDIST_REDUCE_PER_REP_OUTPUT = 2U;
constexpr uint32_t PDIST_INPUT_TENSOR_PAIR = 2U;
constexpr uint32_t PDIST_OUT_TENSOR_COUNT = 2U;
constexpr uint32_t PDIST_UB_RESERVE = 1024U;
constexpr float PDIST_DEFAULT_P_VALUE = 2.0f;

static constexpr uint32_t RoundUp(uint32_t value, uint32_t align) { return ((value + align - 1U) / align) * align; }

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t* ubSize, int64_t* coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    *coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(*coreNum <= 0, OP_LOGE(context, "coreNum is invalid: %ld", *coreNum), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, *ubSize);
    OP_CHECK_IF(*ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(WORKSPACE_NUM);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sizeof(float);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseInputParams(gert::TilingContext* context, uint32_t& rows, uint32_t& cols,
                                        ge::DataType& dataType, float& pValue)
{
    const char* nodeName = context->GetNodeName();
    OP_CHECK_NULL_WITH_CONTEXT(context, nodeName);
    auto inputShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    auto shape = inputShape->GetStorageShape();
    OP_CHECK_IF(shape.GetDimNum() != 2U,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(nodeName, "x", std::to_string(shape.GetDimNum()),
                                                         "input x must be a 2D tensor"),
                return ge::GRAPH_FAILED);
    int64_t rowsI64 = shape.GetDim(0);
    int64_t colsI64 = shape.GetDim(1);
    OP_CHECK_IF(
        rowsI64 < 2,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(nodeName, "x", std::to_string(rowsI64), "rows (dim 0) must be >= 2"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(colsI64 < 1 || colsI64 > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(nodeName, "x", std::to_string(colsI64),
                                                         "cols (dim 1) must be in [1, UINT32_MAX]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(rowsI64 > PDIST_MAX_SUPPORTED_ROWS,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(nodeName, "x", std::to_string(rowsI64),
                                                         "rows (dim 0) exceeds max supported 65535"),
                return ge::GRAPH_FAILED);
    rows = static_cast<uint32_t>(rowsI64);
    cols = static_cast<uint32_t>(colsI64);

    auto inputDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    dataType = inputDesc->GetDataType();
    OP_CHECK_IF(dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(nodeName, "x", Ops::Base::ToString(dataType),
                                                      "dtype must be DT_FLOAT or DT_FLOAT16"),
                return ge::GRAPH_FAILED);

    pValue = PDIST_DEFAULT_P_VALUE;
    auto attrP = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrP);
    const float* pPtr = attrP->GetFloat(0);
    if (pPtr != nullptr) {
        pValue = *pPtr;
    }
    OP_CHECK_IF(std::isnan(pValue) || pValue < 0.0f,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "p", std::to_string(pValue),
                                                      "p must be non-negative and not NaN"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static uint32_t ComputeReduceBufSize(uint32_t count)
{
    // Level-2 AscendC::ReduceMax (calIndex=false) writes 2 floats (value, index) per 64-elem repeat
    // into sharedTmpBuffer (and non-c220 ReduceSum writes 1 float per repeat), minimum 1 UB block (32B).
    const uint32_t reduceRepeats = (count > PDIST_MASK_ALIGN) ? (count / PDIST_MASK_ALIGN) : 1U;
    return RoundUp(reduceRepeats * PDIST_REDUCE_PER_REP_OUTPUT * sizeof(float), PDIST_UB_ALIGN_BYTES);
}

static ge::graphStatus ComputeUbBudget(gert::TilingContext* context, uint64_t ubSize, bool isFp16,
                                       uint32_t& ubTensorEachLoop, uint32_t& reduceBufSize)
{
    const uint32_t ubSizeU32 = static_cast<uint32_t>(
        std::min<uint64_t>(ubSize, static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())));
    uint32_t initialUbLoop = ubSizeU32 / (PDIST_INPUT_TENSOR_PAIR * sizeof(float));
    initialUbLoop = (initialUbLoop / PDIST_MASK_ALIGN) * PDIST_MASK_ALIGN;
    reduceBufSize = ComputeReduceBufSize(initialUbLoop);

    const uint32_t cmpBytes = RoundUp(initialUbLoop, PDIST_MASK_ALIGN) / PDIST_BITS_PER_BYTE;
    const uint32_t cmpReserve = RoundUp(cmpBytes, PDIST_UB_ALIGN_BYTES);
    uint32_t reservedBytes = reduceBufSize + PDIST_OUT_TENSOR_COUNT * PDIST_SUM_TENSOR_SIZE * sizeof(float) +
                             cmpReserve + PDIST_UB_RESERVE;
    if (isFp16) {
        reservedBytes += PDIST_SUM_TENSOR_SIZE * sizeof(uint16_t);
    }
    OP_CHECK_IF(ubSizeU32 <= reservedBytes,
                OP_LOGE(context, "UB size %lu too small for reserved %u bytes", ubSize, reservedBytes),
                return ge::GRAPH_FAILED);
    uint32_t availableBytes = ubSizeU32 - reservedBytes;
    const uint32_t bytesPerPair = isFp16 ? (PDIST_INPUT_TENSOR_PAIR * sizeof(float) + sizeof(uint16_t)) :
                                           (PDIST_INPUT_TENSOR_PAIR * sizeof(float));
    ubTensorEachLoop = (availableBytes / bytesPerPair / PDIST_MASK_ALIGN) * PDIST_MASK_ALIGN;
    OP_CHECK_IF(ubTensorEachLoop == 0U, OP_LOGE(context, "UB too small, ubTensorEachLoop is 0"),
                return ge::GRAPH_FAILED);

    reduceBufSize = ComputeReduceBufSize(ubTensorEachLoop);
    return ge::GRAPH_SUCCESS;
}

static void ComputeCoreSplit(uint64_t computeNum, uint32_t& usedCores, uint64_t& numBlockEachCore,
                             uint64_t& lastNumsBlocks, uint64_t& lastNumsNoneFullBlock)
{
    uint64_t neededCores = (computeNum + 7) / 8;
    if (neededCores < usedCores) {
        usedCores = static_cast<uint32_t>(neededCores);
    }
    if (usedCores == 0) {
        usedCores = 1;
    }

    uint64_t dataEachBlock = 8;
    numBlockEachCore = computeNum / usedCores / dataEachBlock;
    uint64_t lastNums = computeNum % (dataEachBlock * usedCores);
    lastNumsBlocks = lastNums / dataEachBlock;
    lastNumsNoneFullBlock = lastNums % dataEachBlock;
}

static ge::graphStatus FillTilingData(gert::TilingContext* context, uint32_t rows, uint32_t cols, float pValue,
                                      uint64_t computeNum, uint32_t ubTensorEachLoop, uint32_t usedCores,
                                      uint32_t reduceBufSize, uint64_t numBlockEachCore, uint64_t lastNumsBlocks,
                                      uint64_t lastNumsNoneFullBlock, ge::DataType dataType)
{
    uint64_t tilingKey = 1;
    if (pValue == 0.0f) {
        tilingKey = 0;
    } else if (std::isinf(pValue)) {
        tilingKey = 2;
    }

    PdistTilingData* tiling = context->GetTilingData<PdistTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(PdistTilingData), 0, sizeof(PdistTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    tiling->rows = rows;
    tiling->cols = cols;
    tiling->pValue = pValue;
    tiling->computeNum = computeNum;
    tiling->ubTensorEachLoop = ubTensorEachLoop;
    tiling->coreNumVar = usedCores;
    tiling->tilingKey = static_cast<uint32_t>(tilingKey);
    tiling->reduceBufSize = reduceBufSize;
    tiling->numBlockEachCore = numBlockEachCore;
    tiling->lastNumsBlocks = lastNumsBlocks;
    tiling->lastNumsNoneFullBlock = lastNumsNoneFullBlock;

    context->SetBlockDim(usedCores);

    uint32_t dTypeX = static_cast<uint32_t>(dataType);
    ASCENDC_TPL_SEL_PARAM(context, dTypeX);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus PdistTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize;
    int64_t coreNum;
    OP_CHECK_IF(GetPlatformInfo(context, &ubSize, &coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "stage=PdistTilingFunc callee=GetPlatformInfo failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "stage=PdistTilingFunc callee=GetWorkspaceSize failed"),
                return ge::GRAPH_FAILED);

    uint32_t rows = 0U;
    uint32_t cols = 0U;
    ge::DataType dataType = ge::DT_FLOAT;
    float pValue = PDIST_DEFAULT_P_VALUE;
    OP_CHECK_IF(ParseInputParams(context, rows, cols, dataType, pValue) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "stage=PdistTilingFunc callee=ParseInputParams failed"),
                return ge::GRAPH_FAILED);

    bool isFp16 = (dataType == ge::DT_FLOAT16);
    uint32_t ubTensorEachLoop = 0U;
    uint32_t reduceBufSize = 0U;
    OP_CHECK_IF(ComputeUbBudget(context, ubSize, isFp16, ubTensorEachLoop, reduceBufSize) != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "stage=PdistTilingFunc callee=ComputeUbBudget failed"),
                return ge::GRAPH_FAILED);

    uint64_t computeNum = static_cast<uint64_t>(rows) * (rows - 1) / 2;
    uint32_t usedCores = static_cast<uint32_t>(coreNum);
    uint64_t numBlockEachCore = 0ULL;
    uint64_t lastNumsBlocks = 0ULL;
    uint64_t lastNumsNoneFullBlock = 0ULL;
    ComputeCoreSplit(computeNum, usedCores, numBlockEachCore, lastNumsBlocks, lastNumsNoneFullBlock);

    return FillTilingData(context, rows, cols, pValue, computeNum, ubTensorEachLoop, usedCores, reduceBufSize,
                          numBlockEachCore, lastNumsBlocks, lastNumsNoneFullBlock, dataType);
}

static ge::graphStatus TilingParseForPdist([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct PdistCompileInfo {};

IMPL_OP_OPTILING(Pdist).Tiling(PdistTilingFunc).TilingParse<PdistCompileInfo>(TilingParseForPdist);

} // namespace optiling
