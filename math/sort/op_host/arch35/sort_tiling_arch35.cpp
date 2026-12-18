/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file sort_tiling_arch35.cpp
 * \brief sort ac tiling impl
 */
#include "sort_tiling_arch35.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/sort_tiling_data.h"
#include "../../op_kernel/arch35/sort_tiling_key.h"
#include "sort_tiling_common.h"

namespace optiling {
// =============================================================================
// Parameter validation
// =============================================================================
ge::graphStatus CheckInputAndOutput(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    const char* nodeName = Ops::Base::GetOpInfo(context->GetNodeName());
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "platformInfo", "Platform information is missing"),
                return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= static_cast<uint64_t>(SIMT_UB),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ubSize", std::to_string(ubSize).c_str(),
                                                      "The value of ubSize must be greater than SIMT_UB."),
                return ge::GRAPH_FAILED);
    sortTileInfo.blockUbSize = Ops::Base::GetUbBlockSize(context);
    OP_LOGI(context->GetNodeName(), "ubSize is %ld, blockUbSize %u", ubSize, sortTileInfo.blockUbSize);
    sortTileInfo.ubSize = static_cast<uint32_t>(ubSize);
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_IF(inputShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "x", "The input storage shape is missing"),
                return ge::GRAPH_FAILED);
    const gert::Shape& inputShape = Ops::Base::EnsureNotScalar(inputShapePtr->GetStorageShape());
    auto yStorage = context->GetOutputShape(0);
    OP_CHECK_IF(yStorage == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "y1", "The sorted values storage shape is missing"),
                return ge::GRAPH_FAILED);
    const gert::Shape& outShape = Ops::Base::EnsureNotScalar(yStorage->GetStorageShape());
    auto yStorage1 = context->GetOutputShape(1);
    OP_CHECK_IF(yStorage1 == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "y2", "The sorted indices storage shape is missing"),
                return ge::GRAPH_FAILED);
    const gert::Shape& outShape1 = Ops::Base::EnsureNotScalar(yStorage1->GetStorageShape());
    if (inputShape.GetShapeSize() == 0 || outShape.GetShapeSize() == 0) {
        const auto sizes = std::to_string(inputShape.GetShapeSize()) + ", " + std::to_string(outShape.GetShapeSize());
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "x, y1", sizes.c_str(),
                                              "The values of shape sizes of x and y1 must be positive.");
        return ge::GRAPH_FAILED;
    }
    if (outShape != outShape1 || outShape != inputShape) {
        const auto shapes = Ops::Base::ToString(inputShape) + ", " + Ops::Base::ToString(outShape) + ", " +
                            Ops::Base::ToString(outShape1);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(nodeName, "x, y1, y2", shapes.c_str(),
                                               "The shapes of x, y1, and y2 must be the same.");
        return ge::GRAPH_FAILED;
    }
    sortTileInfo.rank = inputShape.GetDimNum();
    sortTileInfo.sortAxis = static_cast<int32_t>(sortTileInfo.rank) - 1;
    ComputeAxisDimProducts(inputShape, sortTileInfo.sortAxis, sortTileInfo);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckSortOutputDtypes(gert::TilingContext* context, SortKthTileInfo& sortTileInfo,
                                      ge::DataType dataType)
{
    const char* nodeName = Ops::Base::GetOpInfo(context->GetNodeName());
    auto outDescPtr = context->GetOutputDesc(1);
    OP_CHECK_IF(
        outDescPtr == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "y2", "The sorted indices tensor descriptor is missing"),
        return ge::GRAPH_FAILED);
    auto y2DType = outDescPtr->GetDataType();
    auto outDescPtr0 = context->GetOutputDesc(0);
    OP_CHECK_IF(
        outDescPtr0 == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "y1", "The sorted values tensor descriptor is missing"),
        return ge::GRAPH_FAILED);
    auto y1DType = outDescPtr0->GetDataType();
    OP_CHECK_IF(
        (y2DType != ge::DT_INT64) && (y2DType != ge::DT_INT32),
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "y2", Ops::Base::ToString(y2DType).c_str(), "INT32 or INT64"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(y1DType != dataType,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "x, y1",
                    (Ops::Base::ToString(dataType) + ", " + Ops::Base::ToString(y1DType)).c_str(),
                    "The dtypes of x and y1 must be the same."),
                return ge::GRAPH_FAILED);
    ge::TypeUtils::GetDataTypeLength(y2DType, sortTileInfo.y2DtypeSize);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ComputeNonLastAxisLayout(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, int32_t sortAxis)
{
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_IF(inputShapePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    Ops::Base::GetOpInfo(context->GetNodeName()), "x",
                    "The input storage shape is required to compute the non-last-axis layout"),
                return ge::GRAPH_FAILED);
    const gert::Shape& inputShape = Ops::Base::EnsureNotScalar(inputShapePtr->GetStorageShape());
    ComputeAxisDimProducts(inputShape, sortAxis, sortTileInfo);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SortCheckParams(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    if (CheckInputAndOutput(context, sortTileInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const char* nodeName = Ops::Base::GetOpInfo(context->GetNodeName());
    auto inputDescPtr = context->GetInputDesc(0);
    OP_CHECK_IF(inputDescPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "x", "The input tensor descriptor is missing"),
                return ge::GRAPH_FAILED);
    ge::DataType dataType = inputDescPtr->GetDataType();
    sortTileInfo.dataType = dataType;
    OP_CHECK_IF(
        !ge::TypeUtils::GetDataTypeLength(dataType, sortTileInfo.dtypeSize),
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(dataType).c_str(),
                                  "INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, FLOAT, FLOAT16, BF16"),
        return ge::GRAPH_FAILED);
    if (CheckSortOutputDtypes(context, sortTileInfo, dataType) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    auto const attrs = context->GetAttrs();
    OP_CHECK_IF(attrs == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "attributes", "Attribute list is missing"),
                return ge::GRAPH_FAILED);
    const bool* isDescending = attrs->GetAttrPointer<bool>(1);
    const int64_t* sortAxisPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(isDescending == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "descending", "Bool attribute is missing"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(sortAxisPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(nodeName, "axis", "Int64 attribute is missing"),
                return ge::GRAPH_FAILED);
    int32_t sortAxis = static_cast<int32_t>(*sortAxisPtr);
    sortAxis = sortAxis < 0 ? (sortAxis + static_cast<int32_t>(sortTileInfo.rank)) : sortAxis;
    if (sortAxis < 0 || sortAxis >= static_cast<int32_t>(sortTileInfo.rank)) {
        const auto rank = std::to_string(sortTileInfo.rank);
        const auto validRange = "The axis must be in [-" + rank + ", " + rank + ") for the input rank";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "axis", std::to_string(*sortAxisPtr).c_str(),
                                              validRange.c_str());
        return ge::GRAPH_FAILED;
    }
    sortTileInfo.sortAxis = sortAxis;
    sortTileInfo.isNonLastAxis = (sortAxis != (static_cast<int32_t>(sortTileInfo.rank) - 1));
    if (sortTileInfo.isNonLastAxis) {
        return ComputeNonLastAxisLayout(context, sortTileInfo, sortAxis);
    }
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// UB computation and layout helpers
// =============================================================================
void SetSortTmpSize(ge::DataType dataType, uint32_t tileData, bool isDescend, SortKthTileInfo& sortTileInfo)
{
    int64_t realLen = std::min(sortTileInfo.lastAxis, static_cast<int64_t>(tileData));
    std::vector<int64_t> shapeVec = {realLen};
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = isDescend;
    // The one-core kernel uses Sort's implicit-index overload. sourceOrder is
    // consumed only after Sort to restore signed-zero signs by output index.
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0;
    uint32_t minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, config, maxValue, minValue);
    OP_LOGI("RadixSortTiling", "api of sort shape is %ld, maxUb is %u", realLen, maxValue);
    sortTileInfo.tmpUbSize = maxValue;
    return;
}

// =============================================================================
// Non-last axis helpers
// =============================================================================
static bool TryGetSortNonLastTileCount(const SortKthTileInfo& info, uint32_t innerChunk, uint32_t& innerLoopNum,
                                       uint64_t& tileCount)
{
    if (innerChunk == 0U || info.innerSize <= 0 || info.outerSize <= 0) {
        return false;
    }
    uint64_t innerLoopNum64 = Ops::Base::CeilDiv(static_cast<uint64_t>(info.innerSize),
                                                 static_cast<uint64_t>(innerChunk));
    if (innerLoopNum64 == 0U || innerLoopNum64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    tileCount = static_cast<uint64_t>(info.outerSize) * innerLoopNum64;
    innerLoopNum = static_cast<uint32_t>(innerLoopNum64);
    return tileCount > 0U;
}

// Clamp batchSize to innerSize, then compute total tile count across all outer batches.
// Returns false on overflow or zero tile count.
bool ComputeSortNonLastBatchPlan(const SortKthTileInfo& sortTileInfo, uint32_t& batchSize, uint32_t& innerLoopNum,
                                 uint32_t& batchNum)
{
    batchSize = static_cast<uint32_t>(
        std::min<uint64_t>(static_cast<uint64_t>(batchSize), static_cast<uint64_t>(sortTileInfo.innerSize)));
    if (!ComputeNonLastBatchNum(sortTileInfo.outerSize, sortTileInfo.innerSize, batchSize, batchNum)) {
        return false;
    }
    uint64_t tileCount64 = 0;
    if (!TryGetSortNonLastTileCount(sortTileInfo, batchSize, innerLoopNum, tileCount64)) {
        return false;
    }
    if (tileCount64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    batchNum = static_cast<uint32_t>(tileCount64);
    return batchNum > 0;
}

bool IsRadixSortOneCore(SortKthTileInfo& sortTileInfo)
{
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        return false;
    }
    uint32_t xUbSize = 0;
    uint32_t y2UbSize = 0;
    if (!ComputeRadixOneCoreUbSizes(sortTileInfo.lastAxis, sortTileInfo.dtypeSize,
                                    static_cast<uint32_t>(sizeof(int32_t)), sortTileInfo.blockUbSize, xUbSize,
                                    y2UbSize)) {
        return false;
    }

    // For int64 output, the kernel writes the temporary uint32 indices in the upper half.
    uint32_t halfNum = y2UbSize / static_cast<uint32_t>(sizeof(int32_t));
    if (sortTileInfo.y2DtypeSize == static_cast<uint32_t>(sizeof(int64_t)) &&
        !TryExpandRadixOneCoreIndexUbForInt64(y2UbSize)) {
        return false;
    }
    sortTileInfo.keyParams0 = xUbSize;
    sortTileInfo.keyParams1 = y2UbSize;
    sortTileInfo.keyParams2 = halfNum;
    sortTileInfo.keyParams3 = 1;
    int64_t sourceOrderBytes = NeedsSignedZeroSourceOrder(sortTileInfo.dataType) ?
                                   static_cast<int64_t>(halfNum) * sizeof(uint32_t) :
                                   0;
    // keyParams3 records whether the queues can use double buffer after reserving Sort tmp UB.
    int64_t oneBufferQueSize = static_cast<int64_t>(xUbSize) * 2 + static_cast<int64_t>(y2UbSize);
    int64_t remainUb = static_cast<int64_t>(sortTileInfo.ubSize) - oneBufferQueSize - sourceOrderBytes;
    if (remainUb <= static_cast<int64_t>(0)) {
        return false;
    }
    remainUb = (remainUb / static_cast<int64_t>(sortTileInfo.blockUbSize)) *
               static_cast<int64_t>(sortTileInfo.blockUbSize);
    SetSortTmpSize(sortTileInfo.dataType, static_cast<uint32_t>(sortTileInfo.lastAxis), sortTileInfo.isDescend,
                   sortTileInfo);
    int64_t tmpUb = static_cast<int64_t>(sortTileInfo.tmpUbSize);
    OP_LOGI("RadixSortTiling", "remainUb is %ld, tmpUb is %ld", remainUb, tmpUb);
    if (tmpUb > remainUb) {
        return false;
    }

    int64_t doubleBufferRemainUb = static_cast<int64_t>(sortTileInfo.ubSize) - oneBufferQueSize * DOUBLE_BUFFER_NUM -
                                   sourceOrderBytes;
    doubleBufferRemainUb = (doubleBufferRemainUb / static_cast<int64_t>(sortTileInfo.blockUbSize)) *
                           static_cast<int64_t>(sortTileInfo.blockUbSize);
    if (tmpUb <= doubleBufferRemainUb) {
        sortTileInfo.keyParams3 = DOUBLE_BUFFER_NUM;
    }
    OP_LOGI("RadixSortTiling", "radix one-core bufferNum is %u", sortTileInfo.keyParams3);
    return true;
}

// =============================================================================
// Individual strategy Set functions
// =============================================================================
bool IsAxisOneCopy(const SortKthTileInfo& sortTileInfo) { return sortTileInfo.lastAxis == static_cast<int64_t>(1); }

ge::graphStatus SetAxisOneCopyTiling(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    // double buffer
    const uint64_t bytesPerElem = 2ULL * (static_cast<uint64_t>(sortTileInfo.dtypeSize) + sortTileInfo.y2DtypeSize);
    if (bytesPerElem == 0) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x",
                                              Ops::Base::ToString(sortTileInfo.dataType).c_str(),
                                              "The dtype size of x must be greater than 0.");
        return ge::GRAPH_FAILED;
    }
    uint64_t copyElemsPerLoop64 = static_cast<uint64_t>(sortTileInfo.ubSize) / bytesPerElem;
    if (copyElemsPerLoop64 == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "copyElemsPerLoop",
                                              std::to_string(copyElemsPerLoop64).c_str(),
                                              "The value of copyElemsPerLoop must be greater than 0.");
        return ge::GRAPH_FAILED;
    }
    if (copyElemsPerLoop64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "copyElemsPerLoop", std::to_string(copyElemsPerLoop64).c_str(),
            "The value of copyElemsPerLoop must be less than or equal to uint32 max.");
        return ge::GRAPH_FAILED;
    }
    const uint64_t totalElems = static_cast<uint64_t>(sortTileInfo.unsortedDim) * sortTileInfo.lastAxis;
    uint64_t loopTimes64 = (totalElems + copyElemsPerLoop64 - 1) / copyElemsPerLoop64;
    if (loopTimes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "loopTimes", std::to_string(loopTimes64).c_str(),
                                              "The value of loopTimes must be less than or equal to uint32 max.");
        return ge::GRAPH_FAILED;
    }
    uint32_t loopTimes = static_cast<uint32_t>(loopTimes64);

    uint32_t coreNumNeed = std::min(sortTileInfo.maxCoreNum, loopTimes);
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(copyElemsPerLoop64);
    sortTileInfo.keyParams0 = sortTileInfo.numTileDataSize;
    sortTileInfo.keyParams1 = loopTimes;
    sortTileInfo.coreNumNeed = coreNumNeed;
    sortTileInfo.unsortedDimParallel = coreNumNeed;
    sortTileInfo.lastDimTileNum = 1;
    sortTileInfo.lastDimNeedCore = 1;
    sortTileInfo.sortLoopTimes = Ops::Base::CeilDiv(static_cast<int64_t>(loopTimes), static_cast<int64_t>(coreNumNeed));
    sortTileInfo.tmpUbSize = 0;

    size_t* userWorkSpaceSize = GetSortWorkspaceSizes(*context);
    if (userWorkSpaceSize == nullptr) {
        return ge::GRAPH_FAILED;
    }
    userWorkSpaceSize[0] = 0;
    OP_LOGI("AxisOneCopyTiling", "totalElems %lu, copyElemsPerLoop %u, loopTimes %u, coreNumNeed %u", totalElems,
            sortTileInfo.keyParams0, sortTileInfo.keyParams1, coreNumNeed);
    return ge::GRAPH_SUCCESS;
}

bool FillSmallAxisBatched(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, const SmallAxisRoutePlan& plan)
{
    size_t* userWorkSpaceSize = GetSortWorkspaceSizes(*context);
    if (userWorkSpaceSize == nullptr) {
        return false;
    }

    sortTileInfo.ubSize = sortTileInfo.ubSize - SIMT_UB; // reserve 32KB for SIMT kernel scratch
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.lastAxis);
    sortTileInfo.keyParams0 = plan.batchSize;                // rows per batch
    sortTileInfo.keyParams1 = plan.batchNum;                 // total batches
    sortTileInfo.keyParams2 = plan.useRankInverse ? 1U : 0U; // enable rank-inverse second pass
    // A non-last axis whose trailing-dimension product is one is physically contiguous.
    bool useNonLastLayout = sortTileInfo.isNonLastAxis && sortTileInfo.innerSize != 1;
    sortTileInfo.keyParams3 = useNonLastLayout ? 1U : 0U; // non-last axis flag
    sortTileInfo.keyParams4 = 0U;                         // grouped outer slices per batch
    if (useNonLastLayout) {
        if (plan.groupOuterSlices) {
            sortTileInfo.keyParams4 = plan.batchSize / static_cast<uint32_t>(sortTileInfo.innerSize);
            sortTileInfo.innerLoopNum = 1U;
        } else {
            uint64_t tileCount64 = 0;
            TryGetSortNonLastTileCount(sortTileInfo, plan.batchSize, sortTileInfo.innerLoopNum, tileCount64);
        }
    }
    sortTileInfo.coreNumNeed = plan.blockDim;
    sortTileInfo.tmpUbSize = plan.tmpUbSize;
    userWorkSpaceSize[0] = 0;
    return true;
}

// Compute per-row UB footprint for merge-sort multi-core kernel, then derive
// how many rows fit in available UB via ComputeMergeMoreCoreTiling.
ge::graphStatus SetMergeMoreCoreTiling(gert::TilingContext* context, SortKthTileInfo& info)
{
    uint32_t byteNum = MERGE_SORT_LIST_NUM * MERGE_SORT_DATA_BYTES * 2;       // value double buffer
    byteNum += MERGE_SORT_LIST_NUM * static_cast<uint32_t>(sizeof(uint32_t)); // int32 index
    if (info.y2DtypeSize == sizeof(int64_t)) {
        byteNum += MERGE_SORT_LIST_NUM * static_cast<uint32_t>(sizeof(int64_t)); // int64 index extra
    }
    byteNum += MERGE_SORT_LIST_NUM * info.dtypeSize;
    OP_CHECK_IF(
        !ComputeMergeMoreCoreTiling(context, info, byteNum),
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context->GetNodeName()), "tiling",
                                                 "Unable to prepare the multi-core merge partitions and buffers"),
        return ge::GRAPH_FAILED);
    OP_LOGI("[mergeSort]", "maxDealingNum: %u, syncMergeBlockSize: %u", info.keyParams0, info.keyParams1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BuildRadixOneCorePlan(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    sortTileInfo.lastDimNeedCore = static_cast<uint32_t>(1);
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.lastAxis);
    sortTileInfo.lastDimTileNum = static_cast<uint32_t>(1);
    uint64_t sortLoopTimes64 = Ops::Base::CeilDiv(sortTileInfo.unsortedDim,
                                                  static_cast<int64_t>(sortTileInfo.maxCoreNum));
    if (sortLoopTimes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "sortLoopTimes",
                                              std::to_string(sortLoopTimes64).c_str(),
                                              "The value of sortLoopTimes must be less than or equal to uint32 max.");
        return ge::GRAPH_FAILED;
    }
    sortTileInfo.sortLoopTimes = static_cast<uint32_t>(sortLoopTimes64);
    if (sortTileInfo.sortLoopTimes > static_cast<uint32_t>(1)) {
        sortTileInfo.coreNumNeed = sortTileInfo.maxCoreNum;
    } else {
        uint32_t core = static_cast<uint32_t>(sortTileInfo.unsortedDim) % sortTileInfo.maxCoreNum;
        sortTileInfo.coreNumNeed = core == uint32_t(0) ? sortTileInfo.maxCoreNum : core;
    }
    sortTileInfo.unsortedDimParallel = sortTileInfo.coreNumNeed;
    sortTileInfo.workspaceSize = 0;
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// Fill and print functions
// =============================================================================
void FillTilingDataSort(SortKthTileInfo& info, SortRegBaseTilingData* sortTilingData)
{
    PlanToTilingData(info, sortTilingData);
    sortTilingData->outputIndexRowBytes = info.outputIndexRowBytes;
    return;
}

void PrintTilingDataSort(gert::TilingContext* context, SortKthTileInfo& sortTileInfo)
{
    OP_LOGI(context->GetNodeName(),
            "realCoreNum %u, numTileDataSize %u, unsortedDimParallel %u, "
            "lastDimTileNum %u, sortLoopTimes %u, lastDimNeedCore %u, keyParams0 %u, keyParams1 %u "
            "keyParams2 %u, keyParams3 %u, keyParams4 %u, keyParams5 %u, tmpUbSize %u, "
            "lastAxisNum %ld, unsortedDimNum %ld, outerSize %ld, innerSize %ld, innerChunk %u ",
            sortTileInfo.coreNumNeed, sortTileInfo.numTileDataSize, sortTileInfo.unsortedDimParallel,
            sortTileInfo.lastDimTileNum, sortTileInfo.sortLoopTimes, sortTileInfo.lastDimNeedCore,
            sortTileInfo.keyParams0, sortTileInfo.keyParams1, sortTileInfo.keyParams2, sortTileInfo.keyParams3,
            sortTileInfo.keyParams4, sortTileInfo.keyParams5, sortTileInfo.tmpUbSize, sortTileInfo.lastAxis,
            sortTileInfo.unsortedDim, sortTileInfo.outerSize, sortTileInfo.innerSize, sortTileInfo.innerChunk);
    return;
}

ge::graphStatus SetMergeSortTiling(gert::TilingContext* context, SortKthTileInfo& info, bool useUbCapacity = false)
{
    // A rejected candidate falls through to another schedule; it is not a tiling error.
    if (!ComputeMergeSortTiling(context, info, info.y2DtypeSize, useUbCapacity)) {
        return ge::GRAPH_FAILED;
    }
    info.keyParams5 = 0U;
    // This is a measured batching policy, not a dtype/UB capability check. It must match
    // the FP16/int64-only SortBatchedRows instantiation; other types keep row-local proposals.
    if (info.dataType == ge::DT_FLOAT16 && info.y2DtypeSize == sizeof(int64_t) &&
        info.keyParams0 >= SORT_BATCH_MERGE_MIN_ROWS) {
        uint64_t batchElements = static_cast<uint64_t>(info.keyParams0) * info.keyParams3;
        constexpr uint32_t proposalBytes = sizeof(float) + sizeof(uint32_t);
        uint64_t queueBytesPerElement = static_cast<uint64_t>(info.keyParams4) *
                                        (2U * info.dtypeSize + info.y2DtypeSize);
        // Batched merge keeps a B32 index sequence and two 8-byte proposal arrays
        // for every row, in addition to the existing double-buffered I/O queues.
        constexpr uint32_t maxSortElements = std::numeric_limits<uint8_t>::max() * SORT32_SMALL_AXIS_THRESHOLD;
        if (batchElements <= maxSortElements) {
            uint64_t requiredUb = batchElements * (queueBytesPerElement + sizeof(uint32_t) + 2U * proposalBytes);
            if (requiredUb <= info.ubSize) {
                info.keyParams5 = 1U;
            }
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SetMergeIntraCoreTiling(gert::TilingContext* context, SortKthTileInfo& info)
{
    OP_CHECK_IF(!ComputeMergeIntraCoreTiling(context, info),
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(Ops::Base::GetOpInfo(context->GetNodeName()), "tiling",
                                                         "Unable to prepare the per-core merge partitions and buffers"),
                return ge::GRAPH_FAILED);
    if (info.lastDimTileNum == SORT_RESIDENT_MERGE_MAX_BLOCKS) {
        constexpr uint32_t proposalBytes = sizeof(float) + sizeof(uint32_t);
        constexpr uint32_t scratchBytes = sizeof(float) + sizeof(uint32_t) + proposalBytes;
        constexpr uint32_t residentBytes = 2U * SORT_RESIDENT_MERGE_MIN_BLOCKS * proposalBytes + scratchBytes;
        uint64_t blockSize = Ops::Base::CeilAlign(
            Ops::Base::CeilDiv(static_cast<uint64_t>(info.lastAxis),
                               static_cast<uint64_t>(SORT_RESIDENT_MERGE_MIN_BLOCKS)),
            static_cast<uint64_t>(SORT32_SMALL_AXIS_THRESHOLD));
        if (blockSize > 0 && blockSize <= MERGE_SORT_MAX_LIST_LENGTH && blockSize * residentBytes <= info.ubSize) {
            // Resident two-list merging permits larger initial blocks; the old workspace remains an upper bound.
            info.numTileDataSize = static_cast<uint32_t>(blockSize);
            info.lastDimTileNum = SORT_RESIDENT_MERGE_MIN_BLOCKS;
            info.keyParams3 = info.numTileDataSize * SORT_RESIDENT_MERGE_MIN_BLOCKS;
            info.keyParams5 = static_cast<uint32_t>(INT32_MAX / blockSize);
        }
    }
    OP_LOGI("MergeIntraCoreTiling",
            "B %ld, N %ld, batchPerCore %u, actualCoreNum %u, blockSortSize %u, extractChunkSize %u, "
            "blocksPerRow %u, alignNum %u, ubSize %u",
            info.unsortedDim, info.lastAxis, info.keyParams0, info.coreNumNeed, info.numTileDataSize, info.keyParams4,
            info.lastDimTileNum, info.keyParams3, info.ubSize);
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// Try functions
// =============================================================================
bool TrySmallAxis(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (sortTileInfo.lastAxis > static_cast<int64_t>(SMALL_AXIS_THRESHOLD)) {
        return false;
    }
    if (IsAxisOneCopy(sortTileInfo)) {
        if (SetAxisOneCopyTiling(context, sortTileInfo) != ge::GRAPH_SUCCESS) {
            return false;
        }
        schId = SORT_SCHID_7;
        return true;
    }
    SmallAxisRoutePlan smallAxisRoutePlan;
    bool isPhysicallyContiguous = sortTileInfo.isNonLastAxis && sortTileInfo.innerSize == 1;
    bool selected = false;
    if (isPhysicallyContiguous) {
        selected = SelectSmallAxisRoute(sortTileInfo, smallAxisRoutePlan);
    } else if (sortTileInfo.isNonLastAxis) {
        selected = SelectSortNonLastSmallAxisRoute(sortTileInfo, smallAxisRoutePlan);
    } else {
        selected = SelectSmallAxisRoute(sortTileInfo, smallAxisRoutePlan);
    }
    if (!selected) {
        return false;
    }
    // Small-axis schedules also support non-last axes by batching adjacent inner positions.
    // Try them before the generic tile-local transpose path because they have lower setup cost.
    if (smallAxisRoutePlan.kind == SmallAxisRouteKind::TWO_STAGE) {
        // Keep sch6 for last-axis and physically contiguous innerSize==1 layouts. Strided non-last layouts use
        // sch11 so their Sort-only batching and GM mapping cannot change the KthValue/last-axis binary.
        schId = sortTileInfo.isNonLastAxis && sortTileInfo.innerSize != 1 ? SORT_SCHID_11 : SORT_SCHID_6;
    } else if (smallAxisRoutePlan.kind == SmallAxisRouteKind::INSERTION) {
        schId = SORT_SCHID_5;
    } else {
        return false;
    }
    return FillSmallAxisBatched(context, sortTileInfo, smallAxisRoutePlan);
}

static bool TryAlignBytesToUint32(uint64_t bytes, uint32_t alignBytes, uint32_t& alignedBytes)
{
    if (bytes > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    uint64_t alignedBytes64 = Ops::Base::CeilAlign<uint64_t>(bytes, static_cast<uint64_t>(alignBytes));
    if (alignedBytes64 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    alignedBytes = static_cast<uint32_t>(alignedBytes64);
    return true;
}

static bool AddBankRotationPadding(uint32_t blockBytes, uint32_t& rowBytes)
{
    // A merge row stride spanning a multiple of two 32-byte blocks repeatedly addresses the same bank groups.
    // One allocated block of padding rotates successive row starts without changing the logical Sort length.
    constexpr uint32_t bankConcentrationStrideBlocks = 2U;
    if (blockBytes == 0U || blockBytes > std::numeric_limits<uint32_t>::max() / bankConcentrationStrideBlocks) {
        return false;
    }
    uint32_t bankConcentrationGranularityBytes = bankConcentrationStrideBlocks * blockBytes;
    if (rowBytes % bankConcentrationGranularityBytes != 0U) {
        return true;
    }
    if (rowBytes > std::numeric_limits<uint32_t>::max() - blockBytes) {
        return false;
    }
    rowBytes += blockBytes;
    return true;
}

struct SortNonLastUbLayout {
    uint32_t inputRowBytes = 0;       // one row of input along inner axis
    uint32_t valueAxisBytes = 0;      // sort-axis value buffer per inner position
    uint32_t indexAxisBytes = 0;      // sort-axis index buffer per inner position
    uint32_t outputIndexRowBytes = 0; // one row of output index along inner axis
};

static bool ComputeSortNonLastUbLayout(const SortKthTileInfo& sortTileInfo, uint32_t innerChunk, uint32_t sortCount,
                                       bool useMergeSort, SortNonLastUbLayout& layout)
{
    uint32_t align = sortTileInfo.blockUbSize;
    uint32_t sortDtypeSize = GetNonLastSortDtypeSize(sortTileInfo.dtypeSize, useMergeSort, sortTileInfo.dataType);
    uint64_t valueAxisRawBytes = static_cast<uint64_t>(sortCount) * sortDtypeSize;
    if (useMergeSort && sortTileInfo.keyParams5 == 0U) {
        valueAxisRawBytes = std::max(valueAxisRawBytes, static_cast<uint64_t>(sortCount) * SORT_STRUCT_BYTES);
    }
    if (!TryAlignBytesToUint32(static_cast<uint64_t>(innerChunk) * sortTileInfo.dtypeSize, align,
                               layout.inputRowBytes) ||
        !TryAlignBytesToUint32(valueAxisRawBytes, align, layout.valueAxisBytes) ||
        !TryAlignBytesToUint32(static_cast<uint64_t>(sortCount) * sizeof(uint32_t), align, layout.indexAxisBytes) ||
        !TryAlignBytesToUint32(static_cast<uint64_t>(innerChunk) * sortTileInfo.y2DtypeSize, align,
                               layout.outputIndexRowBytes)) {
        return false;
    }
    return !useMergeSort || (AddBankRotationPadding(align, layout.valueAxisBytes) &&
                             AddBankRotationPadding(align, layout.indexAxisBytes));
}

// Estimate peak UB consumption for a non-last-axis small-axis sort candidate.
// innerChunk: number of adjacent inner positions batched into one sort invocation.
// On success, writes peak UB bytes to peakUb and the chosen layout to candidate.
static bool EstimateSortNonLastSmallAxisUb(SortKthTileInfo& sortTileInfo, uint32_t innerChunk, uint64_t usableUb,
                                           uint64_t& peakUb, bool useMergeSort, NonLastSmallAxisCandidate& candidate)
{
    if (innerChunk == 0U) {
        return false;
    }
    sortTileInfo.keyParams4 = 0U;
    uint32_t axisLen = static_cast<uint32_t>(sortTileInfo.lastAxis);
    uint32_t sortCount = GetNonLastSortCount(sortTileInfo.dataType, axisLen);
    SortNonLastUbLayout layout;
    if (!ComputeSortNonLastUbLayout(sortTileInfo, innerChunk, sortCount, useMergeSort, layout)) {
        return false;
    }

    // 8/16-bit gather uses uint16_t offsets represented through signed 16-bit RangeType bit patterns.
    uint64_t inputRowElems = static_cast<uint64_t>(layout.inputRowBytes) / sortTileInfo.dtypeSize;
    uint64_t valueAxisElems = static_cast<uint64_t>(layout.valueAxisBytes) /
                              GetNonLastSortDtypeSize(sortTileInfo.dtypeSize, useMergeSort, sortTileInfo.dataType);
    if (sortTileInfo.dtypeSize <= sizeof(uint16_t) &&
        ((static_cast<uint64_t>(axisLen) - 1U) * inputRowElems > std::numeric_limits<uint16_t>::max() ||
         static_cast<uint64_t>(innerChunk - 1U) * valueAxisElems > std::numeric_limits<uint16_t>::max())) {
        // Keep 16-bit offset bit patterns addressable after reinterpret-casting to uint16_t.
        return false;
    }

    // BF16 merge-sort needs an extra bf16 staging buffer (innerChunk rows) before Cast to fp32.
    uint64_t bf16CastBytes = 0;
    if (useMergeSort && sortTileInfo.dataType == ge::DT_BF16) {
        // BF16 merge uses an extra bf16 staging row before casting to fp32. It is a
        // real producer buffer because its aligned padding is consumed by Cast.
        uint32_t inputValueAxisBytes = 0;
        if (!TryAlignBytesToUint32(static_cast<uint64_t>(sortCount) * sortTileInfo.dtypeSize, sortTileInfo.blockUbSize,
                                   inputValueAxisBytes)) {
            return false;
        }
        bf16CastBytes = static_cast<uint64_t>(innerChunk) * inputValueAxisBytes;
    }

    uint64_t sortedIndexBytes = static_cast<uint64_t>(innerChunk) * layout.indexAxisBytes;
    uint64_t proposalBytes = sortTileInfo.keyParams5 != 0U ? static_cast<uint64_t>(sortCount) * SORT_STRUCT_BYTES :
                                                             static_cast<uint64_t>(innerChunk) * layout.valueAxisBytes;
    uint64_t sortPhaseUb = static_cast<uint64_t>(axisLen) * layout.inputRowBytes +
                           static_cast<uint64_t>(innerChunk) * layout.valueAxisBytes + proposalBytes +
                           sortedIndexBytes + bf16CastBytes + static_cast<uint64_t>(sortTileInfo.tmpUbSize);
    peakUb = sortPhaseUb;
    if (innerChunk > 1U) {
        uint64_t outputIndexBytes = static_cast<uint64_t>(axisLen) * layout.outputIndexRowBytes;
        uint64_t regularPeakUb = sortPhaseUb + outputIndexBytes;
        if (regularPeakUb <= usableUb) {
            peakUb = regularPeakUb;
        } else {
            // The input/value/tmp region is dead after the value MTE3 copy. Keep sortedIndex at the end of one
            // allocation and reuse the prefix for the transposed output indices. The phase sizes are derived from
            // the actual value/index dtypes and aligned row strides, so this layout is independent of dtype and
            // innerChunk. keyParams4 makes the lifetime-based reuse explicit to the kernel.
            uint64_t indexPhaseUb = sortedIndexBytes + outputIndexBytes;
            peakUb = std::max(sortPhaseUb, indexPhaseUb);
            sortTileInfo.keyParams4 = 1U;
        }
    }

    // Write back layout to both candidate (for comparison) and sortTileInfo (for kernel)
    candidate.inputRowBytes = layout.inputRowBytes;
    candidate.valueAxisBytes = layout.valueAxisBytes;
    candidate.indexAxisBytes = layout.indexAxisBytes;
    candidate.outputIndexRowBytes = layout.outputIndexRowBytes;
    sortTileInfo.inputRowBytes = layout.inputRowBytes;
    sortTileInfo.valueAxisBytes = layout.valueAxisBytes;
    sortTileInfo.indexAxisBytes = layout.indexAxisBytes;
    sortTileInfo.outputIndexRowBytes = layout.outputIndexRowBytes;
    return true;
}

bool ApplyNonLastSmallAxisResult(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId,
                                 bool useMergeSort, const NonLastSmallAxisCandidate& best, uint64_t usableUb)
{
    sortTileInfo.innerChunk = best.innerChunk;
    sortTileInfo.innerLoopNum = best.innerLoopNum;
    sortTileInfo.coreNumNeed = best.activeCore;
    sortTileInfo.inputRowBytes = best.inputRowBytes;
    sortTileInfo.valueAxisBytes = best.valueAxisBytes;
    sortTileInfo.indexAxisBytes = best.indexAxisBytes;
    sortTileInfo.outputIndexRowBytes = best.outputIndexRowBytes;
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(sortTileInfo.lastAxis);
    sortTileInfo.lastDimTileNum = 1;
    sortTileInfo.lastDimNeedCore = 1;
    sortTileInfo.sortLoopTimes = 1;
    sortTileInfo.ubSize = sortTileInfo.ubSize - SIMT_UB;
    // Schedule 9 and 10 share the same GM/UB layout. Only the per-row sort primitive
    // differs, so use the selected sort type to choose the binary.
    schId = useMergeSort ? SORT_SCHID_9 : SORT_SCHID_10;
    size_t* userWorkSpaceSize = GetSortWorkspaceSizes(*context);
    if (userWorkSpaceSize == nullptr) {
        return false;
    }
    userWorkSpaceSize[0] = 0;
    OP_LOGI(context->GetNodeName(),
            "non-last small-axis no-transpose selected axis=%ld inner=%ld outer=%ld innerChunk=%u tileCount=%lu "
            "activeCore=%u peakUb=%lu usableUb=%lu",
            sortTileInfo.lastAxis, sortTileInfo.innerSize, sortTileInfo.outerSize, best.innerChunk, best.tileCount,
            best.activeCore, best.peakUb, usableUb);
    return true;
}

static bool UseCompactNonLastMerge(gert::TilingContext* context, const SortKthTileInfo& sortTileInfo, bool useMergeSort)
{
    // Limit the compact NDDMA path to short floating axes with enough rows to
    // amortize two full waves of column tiles. BF16 retains its cast/transpose path.
    // Start at the third Sort32 run; this crossover is in elements, not UB-block bytes.
    constexpr uint32_t compactMinAxis = 2U * SORT32_SMALL_AXIS_THRESHOLD + 1U;
    constexpr uint32_t compactMaxAxis = 256U;
    const uint32_t compactBatchColumns = Ops::Base::GetVRegSize(context) / sizeof(uint32_t);
    constexpr uint32_t compactMinWaves = 2U;
    return useMergeSort && sortTileInfo.dataType != ge::DT_BF16 && sortTileInfo.lastAxis >= compactMinAxis &&
           sortTileInfo.lastAxis <= compactMaxAxis && sortTileInfo.innerSize >= compactBatchColumns &&
           static_cast<uint64_t>(sortTileInfo.unsortedDim) >=
               static_cast<uint64_t>(sortTileInfo.maxCoreNum) * compactBatchColumns * compactMinWaves;
}

template <typename EstimateUb>
static void RefineCompactNonLastPlan(gert::TilingContext* context, const SortKthTileInfo& sortTileInfo,
                                     uint64_t usableUb, const EstimateUb& estimateUb, NonLastSmallAxisCandidate& best,
                                     SortKthTileInfo& selectedInfo)
{
    const uint32_t compactBatchColumns = Ops::Base::GetVRegSize(context) / sizeof(uint32_t);
    if (sortTileInfo.keyParams5 != 0U) {
        // Compact value rows and the shared proposal buffer permit wider batches.
        // Cap at one B32 vector of output indices; retain the original core utilization.
        constexpr uint32_t chunkReduction = 2U;
        for (uint32_t chunk : {compactBatchColumns, compactBatchColumns / chunkReduction}) {
            if (chunk > sortTileInfo.innerSize) {
                continue;
            }
            NonLastSmallAxisCandidate cur;
            cur.innerChunk = chunk;
            if (!TryGetSortNonLastTileCount(sortTileInfo, chunk, cur.innerLoopNum, cur.tileCount)) {
                continue;
            }
            cur.activeCore = static_cast<uint32_t>(std::min<uint64_t>(sortTileInfo.maxCoreNum, cur.tileCount));
            SortKthTileInfo candidateInfo = sortTileInfo;
            if (!estimateUb(candidateInfo, chunk, cur.peakUb, cur) || cur.peakUb > usableUb) {
                continue;
            }
            if (cur.activeCore > best.activeCore ||
                (cur.activeCore == best.activeCore && cur.innerChunk > best.innerChunk)) {
                best = cur;
                selectedInfo = candidateInfo;
            }
        }
    }
    const uint32_t minBalancedColumns = compactBatchColumns / 2U;
    if (sortTileInfo.keyParams5 != 0U && sortTileInfo.outerSize == 1 && best.innerChunk >= minBalancedColumns &&
        sortTileInfo.maxCoreNum > 0U && best.tileCount > 0U) {
        // Keep the same number of tile iterations on the busiest core, but reduce
        // each tile to the columns needed to distribute the row across all cores.
        uint64_t tilesPerCore = Ops::Base::CeilDiv(best.tileCount, static_cast<uint64_t>(sortTileInfo.maxCoreNum));
        uint64_t columnsPerCore = Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.innerSize),
                                                     static_cast<uint64_t>(sortTileInfo.maxCoreNum));
        uint64_t balancedColumns = Ops::Base::CeilDiv(columnsPerCore, tilesPerCore);
        if (balancedColumns >= minBalancedColumns && balancedColumns < best.innerChunk) {
            NonLastSmallAxisCandidate cur;
            cur.innerChunk = static_cast<uint32_t>(balancedColumns);
            SortKthTileInfo candidateInfo = sortTileInfo;
            if (TryGetSortNonLastTileCount(sortTileInfo, cur.innerChunk, cur.innerLoopNum, cur.tileCount)) {
                cur.activeCore = static_cast<uint32_t>(std::min<uint64_t>(sortTileInfo.maxCoreNum, cur.tileCount));
                if (cur.activeCore == best.activeCore &&
                    Ops::Base::CeilDiv(cur.tileCount, static_cast<uint64_t>(sortTileInfo.maxCoreNum)) <= tilesPerCore &&
                    estimateUb(candidateInfo, cur.innerChunk, cur.peakUb, cur) && cur.peakUb <= usableUb) {
                    best = cur;
                    selectedInfo = candidateInfo;
                }
            }
        }
    }
}

bool TryNonLastSmallAxis(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (!sortTileInfo.isNonLastAxis) {
        return false;
    }
    if (sortTileInfo.lastAxis < NON_LAST_SMALL_AXIS_MIN_AXIS_LEN ||
        sortTileInfo.lastAxis > NON_LAST_SMALL_AXIS_THRESHOLD) {
        return false;
    }
    if (sortTileInfo.innerSize <= 0 || sortTileInfo.outerSize <= 0) {
        return false;
    }
    uint64_t usableUb = ComputeUbAfterSimtReserve(sortTileInfo.ubSize);
    if (usableUb == 0) {
        return false;
    }

    uint32_t sortCount = GetNonLastSortCount(sortTileInfo.dataType, static_cast<uint32_t>(sortTileInfo.lastAxis));
    bool useMergeSort = UseNonLastMergeSort(sortTileInfo.dataType, static_cast<uint32_t>(sortTileInfo.lastAxis));
    sortTileInfo.keyParams5 = UseCompactNonLastMerge(context, sortTileInfo, useMergeSort);

    // Query Sort tmp with the same aligned sortCount and effective dtype that the
    // kernel will use; BF16 merge sorts as fp32 after the UB cast.
    uint32_t tmpUb = 0;
    GetNonLastSortTmpSize(sortTileInfo.dataType, sortCount, useMergeSort, sortTileInfo.isDescend, tmpUb);
    sortTileInfo.tmpUbSize = tmpUb;

    NonLastSmallAxisCandidate best;
    SortKthTileInfo selectedInfo = sortTileInfo;
    // Bind useMergeSort into a callback so SearchNonLastSmallAxisPlan can evaluate
    // each innerChunk candidate without knowing the sort-type decision.
    auto estimateUb = [useMergeSort, usableUb](SortKthTileInfo& candidateInfo, uint32_t innerChunk, uint64_t& peakUb,
                                               NonLastSmallAxisCandidate& candidate) -> bool {
        return EstimateSortNonLastSmallAxisUb(candidateInfo, innerChunk, usableUb, peakUb, useMergeSort, candidate);
    };
    if (!SearchNonLastSmallAxisPlan(sortTileInfo, usableUb, estimateUb, best, &selectedInfo)) {
        OP_LOGI(context->GetNodeName(), "non-last small-axis no-transpose no valid innerChunk");
        return false;
    }
    RefineCompactNonLastPlan(context, sortTileInfo, usableUb, estimateUb, best, selectedInfo);
    sortTileInfo = selectedInfo;
    return ApplyNonLastSmallAxisResult(context, sortTileInfo, schId, useMergeSort, best, usableUb);
}

static bool PreferSortMergeMoreCore(const SortKthTileInfo& info)
{
    uint32_t dataSize = 0U;
    if (!IsMergeMoreCoreProfitable(info.dataType, info.lastAxis, info.unsortedDim, info.maxCoreNum) ||
        !SelectMergeMoreCoreDataSize(info.lastAxis, info.unsortedDim, info.maxCoreNum, dataSize)) {
        return false;
    }
    // Native blocks have no local serial merge; keep this path when all rows fit.
    uint64_t coresPerRow = Ops::Base::CeilDiv(static_cast<uint64_t>(info.lastAxis), static_cast<uint64_t>(dataSize));
    if (coresPerRow == 0U) {
        return false;
    }
    if (static_cast<uint64_t>(info.unsortedDim) <= info.maxCoreNum / coresPerRow) {
        return true;
    }
    // Sync blocks must fit all rows in one round. Prefer radix only when its
    // single-round plan gives each row more cores than the sync-merge plan.
    uint32_t syncBlockSize = 0U;
    if (!SelectMergeSyncMergeBlockSize(info.lastAxis, info.unsortedDim, info.maxCoreNum, syncBlockSize)) {
        return false;
    }
    SortKthTileInfo radix = info;
    uint64_t syncCoresPerRow = Ops::Base::CeilDiv(static_cast<uint64_t>(info.lastAxis),
                                                  static_cast<uint64_t>(syncBlockSize));
    return !FillRadixMoreCoreInfo(radix) || radix.sortLoopTimes > 1U || radix.lastDimNeedCore <= syncCoresPerRow;
}

static void TryParallelFinalMerge(gert::TilingContext* context, const SortKthTileInfo& candidate,
                                  bool useDirectSchedule, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    // Keep two final runs for Merge Path. Retile nine to twelve native runs
    // into eight; their larger native blocks still fit the reserved UB budget.
    // Reserve SIMT scratch before recomputing the parallel final-merge plan.
    constexpr uint32_t minParallelRows = 4U;
    constexpr uint32_t minRetiledRows = 2U;
    constexpr uint32_t minInitialRuns = 6U;
    constexpr uint32_t maxInitialRuns = MERGE_SORT_LIST_NUM * 2U;
    constexpr uint32_t maxRetiledRuns = MERGE_SORT_LIST_NUM * 3U;
    constexpr uint32_t mergePathRankBytes = 32U; // two int64 co-ranks, UB-block aligned
    constexpr uint32_t mergePathBytesPerElem = MERGE_SORT_LIST_NUM * MERGE_SORT_DATA_BYTES * DOUBLE_BUFFER_NUM;
    if (useDirectSchedule &&
        (candidate.unsortedDim >= minParallelRows ||
         (candidate.unsortedDim >= minRetiledRows && candidate.lastDimNeedCore > maxInitialRuns)) &&
        candidate.lastDimNeedCore >= minInitialRuns && candidate.lastDimNeedCore <= maxRetiledRuns &&
        candidate.ubSize >= SIMT_UB + mergePathRankBytes + mergePathBytesPerElem * MERGE_INTRA_CORE_SORT_ALIGN) {
        SortKthTileInfo parallel = candidate;
        parallel.ubSize -= SIMT_UB;
        if (SetMergeMoreCoreTiling(context, parallel) == ge::GRAPH_SUCCESS) {
            if (parallel.lastDimNeedCore > maxInitialRuns) {
                // Direct scheduling already fits all rows. Reducing cores per row
                // preserves that plan and its row-workspace size.
                // Phase 1 is FP32: align32(last run) * (4 + 8 + 4 + 8) bytes.
                // At most 12 initial runs of <=4096 elements give axis <=49152.
                // After retile, last run = floor(axis/8) + axis%8 <=6151;
                // align32 <=6176, so phase 1 uses <=148224 bytes. Together
                // with 32768 SIMT bytes this fits the current 248-KiB usable UB.
                // ProcessDirect resets the pipe after SyncAll before merge allocation.
                // Recheck this bound if the run limits or phase-1 buffers change.
                parallel.lastDimNeedCore = maxInitialRuns;
                parallel.numTileDataSize = static_cast<uint32_t>(parallel.lastAxis / maxInitialRuns);
                parallel.coreNumNeed = static_cast<uint32_t>(parallel.unsortedDim) * maxInitialRuns;
            }
            // Fused output needs only input/output proposal windows and co-rank scratch.
            // Kernel rounds the per-run capacity down to a Sort-aligned element count.
            parallel.keyParams0 = (parallel.ubSize - mergePathRankBytes) / mergePathBytesPerElem;
            sortTileInfo = parallel;
            schId = SORT_SCHID_13;
        }
    }
}

bool TryMerge(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    // Performance thresholds, independent of kernel buffer capacity.
    constexpr int64_t maxFp16MergeAxis = 2048;
    constexpr int64_t maxBf16MergeAxis = 1536;
    bool useB16Merge = (sortTileInfo.dataType == ge::DT_FLOAT16 && sortTileInfo.lastAxis <= maxFp16MergeAxis) ||
                       (sortTileInfo.dataType == ge::DT_BF16 && sortTileInfo.lastAxis <= maxBf16MergeAxis);
    if (useB16Merge || IsMergeSortSupported(sortTileInfo.dataType, sortTileInfo.lastAxis)) {
        SortKthTileInfo candidate = sortTileInfo;
        if (SetMergeSortTiling(context, candidate) == ge::GRAPH_SUCCESS) {
            sortTileInfo = candidate;
            schId = (sortTileInfo.lastAxis <= SORT32_SMALL_AXIS_THRESHOLD) ? SORT_SCHID_8 : static_cast<uint64_t>(0);
            return true;
        }
    }

    if (PreferSortMergeMoreCore(sortTileInfo)) {
        SortKthTileInfo candidate = sortTileInfo;
        if (SetMergeMoreCoreTiling(context, candidate) == ge::GRAPH_SUCCESS) {
            sortTileInfo = candidate;
            const bool useDirectSchedule = sortTileInfo.sortLoopTimes == 1U && sortTileInfo.keyParams1 == 0U;
            schId = useDirectSchedule ? SORT_SCHID_12 : SORT_SCHID_3;
            TryParallelFinalMerge(context, candidate, useDirectSchedule, sortTileInfo, schId);
            return true;
        }
    }

    // Large FP32 rows can use whole-row merge when the batch policy, UB and API limits allow it.
    if (IsMergeIntraCoreSupported(sortTileInfo.dataType, sortTileInfo.lastAxis, sortTileInfo.unsortedDim,
                                  sortTileInfo.maxCoreNum, sortTileInfo.ubSize)) {
        SortKthTileInfo candidate = sortTileInfo;
        if (SetMergeSortTiling(context, candidate, true) == ge::GRAPH_SUCCESS) {
            sortTileInfo = candidate;
            schId = static_cast<uint64_t>(0);
            return true;
        }
    }
    return false;
}

bool TryMergeIntraCore(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (!IsMergeIntraCoreSupported(sortTileInfo.dataType, sortTileInfo.lastAxis, sortTileInfo.unsortedDim,
                                   sortTileInfo.maxCoreNum, sortTileInfo.ubSize)) {
        return false;
    }
    SortKthTileInfo candidate = sortTileInfo;
    if (SetMergeIntraCoreTiling(context, candidate) != ge::GRAPH_SUCCESS) {
        return false;
    }
    sortTileInfo = candidate;
    schId = SORT_SCHID_4;
    return true;
}

// Equivalent bytes per radix pass, fitted to 1- and 2-row int32/int64 Sort timings.
// Both routes run one pass per key byte. Amortize one-time costs over those passes.
static uint64_t RadixParallelOverhead(uint32_t coresPerRow, uint32_t parallelRows)
{
    // Keep the fitted per-core slope. Round the upper envelope of measured
    // one-row overheads after the bulk prefix optimization up to a whole KiB.
    constexpr uint64_t fixedBytes = 36 * 1024;
    // Concurrent rows share GM bandwidth. Charge each additional row the same
    // incremental cost as another cooperating core instead of treating it as free.
    constexpr uint64_t incrementBytes = 1536;
    return fixedBytes + incrementBytes * (static_cast<uint64_t>(coresPerRow) + parallelRows - 1);
}

static bool TryBuildFasterParallelRadix(const SortKthTileInfo& oneCorePlan, SortKthTileInfo& multiCorePlan)
{
    // Both kernels use uint32 internal indices whenever the one-core plan is feasible.
    const uint64_t recordBytes = oneCorePlan.dtypeSize + sizeof(uint32_t);
    const uint64_t rowBytes = recordBytes * oneCorePlan.numTileDataSize;
    // Preserve row parallelism at saturation. Otherwise the one-core plan takes one round.
    // Skip the extra UB queries if even a two-core split of one row cannot pay off.
    constexpr uint32_t minCoresPerRow = 2;
    if (oneCorePlan.coreNumNeed == oneCorePlan.maxCoreNum || rowBytes <= RadixParallelOverhead(minCoresPerRow, 1U)) {
        return false;
    }
    if (!FillRadixMoreCoreInfo(multiCorePlan)) {
        return false;
    }
    // Charge the busiest core for complete tiles, including alignment and tail imbalance.
    const uint64_t tilesPerCore = Ops::Base::CeilDiv(multiCorePlan.lastDimTileNum, multiCorePlan.lastDimNeedCore);
    const uint64_t tileBytes = tilesPerCore * multiCorePlan.numTileDataSize * recordBytes;
    const uint64_t overhead = RadixParallelOverhead(multiCorePlan.lastDimNeedCore, multiCorePlan.unsortedDimParallel);
    const uint64_t parallelBytes = (tileBytes + overhead) * multiCorePlan.sortLoopTimes;

    // Repeated passes redistribute the previous pass's output. Require the batch
    // to save at least 5% of one row's repeated-pass work before switching.
    constexpr uint64_t minSavingPercent = 5;
    constexpr uint64_t percentScale = 100;
    const uint64_t passes = oneCorePlan.dtypeSize;
    const uint64_t batchPasses = passes * multiCorePlan.unsortedDimParallel;
    uint64_t margin = rowBytes * (passes - 1) * minSavingPercent / (percentScale * batchPasses);

    // For passes between the first and last scatter, reserve one index stream per batch
    // as a crossover margin. Widening the output offsets this allowance: the one-core
    // kernel casts a full row separately, while the parallel kernel widens on final scatter.
    constexpr uint64_t firstAndLastPasses = 2;
    if (passes > firstAndLastPasses && oneCorePlan.y2DtypeSize == sizeof(uint32_t)) {
        const uint64_t indexBytes = static_cast<uint64_t>(oneCorePlan.numTileDataSize) * sizeof(uint32_t);
        margin = std::max(margin, indexBytes / batchPasses);
    }
    return parallelBytes < rowBytes - margin;
}

static ge::graphStatus SetRadixSchedule(gert::TilingContext* context, SortKthTileInfo& info, uint64_t& schId)
{
    size_t* userWorkSpaceSize = GetSortWorkspaceSizes(*context);
    if (userWorkSpaceSize == nullptr) {
        return ge::GRAPH_FAILED;
    }
    SortKthTileInfo oneCorePlan = info;
    SortKthTileInfo multiCorePlan = info;
    if (IsRadixSortOneCore(oneCorePlan) && BuildRadixOneCorePlan(context, oneCorePlan) == ge::GRAPH_SUCCESS) {
        if (!TryBuildFasterParallelRadix(oneCorePlan, multiCorePlan)) {
            info = oneCorePlan;
            schId = SORT_SCHID_1;
            userWorkSpaceSize[0] = info.workspaceSize;
            return ge::GRAPH_SUCCESS;
        }
    } else if (!FillRadixMoreCoreInfo(multiCorePlan)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            Ops::Base::GetOpInfo(context->GetNodeName()), "tiling",
            "Unable to compute multi-core radix tiles and workspace for this input.");
        return ge::GRAPH_FAILED;
    }

    const auto status = context->SetScheduleMode(1);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "SetScheduleMode status",
                                              std::to_string(status).c_str(),
                                              "Multi-core radix sort requires schedule mode 1 for SyncAll.");
        return status;
    }
    info = multiCorePlan;
    info.ubSize -= SIMT_UB;
    schId = SORT_SCHID_2;
    userWorkSpaceSize[0] = info.workspaceSize;
    return ge::GRAPH_SUCCESS;
}

// =============================================================================
// Route selection
// =============================================================================
ge::graphStatus SelectSortSchedule(gert::TilingContext* context, SortKthTileInfo& sortTileInfo, uint64_t& schId)
{
    if (TrySmallAxis(context, sortTileInfo, schId)) {
        return ge::GRAPH_SUCCESS;
    }
    if (TryNonLastSmallAxis(context, sortTileInfo, schId)) {
        return ge::GRAPH_SUCCESS;
    }
    if (sortTileInfo.isNonLastAxis) {
        // L0 Sort cannot fall back to full-tensor transpose here. aclnnSort should only
        // dispatch non-last axes that satisfy one of the no-transpose schedules above.
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "sortAxis", std::to_string(sortTileInfo.sortAxis).c_str(),
            "The value of sortAxis must be the last axis or meet no-transpose schedule constraints.");
        return ge::GRAPH_FAILED;
    }
    if (TryMerge(context, sortTileInfo, schId) || TryMergeIntraCore(context, sortTileInfo, schId)) {
        return ge::GRAPH_SUCCESS;
    }

    return SetRadixSchedule(context, sortTileInfo, schId);
}

// =============================================================================
// Main entry
// =============================================================================
ge::graphStatus RadixSortTiling(gert::TilingContext* context, int32_t maxCoreNum)
{
    SortRegBaseTilingData* sortTilingData{nullptr};
    sortTilingData = context->GetTilingData<SortRegBaseTilingData>();
    const char* nodeName = Ops::Base::GetOpInfo(context->GetNodeName());
    OP_CHECK_IF(sortTilingData == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    nodeName, "tilingData",
                    "The tiling context needs a writable buffer large enough for SortRegBaseTilingData"),
                return ge::GRAPH_FAILED);
    const auto clearStatus = memset_s(sortTilingData, sizeof(SortRegBaseTilingData), 0, sizeof(SortRegBaseTilingData));
    OP_CHECK_IF(clearStatus != EOK,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(nodeName, "memset_s status", std::to_string(clearStatus).c_str(),
                                                      "Failed to zero-initialize the Sort tiling data"),
                return ge::GRAPH_FAILED);
    SortKthTileInfo sortTileInfo;
    if (SortCheckParams(context, sortTileInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (GetSortWorkspaceSizes(*context) == nullptr) {
        return ge::GRAPH_FAILED;
    }
    sortTileInfo.maxCoreNum = static_cast<uint32_t>(maxCoreNum);
    uint64_t isInt32 = static_cast<uint64_t>(IsRadixUint32CounterRange(sortTileInfo.lastAxis));
    const bool* isDescending = context->GetAttrs()->GetAttrPointer<bool>(1);
    uint64_t isDescend = *isDescending;
    sortTileInfo.isDescend = static_cast<bool>(isDescend);
    sortTileInfo.isInt32 = static_cast<uint32_t>(isInt32);
    OP_LOGI(context->GetNodeName(), "isInt32 is %lu, isDescend is %lu", isInt32, isDescend);
    uint64_t schId = static_cast<uint64_t>(0);
    if (SelectSortSchedule(context, sortTileInfo, schId) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const uint64_t tilingKey = GET_TPL_TILING_KEY(schId, isInt32, isDescend);
    OP_LOGI(context->GetNodeName(), "tilingKey is %lu, maxCoreNum %d, schId %lu", tilingKey, maxCoreNum, schId);
    context->SetTilingKey(tilingKey);
    context->SetBlockDim(sortTileInfo.coreNumNeed);
    context->SetLocalMemorySize(sortTileInfo.ubSize);
    FillTilingDataSort(sortTileInfo, sortTilingData);
    PrintTilingDataSort(context, sortTileInfo);
    OP_LOGI(context->GetNodeName(), "end RadixSortTIling ");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SortTilingSimt(gert::TilingContext* context, int32_t maxCoreNum)
{
    return RadixSortTiling(context, maxCoreNum);
}
} // namespace optiling
