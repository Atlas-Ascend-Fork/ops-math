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
 * \file top_k_v2_tiling_arch35.cpp
 * \brief top_k_v2 impl
 */
#include "top_k_v2_tiling_arch35.h"
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "sort_with_index_tiling.h"
#include "top_k_v2_tiling_base.h"
#include "op_host/tiling_util.h"
#include "top_k_v2_deep_select_policy.h"
#include "../../op_kernel/arch35/top_k_constant_var_simd.h"

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace optiling {
namespace topkV2 {

static uint64_t GetRadixSharedBufferSize(uint32_t apiBytes, int64_t tileCount)
{
    const uint64_t bytes = std::max<uint64_t>(apiBytes, tileCount * sizeof(uint32_t));
    return Ops::Base::CeilAlign(bytes, topkV2DataInfo::AGLIN_FACTOR);
}

static uint64_t RadixRuntimeBytes(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info, uint32_t tileSize,
                                  uint32_t coresPerRow)
{
    const uint32_t outputIndexSize = GetDataTypeSize(info.indicesDType);
    const uint32_t internalIndexSize = info.isInInt32Range ? sizeof(int32_t) : sizeof(int64_t);
    return GetTopkMultiCoreRunTimeNeedSpace(info.lastAxisNum, tileSize, coresPerRow, GetDataTypeSize(info.dataType),
                                            outputIndexSize, internalIndexSize, info.kValue);
}

static uint64_t RadixSharedBytes(const gert::TilingContext* context, TopKV2TilingDataSimd& data,
                                 const topkV2DataInfo::TopkComputeNowTileSizeInfo& info, uint32_t tileSize,
                                 uint32_t coresPerRow);

uint32_t ComputeTopkRadixMoreCoreTileData(const gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                          const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    uint32_t tileData = GetDefaultTileDataSize(info.dataType);
    while (tileData > 0) {
        const uint64_t sharedBytes = RadixSharedBytes(context, topkTilingData, info, tileData, info.maxCoreNum);
        if (sharedBytes != 0) {
            topkTilingData.set_topkAcApiTmpBufferSize(static_cast<uint32_t>(sharedBytes));
            return tileData;
        }
        if (tileData <= topkV2DataInfo::RADIX_TILE_SEARCH_STEP) {
            break;
        }
        tileData -= topkV2DataInfo::RADIX_TILE_SEARCH_STEP;
    }
    return 0U;
}

uint32_t ComputeMergeSortTileData(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                  topkV2DataInfo::TopkComputeNowTileSizeInfo& computeTileSizeInfo, const char* opName)
{
    ge::DataType dataType = computeTileSizeInfo.dataType;
    ge::DataType indicesDType = computeTileSizeInfo.indicesDType;
    int64_t lastAxisNum = computeTileSizeInfo.lastAxisNum;
    uint32_t maxCoreNum = computeTileSizeInfo.maxCoreNum;
    uint64_t unsortedDimNum = computeTileSizeInfo.unsortedDimNum;
    uint64_t ubSizePlatForm = computeTileSizeInfo.ubSizePlatForm;

    uint32_t xDtypeSize = GetDataTypeSize(dataType);
    uint32_t indexToDtypeSize = GetDataTypeSize(indicesDType);
    uint32_t convertTypeSize = GetDataTypeSize(dataType);
    const bool isAscend5162 = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCurNpuArch() ==
                              Ops::Base::DAV_5162;
    if (dataType == ge::DT_BF16 || (dataType == ge::DT_FLOAT16 && isAscend5162)) {
        // bf16，以及 Ascend5162A 上的 half，按 float 排序并计入 cast 缓冲。
        convertTypeSize = GetDataTypeSize(ge::DT_FLOAT);
    }

    uint32_t mergeSortAcApiNeedBuffer = topkTilingData.get_mergSortAcApiNeedBufferSize();
    uint32_t initUb = ubSizePlatForm - mergeSortAcApiNeedBuffer;
    OP_LOGD(opName,
            "merge sort mergeSortAcApiNeedBuffer=%u, ubSizePlatForm=%lu, "
            "convertTypeSize=%u",
            mergeSortAcApiNeedBuffer, ubSizePlatForm, convertTypeSize);

    uint32_t alignNum = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(lastAxisNum), topkV2DataInfo::AGLIN_FACTOR));
    uint32_t bufferNum = lastAxisNum >= topkV2DataInfo::MERGE_SORT_DISABLE_DOUBLE_BUFFER_SIZE ?
                             1 :
                             topkV2DataInfo::CONST_TWO;
    uint32_t initSpace = alignNum * sizeof(uint32_t) +
                         alignNum * topkV2DataInfo::CONST_TWO * convertTypeSize * topkV2DataInfo::INT64_BYTE;

    if (initUb < initSpace) {
        OP_LOGD(opName,
                "Not enough remaining space, initUb=%u, tensorSpace=%u,"
                " bufferNum=%u",
                initUb, initSpace, bufferNum);
        // 空间不足返回默认最小tileData
        return topkV2DataInfo::SMALL_TILE_DATA_NUM;
    }

    uint32_t oneCoreRowNumSize = initUb - initSpace;
    // 每个核最多可以处理多少行
    uint32_t factor = topkV2DataInfo::CONST_TWO * xDtypeSize + indexToDtypeSize + convertTypeSize;
    uint32_t oneCoreNeedSpace = alignNum * bufferNum * factor;
    uint32_t oneCoreRowNumMax = oneCoreRowNumSize / oneCoreNeedSpace;

    uint32_t tileMaxData = oneCoreRowNumMax * alignNum * bufferNum;
    OP_LOGD(opName,
            "tileMaxData=%u, maxCoreNum=%u, oneCoreRowNumMax=%u, "
            "oneCoreRowNumSize=%u",
            tileMaxData, maxCoreNum, oneCoreRowNumMax, oneCoreRowNumSize);

    uint32_t tileData = GetTileDataForMergeSort(unsortedDimNum, maxCoreNum, tileMaxData, bufferNum, alignNum, opName);

    return tileData;
}

bool TileModeSmallSizeOptim(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                            topkV2DataInfo::TopkTileInfo& topkTileInfo,
                            topkV2DataInfo::TopkComputeNowTileSizeInfo& computeTileSizeInfo)
{
    uint64_t unsortedDimNum = computeTileSizeInfo.unsortedDimNum;
    uint32_t maxCoreNum = computeTileSizeInfo.maxCoreNum;
    int64_t lastAxisNum = computeTileSizeInfo.lastAxisNum;
    ge::DataType dataType = computeTileSizeInfo.dataType;

    SetMergeSortTmpSize(context, dataType, lastAxisNum, topkTilingData);
    uint32_t nowTileSize = ComputeMergeSortTileData(context, topkTilingData, computeTileSizeInfo,
                                                    context->GetNodeName());

    uint32_t alignNum = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(lastAxisNum), topkV2DataInfo::AGLIN_FACTOR));
    uint32_t bufferNum = lastAxisNum >= topkV2DataInfo::MERGE_SORT_DISABLE_DOUBLE_BUFFER_SIZE ?
                             1 :
                             topkV2DataInfo::CONST_TWO;

    const bool isAscend5162 = platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetCurNpuArch() ==
                              Ops::Base::DAV_5162;
    if (isAscend5162 && nowTileSize < bufferNum * alignNum) {
        OP_LOGI(context, "mode 0 cannot hold one row on Ascend5162A, nowTileSize=%u, need=%u, fallback.", nowTileSize,
                bufferNum * alignNum);
        return false;
    }

    uint32_t oneCoreRowNum = std::max((nowTileSize / bufferNum) / alignNum, 1U);
    uint64_t virUnsortedDimNum = (unsortedDimNum + oneCoreRowNum - 1) / oneCoreRowNum;
    uint64_t sortLoopTimes = (virUnsortedDimNum + maxCoreNum - 1) / maxCoreNum;

    uint32_t realCoreNum = virUnsortedDimNum % maxCoreNum;
    uint32_t coreNumNeed = (sortLoopTimes == 1) ? (realCoreNum == 0 ? maxCoreNum : realCoreNum) : maxCoreNum;

    topkTilingData.set_sortLoopTimes(sortLoopTimes);
    topkTilingData.set_lastDimTileNum(1);
    topkTilingData.set_unsortedDimParallel(coreNumNeed);
    topkTilingData.set_lastDimNeedCore(1);
    topkTilingData.set_numTileDataSize(lastAxisNum);
    topkTilingData.set_keyParams4(bufferNum);

    topkTileInfo.ubRealLoadDataNum = lastAxisNum;
    topkTileInfo.coreNumNeed = coreNumNeed;
    topkTileInfo.lastDimTileNum = 1;
    topkTileInfo.unsortedDimParallel = coreNumNeed;
    topkTileInfo.oneCoreRowNum = oneCoreRowNum;

    OP_LOGI(context->GetNodeName(),
            "Small size opt mode coreNumNeed=%u sortLoopTimes=%lu lastAxisNum=%ld, "
            "oneCoreRowNum=%u, nowTileSize=%u.",
            coreNumNeed, sortLoopTimes, lastAxisNum, oneCoreRowNum, nowTileSize);
    return true;
}

uint32_t ComputeSingleBlockTileData(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                    ge::DataType dataType, ge::DataType indicesDType, bool isLargest, bool isSort,
                                    int64_t lastAxisNum, int64_t kValue, uint64_t ubSizePlatForm)
{
    uint32_t xDtypeSize = GetDataTypeSize(dataType);
    uint32_t indexToDtypeSize = GetDataTypeSize(indicesDType);
    uint32_t tileData = GetSingleBlockModelDefaultTileDataSize(dataType);

    GetTopkApiTmpBufferSize(context, topkTilingData, tileData, kValue, isLargest, dataType, isSort, tileData);
    uint32_t topkAcApiNeedBuffer = topkTilingData.get_topkAcApiTmpBufferSize();
    uint64_t needSpace = GetSingleBlockTopkRunTimeNeedSpace(lastAxisNum, tileData, xDtypeSize, indexToDtypeSize,
                                                            kValue);

    while (topkAcApiNeedBuffer + needSpace > ubSizePlatForm) {
        tileData -= topkV2DataInfo::BIN_NUM;
        if (tileData < lastAxisNum) {
            OP_LOGI("TopKV2TilingForAscendC", "tileData is less than lastAxisNum, tileData=%u", tileData);
            return 0U;
        }
        GetTopkApiTmpBufferSize(context, topkTilingData, tileData, kValue, isLargest, dataType, isSort, tileData);
        topkAcApiNeedBuffer = topkTilingData.get_topkAcApiTmpBufferSize();
        needSpace = GetSingleBlockTopkRunTimeNeedSpace(lastAxisNum, tileData, xDtypeSize, indexToDtypeSize, kValue);
    }

    OP_LOGI("TopKV2TilingForAscendC", "single block model tileData=%u, TempBuffer=%lu, ApiTempBuffer=%u", tileData,
            needSpace, topkAcApiNeedBuffer);
    return tileData;
}

uint32_t ComputeMultiCoreOptimTileData(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                       topkV2DataInfo::TopkComputeNowTileSizeInfo& computeNowTileSizeInfo)
{
    uint32_t xDtypeSize = GetDataTypeSize(computeNowTileSizeInfo.dataType);
    uint32_t indexToDtypeSize = GetDataTypeSize(computeNowTileSizeInfo.indicesDType);
    uint32_t tileData = GetDefaultTileDataSize(computeNowTileSizeInfo.dataType);
    if (tileData < computeNowTileSizeInfo.kValue) {
        OP_LOGD("TopKV2TilingForAscendC", "K value exceeds initial tileData");
        return 0;
    }
    GetTopkApiTmpBufferSize(context, topkTilingData, tileData, computeNowTileSizeInfo.kValue,
                            computeNowTileSizeInfo.isLargest, computeNowTileSizeInfo.dataType,
                            computeNowTileSizeInfo.isSort, tileData);
    uint32_t topkAcApiNeedBuffer = topkTilingData.get_topkAcApiTmpBufferSize();
    uint64_t needSpace = GetTopkMultiCoreOptimModeRunTimeNeedSpace(
        computeNowTileSizeInfo.lastAxisNum, tileData, xDtypeSize, indexToDtypeSize, computeNowTileSizeInfo.kValue,
        computeNowTileSizeInfo.ubBlockAlignSize);
    OP_LOGD("TopKV2TilingForAscendC",
            "multi core optim model init tileData=%u, init tempBuffer=%lu, init apiTempBuffer=%u, xDtypeSize=%u, "
            "indexToDtypeSize=%u",
            tileData, needSpace, topkAcApiNeedBuffer, xDtypeSize, indexToDtypeSize);
    while (topkAcApiNeedBuffer + needSpace > computeNowTileSizeInfo.ubSizePlatForm) {
        tileData -= topkV2DataInfo::TILE_SIZE_DECREASING_FACTOR;
        if (tileData < computeNowTileSizeInfo.kValue) {
            OP_LOGD("TopKV2TilingForAscendC", "K value exceeds adjusted tileData");
            return 0;
        }
        GetTopkApiTmpBufferSize(context, topkTilingData, tileData, computeNowTileSizeInfo.kValue,
                                computeNowTileSizeInfo.isLargest, computeNowTileSizeInfo.dataType,
                                computeNowTileSizeInfo.isSort, tileData);
        topkAcApiNeedBuffer = topkTilingData.get_topkAcApiTmpBufferSize();
        needSpace = GetTopkMultiCoreOptimModeRunTimeNeedSpace(computeNowTileSizeInfo.lastAxisNum, tileData, xDtypeSize,
                                                              indexToDtypeSize, computeNowTileSizeInfo.kValue,
                                                              computeNowTileSizeInfo.ubBlockAlignSize);
        OP_LOGD("TopKV2TilingForAscendC",
                "multi core optim model now tileData=%u, now tempBuffer=%lu, now apiTempBuffer=%u.", tileData,
                needSpace, topkAcApiNeedBuffer);
    }
    OP_CHECK_IF(
        tileData == 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "tileData", std::to_string(tileData).c_str(),
                                              "The value of tileData must be greater than 0."),
        return 0);
    return tileData;
}

bool IsMultiCoreOptimMode(gert::TilingContext* context, uint32_t& inputNowTileSize,
                          TopKV2TilingDataSimd& topkTilingData,
                          topkV2DataInfo::TopkComputeNowTileSizeInfo& computeNowTileSizeInfo)
{
    uint32_t tileData = ComputeMultiCoreOptimTileData(context, topkTilingData, computeNowTileSizeInfo);
    if (tileData == 0) {
        return false;
    }

    // 在确定正确的tileData之后，必须确保尾轴是多核模式，否则会出现多核的tiling模式，走的是singleBlock的模板
    if (tileData >= computeNowTileSizeInfo.lastAxisNum) {
        OP_LOGD("TopKV2TilingForAscendC", "tileData >= lastAxisNum, not suitable for multi-core");
        return false;
    }

    uint32_t lastDimTileNum = Ops::Base::CeilDiv(static_cast<uint64_t>(computeNowTileSizeInfo.lastAxisNum),
                                                 static_cast<uint64_t>(tileData));
    uint32_t inputTopkSize = computeNowTileSizeInfo.kValue * lastDimTileNum;
    if (inputTopkSize > tileData) {
        return false;
    }
    inputNowTileSize = tileData;
    OP_LOGI("TopKV2TilingForAscendC", "Multi-core optim valid: tileData=%u, topkSize=%u", inputNowTileSize,
            inputTopkSize);
    return true;
}

uint32_t ComputeSingleCoreTileData(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                   ge::DataType dataType, ge::DataType indicesDType, bool isLargest, bool isSort,
                                   int64_t lastAxisNum, int64_t kValue, uint64_t ubSizePlatForm)
{
    uint32_t xDtypeSize = GetDataTypeSize(dataType);
    uint32_t indexToDtypeSize = GetDataTypeSize(indicesDType);
    uint32_t tileData = GetSingleCoreModelDefaultTileDataSize(dataType);

    GetTopkApiTmpBufferSize(context, topkTilingData, tileData, kValue, isLargest, dataType, isSort, tileData);
    uint32_t topkAcApiNeedBuffer = topkTilingData.get_topkAcApiTmpBufferSize();
    uint64_t needSpace = GetSingleCoreTopkRunTimeNeedSpace(lastAxisNum, tileData, xDtypeSize, indexToDtypeSize, kValue,
                                                           isSort);

    while (topkAcApiNeedBuffer + needSpace > ubSizePlatForm) {
        tileData -= topkV2DataInfo::BIN_NUM;
        OP_CHECK_IF(
            tileData == 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "tileData", std::to_string(tileData).c_str(),
                                                  "The value of tileData must be greater than 0."),
            return 0);
        GetTopkApiTmpBufferSize(context, topkTilingData, tileData, kValue, isLargest, dataType, isSort, tileData);
        topkAcApiNeedBuffer = topkTilingData.get_topkAcApiTmpBufferSize();
        needSpace = GetSingleCoreTopkRunTimeNeedSpace(lastAxisNum, tileData, xDtypeSize, indexToDtypeSize, kValue,
                                                      isSort);
        OP_LOGI("TopKV2TilingForAscendC", "single core model now tileData=%u, now TempBuffer=%lu, now ApiTempBuffer=%u",
                tileData, needSpace, topkAcApiNeedBuffer);
    }
    OP_LOGD("TopKV2TilingForAscendC", "single core model tileData=%u, TempBuffer=%lu, ApiTempBuffer=%u", tileData,
            needSpace, topkAcApiNeedBuffer);
    return tileData;
}

void TileModeSmallSize(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                       topkV2DataInfo::TopkTileInfo& topkTileInfo,
                       const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo, uint32_t nowTileSize)
{
    const int64_t lastAxisNum = computeInfo.lastAxisNum;
    const uint64_t unsortedDimNum = computeInfo.unsortedDimNum;
    OP_CHECK_IF(lastAxisNum <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TopkV2", "lastAxisNum", std::to_string(lastAxisNum).c_str(),
                                                      "The value of lastAxisNum must be greater than 0."),
                return);
    const uint32_t coreNumNeed = static_cast<uint32_t>(
        std::min<uint64_t>(computeInfo.maxCoreNum, std::max<uint64_t>(unsortedDimNum, 1)));
    topkTilingData.set_modeType(topkV2DataInfo::SINGLE_BLOCK_MODE);
    topkTilingData.set_unsortedDimParallel(coreNumNeed);
    topkTilingData.set_numTileDataSize(lastAxisNum);
    topkTilingData.set_lastDimTileNum(1);
    topkTilingData.set_lastDimNeedCore(1);
    uint32_t batchNumInUb = nowTileSize / static_cast<uint32_t>(lastAxisNum);
    batchNumInUb = ConfigureSingleBlockInputSelect(context, topkTilingData, computeInfo, batchNumInUb, coreNumNeed);
    const uint64_t rowsPerLoop = uint64_t(coreNumNeed) * batchNumInUb;
    const uint64_t tailRows = unsortedDimNum % rowsPerLoop;
    topkTilingData.set_sortLoopTimes(Ops::Base::CeilDiv(unsortedDimNum, rowsPerLoop));
    topkTileInfo.batchNumInUb = batchNumInUb;
    topkTileInfo.tailLoopBatchNum = tailRows / coreNumNeed;
    topkTileInfo.tailBatchNum = tailRows % coreNumNeed;
    topkTileInfo.ubRealLoadDataNum = lastAxisNum;
    topkTileInfo.coreNumNeed = coreNumNeed;
    topkTileInfo.lastDimTileNum = 1;
    topkTileInfo.unsortedDimParallel = coreNumNeed;
    OP_LOGI("TopKV2TilingForAscendC", "Small size mode coreNumNeed=%u sortLoopTimes=%lu lastAxisNum=%ld", coreNumNeed,
            topkTilingData.get_sortLoopTimes(), lastAxisNum);
}

void TileModeSingleCore(uint64_t unsortedDimNum, uint32_t maxCoreNum, int64_t lastAxisNum,
                        TopKV2TilingDataSimd& topkTilingData, topkV2DataInfo::TopkTileInfo& topkTileInfo,
                        uint32_t nowTileSize)
{
    OP_CHECK_IF(nowTileSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TopkV2", "nowTileSize", std::to_string(nowTileSize).c_str(),
                                                      "The value of nowTileSize must be greater than 0."),
                return);
    int64_t lastDimTileNum = (lastAxisNum + nowTileSize - 1) / nowTileSize;
    uint64_t sortLoopTimes = unsortedDimNum / maxCoreNum;
    uint32_t tailBatchNum = unsortedDimNum % maxCoreNum;
    uint32_t tileNum = lastAxisNum / lastDimTileNum;
    uint32_t tailTileNum = lastAxisNum % lastDimTileNum;

    topkTilingData.set_lastDimTileNum(lastDimTileNum);
    topkTilingData.set_sortLoopTimes(sortLoopTimes);
    topkTilingData.set_numTileDataSize(tileNum);
    topkTilingData.set_unsortedDimParallel(maxCoreNum);

    topkTilingData.set_modeType(topkV2DataInfo::SINGLE_CORE_MODE);

    topkTileInfo.tailBatchNum = tailBatchNum;
    topkTileInfo.tailTileNum = tailTileNum;

    topkTileInfo.ubRealLoadDataNum = tileNum + 1;
    topkTileInfo.coreNumNeed = maxCoreNum;
    topkTileInfo.lastDimTileNum = lastDimTileNum;
    topkTileInfo.unsortedDimParallel = maxCoreNum;

    OP_LOGI("TopKV2TilingForAscendC", "Single core mode coreNumNeed=%u sortLoopTimes=%lu lastAxisNum=%ld",
            topkTileInfo.coreNumNeed, sortLoopTimes, lastAxisNum);
}

void TileModeMediumSize(uint64_t unsortedDimNum, uint32_t maxCoreNum, int64_t lastAxisNum,
                        TopKV2TilingDataSimd& topkTilingData, topkV2DataInfo::TopkTileInfo& topkTileInfo,
                        uint32_t nowTileSize)
{
    OP_CHECK_IF(nowTileSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TopkV2", "nowTileSize", std::to_string(nowTileSize).c_str(),
                                                      "The value of nowTileSize must be greater than 0."),
                return);
    // 能进入中规模radix基数排序，lastAxisNum范围在几十万到百万之间
    uint32_t lastDimTileNum = (static_cast<uint32_t>(lastAxisNum) + nowTileSize - 1) / nowTileSize;
    uint32_t unsortedDimParallel = maxCoreNum / lastDimTileNum;
    uint32_t coreNumNeed = lastDimTileNum * unsortedDimParallel;
    uint64_t sortLoopTimes = (unsortedDimNum + unsortedDimParallel - 1) / unsortedDimParallel;
    if (sortLoopTimes == 1) {
        coreNumNeed = unsortedDimNum * lastDimTileNum;
        unsortedDimParallel = unsortedDimNum;
    }
    topkTilingData.set_modeType(topkV2DataInfo::MULT_CORE_MODE);
    topkTilingData.set_sortLoopTimes(sortLoopTimes);
    topkTilingData.set_lastDimTileNum(lastDimTileNum);
    topkTilingData.set_unsortedDimParallel(unsortedDimParallel);
    topkTilingData.set_lastDimNeedCore(lastDimTileNum);
    topkTilingData.set_numTileDataSize(nowTileSize);
    topkTileInfo.ubRealLoadDataNum = nowTileSize;
    // 为了适配TopK拼接sortwithindex，TopK MediumSize Mode需要满核运行
    topkTileInfo.coreNumNeed = maxCoreNum;
    topkTileInfo.lastDimTileNum = lastDimTileNum;
    topkTileInfo.unsortedDimParallel = unsortedDimParallel;
    OP_LOGI("TopKV2TilingForAscendC", "Medium size mode coreNumNeed=%u sortLoopTimes=%lu lastAxisNum=%ld", coreNumNeed,
            sortLoopTimes, lastAxisNum);
    OP_LOGI("TopKV2TilingForAscendC", "Medium size mode lastDimTileNum=%u unsortedDimParallel=%u lastDimRealCore=%u",
            lastDimTileNum, unsortedDimParallel, lastDimTileNum);
}
void TileModeBigSize(uint64_t unsortedDimNum, uint32_t maxCoreNum, int64_t lastAxisNum,
                     TopKV2TilingDataSimd& topkTilingData, topkV2DataInfo::TopkTileInfo& topkTileInfo,
                     uint32_t nowTileSize)
{
    OP_CHECK_IF(nowTileSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TopkV2", "nowTileSize", std::to_string(nowTileSize).c_str(),
                                                      "The value of nowTileSize must be greater than 0."),
                return);
    int64_t lastDimTileNum = (lastAxisNum + nowTileSize - 1) / nowTileSize;
    uint32_t coreNumNeed = static_cast<uint32_t>(std::min(static_cast<int64_t>(maxCoreNum), lastDimTileNum));
    topkTilingData.set_modeType(topkV2DataInfo::MULT_CORE_MODE);
    topkTilingData.set_sortLoopTimes(unsortedDimNum);
    topkTilingData.set_lastDimTileNum(lastDimTileNum);
    topkTilingData.set_unsortedDimParallel(1);
    topkTilingData.set_lastDimNeedCore(coreNumNeed);
    topkTilingData.set_numTileDataSize(nowTileSize);
    topkTileInfo.ubRealLoadDataNum = nowTileSize;
    // 为了适配TopK拼接sortwithindex，TopK  BigSize Mode需要满核运行
    topkTileInfo.coreNumNeed = maxCoreNum;
    topkTileInfo.lastDimTileNum = lastDimTileNum;
    topkTileInfo.unsortedDimParallel = 1;
    OP_LOGI("TopKV2TilingForAscendC", "Big size mode coreNumNeed=%u sortLoopTimes=%lu lastAxisNum=%ld", coreNumNeed,
            unsortedDimNum, lastAxisNum);
}

static uint64_t RadixSharedBytes(const gert::TilingContext* context, TopKV2TilingDataSimd& data,
                                 const topkV2DataInfo::TopkComputeNowTileSizeInfo& info, uint32_t tileSize,
                                 uint32_t coresPerRow)
{
    const int64_t tiles = Ops::Base::CeilDiv(info.lastAxisNum, static_cast<int64_t>(tileSize));
    const uint64_t runtimeBytes = RadixRuntimeBytes(info, tileSize, coresPerRow);
    if (runtimeBytes + GetRadixSharedBufferSize(0, tiles) > info.ubSizePlatForm) {
        return 0;
    }
    if (GetTopkApiTmpBufferSize(context, data, tileSize, std::max(tiles, info.kValue), info.isLargest, info.dataType,
                                info.isSort, tileSize) != ge::GRAPH_SUCCESS) {
        return 0;
    }
    const uint64_t sharedBytes = GetRadixSharedBufferSize(data.get_topkAcApiTmpBufferSize(), tiles);
    return runtimeBytes + sharedBytes <= info.ubSizePlatForm ? sharedBytes : 0;
}

static uint32_t GetRadixLocalSortMaxK(ge::DataType dataType)
{
    if (GetDataTypeSize(dataType) == sizeof(int64_t)) {
        return topkV2DataInfo::SUPPORT_SORT_MAX_SIZE / topkV2DataInfo::CONST_TWO;
    }
    return topkV2DataInfo::SUPPORT_SORT_MAX_SIZE;
}

static uint32_t GetRadixLocalSortMinTileSize(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    return info.isSort && info.kValue <= GetRadixLocalSortMaxK(info.dataType) ? static_cast<uint32_t>(info.kValue) : 0U;
}

static uint64_t GetRadixMaxCoreElements(uint64_t rowSize, uint32_t tileSize, uint32_t coresPerRow)
{
    const uint64_t elementsPerRound = static_cast<uint64_t>(tileSize) * coresPerRow;
    const uint64_t fullRounds = rowSize / elementsPerRound;
    const uint64_t remaining = rowSize % elementsPerRound;
    return fullRounds * tileSize + std::min<uint64_t>(remaining, tileSize);
}

struct RadixTileChoice {
    uint32_t tileSize;
    uint32_t parallelRows;
    uint32_t sharedBytes;
    uint64_t estimatedWork;
};

static void TryUpdateRadixTileChoice(const gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                     const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                     const RadixTileChoice& initial, RadixTileChoice candidate, RadixTileChoice& best)
{
    if (candidate.estimatedWork > best.estimatedWork ||
        (candidate.estimatedWork == best.estimatedWork && candidate.parallelRows <= best.parallelRows)) {
        return;
    }
    const uint32_t coresPerRow = info.maxCoreNum / candidate.parallelRows;
    if (candidate.tileSize == initial.tileSize) {
        if (initial.sharedBytes + RadixRuntimeBytes(info, candidate.tileSize, coresPerRow) > info.ubSizePlatForm) {
            return;
        }
        candidate.sharedBytes = initial.sharedBytes;
    } else {
        const uint64_t sharedBytes = RadixSharedBytes(context, topkTilingData, info, candidate.tileSize, coresPerRow);
        if (sharedBytes == 0) {
            return;
        }
        candidate.sharedBytes = static_cast<uint32_t>(sharedBytes);
    }
    best = candidate;
}

static uint32_t SelectRadixTileSizeAndParallelRows(const gert::TilingContext* context,
                                                   TopKV2TilingDataSimd& topkTilingData,
                                                   const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                                   uint32_t& nowTileSize)
{
    const uint32_t maxParallelRows = std::min<uint64_t>(computeInfo.unsortedDimNum, computeInfo.maxCoreNum);
    const uint32_t tilesPerRow = Ops::Base::CeilDiv(static_cast<uint32_t>(computeInfo.lastAxisNum), nowTileSize);
    const uint32_t initialSharedBytes = topkTilingData.get_topkAcApiTmpBufferSize();
    const uint32_t localSortMinTileSize = GetRadixLocalSortMinTileSize(computeInfo);
    const bool enableTileBalance = tilesPerRow > computeInfo.maxCoreNum;
    const uint64_t maxTotalIterations = computeInfo.unsortedDimNum *
                                        Ops::Base::CeilDiv(tilesPerRow, computeInfo.maxCoreNum);
    const uint64_t initialWork = computeInfo.unsortedDimNum *
                                 GetRadixMaxCoreElements(computeInfo.lastAxisNum, nowTileSize, computeInfo.maxCoreNum);
    const RadixTileChoice initial{nowTileSize, 1, initialSharedBytes, initialWork};
    RadixTileChoice best = initial;
    const uint32_t firstParallelRows = enableTileBalance && IsDataType64Bit(computeInfo.dataType) ?
                                           1U :
                                           topkV2DataInfo::RADIX_MIN_MULTI_ROW_PARALLEL;
    for (uint32_t parallelRows = firstParallelRows; parallelRows <= maxParallelRows; ++parallelRows) {
        if (computeInfo.unsortedDimNum % parallelRows != 0 ||
            (computeInfo.isSort && computeInfo.maxCoreNum % parallelRows != 0)) {
            continue;
        }
        const uint32_t coresPerRow = computeInfo.maxCoreNum / parallelRows;
        const uint32_t iterationsPerRow = Ops::Base::CeilDiv(tilesPerRow, coresPerRow);
        const uint64_t batches = computeInfo.unsortedDimNum / parallelRows;
        const uint64_t totalIterations = batches * iterationsPerRow;
        if (totalIterations > maxTotalIterations) {
            continue;
        }
        uint32_t balancedTileSize = nowTileSize;
        if (enableTileBalance) {
            const uint32_t minTileSize = Ops::Base::CeilDiv(static_cast<uint32_t>(computeInfo.lastAxisNum),
                                                            iterationsPerRow * coresPerRow);
            const uint32_t requiredTileSize = std::max(minTileSize, localSortMinTileSize);
            balancedTileSize = Ops::Base::CeilAlign(requiredTileSize, topkV2DataInfo::RADIX_TILE_ALIGN_ELEMENTS);
        }
        for (uint32_t candidateTileSize : {balancedTileSize, nowTileSize}) {
            const uint64_t estimatedWork = batches * GetRadixMaxCoreElements(computeInfo.lastAxisNum, candidateTileSize,
                                                                             coresPerRow);
            const RadixTileChoice candidate{candidateTileSize, parallelRows, 0, estimatedWork};
            TryUpdateRadixTileChoice(context, topkTilingData, computeInfo, initial, candidate, best);
        }
    }
    nowTileSize = best.tileSize;
    topkTilingData.set_topkAcApiTmpBufferSize(best.sharedBytes);
    return best.parallelRows;
}

/**
 * Topk自身多核基数模板
 * 进入条件:
 * 1. 能计算出正确的tileSize；
 */
void TileTopkMoreCoreMode(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                          topkV2DataInfo::TopkTileInfo& topkTileInfo,
                          const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo, uint32_t& nowTileSize)
{
    const uint64_t unsortedDimNum = computeInfo.unsortedDimNum;
    const uint32_t maxCoreNum = computeInfo.maxCoreNum;
    const int64_t lastAxisNum = computeInfo.lastAxisNum;
    uint32_t sortedDimParallelData = (nowTileSize * maxCoreNum) / 2;
    if (lastAxisNum <= sortedDimParallelData) {
        TileModeMediumSize(unsortedDimNum, maxCoreNum, lastAxisNum, topkTilingData, topkTileInfo, nowTileSize);
        return;
    }

    const uint32_t rowsParallel = SelectRadixTileSizeAndParallelRows(context, topkTilingData, computeInfo, nowTileSize);
    TileModeBigSize(unsortedDimNum, maxCoreNum, lastAxisNum, topkTilingData, topkTileInfo, nowTileSize);
    if (rowsParallel == 1) {
        return;
    }
    const uint32_t coresPerRow = maxCoreNum / rowsParallel;
    topkTilingData.set_platformCoreNum(coresPerRow);
    topkTilingData.set_lastDimNeedCore(coresPerRow);
    topkTilingData.set_unsortedDimParallel(rowsParallel);
    topkTilingData.set_sortLoopTimes(unsortedDimNum / rowsParallel);
    topkTileInfo.unsortedDimParallel = rowsParallel;
    topkTileInfo.coreNumNeed = coresPerRow * rowsParallel;
}

/**
 * Topk自身多核基数排序优化模板
 * 进入条件:
 * 1. k * (lastAxisNum / nowTileSize) <= nowTileSize, 假设 lastAxisNum 一共需要N个核处理，每个核计算出Topk的值；
 *    然后将前面每个核的Topk的值集中到一个核（前提是这个核的UB能装的下），再进行一次Topk处理;
 */
void TileMultiCoreOptimSize(TopKV2TilingDataSimd& topkTilingData, topkV2DataInfo::TopkTileInfo& topkTileInfo,
                            const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo, uint32_t nowTileSize)
{
    const uint64_t unsortedDimNum = computeInfo.unsortedDimNum;
    const uint32_t maxCoreNum = computeInfo.maxCoreNum;
    const int64_t lastAxisNum = computeInfo.lastAxisNum;
    const ge::DataType dataType = computeInfo.dataType;
    const int64_t outLastAxisNum = computeInfo.kValue;
    uint32_t sortedDimParallelData = (nowTileSize * maxCoreNum) / 2;
    if (lastAxisNum <= sortedDimParallelData) {
        TileModeMediumSize(unsortedDimNum, maxCoreNum, lastAxisNum, topkTilingData, topkTileInfo, nowTileSize);
    } else {
        TileModeBigSize(unsortedDimNum, maxCoreNum, lastAxisNum, topkTilingData, topkTileInfo, nowTileSize);
    }
    // tiling和多核基数排序保持一致, modelType不同
    topkTilingData.set_modeType(topkV2DataInfo::MULT_CORE_OPTIM_MODE);
    if ((dataType == ge::DT_INT64 || dataType == ge::DT_UINT64) &&
        outLastAxisNum <= topkV2DataInfo::BITONIC_SMALL_TOPK_MAX_K && unsortedDimNum > 1 &&
        unsortedDimNum <= static_cast<uint64_t>(maxCoreNum)) {
        uint32_t coresPerRow = std::min<uint32_t>(topkTilingData.get_lastDimNeedCore(), maxCoreNum / unsortedDimNum);
        uint32_t rowsParallel = maxCoreNum / coresPerRow;
        topkTilingData.set_lastDimNeedCore(coresPerRow);
        topkTilingData.set_unsortedDimParallel(rowsParallel);
        topkTilingData.set_sortLoopTimes(Ops::Base::CeilDiv(unsortedDimNum, uint64_t(rowsParallel)));
        topkTileInfo.unsortedDimParallel = rowsParallel;
    }
}

/**
 * 进入条件：
 * 1. 尾轴不超过1000万;
 * 2. topk自有的基于多核radix基数排序算能够计算出正确的UB tileSize;
 */
bool IsTopkRadixMoreCoreMode(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                             topkV2DataInfo::TopkComputeNowTileSizeInfo& computeNowTileSizeInfo, uint32_t& nowTileSize)
{
    if (computeNowTileSizeInfo.lastAxisNum >= topkV2DataInfo::SORT_AND_TOP_K_THRESHOLD) {
        OP_LOGD("[TopKV2Tiling] lastAxisNum exceeds 10 million.");
        return false;
    }
    if (computeNowTileSizeInfo.isSort &&
        computeNowTileSizeInfo.kValue > GetRadixLocalSortMaxK(computeNowTileSizeInfo.dataType) &&
        computeNowTileSizeInfo.kValue <= topkV2DataInfo::SUPPORT_SORT_MAX_SIZE) {
        return false;
    }
    uint32_t tmpTileSize = ComputeTopkRadixMoreCoreTileData(context, topkTilingData, computeNowTileSizeInfo);
    if (tmpTileSize > 0 && tmpTileSize >= GetRadixLocalSortMinTileSize(computeNowTileSizeInfo)) {
        nowTileSize = tmpTileSize;
        OP_LOGD("[TopKV2Tiling]", "radix more core final tileSize=%u", nowTileSize);
        return true;
    }
    return false;
}

ge::graphStatus IsValidParam(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE_WITH_INVALID_INPUT("TopKV2", "context"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetInputDesc(0) == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetInputDesc(1) == nullptr, OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "k"),
                return ge::GRAPH_FAILED);
    auto inputDataType = context->GetInputDesc(0)->GetDataType();
    auto kDataType = context->GetInputDesc(1)->GetDataType();
    OP_CHECK_IF(context->GetOutputShape(0) == nullptr || context->GetOutputShape(1) == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "outputShape"), return ge::GRAPH_FAILED);
    const gert::Shape outValueShape = context->GetOutputShape(0)->GetStorageShape();
    const gert::Shape outIndexShape = context->GetOutputShape(1)->GetStorageShape();
    OP_CHECK_IF(context->GetOutputDesc(0) == nullptr || context->GetOutputDesc(1) == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "outputDesc"), return ge::GRAPH_FAILED);
    auto outputValueDataType = context->GetOutputDesc(0)->GetDataType();
    auto outputIndexDataType = context->GetOutputDesc(1)->GetDataType();
    OP_CHECK_IF(
        topkV2DataInfo::tilingDataTypeKeyMap.count(inputDataType) == 0,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(inputDataType).c_str(),
                                  "INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, FLOAT, FLOAT16, BF16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputDataType != outputValueDataType,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "x, values",
                    (Ops::Base::ToString(inputDataType) + ", " + Ops::Base::ToString(outputValueDataType)).c_str(),
                    "The dtypes of x and values must be the same."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(kDataType != ge::DT_INT32 && kDataType != ge::DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "k", Ops::Base::ToString(kDataType).c_str(),
                                          "INT32 or INT64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(outputIndexDataType != ge::DT_INT32 && outputIndexDataType != ge::DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "indices",
                                          Ops::Base::ToString(outputIndexDataType).c_str(), "INT32 or INT64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(outValueShape != outIndexShape,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "values, indices",
                    (Ops::Base::ToString(outValueShape) + ", " + Ops::Base::ToString(outIndexShape)).c_str(),
                    "The shapes of values and indices must be the same."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

/**
 * 判断是否为 Single Block 模式
 *
 * 执行条件：
 * 1. lastAxisNum 能一次性装入 UB 中，即 tileSize >= lastAxisNum
 *    这样一个核可以处理多个 lastAxisNum（batch），充分利用 UB 空间
 * 2. 能计算出有效的 tileSize（大于 0）
 */
bool IsSingleBlockMode(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData, uint32_t& tileSize,
                       topkV2DataInfo::TopkComputeNowTileSizeInfo& computeTileSizeInfo)
{
    // 计算 Single Block 模式所需的 tileSize
    uint32_t computedTileSize = ComputeSingleBlockTileData(
        context, topkTilingData, computeTileSizeInfo.dataType, computeTileSizeInfo.indicesDType,
        computeTileSizeInfo.isLargest, computeTileSizeInfo.isSort, computeTileSizeInfo.lastAxisNum,
        computeTileSizeInfo.kValue, computeTileSizeInfo.ubSizePlatForm);

    // 判断是否为 Single Block 模式
    // 条件1：计算出的 tileSize 必须大于 0（有效）
    // 条件2：tileSize >= lastAxisNum（能一次性装入 UB）
    bool isSingleBlockMode = (computedTileSize > 0) && (computedTileSize >= computeTileSizeInfo.lastAxisNum);

    if (isSingleBlockMode) {
        tileSize = computedTileSize;
        OP_LOGI("[TopKV2Tiling]", "Single block mode enabled: tileSize=%u >= lastAxisNum=%ld", tileSize,
                computeTileSizeInfo.lastAxisNum);
    }
    return isSingleBlockMode;
}

static void FillDeepSelectCommonTiling(TopKV2TilingDataSimd& tilingData,
                                       const topkV2DataInfo::TopkComputeNowTileSizeInfo& info, uint32_t mode)
{
    tilingData.set_isLargest(info.isLargest);
    tilingData.set_isSort(info.isSort);
    tilingData.set_isInInt32Range(info.isInInt32Range);
    tilingData.set_lastAxisNum(info.lastAxisNum);
    tilingData.set_unsortedDimNum(info.unsortedDimNum);
    tilingData.set_topKRealValue(info.kValue);
    tilingData.set_deepSelectCapacityK(static_cast<uint32_t>(info.kValue));
    tilingData.set_outputLastDimValue(info.kValue);
    tilingData.set_platformCoreNum(info.maxCoreNum);
    tilingData.set_modeType(mode);
}

// DeepSelect 和 FP32 多核归并共用输出检查，避免切换到归并路径时遗漏校验。
static ge::graphStatus FinalizeTopKSelectionTiling(gert::TilingContext* context, TopKV2TilingDataSimd& tilingData,
                                                   uint64_t tilingKey, uint32_t blockDim, size_t workspaceBytes,
                                                   uint32_t localMemorySize)
{
    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, raw);
    OP_CHECK_NULL_WITH_CONTEXT(context, raw->GetData());
    OP_CHECK_IF(raw->GetCapacity() < tilingData.GetDataSize(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "tiling buffer capacity", std::to_string(raw->GetCapacity()).c_str(),
                    ("Required bytes: " + std::to_string(tilingData.GetDataSize())).c_str()),
                return ge::GRAPH_FAILED);
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    OP_CHECK_IF(context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "TilingKey",
                                                      std::to_string(tilingKey).c_str(), "TopKV2 SetTilingKey failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "BlockDim",
                                                      std::to_string(blockDim).c_str(), "TopKV2 SetBlockDim failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetLocalMemorySize(localMemorySize) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "LocalMemorySize",
                                                      std::to_string(localMemorySize).c_str(),
                                                      "TopKV2 SetLocalMemorySize failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ScheduleMode", std::to_string(1).c_str(),
                                                      "TopKV2 SetScheduleMode failed."),
                return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(tilingData.GetDataSize());
    workspace[0] = workspaceBytes;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TileModeDeepSelectMultiCore(gert::TilingContext* context, TopKV2TilingDataSimd& tilingData,
                                            const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                            const DeepSelectRoute& route)
{
    const uint32_t lanes = route.lanes;
    const uint32_t blockDim = info.unsortedDimNum * lanes;
    const uint32_t valueBytes = GetDataTypeSize(info.dataType);
    const uint32_t indexBytes = GetDataTypeSize(info.indicesDType);
    // 路由选择可以使用对齐后的容量档位，公共 tiling 字段仍保留实际 K，
    // Kernel 按实际 K 生成最终输出。
    const uint32_t layoutK = route.tilingK == 0 ? static_cast<uint32_t>(info.kValue) : route.tilingK;
    const auto layout = ::topkV2::GetDeepSelectMultiCoreLayout(info.unsortedDimNum, static_cast<uint32_t>(info.kValue),
                                                               layoutK, lanes, valueBytes, indexBytes, info.isSort,
                                                               route.strategy);
    FillDeepSelectCommonTiling(tilingData, info, ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE);
    tilingData.set_deepSelectCapacityK(layoutK);
    tilingData.set_lastDimNeedCore(lanes);
    size_t workspaceBytes = layout.workspaceBytes;
    if (route.needMultiCoreSort) {
        // 排序使用实际启动的核数和 K，候选区已由 DeepSelect 分配，仅追加排序临时空间。
        sortWithIndex::SortTileInfo sortInfo;
        sortInfo.sortAxisNum = info.kValue;
        sortInfo.unSortDimNum = info.unsortedDimNum;
        sortInfo.maxCoreNum = blockDim;
        sortInfo.dtypeSize = valueBytes;
        sortInfo.y2DtypeSize = indexBytes;
        sortInfo.ubSize = info.ubSizePlatForm;
        sortInfo.blockUbSize = Ops::Base::GetUbBlockSize(context);
        sortInfo.isInt32 = 1; // DeepSelect 的轴长上限保证排序桶计数不超过 32 位。
        sortWithIndex::TileMoreCoreModeOfIdx(sortInfo, &workspaceBytes);
        sortWithIndex::FillRadixSortTilingDataSort(sortInfo, tilingData);
    } else {
        // 公共排序会写入 keyParams0～5。仅在未启用时用 keyParams1 标识 RADIX 或 SHARDED。
        tilingData.set_lastDimNeedCoreForSort(0);
        tilingData.set_keyParams0(0);
        tilingData.set_keyParams1(static_cast<uint32_t>(route.strategy));
        tilingData.set_keyParams2(0);
    }
    OP_LOGI(context->GetNodeName(), "DeepSelect MULTI_CORE_PER_ROW B=%lu N=%ld K=%ld lanes=%u strategy=%u",
            info.unsortedDimNum, info.lastAxisNum, info.kValue, lanes, static_cast<uint32_t>(route.strategy));
    return FinalizeTopKSelectionTiling(context, tilingData, topkV2DataInfo::TOPK_DEEP_SELECT_TILING_KEY, blockDim,
                                       workspaceBytes, route.needMultiCoreSort ? info.ubSizePlatForm : 0);
}

ge::graphStatus TileModeDeepSelectSingleCore(gert::TilingContext* context, TopKV2TilingDataSimd& tilingData,
                                             const topkV2DataInfo::TopkComputeNowTileSizeInfo& info,
                                             const DeepSelectRowPlan& plan)
{
    const uint32_t activeCores = std::min<uint64_t>(info.maxCoreNum, info.unsortedDimNum);
    OP_LOGI(context->GetNodeName(), "DeepSelect SINGLE_CORE_PER_ROW B=%lu N=%ld K=%ld", info.unsortedDimNum,
            info.lastAxisNum, info.kValue);
    FillDeepSelectCommonTiling(tilingData, info, plan.mode);
    size_t workspace = 0;
    // 基数选择由核内布局决定是否分页，只有分页归并需要额外工作区。
    tilingData.set_keyParams0(0);
    tilingData.set_keyParams1(0);
    if (plan.IsPaged() && info.isSort) {
        const uint32_t valueBytes = GetDataTypeSize(info.dataType);
        const uint32_t indexBytes = GetDataTypeSize(info.indicesDType);
        const bool floatKeys = topkV2DataInfo::optDataTypeBitMap.count(info.dataType) != 0;
        using PagedSort = ::topkV2::DeepSelectPagedSort;
        const auto sortMode = ::topkV2::DeepSelectPagedSortMode(info.kValue, valueBytes, indexBytes, floatKeys);
        if (sortMode == PagedSort::GM_MULTI_RUN_MERGE) {
            // 分块归并每个活动核复用一行工作区。
            const uint32_t positionBytes = ::topkV2::DeepSelectPagedPositionBytes(valueBytes, indexBytes, floatKeys);
            workspace = activeCores * (::topkV2::DeepSelectAlignedRowBytes(info.kValue, valueBytes) +
                                       ::topkV2::DeepSelectAlignedRowBytes(info.kValue, positionBytes));
        }
    } else if (plan.mode == ::topkV2::TOPK_DEEP_SELECT_FILTER_BY_BLOCK) {
        // 分块过滤使用 keyParams0 选择 Upper/Lower，keyParams1 指定 K 档位。
        const auto policy = SelectDeepSelectPagePolicy(info);
        tilingData.set_keyParams0(policy.useUpper);
        tilingData.set_keyParams1(policy.tier);
    }
    return FinalizeTopKSelectionTiling(context, tilingData, topkV2DataInfo::TOPK_DEEP_SELECT_TILING_KEY, activeCores,
                                       workspace, 0);
}

/**
 * 执行条件：
 * 1. 非尾轴大于等于核数, B轴均匀分核确定是有性能收益, 均匀分核场景，需要考虑尾行处理的时间与核间同步时间的均衡；
 *    目前测试非均匀分核性能也有提升，故不区分是否均匀分核，直接返回true，后面如果有性能走这个模板有性能劣化可以考虑这一点;
 * 2. UB能找到合适的tileSize;
 */
bool IsSingleCoreMode(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData, uint32_t& initTileSize,
                      topkV2DataInfo::TopkComputeNowTileSizeInfo& computTileInfo)
{
    if (computTileInfo.unsortedDimNum < computTileInfo.maxCoreNum) {
        OP_LOGD("[TopKV2Tiling], single core model unsortedDimNum is less than maxCoreNum.");
        return false;
    }
    uint32_t nowTileSizeTmp = ComputeSingleCoreTileData(
        context, topkTilingData, computTileInfo.dataType, computTileInfo.indicesDType, computTileInfo.isLargest,
        computTileInfo.isSort, computTileInfo.lastAxisNum, computTileInfo.kValue, computTileInfo.ubSizePlatForm);
    if (nowTileSizeTmp > 0) {
        initTileSize = nowTileSizeTmp;
        OP_LOGD("[TopKV2Tiling]", "single core final tileSize=%u", initTileSize);
        return true;
    }
    return false;
}

bool IsNonLastDimTopKMode(int32_t dimValue, size_t inputDimNum)
{
    return dimValue != static_cast<int32_t>(inputDimNum) - 1;
}

static ge::graphStatus GetTopkMergeMoreCoreFp32(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                                uint32_t maxCoreNum, uint64_t unsortedDimNum, int64_t lastAxisNum,
                                                int64_t outLastAxisNum, uint32_t onceMaxElements,
                                                uint64_t ubSizePlatForm, uint32_t splitCoreNum)
{
    // 当前分支下lastAxisNum范围通常在10万以内
    uint32_t numTileDataSize = splitCoreNum == 0 ? 0 : static_cast<uint32_t>(lastAxisNum) / splitCoreNum;
    uint32_t coreNumNeed = unsortedDimNum * splitCoreNum;
    uint32_t onceMaxElementsAlign = (onceMaxElements / topkV2DataInfo::MERGE_INTRA_CORE_SORT_ALIGN) *
                                    topkV2DataInfo::MERGE_INTRA_CORE_SORT_ALIGN;
    int64_t lastDimTileNumTimes = Ops::Base::CeilDiv(static_cast<int64_t>(splitCoreNum),
                                                     static_cast<int64_t>(maxCoreNum));

    topkTilingData.set_modeType(topkV2DataInfo::FP32_MERGE_MORE_CORE_MODE);
    topkTilingData.set_sortLoopTimes(1);
    topkTilingData.set_unsortedDimParallel(unsortedDimNum);
    topkTilingData.set_lastDimNeedCore(splitCoreNum);
    topkTilingData.set_numTileDataSize(numTileDataSize);
    topkTilingData.set_lastDimTileNum(splitCoreNum);
    topkTilingData.set_oneCoreRowNum(1);
    topkTilingData.set_keyParams0(onceMaxElementsAlign);
    topkTilingData.set_lastAxisNum(lastAxisNum);
    topkTilingData.set_unsortedDimNum(unsortedDimNum);
    topkTilingData.set_topKRealValue(outLastAxisNum);
    topkTilingData.set_outputLastDimValue(outLastAxisNum);
    topkTilingData.set_lastDimTileNumTimes(lastDimTileNumTimes);

    uint32_t alignInput = AlignTopkMergeMoreCoreWorkspaceElems(lastAxisNum);
    size_t usrSize = static_cast<size_t>(unsortedDimNum) * alignInput * topkV2DataInfo::SORT_STRUCT_SIZE_FP32 *
                     topkV2DataInfo::CONST_TWO;
    return FinalizeTopKSelectionTiling(context, topkTilingData,
                                       topkV2DataInfo::TOPK_MERGE_SORT_MORE_CORE_TILING_KEY_FLOAT, coreNumNeed, usrSize,
                                       ubSizePlatForm);
}

ge::graphStatus TileModeFp32MoreCoreSort(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                         topkV2DataInfo::TopkComputeNowTileSizeInfo& computNowTileInfo,
                                         uint32_t splitCoreNum)
{
    topkTilingData.set_isLargest(computNowTileInfo.isLargest);
    topkTilingData.set_isSort(computNowTileInfo.isSort);
    topkTilingData.set_isInInt32Range(computNowTileInfo.isInInt32Range);
    topkTilingData.set_platformCoreNum(computNowTileInfo.maxCoreNum);

    uint32_t mergeMoreCoreOnceMaxElements = ComputeTopkMergeMoreCoreOnceMaxElements(computNowTileInfo.ubSizePlatForm,
                                                                                    computNowTileInfo.indicesDType);

    return GetTopkMergeMoreCoreFp32(context, topkTilingData, static_cast<uint32_t>(computNowTileInfo.maxCoreNum),
                                    computNowTileInfo.unsortedDimNum, computNowTileInfo.lastAxisNum,
                                    computNowTileInfo.kValue, mergeMoreCoreOnceMaxElements,
                                    computNowTileInfo.ubSizePlatForm, splitCoreNum);
}

void GetTopkMergeIntraCoreFp32(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData, uint32_t maxCoreNum,
                               uint64_t unsortedDimNum, int64_t lastAxisNum, int64_t outLastAxisNum,
                               uint32_t blockSortSize, uint32_t extractChunkSize, uint64_t ubSizePlatForm)
{
    uint32_t blocksPerRow = Ops::Base::CeilDiv(static_cast<uint64_t>(lastAxisNum),
                                               static_cast<uint64_t>(blockSortSize));
    uint32_t alignNum = blocksPerRow * blockSortSize;
    uint32_t actualCoreNum = std::min(static_cast<uint64_t>(maxCoreNum), unsortedDimNum);
    int64_t batchPerCore = Ops::Base::CeilDiv(unsortedDimNum, static_cast<uint64_t>(actualCoreNum));
    uint32_t sortLoopTimes = 1;
    int64_t lastDimTileNumTimes = Ops::Base::CeilDiv(static_cast<int64_t>(blocksPerRow),
                                                     static_cast<int64_t>(maxCoreNum));

    topkTilingData.set_modeType(topkV2DataInfo::FP32_MERGE_INTRA_CORE_MODE);
    topkTilingData.set_sortLoopTimes(sortLoopTimes);
    topkTilingData.set_unsortedDimParallel(actualCoreNum);
    topkTilingData.set_lastDimNeedCore(actualCoreNum);
    topkTilingData.set_numTileDataSize(blockSortSize);
    topkTilingData.set_lastDimTileNum(blocksPerRow);
    topkTilingData.set_oneCoreRowNum(batchPerCore);
    topkTilingData.set_keyParams0(batchPerCore);
    topkTilingData.set_keyParams1(blockSortSize * topkV2DataInfo::CONST_TWO);
    topkTilingData.set_keyParams2(alignNum * topkV2DataInfo::CONST_TWO);
    topkTilingData.set_keyParams3(alignNum);
    topkTilingData.set_keyParams4(extractChunkSize);
    topkTilingData.set_keyParams5(
        blockSortSize == 0 ? 0 : static_cast<uint32_t>(std::numeric_limits<int32_t>::max() / blockSortSize));
    topkTilingData.set_lastAxisNum(lastAxisNum);
    topkTilingData.set_unsortedDimNum(unsortedDimNum);
    topkTilingData.set_topKRealValue(outLastAxisNum);
    topkTilingData.set_outputLastDimValue(outLastAxisNum);
    topkTilingData.set_lastDimTileNumTimes(lastDimTileNumTimes);

    size_t perCoreWorkspace = static_cast<size_t>(alignNum) * topkV2DataInfo::SORT_STRUCT_SIZE_FP32 *
                              topkV2DataInfo::CONST_TWO;
    size_t usrSize = perCoreWorkspace * actualCoreNum;
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = usrSize;
    context->SetTilingKey(topkV2DataInfo::TOPK_MERGE_SORT_INTRA_CORE_TILING_KEY_FLOAT);
    context->SetBlockDim(actualCoreNum);
    context->SetLocalMemorySize(ubSizePlatForm);
    context->SetScheduleMode(1);
}

ge::graphStatus TileModeFp32IntraCoreSort(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                          topkV2DataInfo::TopkComputeNowTileSizeInfo& computNowTileInfo)
{
    topkTilingData.set_isLargest(computNowTileInfo.isLargest);
    topkTilingData.set_isSort(computNowTileInfo.isSort);
    topkTilingData.set_isInInt32Range(computNowTileInfo.isInInt32Range);
    topkTilingData.set_platformCoreNum(computNowTileInfo.maxCoreNum);

    uint32_t mergeIntraCoreBlockSortSize = ComputeTopkMergeIntraCoreBlockSortSize(computNowTileInfo.ubSizePlatForm);
    uint32_t mergeIntraCoreExtractChunkSize = ComputeTopkMergeIntraCoreExtractChunkSize(
        computNowTileInfo.ubSizePlatForm, computNowTileInfo.indicesDType);

    GetTopkMergeIntraCoreFp32(context, topkTilingData, static_cast<uint32_t>(computNowTileInfo.maxCoreNum),
                              computNowTileInfo.unsortedDimNum, computNowTileInfo.lastAxisNum, computNowTileInfo.kValue,
                              mergeIntraCoreBlockSortSize, mergeIntraCoreExtractChunkSize,
                              computNowTileInfo.ubSizePlatForm);
    topkTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(topkTilingData.GetDataSize());
    OP_LOGI("TopKV2TilingForAscendC", "TopKV2 fp32 merge intra-core tiling end");
    return ge::GRAPH_SUCCESS;
}

// sort核间模板tiling计算相关函数
uint32_t ComputeRemainUb(topkV2DataInfo::SortTileInfo& sortTileInfo, uint32_t tileData, uint32_t ubExtra,
                         uint32_t tileFactor)
{
    uint32_t tmpUb = sortTileInfo.ubSize - (ubExtra + tileFactor * tileData);
    return tmpUb;
}

void SetSortTmpSize(ge::DataType dataType, uint32_t tileData, bool isDescend,
                    topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    int64_t realLen = std::min(sortTileInfo.sortAxisNum, static_cast<int64_t>(tileData));
    std::vector<int64_t> shapeVec = {realLen};
    ge::Shape srcShape(shapeVec);
    AscendC::SortConfig config;
    config.type = AscendC::SortType::RADIX_SORT;
    config.isDescend = isDescend;
    config.hasSrcIndex = false;
    config.hasDstIndex = true;
    uint32_t maxValue = 0, minValue = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, config, maxValue, minValue);
    OP_LOGD("RadixSortTiling", "api of sort shape is %ld, maxUb is %u", realLen, maxValue);
    sortTileInfo.tmpUbSize = maxValue;
    return;
}

void AdjTmpUb(topkV2DataInfo::SortTileInfo& sortTileInfo, uint32_t tileData, uint32_t ubExtra, uint32_t tileFactor)
{
    uint32_t remainUbNew = ComputeRemainUb(sortTileInfo, tileData, ubExtra, tileFactor) - sortTileInfo.tmpUbSize;
    remainUbNew = remainUbNew > sortTileInfo.blockUbSize ? (remainUbNew - sortTileInfo.blockUbSize) : uint32_t(0);
    uint32_t alignUbSize = (remainUbNew / sortTileInfo.blockUbSize) * sortTileInfo.blockUbSize;
    OP_LOGI("RadixSortTiling", "alignUbSize %u", alignUbSize);
    sortTileInfo.tmpUbSize = sortTileInfo.tmpUbSize + alignUbSize; // 剩余的ub都给tmpUbsize
}

void ComputeTileDataOne(topkV2DataInfo::SortTileInfo& sortTileInfo, int64_t lastDimTileNum, uint32_t ubExtra,
                        uint32_t& tileData, uint32_t tileFactor)
{
    uint32_t allCore = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(lastDimTileNum), static_cast<uint64_t>(sortTileInfo.maxCoreNum)));
    uint32_t newTileData = static_cast<uint32_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.sortAxisNum), static_cast<uint64_t>(allCore)));
    tileData = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(newTileData), static_cast<uint64_t>(topkV2DataInfo::BIN_NUM)));
    tileData = std::max(tileData, topkV2DataInfo::SMALL_TILE_DATA_NUM);
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
    return;
}

void AdjTileDataWhenBothOne(topkV2DataInfo::SortTileInfo& sortTileInfo, uint32_t& tileData, uint32_t ubExtra,
                            uint32_t tileFactor)
{
    OP_LOGI("RadixSortTiling", "unSortDimNum and lastDimTileNum is 1");
    uint32_t newTileData = static_cast<uint32_t>(Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.sortAxisNum),
                                                                    static_cast<uint64_t>(sortTileInfo.maxCoreNum)));
    newTileData = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(newTileData), static_cast<uint64_t>(topkV2DataInfo::BIN_NUM)));
    tileData = std::max(newTileData, topkV2DataInfo::SMALL_TILE_DATA_NUM);
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
}

void AdjTileDataWhenSmallBatchSingleTile(topkV2DataInfo::SortTileInfo& sortTileInfo, uint32_t& tileData,
                                         uint32_t ubExtra, uint32_t tileFactor)
{
    OP_LOGI("RadixSortTiling", "unSortDimNum greater than 1,and unSortDimNum small and lastDimTileNum is one");
    uint32_t hCore = sortTileInfo.maxCoreNum / static_cast<uint32_t>(sortTileInfo.unSortDimNum);
    uint32_t hTileData = static_cast<uint32_t>(sortTileInfo.sortAxisNum) / hCore;
    tileData = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(hTileData), static_cast<uint64_t>(topkV2DataInfo::BIN_NUM)));
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
}

void AdjTileDataWhenMultiBatchMultiTile(topkV2DataInfo::SortTileInfo& sortTileInfo, uint32_t& tileData,
                                        int64_t lastDimTileNum, uint32_t ubExtra, uint32_t tileFactor)
{
    OP_LOGI("RadixSortTiling", "unSortDimNum is one, lastDimTileNum greater than one");
    int64_t newTileData = sortTileInfo.sortAxisNum / int64_t(lastDimTileNum);
    tileData = static_cast<uint32_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(newTileData), static_cast<uint64_t>(topkV2DataInfo::BIN_NUM)));
    lastDimTileNum = static_cast<uint32_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.sortAxisNum), static_cast<uint64_t>(tileData)));
    uint32_t bCore = lastDimTileNum == 0 ? sortTileInfo.maxCoreNum : sortTileInfo.maxCoreNum / lastDimTileNum;
    if (lastDimTileNum < sortTileInfo.maxCoreNum && sortTileInfo.unSortDimNum < int64_t(sortTileInfo.maxCoreNum)) {
        if (sortTileInfo.unSortDimNum < int64_t(bCore)) {
            bCore = static_cast<uint32_t>(sortTileInfo.unSortDimNum);
            uint32_t hCore = sortTileInfo.maxCoreNum / bCore;
            uint32_t tileDataNew = static_cast<uint32_t>(
                Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.sortAxisNum), static_cast<uint64_t>(hCore)));
            tileData = static_cast<uint32_t>(Ops::Base::CeilAlign(static_cast<uint64_t>(tileDataNew),
                                                                  static_cast<uint64_t>(topkV2DataInfo::BIN_NUM)));
        }
    }
    if (bCore == static_cast<uint32_t>(1) && lastDimTileNum < sortTileInfo.maxCoreNum) {
        ComputeTileDataOne(sortTileInfo, lastDimTileNum, ubExtra, tileData, tileFactor);
    }
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
}

bool NeedAdjTileData(topkV2DataInfo::SortTileInfo& sortTileInfo, uint32_t& tileData, int64_t lastDimTileNum,
                     uint32_t ubExtra, uint32_t tileFactor)
{
    if (sortTileInfo.unSortDimNum == int64_t(1) && lastDimTileNum == int64_t(1)) {
        AdjTileDataWhenBothOne(sortTileInfo, tileData, ubExtra, tileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum == int64_t(1) || (lastDimTileNum >= sortTileInfo.maxCoreNum)) {
        OP_LOGI("RadixSortTiling", "unSortDimNum is 1 and lastDimTileNum greater than allCore");
        ComputeTileDataOne(sortTileInfo, lastDimTileNum, ubExtra, tileData, tileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum > int64_t(1) && sortTileInfo.unSortDimNum < int64_t(sortTileInfo.maxCoreNum) &&
        lastDimTileNum == int64_t(1)) {
        AdjTileDataWhenSmallBatchSingleTile(sortTileInfo, tileData, ubExtra, tileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum > int64_t(1) && lastDimTileNum > int64_t(1)) {
        AdjTileDataWhenMultiBatchMultiTile(sortTileInfo, tileData, lastDimTileNum, ubExtra, tileFactor);
        return true;
    }
    return false;
}

uint32_t ComputeTileData(topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    uint32_t ubExtra;
    uint32_t tileFactor;
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        ubExtra = topkV2DataInfo::UB_CONST_INT64;
        tileFactor = topkV2DataInfo::CONST_14 + sortTileInfo.dtypeSize;
    } else {
        ubExtra = topkV2DataInfo::UB_CONST_INT32;
        tileFactor = topkV2DataInfo::CONST_10 + sortTileInfo.dtypeSize;
    }

    uint32_t tileData = (sortTileInfo.ubSize - ubExtra) / tileFactor;
    tileData = (tileData / topkV2DataInfo::BIN_NUM) * topkV2DataInfo::BIN_NUM;

    uint32_t remainUb = ComputeRemainUb(sortTileInfo, tileData, ubExtra, tileFactor);
    SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);

    uint32_t tmpUbSize = sortTileInfo.tmpUbSize;
    while (tmpUbSize > remainUb) {
        tileData = tileData - topkV2DataInfo::BIN_NUM;
        remainUb = ComputeRemainUb(sortTileInfo, tileData, ubExtra, tileFactor);
        SetSortTmpSize(ge::DT_UINT8, tileData, false, sortTileInfo);
        tmpUbSize = sortTileInfo.tmpUbSize;
    }
    int64_t lastDimTileNum = Ops::Base::CeilDiv(sortTileInfo.sortAxisNum, static_cast<int64_t>(tileData));
    OP_LOGI("RadixSortTiling", "tileData %u, lastDimTileNum %ld, tmpUbSize %u", tileData, lastDimTileNum, tmpUbSize);
    bool smallTile = (sortTileInfo.sortAxisNum <= static_cast<int64_t>(topkV2DataInfo::SMALL_TILE_DATA_NUM)) &&
                     lastDimTileNum == int64_t(1);
    if ((lastDimTileNum % sortTileInfo.maxCoreNum == static_cast<uint32_t>(0)) || smallTile) {
        OP_LOGI("RadixSortTiling", "lastDimTileNum align or smallTile");
        AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
        return tileData;
    }
    if (NeedAdjTileData(sortTileInfo, tileData, lastDimTileNum, ubExtra, tileFactor)) {
        return tileData;
    }
    AdjTmpUb(sortTileInfo, tileData, ubExtra, tileFactor);
    return tileData;
}

void ComputeWorkSpace(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    uint32_t dtypeSizeWk = static_cast<uint32_t>(sizeof(int32_t));
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        dtypeSizeWk = static_cast<uint32_t>(sizeof(int64_t));
    }
    size_t excusiveBinsGmWkSize = static_cast<size_t>(sortTileInfo.keyParams1) * sortTileInfo.keyParams4 * dtypeSizeWk;
    excusiveBinsGmWkSize = static_cast<size_t>(Ops::Base::CeilAlign(static_cast<uint64_t>(excusiveBinsGmWkSize),
                                                                    static_cast<uint64_t>(sortTileInfo.blockUbSize)));

    size_t globalHistGmWkSize = static_cast<size_t>(sortTileInfo.keyParams3) * sortTileInfo.keyParams2 *
                                sortTileInfo.keyParams0 * dtypeSizeWk;
    globalHistGmWkSize = static_cast<size_t>(Ops::Base::CeilAlign(static_cast<uint64_t>(globalHistGmWkSize),
                                                                  static_cast<uint64_t>(sortTileInfo.blockUbSize)));

    size_t outIdxDbWK = static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel * dtypeSizeWk;
    outIdxDbWK = static_cast<size_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(outIdxDbWK), static_cast<uint64_t>(sortTileInfo.blockUbSize)));

    size_t sortOutIdxGMWK = static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel *
                            sortTileInfo.y2DtypeSize;
    sortOutIdxGMWK = static_cast<size_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(sortOutIdxGMWK), static_cast<uint64_t>(sortTileInfo.blockUbSize)));

    size_t histTileGmWk = static_cast<size_t>(sortTileInfo.lastDimTileNum) * topkV2DataInfo::BIN_NUM *
                          sortTileInfo.unsortedDimParallel * sizeof(int16_t) * topkV2DataInfo::CONST_2;

    size_t xB8GmWkSize = static_cast<size_t>(sortTileInfo.lastDimTileNum) * sortTileInfo.numTileDataSize *
                         sortTileInfo.unsortedDimParallel;
    xB8GmWkSize = static_cast<size_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(xB8GmWkSize), static_cast<uint64_t>(sortTileInfo.blockUbSize)));

    size_t outValueDbWKSize = static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel *
                              sortTileInfo.dtypeSize;
    outValueDbWKSize = static_cast<size_t>(
        Ops::Base::CeilAlign(static_cast<uint64_t>(outValueDbWKSize), static_cast<uint64_t>(sortTileInfo.blockUbSize)));
    outValueDbWKSize *= topkV2DataInfo::CONST_2;

    OP_LOGI("RadixSortTiling",
            "excusiveBinsGmWkSize %lu, globalHistGmWkSize %lu, outIdxDbWK %lu, sortOutIdxGMWK %lu, histTileGmWk %lu,"
            " xB8GmWkSize %lu, outValueDbWKSize %lu ",
            excusiveBinsGmWkSize, globalHistGmWkSize, outIdxDbWK, sortOutIdxGMWK, histTileGmWk, xB8GmWkSize,
            outValueDbWKSize);
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    size_t usrSize = excusiveBinsGmWkSize + globalHistGmWkSize + outIdxDbWK + sortOutIdxGMWK + histTileGmWk +
                     xB8GmWkSize + outValueDbWKSize;
    userWorkSpaceSize[0] = usrSize;
    return;
}

// 计算多核切分参数与直方图workspace相关的keyParams
void CalcSortParallelAndHistParams(topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    sortTileInfo.ubSize = sortTileInfo.ubSize - topkV2DataInfo::SIMT_UB;
    uint32_t tileData = ComputeTileData(sortTileInfo);
    uint32_t lastDimTileNum = Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.sortAxisNum),
                                                 static_cast<uint64_t>(tileData));
    if (sortTileInfo.maxCoreNum <= lastDimTileNum) {
        sortTileInfo.unsortedDimParallel = static_cast<uint32_t>(1);
    } else {
        sortTileInfo.unsortedDimParallel = lastDimTileNum == 0 ? sortTileInfo.maxCoreNum :
                                                                 sortTileInfo.maxCoreNum / lastDimTileNum;
        if (sortTileInfo.unSortDimNum < static_cast<int64_t>(sortTileInfo.unsortedDimParallel)) {
            sortTileInfo.unsortedDimParallel = static_cast<uint32_t>(sortTileInfo.unSortDimNum);
        }
    }
    sortTileInfo.numTileDataSize = tileData;
    sortTileInfo.sortLoopTimes = Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.unSortDimNum),
                                                    static_cast<uint64_t>(sortTileInfo.unsortedDimParallel));
    sortTileInfo.lastDimNeedCore = std::min(sortTileInfo.maxCoreNum, lastDimTileNum);
    sortTileInfo.coreNumNeed = sortTileInfo.unsortedDimParallel * sortTileInfo.lastDimNeedCore;
    sortTileInfo.lastDimTileNum = lastDimTileNum;

    uint32_t ubSizeNum = sortTileInfo.tmpUbSize / static_cast<uint32_t>(sizeof(uint32_t));
    if (sortTileInfo.isInt32 == static_cast<uint32_t>(0)) {
        ubSizeNum = sortTileInfo.tmpUbSize / static_cast<uint32_t>(sizeof(int64_t));
    }
    uint64_t allNumGloblHist = static_cast<uint64_t>(topkV2DataInfo::BIN_NUM) * lastDimTileNum *
                               sortTileInfo.dtypeSize * sortTileInfo.unsortedDimParallel;
    uint32_t allNumExcusiveBin = topkV2DataInfo::BIN_NUM * sortTileInfo.dtypeSize * sortTileInfo.unsortedDimParallel;
    uint32_t oneCoreSize = Ops::Base::CeilDiv(static_cast<uint64_t>(allNumGloblHist),
                                              static_cast<uint64_t>(sortTileInfo.coreNumNeed));
    sortTileInfo.keyParams5 = std::max(static_cast<int64_t>(oneCoreSize),
                                       static_cast<int64_t>(sortTileInfo.blockUbSize));
    sortTileInfo.keyParams0 = Ops::Base::CeilDiv(static_cast<uint64_t>(allNumGloblHist),
                                                 static_cast<uint64_t>(sortTileInfo.keyParams5));
    sortTileInfo.keyParams3 = Ops::Base::CeilDiv(static_cast<uint64_t>(sortTileInfo.keyParams5),
                                                 static_cast<uint64_t>(ubSizeNum));
    sortTileInfo.keyParams2 = sortTileInfo.keyParams5 > ubSizeNum ? ubSizeNum : sortTileInfo.keyParams5;

    uint32_t oneCoreSize1 = Ops::Base::CeilDiv(static_cast<uint64_t>(allNumExcusiveBin),
                                               static_cast<uint64_t>(sortTileInfo.coreNumNeed));
    sortTileInfo.keyParams4 = std::max(static_cast<uint64_t>(oneCoreSize1),
                                       static_cast<uint64_t>(sortTileInfo.blockUbSize));

    sortTileInfo.keyParams1 = Ops::Base::CeilDiv(static_cast<uint64_t>(allNumExcusiveBin),
                                                 static_cast<uint64_t>(sortTileInfo.keyParams4));
}

// 取前k个结果相关流程的tile计算
ge::graphStatus CalcSortTopkTileParams(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    uint32_t avilableUbSize = (sortTileInfo.ubSize - 1) / topkV2DataInfo::AGLIN_FACTOR * topkV2DataInfo::AGLIN_FACTOR;
    OP_CHECK_IF(avilableUbSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "avilableUbSize",
                                                      std::to_string(avilableUbSize).c_str(),
                                                      "The value of avilableUbSize must be greater than 0."),
                return ge::GRAPH_FAILED);
    auto dataType = context->GetInputDesc(0)->GetDataType();
    auto indicesDType = context->GetOutputDesc(1)->GetDataType();

    uint32_t xDtypeSize = GetDataTypeSize(dataType);
    uint32_t indexToDtypeSize = GetDataTypeSize(indicesDType);
    uint32_t kGetDtypeSize = std::max(xDtypeSize, indexToDtypeSize);
    OP_CHECK_IF(kGetDtypeSize == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "kGetDtypeSize",
                                                      std::to_string(kGetDtypeSize).c_str(),
                                                      "The value of kGetDtypeSize must be greater than 0."),
                return ge::GRAPH_FAILED);
    sortTileInfo.tileDataSize = avilableUbSize / kGetDtypeSize;
    uint32_t totalTileNum = (sortTileInfo.topKRealValue + sortTileInfo.tileDataSize - 1) / sortTileInfo.tileDataSize;
    sortTileInfo.blockTileNum = totalTileNum / sortTileInfo.maxCoreNum;
    sortTileInfo.tailTileNum = totalTileNum % sortTileInfo.maxCoreNum;
    OP_CHECK_IF(
        sortTileInfo.blockTileNum == 0 && sortTileInfo.tailTileNum == 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "blockTileNum, tailTileNum",
            (std::to_string(sortTileInfo.blockTileNum) + ", " + std::to_string(sortTileInfo.tailTileNum)).c_str(),
            "The values of blockTileNum and tailTileNum cannot both be 0."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetRadixSortMoreCore(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    CalcSortParallelAndHistParams(sortTileInfo);
    OP_CHECK_IF(CalcSortTopkTileParams(context, sortTileInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "calculate radix sort more core tile params failed."),
                return ge::GRAPH_FAILED);
    ComputeWorkSpace(context, sortTileInfo);
    context->SetScheduleMode(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckInputAndOutput(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= static_cast<uint64_t>(topkV2DataInfo::SIMT_UB),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ubSize", std::to_string(ubSize).c_str(),
                                                      "The value of ubSize must be greater than SIMT_UB."),
                return ge::GRAPH_FAILED);
    sortTileInfo.blockUbSize = Ops::Base::GetUbBlockSize(context);
    OP_LOGI(context->GetNodeName(), "ubSize is %lu, blockUbSize %u", ubSize, sortTileInfo.blockUbSize);
    sortTileInfo.ubSize = ubSize;
    auto inputShapePtr = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShapePtr);
    const gert::Shape& inputShape = Ops::Base::EnsureNotScalar(inputShapePtr->GetStorageShape());
    auto yStorage = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yStorage);
    const gert::Shape& outShape = Ops::Base::EnsureNotScalar(yStorage->GetStorageShape());
    OP_CHECK_IF(
        inputShape.GetShapeSize() == 0 || outShape.GetShapeSize() == 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context->GetNodeName(), "x, values",
            (std::to_string(inputShape.GetShapeSize()) + ", " + std::to_string(outShape.GetShapeSize())).c_str(),
            "The values of shape sizes of x and values must be positive."),
        return ge::GRAPH_FAILED);
    int32_t xDimNum = inputShape.GetDimNum();
    sortTileInfo.xDimNum = xDimNum;
    int64_t sortAxisNum = inputShape.GetDim(xDimNum - 1);
    sortTileInfo.sortAxisNum = sortAxisNum;
    int64_t unSortDimNum = static_cast<int64_t>(1);
    for (uint32_t i = 0; i < static_cast<uint32_t>((xDimNum - 1)); i++) {
        int64_t dimSize = static_cast<int64_t>(inputShape.GetDim(i));
        unSortDimNum *= dimSize;
    }
    sortTileInfo.unSortDimNum = unSortDimNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SortCheckParams(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    OP_CHECK_IF(CheckInputAndOutput(context, sortTileInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "CheckInputAndOutput", "GRAPH_FAILED",
                                                      "The value of CheckInputAndOutput must be GRAPH_SUCCESS."),
                return ge::GRAPH_FAILED);
    auto inputDescPtr = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDescPtr);
    ge::DataType dataType = inputDescPtr->GetDataType();
    OP_CHECK_IF(
        topkV2DataInfo::tilingDataTypeBitMap.count(dataType) == 0,
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(dataType).c_str(),
                                  "INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, FLOAT, FLOAT16, BF16"),
        return ge::GRAPH_FAILED);
    sortTileInfo.dataType = dataType;
    sortTileInfo.dtypeSize = topkV2DataInfo::tilingDataTypeBitMap.find(dataType)->second;
    auto outDescPtr = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDescPtr);
    auto y2DType = outDescPtr->GetDataType();
    auto outDescPtr0 = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outDescPtr0);
    auto y1DType = outDescPtr0->GetDataType();
    OP_CHECK_IF((y2DType != ge::DT_INT64) && (y2DType != ge::DT_INT32),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "indices", Ops::Base::ToString(y2DType).c_str(),
                                          "INT32 or INT64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(y1DType != dataType,
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context->GetNodeName(), "x, values",
                    (Ops::Base::ToString(dataType) + ", " + Ops::Base::ToString(y1DType)).c_str(),
                    "The dtypes of x and values must be the same."),
                return ge::GRAPH_FAILED);
    sortTileInfo.y2DtypeSize = topkV2DataInfo::tilingDataTypeBitMap.find(y2DType)->second;
    return ge::GRAPH_SUCCESS;
}

void FillTilingDataSort(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo,
                        TopKV2TilingDataSimd& topkTilingData)
{
    if (sortTileInfo.isDescend) {
        topkTilingData.set_isLargest(topkV2DataInfo::CONST_TWO);
    } else {
        topkTilingData.set_isLargest(topkV2DataInfo::CONST_ZERO);
    }
    topkTilingData.set_isInInt32Range(sortTileInfo.isInt32);
    topkTilingData.set_numTileDataSize(sortTileInfo.numTileDataSize);
    topkTilingData.set_unsortedDimParallel(sortTileInfo.unsortedDimParallel);
    topkTilingData.set_lastDimTileNum(sortTileInfo.lastDimTileNum);
    topkTilingData.set_sortLoopTimes(sortTileInfo.sortLoopTimes);
    topkTilingData.set_lastDimNeedCore(sortTileInfo.lastDimNeedCore);
    topkTilingData.set_keyParams0(sortTileInfo.keyParams0);
    topkTilingData.set_keyParams1(sortTileInfo.keyParams1);
    topkTilingData.set_keyParams2(sortTileInfo.keyParams2);
    topkTilingData.set_keyParams3(sortTileInfo.keyParams3);
    topkTilingData.set_keyParams4(sortTileInfo.keyParams4);
    topkTilingData.set_keyParams5(sortTileInfo.keyParams5);
    topkTilingData.set_tmpUbSize(sortTileInfo.tmpUbSize);
    topkTilingData.set_lastAxisNum(sortTileInfo.sortAxisNum);
    topkTilingData.set_unsortedDimNum(sortTileInfo.unSortDimNum);
    topkTilingData.set_topKRealValue(sortTileInfo.topKRealValue);
    topkTilingData.set_sortAndTopkTileDataSize(sortTileInfo.tileDataSize);
    topkTilingData.set_sortAndTopkBlockTileNum(sortTileInfo.blockTileNum);
    topkTilingData.set_sortAndTopkTailTileNum(sortTileInfo.tailTileNum);
    topkTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(topkTilingData.GetDataSize());
    return;
}

void PrintTilindDataSort(gert::TilingContext* context, topkV2DataInfo::SortTileInfo& sortTileInfo)
{
    OP_LOGI(context->GetNodeName(),
            "realCoreNum %u, numTileDataSize %u, unsortedDimParallel %u, "
            "lastDimTileNum %ld, sortLoopTimes %lu, lastDimNeedCore %u, keyParams0 %u, keyParams1 %u "
            "keyParams2 %u, keyParams3 %u, keyParams4 %u, keyParams5 %u, tmpUbSize %u, "
            "lastAxisNum %ld, unsortedDimNum %ld, topKRealValue %ld, tileDataSize %u, blockTileNum %u, tailTileNum %u",
            sortTileInfo.coreNumNeed, sortTileInfo.numTileDataSize, sortTileInfo.unsortedDimParallel,
            sortTileInfo.lastDimTileNum, sortTileInfo.sortLoopTimes, sortTileInfo.lastDimNeedCore,
            sortTileInfo.keyParams0, sortTileInfo.keyParams1, sortTileInfo.keyParams2, sortTileInfo.keyParams3,
            sortTileInfo.keyParams4, sortTileInfo.keyParams5, sortTileInfo.tmpUbSize, sortTileInfo.sortAxisNum,
            sortTileInfo.unSortDimNum, sortTileInfo.topKRealValue, sortTileInfo.tileDataSize, sortTileInfo.blockTileNum,
            sortTileInfo.tailTileNum);
    return;
}

ge::graphStatus TileModeSortAndTopK(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                    topkV2DataInfo::TopkComputeNowTileSizeInfo& computeNowTileSizeInfo)
{
    topkV2DataInfo::SortTileInfo sortTileInfo;

    OP_CHECK_IF(SortCheckParams(context, sortTileInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "SortCheckParams", "GRAPH_FAILED",
                                                      "The value of SortCheckParams must be GRAPH_SUCCESS."),
                return ge::GRAPH_FAILED);
    topkTilingData.set_modeType(topkV2DataInfo::SORT_AND_TOP_K_MODE);
    OP_LOGI("[TopKV2Tiling]", "topkTilingData.set_modeType is: %u, SORT_AND_TOP_K_MODE: %u",
            topkTilingData.get_modeType(), topkV2DataInfo::SORT_AND_TOP_K_MODE);
    sortTileInfo.maxCoreNum = static_cast<uint32_t>(computeNowTileSizeInfo.maxCoreNum);
    sortTileInfo.isDescend = static_cast<bool>(computeNowTileSizeInfo.isLargest);
    sortTileInfo.isInt32 = static_cast<uint32_t>(computeNowTileSizeInfo.lastAxisNum <=
                                                 topkV2DataInfo::INT32_MAX_RANGE_VALUE_FOR_SORT);
    sortTileInfo.topKRealValue = computeNowTileSizeInfo.kValue;
    OP_CHECK_IF(GetRadixSortMoreCore(context, sortTileInfo) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "GetRadixSortMoreCore", "GRAPH_FAILED",
                                                      "The value of GetRadixSortMoreCore must be GRAPH_SUCCESS."),
                return ge::GRAPH_FAILED);
    auto dataTypeKey = topkV2DataInfo::tilingDataTypeKeyMap.find(computeNowTileSizeInfo.dataType)->second;
    if (IsBitonicSmallTopkMode(computeNowTileSizeInfo.kValue, topkTilingData.get_sortPolicy())) {
        dataTypeKey += topkV2DataInfo::BITONIC_SORT_TILING_OFFSET;
    }
    context->SetTilingKey(dataTypeKey);
    context->SetBlockDim(sortTileInfo.coreNumNeed);
    context->SetLocalMemorySize(sortTileInfo.ubSize);
    FillTilingDataSort(context, sortTileInfo, topkTilingData);
    PrintTilindDataSort(context, sortTileInfo);
    // sortAndTopK模板核心是Sort，不需要后续Topk相关的tiling计算过程
    OP_LOGI("TopKV2TilingForAscendC", "TopKV2Tiling end");
    return ge::GRAPH_SUCCESS;
}

uint32_t GetFp32MergeSplitCount(const topkV2DataInfo::TopkComputeNowTileSizeInfo& info)
{
    const uint32_t splits = GetFp32MergeTargetSplits(info);
    if (splits == 0 || splits > info.maxCoreNum / info.unsortedDimNum) {
        return 0;
    }
    OP_LOGD("TopKV2Tiling", "float32 more core model splitCoreNum = %u.", splits);
    return splits;
}

/**
 * 执行条件：
 * 1. MoreCore 路由未命中, 即 GetFp32MergeSplitCount 返回 0;
 * 2. dtype == fp32 且 尾轴 > 4096 且 blocksPerRow = ceil(N / blockSortSize) <= 256 且 K > 0
 *
 */
bool IsTopkMergeSortIntraCoreFp32Mode(topkV2DataInfo::TopkComputeNowTileSizeInfo& computTileInfo)
{
    if (computTileInfo.dataType != ge::DT_FLOAT ||
        computTileInfo.unsortedDimNum <
            computTileInfo.maxCoreNum / topkV2DataInfo::FP32_MERGE_INTRA_CORE_MIN_CORE_NUM_DIVISOR) {
        return false;
    }
    if (computTileInfo.kValue <= 0) {
        return false;
    }
    double ratio = static_cast<double>(computTileInfo.kValue) / computTileInfo.lastAxisNum;
    if (ratio < topkV2DataInfo::FP32_K_LAST_AXIS_LOWER_RATIO || topkV2DataInfo::FP32_K_LAST_AXIS_UPPER_RATIO <= ratio) {
        return false;
    }
    if (!computTileInfo.isSort && computTileInfo.kValue <= topkV2DataInfo::SUPPORT_SORT_MAX_SIZE) {
        return false;
    }

    uint32_t blockSortSize = ComputeTopkMergeIntraCoreBlockSortSize(computTileInfo.ubSizePlatForm);
    uint32_t extractChunkSize = ComputeTopkMergeIntraCoreExtractChunkSize(computTileInfo.ubSizePlatForm,
                                                                          computTileInfo.indicesDType);
    if (blockSortSize == 0 || extractChunkSize == 0) {
        return false;
    }
    OP_LOGI("IsTopkMergeIntraCoreFp32", "blockSortSize = %u, extractChunkSize=%u, dataType=%d, kValue=%ld.",
            blockSortSize, extractChunkSize, computTileInfo.dataType, computTileInfo.kValue);
    uint64_t blocksPerRow = Ops::Base::CeilDiv(static_cast<uint64_t>(computTileInfo.lastAxisNum),
                                               static_cast<uint64_t>(blockSortSize));
    return blocksPerRow > 1 && blocksPerRow <= topkV2DataInfo::MERGE_INTRA_CORE_MAX_BLOCKS;
}

bool IsFp32MergeSortMode(topkV2DataInfo::TopkComputeNowTileSizeInfo& computNowTileInfo)
{
    bool isMoreCoreModel = GetFp32MergeSplitCount(computNowTileInfo) != 0;
    bool isIntraCoreModel = IsTopkMergeSortIntraCoreFp32Mode(computNowTileInfo);
    return isMoreCoreModel || isIntraCoreModel;
}

ge::graphStatus TileModeFp32MergeSort(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                      topkV2DataInfo::TopkComputeNowTileSizeInfo& computNowTileInfo)
{
    const uint32_t splitCoreNum = GetFp32MergeSplitCount(computNowTileInfo);
    if (splitCoreNum != 0) {
        return TileModeFp32MoreCoreSort(context, topkTilingData, computNowTileInfo, splitCoreNum);
    } else {
        return TileModeFp32IntraCoreSort(context, topkTilingData, computNowTileInfo);
    }
}

/**
 * @brief 填充非尾轴小轴TopK场景的TilingData并设置Context参数
 * @details 该函数将搜索得到的最优切分方案填充到topkTilingData中，并设置context的相关参数，
 *          包括TilingKey、BlockDim、LocalMemorySize等，最后保存TilingData并打印日志。
 */
ge::graphStatus FillTopkNonLastSmallAxisTilingData(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                                   const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                                   const TopkNonLastSmallAxisTileInfo& info,
                                                   const TopkNonLastSmallAxisCandidate& best, uint32_t dataTypeKey,
                                                   int32_t axis, bool useMergeSort, uint32_t sortCount,
                                                   uint64_t originUbSize)
{
    // 设置TopK的基本参数
    topkTilingData.set_isLargest(computeInfo.isLargest);
    topkTilingData.set_isSort(computeInfo.isSort);
    topkTilingData.set_isInInt32Range(computeInfo.isInInt32Range);
    topkTilingData.set_lastAxisNum(info.lastAxis);
    topkTilingData.set_unsortedDimNum(info.innerSize);
    topkTilingData.set_oneCoreRowNum(info.outerSize);
    topkTilingData.set_topKRealValue(computeInfo.kValue);
    topkTilingData.set_outputLastDimValue(computeInfo.kValue);
    topkTilingData.set_platformCoreNum(computeInfo.maxCoreNum);
    topkTilingData.set_sortLoopTimes(1);
    topkTilingData.set_unsortedDimParallel(best.activeCore);
    topkTilingData.set_lastDimTileNum(1);
    topkTilingData.set_lastDimNeedCore(1);
    topkTilingData.set_numTileDataSize(sortCount);
    topkTilingData.set_keyParams0(useMergeSort ? topkV2DataInfo::NON_LAST_SMALL_AXIS_MERGE_SORT :
                                                 topkV2DataInfo::NON_LAST_SMALL_AXIS_RADIX_SELECT);
    topkTilingData.set_keyParams1(best.innerChunk);
    topkTilingData.set_keyParams2(best.innerLoopNum);
    topkTilingData.set_keyParams3(best.inputRowBytes);
    topkTilingData.set_keyParams4(best.valueAxisBytes);
    topkTilingData.set_keyParams5(best.indexAxisBytes);

    context->SetTilingKey(dataTypeKey);
    context->SetBlockDim(best.activeCore);
    context->SetLocalMemorySize(computeInfo.ubSizePlatForm);
    context->SetScheduleMode(1);
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = 0;
    topkTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(topkTilingData.GetDataSize());
    OP_LOGI(context->GetNodeName(),
            "TopKV2 non-last small-axis selected axis=%d axisLen=%ld outer=%ld inner=%ld k=%ld algo=%u "
            "innerChunk=%u tileCount=%lu activeCore=%u peakUb=%lu usableUb=%lu originUb=%lu",
            axis, info.lastAxis, info.outerSize, info.innerSize, computeInfo.kValue,
            useMergeSort ? topkV2DataInfo::NON_LAST_SMALL_AXIS_MERGE_SORT :
                           topkV2DataInfo::NON_LAST_SMALL_AXIS_RADIX_SELECT,
            best.innerChunk, best.tileCount, best.activeCore, best.peakUb, computeInfo.ubSizePlatForm, originUbSize);
    return ge::GRAPH_SUCCESS;
}

/**
 * @brief 初始化TopKV2小轴排序路由信息
 * @details 填充数据类型、UB、核心数等基础字段，并计算轴维乘积。
 * @param info 排序Tiling信息
 * @param computeInfo TopK计算信息
 * @param inputShape 输入张量的形状
 * @param axis TopK操作的目标轴索引
 * @param originUbSize 原始UB大小
 */
static void InitTopKSmallAxisTileInfo(TopKSmallAxisRouteInfo& info,
                                      const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                      const gert::Shape& inputShape, int32_t axis, uint64_t originUbSize)
{
    info.dataType = computeInfo.dataType;
    info.dtypeSize = GetDataTypeSize(computeInfo.dataType);
    // UB内索引固定为uint32_t，与kernel侧IDX_T一致，保证段占用估算与实际UB分配吻合
    info.y2DtypeSize = static_cast<uint32_t>(sizeof(uint32_t));
    info.blockUbSize = static_cast<uint32_t>(computeInfo.ubBlockAlignSize);
    info.maxCoreNum = computeInfo.maxCoreNum;
    // 传入未扣SIMT预留的原始UB，sort路由函数内部自行扣除SIMT_UB
    info.ubSize = static_cast<uint32_t>(originUbSize);
    int64_t rank = static_cast<int64_t>(inputShape.GetDimNum());
    info.isNonLastAxis = (axis != rank - 1);
    info.outerSize = 1;
    info.innerSize = 1;
    for (int64_t i = 0; i < rank; ++i) {
        if (i < axis) {
            info.outerSize *= inputShape.GetDim(i);
        } else if (i > axis) {
            info.innerSize *= inputShape.GetDim(i);
        }
    }
    info.lastAxis = inputShape.GetDim(axis);
    info.unsortedDim = info.outerSize * info.innerSize;
}

/**
 * @brief 选择小轴排序路由，仅接管INSERTION/TWO_STAGE两种kind
 * @param info 排序Tiling信息
 * @param plan 待填充的小轴路由方案
 * @param isTwoStage 出参，是否为TWO_STAGE路由
 * @return true 表示命中可接管的排序路由；false 表示未命中，需回落原有模式
 */
static bool SelectTopKSmallAxisRoute(const TopKSmallAxisRouteInfo& info, SmallAxisRoutePlan& plan, bool& isTwoStage)
{
    bool selected = info.isNonLastAxis ? PickTopkNonLastSmallAxisRoute(info, plan) : PickTopkSmallAxisRoute(info, plan);
    if (!selected || (plan.kind != SmallAxisRouteKind::INSERTION && plan.kind != SmallAxisRouteKind::TWO_STAGE)) {
        return false;
    }
    isTwoStage = plan.kind == SmallAxisRouteKind::TWO_STAGE;
    return true;
}

/**
 * @brief 填充小轴排序路由的公共Tiling字段并判定bitonic终排
 * @param topkTilingData TopK Tiling数据结构
 * @param computeInfo TopK计算信息
 * @param info 排序Tiling信息
 * @param plan 已选定的小轴路由方案
 * @param isTwoStage 是否为TWO_STAGE路由
 * @param useBitonicFinalize 出参，是否追加bitonic确定性终排
 */
static void FillTopKSmallAxisCommonTiling(TopKV2TilingDataSimd& topkTilingData,
                                          const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                          const TopKSmallAxisRouteInfo& info, const SmallAxisRoutePlan& plan,
                                          bool isTwoStage, bool& useBitonicFinalize)
{
    // sort_policy=1(且sorted)时对已选出的k个候选追加bitonic确定性终排。
    // k>32时bitonic网络(32通道)放不下,不接管终排照常输出; 终排只重排值与索引,不改变UB布局。
    useBitonicFinalize = IsBitonicSmallTopkMode(computeInfo.kValue, topkTilingData.get_sortPolicy(),
                                                computeInfo.isSort);

    topkTilingData.set_modeType(isTwoStage ? topkV2DataInfo::SMALL_AXIS_TWO_STAGE_MODE :
                                             topkV2DataInfo::SMALL_AXIS_INSERTION_MODE);
    topkTilingData.set_isLargest(computeInfo.isLargest);
    topkTilingData.set_isSort(computeInfo.isSort);
    topkTilingData.set_isInInt32Range(computeInfo.isInInt32Range);
    topkTilingData.set_lastAxisNum(info.lastAxis);
    topkTilingData.set_numTileDataSize(static_cast<uint32_t>(info.lastAxis));
    topkTilingData.set_topKRealValue(computeInfo.kValue);
    topkTilingData.set_outputLastDimValue(computeInfo.kValue);
    topkTilingData.set_platformCoreNum(computeInfo.maxCoreNum);
    topkTilingData.set_keyParams0(plan.batchSize);
    topkTilingData.set_keyParams1(plan.batchNum);
    // INSERTION: keyParams2复用为非last的innerLoopNum；TWO_STAGE: keyParams2为rank-inverse标志（sort sch6同款）
    topkTilingData.set_keyParams2(!isTwoStage ? 0U : (plan.useRankInverse ? 1U : 0U));
    topkTilingData.set_keyParams4(0U);
    topkTilingData.set_tmpUbSize(isTwoStage ? plan.tmpUbSize : 0U);
    topkTilingData.set_unsortedDimParallel(plan.blockDim);
    topkTilingData.set_sortLoopTimes(1);
    topkTilingData.set_lastDimTileNum(1);
    topkTilingData.set_lastDimNeedCore(1);
}

/**
 * @brief 填充小轴排序路由的last/非last布局字段
 * @details 非last轴按模式8同款约定填充unsortedDimNum/oneCoreRowNum并计算innerLoopNum，
 *          再按路由kind将innerLoopNum写入keyParams4（TWO_STAGE）或keyParams2（INSERTION）。
 * @param topkTilingData TopK Tiling数据结构
 * @param info 排序Tiling信息
 * @param plan 已选定的小轴路由方案
 * @param isTwoStage 是否为TWO_STAGE路由
 * @return true 表示布局字段填充成功；false 表示innerChunk为0或innerLoop溢出，需回落原有模式
 */
static bool FillTopKSmallAxisAxisLayout(TopKV2TilingDataSimd& topkTilingData, const TopKSmallAxisRouteInfo& info,
                                        const SmallAxisRoutePlan& plan, bool isTwoStage)
{
    uint32_t innerLoopNum = 0U;
    if (info.isNonLastAxis) {
        // 模式8同款约定：unsortedDimNum=innerSize，oneCoreRowNum=outerSize
        uint32_t innerChunk = static_cast<uint32_t>(std::min<int64_t>(plan.batchSize, info.innerSize));
        if (innerChunk == 0U) {
            return false;
        }
        uint64_t innerLoop = Ops::Base::CeilDiv(static_cast<uint64_t>(info.innerSize),
                                                static_cast<uint64_t>(innerChunk));
        if (innerLoop == 0U || innerLoop > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        innerLoopNum = static_cast<uint32_t>(innerLoop);
        topkTilingData.set_keyParams3(1U);
        topkTilingData.set_unsortedDimNum(static_cast<uint64_t>(info.innerSize));
        topkTilingData.set_oneCoreRowNum(static_cast<uint64_t>(info.outerSize));
    } else {
        topkTilingData.set_keyParams3(0U);
        topkTilingData.set_unsortedDimNum(static_cast<uint64_t>(info.unsortedDim));
        topkTilingData.set_oneCoreRowNum(1U);
    }
    if (isTwoStage) {
        // TWO_STAGE的非last innerLoopNum放在keyParams4（keyParams2已被rank-inverse占用）
        topkTilingData.set_keyParams4(innerLoopNum);
    } else {
        topkTilingData.set_keyParams2(innerLoopNum);
    }
    return true;
}

/**
 * @brief 设置小轴排序路由的Context参数并保存TilingData
 * @details 依次设置TilingKey/BlockDim/LocalMemorySize/ScheduleMode与workspace，
 *          保存TilingData并打印已选路由的关键参数日志。
 * @param context Tiling上下文
 * @param topkTilingData TopK Tiling数据结构
 * @param computeInfo TopK计算信息
 * @param info 排序Tiling信息
 * @param plan 已选定的小轴路由方案
 * @param dataTypeKey 数据类型对应的Tiling Key
 * @param axis TopK操作的目标轴索引
 * @param isTwoStage 是否为TWO_STAGE路由
 * @param useBitonicFinalize 是否追加bitonic确定性终排
 * @return true 表示已完成Context设置与TilingData保存
 */
static bool FinalizeTopKSmallAxisContext(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                         const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                         const TopKSmallAxisRouteInfo& info, const SmallAxisRoutePlan& plan,
                                         uint32_t dataTypeKey, int32_t axis, bool isTwoStage, bool useBitonicFinalize)
{
    context->SetTilingKey(dataTypeKey);
    context->SetBlockDim(plan.blockDim);
    context->SetLocalMemorySize(computeInfo.ubSizePlatForm);
    context->SetScheduleMode(1);
    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, userWorkSpaceSize);
    userWorkSpaceSize[0] = 0;
    topkTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(topkTilingData.GetDataSize());
    OP_LOGI(context->GetNodeName(),
            "TopKV2 small-axis %s selected axis=%d axisLen=%ld k=%ld outer=%ld inner=%ld batchSize=%u "
            "batchNum=%u blockDim=%u useRankInverse=%d tmpUbSize=%u bitonicFinalize=%d",
            isTwoStage ? "two-stage" : "insertion", axis, info.lastAxis, computeInfo.kValue, info.outerSize,
            info.innerSize, plan.batchSize, plan.batchNum, plan.blockDim, static_cast<int>(plan.useRankInverse),
            plan.tmpUbSize, static_cast<int>(useBitonicFinalize));
    return true;
}

static bool IsTopKDirectFloatType(ge::DataType dataType)
{
    return dataType == ge::DT_FLOAT || dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16;
}

static bool IsTopKScalarSelectType(ge::DataType dataType)
{
    const bool isByteInteger = dataType == ge::DT_UINT8 || dataType == ge::DT_INT8;
    if (isByteInteger) {
        return true;
    }
    const bool isHalfwordInteger = dataType == ge::DT_UINT16 || dataType == ge::DT_INT16;
    if (isHalfwordInteger) {
        return true;
    }
    const bool isNarrowFloat = dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16;
    return isNarrowFloat;
}

static bool IsTopKDirectWideIntegerType(ge::DataType dataType)
{
    return dataType == ge::DT_INT64 || dataType == ge::DT_UINT64;
}

static bool IsTopKDirectExactBf16Axis(const TopKSmallAxisRouteInfo& info,
                                      const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo, int64_t sortPolicy)
{
    constexpr int64_t minAxisExclusive = 64, maxAxis = 128;
    return computeInfo.dataType == ge::DT_BF16 && info.innerSize == 1 && info.lastAxis > minAxisExclusive &&
           info.lastAxis <= maxAxis && sortPolicy == topkV2DataInfo::BITONIC_SMALL_TOPK_POLICY && computeInfo.isSort;
}

static bool IsTopKDirectExactF32SmallRankAxis(const TopKSmallAxisRouteInfo& info,
                                              const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                              int64_t sortPolicy)
{
    return computeInfo.dataType == ge::DT_FLOAT && info.innerSize == 1 && info.lastAxis > TOPK_DIRECT_WARP_AXIS &&
           info.lastAxis <= TOPK_DIRECT_FLOAT_CONTIGUOUS_MAX_AXIS &&
           computeInfo.kValue >= topkV2DataInfo::BITONIC_SMALL_TOPK_MIN_K &&
           computeInfo.kValue <= ::topkV2::TOPK_DIRECT_SMALL_RANK_MAX_K &&
           sortPolicy == topkV2DataInfo::BITONIC_SMALL_TOPK_POLICY && computeInfo.isSort;
}

static bool IsTopKDirectMediumFloatAxis(const TopKSmallAxisRouteInfo& info,
                                        const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                        bool exactBf16Axis)
{
    constexpr int64_t selectionRatioDenominator = 2;
    const bool supportedLength = exactBf16Axis ||
                                 (info.lastAxis <= TOPK_DIRECT_FLOAT_STRIDED_MAX_AXIS &&
                                  (info.innerSize > 1 || info.lastAxis <= TOPK_DIRECT_FLOAT_CONTIGUOUS_MAX_AXIS)) ||
                                 (computeInfo.dataType == ge::DT_BF16 && info.innerSize == 1 &&
                                  info.lastAxis > TOPK_DIRECT_FLOAT_STRIDED_MAX_AXIS &&
                                  info.lastAxis <= TOPK_DIRECT_BF16_MAX_AXIS);
    if (!supportedLength || (computeInfo.kValue <= TOPK_TINY_K_MAX && !exactBf16Axis)) {
        return false;
    }
    if (info.innerSize == 1 && info.lastAxis <= TOPK_DIRECT_WARP_AXIS &&
        info.unsortedDim >= TOPK_DIRECT_SMALL_AXIS_SORT_MIN_ROWS) {
        return false;
    }
    return computeInfo.dataType != ge::DT_FLOAT || info.innerSize > 1 ||
           computeInfo.kValue * selectionRatioDenominator >= info.lastAxis;
}

static bool IsTopKDirectMediumIntegerAxis(const TopKSmallAxisRouteInfo& info, ge::DataType dataType)
{
    return IsTopKDirectWideIntegerType(dataType) ||
           (info.lastAxis <= TOPK_DIRECT_INTEGER_MAX_AXIS && info.innerSize == 1) ||
           (info.lastAxis <= TOPK_DIRECT_B16_MAX_AXIS && info.innerSize == 1 &&
            (dataType == ge::DT_INT16 || dataType == ge::DT_UINT16)) ||
           (dataType == ge::DT_UINT32 && info.innerSize == 1);
}

static bool IsTopKDirectAxisSupported(const TopKSmallAxisRouteInfo& info,
                                      const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo, bool exactBf16Axis)
{
    if (info.lastAxis <= TOPK_DIRECT_SCALAR_MAX_AXIS) {
        return true;
    }
    if (info.lastAxis <= TOPK_DIRECT_KEY_SORT_MAX_AXIS) {
        return IsTopKDirectFloatType(computeInfo.dataType) || IsTopKDirectWideIntegerType(computeInfo.dataType) ||
               computeInfo.kValue == info.lastAxis;
    }
    return IsTopKDirectFloatType(computeInfo.dataType) ? IsTopKDirectMediumFloatAxis(info, computeInfo, exactBf16Axis) :
                                                         IsTopKDirectMediumIntegerAxis(info, computeInfo.dataType);
}

static bool HasTopKDirectRows(const TopKSmallAxisRouteInfo& info, bool floatingPoint, bool exactBf16Axis)
{
    if (exactBf16Axis || (floatingPoint && info.lastAxis >= TOPK_DIRECT_KEY_SORT_MIN_AXIS &&
                          info.lastAxis <= TOPK_DIRECT_SCALAR_MAX_AXIS)) {
        return info.unsortedDim >= 1;
    }
    const int64_t minimumRows = info.lastAxis == TOPK_DIRECT_PAIR_AXIS ||
                                        info.lastAxis > TOPK_DIRECT_KEY_SORT_MAX_AXIS ?
                                    TOPK_DIRECT_MIN_BATCH_ROWS :
                                    TOPK_DIRECT_MIN_SMALL_AXIS_ROWS;
    return info.unsortedDim >= minimumRows;
}

static bool CanUseTopKDirectRoute(const TopKSmallAxisRouteInfo& info,
                                  const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo, int64_t sortPolicy,
                                  bool floatingPoint)
{
    const bool exactBf16Axis = IsTopKDirectExactBf16Axis(info, computeInfo, sortPolicy);
    const bool exactF32SmallRankAxis = IsTopKDirectExactF32SmallRankAxis(info, computeInfo, sortPolicy);
    if (computeInfo.kValue > topkV2DataInfo::BITONIC_SMALL_TOPK_MAX_K) {
        return false;
    }
    const bool supportedAxis = IsTopKDirectAxisSupported(info, computeInfo, exactBf16Axis) || exactF32SmallRankAxis;
    if (!supportedAxis) {
        return false;
    }
    const bool enoughRows = HasTopKDirectRows(info, floatingPoint, exactBf16Axis);
    return enoughRows;
}

static uint32_t GetTopKDirectCoreCount(const TopKSmallAxisRouteInfo& info, bool floatingPoint, bool scalarSelect)
{
    const int64_t rowsPerCore = scalarSelect || floatingPoint || info.lastAxis > TOPK_DIRECT_SCALAR_MAX_AXIS ?
                                    TOPK_DIRECT_FINE_ROWS_PER_CORE :
                                    TOPK_DIRECT_COARSE_ROWS_PER_CORE;
    return static_cast<uint32_t>(std::min<int64_t>(info.maxCoreNum, Ops::Base::CeilDiv(info.unsortedDim, rowsPerCore)));
}

static bool FillTopKDirectTiling(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                 const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                 const TopKSmallAxisRouteInfo& info, uint32_t dataTypeKey, bool floatingPoint,
                                 bool scalarSelect = false)
{
    uint32_t cores = GetTopKDirectCoreCount(info, floatingPoint, scalarSelect);
    topkTilingData.set_modeType(topkV2DataInfo::SMALL_AXIS_DIRECT_MODE);
    topkTilingData.set_lastAxisNum(info.lastAxis);
    topkTilingData.set_unsortedDimNum(info.unsortedDim);
    topkTilingData.set_oneCoreRowNum(info.innerSize);
    topkTilingData.set_topKRealValue(computeInfo.kValue);
    topkTilingData.set_isLargest(computeInfo.isLargest);
    topkTilingData.set_isSort(computeInfo.isSort);
    topkTilingData.set_platformCoreNum(computeInfo.maxCoreNum);
    context->SetTilingKey(dataTypeKey);
    context->SetBlockDim(cores);
    context->SetLocalMemorySize(scalarSelect ? 0 : computeInfo.ubSizePlatForm);
    context->SetScheduleMode(TOPK_DIRECT_SCHEDULE_MODE);
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return false;
    }
    workspace[0] = 0;
    topkTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(topkTilingData.GetDataSize());
    return true;
}

static bool ShouldPreferTopKInputSelect(const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                        const TopKSmallAxisRouteInfo& info, const gert::Shape& inputShape, int32_t axis,
                                        int64_t sortPolicy)
{
    if (axis != static_cast<int32_t>(inputShape.GetDimNum()) - 1 || info.innerSize != 1) {
        return false;
    }

    if (CanUseTopKMediumIntegerInputSelect(computeInfo.dataType, computeInfo.indicesDType, info.lastAxis,
                                           info.unsortedDim, computeInfo.kValue, sortPolicy, computeInfo.isSort,
                                           computeInfo.isLargest)) {
        return true;
    }

    if (CanUseTopKBf16MediumInputSelect(computeInfo.dataType, computeInfo.indicesDType, info.lastAxis, info.unsortedDim,
                                        computeInfo.kValue, sortPolicy, computeInfo.isSort, computeInfo.isLargest)) {
        return true;
    }

    const bool isB16Integer = computeInfo.dataType == ge::DT_INT16 || computeInfo.dataType == ge::DT_UINT16;
    if (!isB16Integer) {
        return false;
    }
    if (info.lastAxis < ::topkV2::INPUT_SELECT_B16_SINGLE_MIN_AXIS ||
        info.lastAxis > TOPK_INPUT_SELECT_MEDIUM_MAX_AXIS) {
        return false;
    }
    if (info.unsortedDim < TOPK_INPUT_SELECT_MIN_BATCH_ROWS) {
        return false;
    }
    const bool bitonicSmallTopk = IsBitonicSmallTopkMode(computeInfo.kValue, sortPolicy, computeInfo.isSort);
    return bitonicSmallTopk;
}

/**
 * @brief 小轴Direct及排序路由（复用sort的SmallAxisInsertionBase/SmallAxisTwoStageBase实现）
 * @return true 表示已接管并完成Tiling填充；false 表示未命中，需回落原有模式
 */
static bool TryTopKSmallAxisSort(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                 const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                 const gert::Shape& inputShape, int32_t axis, uint32_t dataTypeKey,
                                 uint64_t originUbSize)
{
    // Direct/scalar-select/insertion/two-stage 路由均依赖 SIMT kernel；
    // SIMT 不可用时关闭整个小轴快速路径。
    if (!Ops::Math::OpTiling::IsSimtSupported(context)) {
        OP_LOGD(context, "SIMT is not supported, skip small-axis sort route.");
        return false;
    }
    if (computeInfo.lastAxisNum <= 1 || computeInfo.kValue <= 0 || computeInfo.kValue > computeInfo.lastAxisNum ||
        computeInfo.lastAxisNum > TOPK_DIRECT_MAX_AXIS) {
        return false;
    }

    TopKSmallAxisRouteInfo info;
    InitTopKSmallAxisTileInfo(info, computeInfo, inputShape, axis, originUbSize);

    const bool floatingPoint = IsTopKDirectFloatType(computeInfo.dataType);
    const bool narrowType = IsTopKScalarSelectType(computeInfo.dataType);
    if (::topkV2::CanUseTopKScalarSelect(narrowType, info.unsortedDim, info.lastAxis, computeInfo.kValue,
                                         computeInfo.isSort, topkTilingData.get_sortPolicy(),
                                         !info.isNonLastAxis && info.innerSize == 1, computeInfo.maxCoreNum)) {
        const uint32_t scalarKey = TOPK_GM_SCALAR_KEY_BASE +
                                   (static_cast<uint32_t>(info.lastAxis) - ::topkV2::TOPK_SCALAR_MIN_N) /
                                       ::topkV2::TOPK_GM_SCALAR_N_PER_KEY;
        return FillTopKDirectTiling(context, topkTilingData, computeInfo, info, scalarKey, floatingPoint, true);
    }

    if (ShouldPreferTopKInputSelect(computeInfo, info, inputShape, axis, topkTilingData.get_sortPolicy())) {
        return false;
    }

    if (CanUseTopKDirectRoute(info, computeInfo, topkTilingData.get_sortPolicy(), floatingPoint)) {
        return FillTopKDirectTiling(context, topkTilingData, computeInfo, info, dataTypeKey, floatingPoint);
    }

    if (floatingPoint && info.innerSize > 1 && info.lastAxis > TOPK_DIRECT_FLOAT_STRIDED_MAX_AXIS &&
        computeInfo.kValue <= TOPK_TINY_K_MAX) {
        return false;
    }

    if (computeInfo.lastAxisNum > static_cast<int64_t>(SMALL_AXIS_THRESHOLD)) {
        return false;
    }

    SmallAxisRoutePlan plan;
    bool isTwoStage = false;
    if (!SelectTopKSmallAxisRoute(info, plan, isTwoStage)) {
        return false;
    }

    bool useBitonicFinalize = false;
    FillTopKSmallAxisCommonTiling(topkTilingData, computeInfo, info, plan, isTwoStage, useBitonicFinalize);

    if (!FillTopKSmallAxisAxisLayout(topkTilingData, info, plan, isTwoStage)) {
        return false;
    }

    // keyParams5: bitonic终排标志（policy=1且sorted且k∈[2,32]时置1，kernel侧store前终排）
    topkTilingData.set_keyParams5(useBitonicFinalize ? 1U : 0U);

    return FinalizeTopKSmallAxisContext(context, topkTilingData, computeInfo, info, plan, dataTypeKey, axis, isTwoStage,
                                        useBitonicFinalize);
}

/**
 * @brief 非尾轴小轴TopK模式的Tiling主函数
 * @details 该函数通过调用多个辅助函数，完成非尾轴小轴TopK场景的Tiling参数计算。
 * @param context Tiling上下文
 * @param topkTilingData TopK Tiling数据结构
 * @param computeInfo TopK计算信息
 * @param inputShape 输入张量的形状
 * @param axis TopK操作的目标轴索引
 * @param dataTypeKey 数据类型对应的Tiling Key
 * @param originUbSize 原始UB大小
 * @return ge::GRAPH_SUCCESS 成功完成Tiling，ge::GRAPH_FAILED 处理失败
 */
ge::graphStatus TileModeNonLastSmallAxisTopK(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                             topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                             const gert::Shape& inputShape, int32_t axis, uint32_t dataTypeKey,
                                             uint64_t originUbSize)
{
    TopkNonLastSmallAxisTileInfo info;
    if (!InitTopkNonLastSmallAxisInfo(context, inputShape, axis, computeInfo, info)) {
        return ge::GRAPH_FAILED;
    }

    topkTilingData.set_modeType(topkV2DataInfo::NON_LAST_SMALL_AXIS_MODE);
    bool useMergeSort = UseTopkNonLastMergeSort(computeInfo.dataType, static_cast<uint32_t>(info.lastAxis));
    uint32_t sortCount = Ops::Base::CeilAlign(static_cast<uint32_t>(info.lastAxis),
                                              topkV2DataInfo::MERGE_INTRA_CORE_SORT_ALIGN);

    if (SetupTopkNonLastSmallAxisTmpUb(context, topkTilingData, computeInfo, info, useMergeSort, sortCount) !=
        ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    TopkNonLastSmallAxisCandidate best;
    if (SearchBestTopkNonLastSmallAxisPlan(context, info, computeInfo, useMergeSort, best) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    return FillTopkNonLastSmallAxisTilingData(context, topkTilingData, computeInfo, info, best, dataTypeKey, axis,
                                              useMergeSort, sortCount, originUbSize);
}

static ge::graphStatus TileTopKNonLastAxis(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                           topkV2DataInfo::TopkComputeNowTileSizeInfo& computeNowTileSizeInfo,
                                           const gert::Shape& inputShape, const gert::Shape& outShape, int32_t dimValue,
                                           uint32_t dataTypeKey, uint64_t originUbSizePlatForm)
{
    const int64_t int32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    computeNowTileSizeInfo.lastAxisNum = inputShape.GetDim(dimValue);
    computeNowTileSizeInfo.kValue = outShape.GetDim(dimValue);
    computeNowTileSizeInfo.isInInt32Range = computeNowTileSizeInfo.lastAxisNum <= int32Max;
    if (TryTopKSmallAxisSort(context, topkTilingData, computeNowTileSizeInfo, inputShape, dimValue, dataTypeKey,
                             originUbSizePlatForm)) {
        return ge::GRAPH_SUCCESS;
    }
    if (IsBitonicSmallTopkMode(computeNowTileSizeInfo.kValue, topkTilingData.get_sortPolicy(),
                               computeNowTileSizeInfo.isSort)) {
        dataTypeKey += topkV2DataInfo::BITONIC_SORT_TILING_OFFSET;
    }
    return TileModeNonLastSmallAxisTopK(context, topkTilingData, computeNowTileSizeInfo, inputShape, dimValue,
                                        dataTypeKey, originUbSizePlatForm);
}

static ge::graphStatus ReadTopKSortPolicy(gert::TilingContext* context, const int* sortPolicy,
                                          TopKV2TilingDataSimd& topkTilingData)
{
    int sortPolicyValue = 0;
    if (sortPolicy != nullptr) {
        OP_LOGD(context->GetNodeName(), "topk sortPolicy=%d.", *sortPolicy);
        OP_CHECK_IF(*sortPolicy != 0 && *sortPolicy != 1,
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "sort_policy",
                                              std::to_string(*sortPolicy).c_str(), "range [0, 1]"),
                    return ge::GRAPH_FAILED);
        sortPolicyValue = *sortPolicy;
    }
    // 非 SIMT 架构的 32B VL 无法容纳 32 通道 bitonic 网络（sort_policy=1）；
    // 强制使用稳定的默认策略 0。
    if (!Ops::Math::OpTiling::IsSimtSupported(context) && sortPolicyValue != 0) {
        OP_LOGW(context->GetNodeName(), "sort_policy=%d is not supported on Ascend5162A, downgrade to 0.",
                sortPolicyValue);
        sortPolicyValue = 0;
    }
    // 设置排序策略
    topkTilingData.set_sortPolicy(sortPolicyValue);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadTopKShapeInfo(gert::TilingContext* context, const gert::Shape& inputShape,
                                         const gert::Shape& outShape, int32_t& dimValue,
                                         topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo)
{
    // 获取输入张量的维度数量
    size_t inputDimNum = inputShape.GetDimNum();

    // 验证 dim 参数的有效性（必须在 [-inputDimNum, inputDimNum-1] 范围内）
    int32_t dimMin = -static_cast<int32_t>(inputDimNum);
    int32_t dimMax = static_cast<int32_t>(inputDimNum) - 1;
    OP_CHECK_IF(dimValue < dimMin || dimValue > dimMax,
                OP_LOGE_FOR_INVALID_VALUE(
                    context->GetNodeName(), "dim", std::to_string(dimValue).c_str(),
                    (std::string("range [") + std::to_string(dimMin) + ", " + std::to_string(dimMax) + "]").c_str()),
                return ge::GRAPH_FAILED);
    if (dimValue < 0) {
        dimValue += static_cast<int32_t>(inputDimNum);
    }

    int64_t lastAxisNum = inputShape.GetDim(inputDimNum - 1);
    OP_CHECK_IF(
        lastAxisNum <= 0,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(inputShape).c_str(),
                                              "The last axis of x must be greater than 0."),
        return ge::GRAPH_FAILED);

    uint64_t unsortedDimNum = 1;
    for (uint32_t i = 0; i < (inputDimNum - 1); i++) {
        unsortedDimNum *= inputShape.GetDim(i);
    }
    size_t outputDimNum = outShape.GetDimNum();
    int64_t outLastAxisNum = outShape.GetDim(outputDimNum - 1);
    int64_t int32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    computeInfo.isInInt32Range = lastAxisNum <= int32Max;
    computeInfo.lastAxisNum = lastAxisNum;
    computeInfo.kValue = outLastAxisNum;
    computeInfo.unsortedDimNum = unsortedDimNum;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadTopKPlatformInfo(gert::TilingContext* context,
                                            topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                            uint64_t& originUbSizePlatForm)
{
    uint64_t ubSizePlatForm = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);

    uint64_t ubBlock = static_cast<uint64_t>(Ops::Base::GetUbBlockSize(context));
    originUbSizePlatForm = ubSizePlatForm;
    OP_LOGI("[TopKV2Tiling]", "ubBlock size = : %lu, originUbSizePlatForm=%lu", ubBlock, originUbSizePlatForm);

    // 预留空间给SIMT（仅支持SIMT的SoC需要扣除）
    const uint64_t reserved = Ops::Math::OpTiling::IsSimtSupported(context) ? topkV2DataInfo::CONST_SIMT_SPACE : 0;
    OP_CHECK_IF(
        ubSizePlatForm <= reserved,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "UB size", std::to_string(ubSizePlatForm).c_str(),
                                              "UB must exceed the reserved SIMT space."),
        return ge::GRAPH_FAILED);
    computeInfo.ubSizePlatForm = ubSizePlatForm - reserved;
    computeInfo.ubBlockAlignSize = ubBlock;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ReadTopKAttributes(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                          const gert::Shape& inputShape, const gert::Shape& outShape,
                                          int32_t maxCoreNum, topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                          int32_t& dimValue, uint64_t& originUbSizePlatForm)
{
    const auto dataType = context->GetInputDesc(0)->GetDataType();
    const auto indicesDType = context->GetOutputDesc(1)->GetDataType();

    auto const attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* isSorted = attrs->GetAttrPointer<bool>(topkV2DataInfo::SORTED_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, isSorted);
    OP_LOGD(context->GetNodeName(), "isSorted=%d", *isSorted);
    const int* dimValuePtr = attrs->GetAttrPointer<int>(topkV2DataInfo::DIM_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimValuePtr);
    OP_LOGD(context->GetNodeName(), "dimValuePtr=%d", *dimValuePtr);
    const bool* isLargest = attrs->GetAttrPointer<bool>(topkV2DataInfo::LARGEST_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, isLargest);
    OP_LOGD(context->GetNodeName(), "isLargest=%d", *isLargest);

    const int* indicesDTypeValuePtr = attrs->GetAttrPointer<int>(topkV2DataInfo::INDICES_DTYPE_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDTypeValuePtr);
    OP_LOGD(context->GetNodeName(), "indicesDTypeValuePtr=%d, outPutIndexType=%ld.", *indicesDTypeValuePtr,
            static_cast<int64_t>(indicesDType));

    const int* sortPolicy = attrs->GetAttrPointer<int>(topkV2DataInfo::SORT_POLICY_ATTR_INDEX);
    if (ReadTopKSortPolicy(context, sortPolicy, topkTilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    dimValue = *dimValuePtr;
    if (ReadTopKShapeInfo(context, inputShape, outShape, dimValue, computeInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (ReadTopKPlatformInfo(context, computeInfo, originUbSizePlatForm) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    computeInfo.isLargest = *isLargest;
    computeInfo.isSort = *isSorted;
    computeInfo.maxCoreNum = maxCoreNum;
    computeInfo.dataType = dataType;
    computeInfo.indicesDType = indicesDType;
    return ge::GRAPH_SUCCESS;
}

static size_t GetTopKWorkspaceSize(const topkV2DataInfo::TopkTileInfo& topkTileInfo, uint32_t modeType,
                                   uint32_t isInInt32Range, int64_t outLastAxisNum, ge::DataType dataType,
                                   bool useSmallSizeMergeSort)
{
    size_t usrSize = 0;

    uint64_t alginFactor = topkV2DataInfo::AGLIN_FACTOR;
    int64_t lastDimTileNum = topkTileInfo.lastDimTileNum;
    uint32_t unsortedDimParallel = topkTileInfo.unsortedDimParallel;

    // 提取公共变量：索引类型大小（根据数据范围选择 int32 或 int64）
    size_t indexTypeSize = isInInt32Range ? sizeof(int32_t) : sizeof(int64_t);

    // 小规模归并和单块模板仅使用 UB，GM workspace 保持为 0。
    if (modeType == topkV2DataInfo::SINGLE_CORE_MODE) {
        usrSize = lastDimTileNum * topkV2DataInfo::BIN_NUM * unsortedDimParallel * indexTypeSize;
    } else if (modeType == topkV2DataInfo::MULT_CORE_OPTIM_MODE && isInInt32Range) {
        uint32_t xDtypeSize = GetDataTypeSize(dataType);
        uint32_t xDtypeSizeFactor = lastDimTileNum * unsortedDimParallel;
        // 计算临时排序结果空间（对齐）
        size_t tempSortResultNeedSize = Ops::Base::CeilAlign(
            static_cast<uint64_t>(xDtypeSize * xDtypeSizeFactor * outLastAxisNum), alginFactor);
        // 计算临时排序索引空间（对齐）
        size_t tempSortIndexNeedSize = Ops::Base::CeilAlign(
            static_cast<uint64_t>(sizeof(int32_t) * xDtypeSizeFactor * outLastAxisNum), alginFactor);
        usrSize = tempSortResultNeedSize + tempSortIndexNeedSize;
    } else if (!useSmallSizeMergeSort && modeType != topkV2DataInfo::SINGLE_BLOCK_MODE) {
        size_t dataSetCumSumHistNeedSize = topkV2DataInfo::BIN_NUM * indexTypeSize * unsortedDimParallel;
        size_t dataSetTileTopkNeedSize = Ops::Base::CeilAlign(
            static_cast<uint64_t>(lastDimTileNum * indexTypeSize * unsortedDimParallel), alginFactor);
        usrSize = dataSetCumSumHistNeedSize + dataSetTileTopkNeedSize * topkV2DataInfo::CONST_TWO;
    }

    return usrSize;
}

static int32_t GetTopKIndependentRowCoreCount(const topkV2DataInfo::TopkComputeNowTileSizeInfo& computeInfo,
                                              ge::DataType dataType, uint64_t unsortedDimNum, int32_t maxCoreNum,
                                              bool isLastAxis)
{
    constexpr uint32_t independentRowCoreDivisor = 4;
    constexpr int64_t minIndependentAxis = 32768, maxIndependentAxis = 262144;
    if (!isLastAxis) {
        return maxCoreNum;
    }
    const bool byteInteger = dataType == ge::DT_INT8 || dataType == ge::DT_UINT8;
    if (!byteInteger) {
        return maxCoreNum;
    }
    if (unsortedDimNum < static_cast<uint64_t>(maxCoreNum / independentRowCoreDivisor) ||
        unsortedDimNum >= static_cast<uint64_t>(maxCoreNum)) {
        return maxCoreNum;
    }
    if (computeInfo.lastAxisNum < minIndependentAxis || computeInfo.lastAxisNum > maxIndependentAxis) {
        return maxCoreNum;
    }
    if (computeInfo.kValue > topkV2DataInfo::BITONIC_SMALL_TOPK_MAX_K) {
        return maxCoreNum;
    }
    return static_cast<uint32_t>(unsortedDimNum);
}

static ge::graphStatus TileAscend5162TailAxis(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                              topkV2DataInfo::TopkTileInfo& topkTileInfo,
                                              topkV2DataInfo::TopkComputeNowTileSizeInfo& computeNowTileSizeInfo,
                                              const gert::Shape& inputShape, uint32_t& dataTypeKey,
                                              uint32_t nowTileSize, bool useSmallSizeMergeSort)
{
    // Ascend5162A 无 SIMT：mode 0 改用高级 RADIX_SORT；
    // mode 1/2/5 依赖自研 256B radix kernel，mode 6/7 使用旧版 Sort，
    // 均不可用，因此这里只路由 mode 0/3/4。
    if (useSmallSizeMergeSort &&
        TileModeSmallSizeOptim(context, topkTilingData, topkTileInfo, computeNowTileSizeInfo)) {
        dataTypeKey += topkV2DataInfo::MERGE_SORT_TILING_OFFSET;
        return ge::GRAPH_SUCCESS;
    }
    if (IsSingleBlockMode(context, topkTilingData, nowTileSize, computeNowTileSizeInfo)) {
        TileModeSmallSize(context, topkTilingData, topkTileInfo, computeNowTileSizeInfo, nowTileSize);
        return ge::GRAPH_SUCCESS;
    }
    if (IsMultiCoreOptimMode(context, nowTileSize, topkTilingData, computeNowTileSizeInfo)) {
        TileMultiCoreOptimSize(topkTilingData, topkTileInfo, computeNowTileSizeInfo, nowTileSize);
        return ge::GRAPH_SUCCESS;
    }
    std::string reason = "Ascend5162A does not support this tail-axis shape (lastAxis=" +
                         std::to_string(computeNowTileSizeInfo.lastAxisNum) +
                         ", k=" + std::to_string(computeNowTileSizeInfo.kValue) +
                         ", dtype=" + Ops::Base::ToString(computeNowTileSizeInfo.dataType) +
                         "). Supported routes are small merge sort, single-block (axis fits in UB), or "
                         "multi-core-optim tile condition.";
    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x", Ops::Base::ToString(inputShape).c_str(),
                                          reason.c_str());
    return ge::GRAPH_FAILED;
}

ge::graphStatus TopKV2Tiling(gert::TilingContext* context, int32_t maxCoreNum)
{
    OP_LOGI("TopKV2TilingForAscendC", "TopKV2Tiling start");
    TopKV2TilingDataSimd topkTilingData;
    OP_CHECK_IF(IsValidParam(context) == ge::GRAPH_FAILED,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TopKV2", "IsValidParam", "GRAPH_FAILED",
                                                      "The value of IsValidParam must be GRAPH_SUCCESS."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(maxCoreNum == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TopKV2", "maxCoreNum", std::to_string(maxCoreNum).c_str(),
                                                      "The value of maxCoreNum must be greater than 0."),
                return ge::GRAPH_FAILED);

    const gert::Shape inputShape = context->GetInputShape(0)->GetStorageShape();
    auto dataType = context->GetInputDesc(0)->GetDataType();
    const gert::Shape outShape = context->GetOutputShape(0)->GetStorageShape();
    auto dataTypeKey = topkV2DataInfo::tilingDataTypeKeyMap.find(dataType)->second;
    auto indicesDType = context->GetOutputDesc(1)->GetDataType();
    std::string opType(context->GetNodeType());
    platform_ascendc::PlatformAscendC ascendcPlatform(context->GetPlatformInfo());
    const bool isAscend5162 = ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_5162;
    const bool isMc62 = ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_5102;

    // 初始化属性、形状和平台信息，供后续模板选择使用。
    topkV2DataInfo::TopkComputeNowTileSizeInfo computeNowTileSizeInfo;
    int32_t dimValue = 0;
    uint64_t originUbSizePlatForm = 0;
    if (ReadTopKAttributes(context, topkTilingData, inputShape, outShape, maxCoreNum, computeNowTileSizeInfo, dimValue,
                           originUbSizePlatForm) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    size_t inputDimNum = inputShape.GetDimNum();
    int64_t lastAxisNum = computeNowTileSizeInfo.lastAxisNum;
    int64_t outLastAxisNum = computeNowTileSizeInfo.kValue;
    uint64_t unsortedDimNum = computeNowTileSizeInfo.unsortedDimNum;
    uint64_t ubSizePlatForm = computeNowTileSizeInfo.ubSizePlatForm;
    int64_t int32Max = static_cast<int64_t>(std::numeric_limits<int32_t>::max());
    uint32_t isInInt32Range = static_cast<uint32_t>(computeNowTileSizeInfo.isInInt32Range);

    maxCoreNum = GetTopKIndependentRowCoreCount(computeNowTileSizeInfo, dataType, unsortedDimNum, maxCoreNum,
                                                dimValue == static_cast<int32_t>(inputDimNum) - 1);
    computeNowTileSizeInfo.maxCoreNum = maxCoreNum;
    OP_LOGI("[TopKV2Tiling]",
            "computeNowTileSizeInfo isLargest: %u, isSort: %u, isInInt32Range: %u, lastAxisNum: %ld, kValue: %ld, "
            "maxCoreNum: %u, ubSizePlatForm: %lu",
            computeNowTileSizeInfo.isLargest, computeNowTileSizeInfo.isSort, computeNowTileSizeInfo.isInInt32Range,
            computeNowTileSizeInfo.lastAxisNum, computeNowTileSizeInfo.kValue, computeNowTileSizeInfo.maxCoreNum,
            computeNowTileSizeInfo.ubSizePlatForm);

    topkV2DataInfo::TopkTileInfo topkTileInfo;
    uint32_t nowTileSize = topkV2DataInfo::TMP_DATA_NUM;

    // 处理非尾轴的topk场景
    if (IsNonLastDimTopKMode(dimValue, inputDimNum)) {
        if (isAscend5162) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "dim", std::to_string(dimValue).c_str(),
                                                  "Ascend5162A only supports the last axis.");
            return ge::GRAPH_FAILED;
        }
        return TileTopKNonLastAxis(context, topkTilingData, computeNowTileSizeInfo, inputShape, outShape, dimValue,
                                   dataTypeKey, originUbSizePlatForm);
    }

    // 尾轴 TopK 优先评估 DeepSelect，按每行所需核数选择单核或多核方案。
    // 若筛选后仍需跨核排序，满足条件时改用 FP32 直接归并，避免额外的筛选开销。
    // 未命中（NONE）时继续按原有逻辑选择模板。
    // Ascend5162 继续使用旧尾轴实现。DeepSelect 依赖 arch35 kernel 布局，不能在该平台选择。
    const auto route = (isAscend5162 || isMc62) ? DeepSelectRoute{} :
                                                  SelectDeepSelectExecutionPlan(computeNowTileSizeInfo);
    switch (route.kind) {
        case DeepSelectKind::SINGLE_CORE_PER_ROW:
            return TileModeDeepSelectSingleCore(context, topkTilingData, computeNowTileSizeInfo, route.rowPlan);
        case DeepSelectKind::MULTI_CORE_PER_ROW:
            return TileModeDeepSelectMultiCore(context, topkTilingData, computeNowTileSizeInfo, route);
        case DeepSelectKind::FP32_MERGE_SORT:
            return TileModeFp32MoreCoreSort(context, topkTilingData, computeNowTileSizeInfo, route.lanes);
        case DeepSelectKind::NONE:
            break;
        default:
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "DeepSelectKind",
                                                  std::to_string(static_cast<uint32_t>(route.kind)).c_str(),
                                                  "Unknown DeepSelect route.");
            return ge::GRAPH_FAILED;
    }

    // 处理尾轴的场景：先尝试小轴排序快路径（复用sort实现），未命中回落现有链路
    if (TryTopKSmallAxisSort(context, topkTilingData, computeNowTileSizeInfo, inputShape,
                             static_cast<int32_t>(inputDimNum) - 1, dataTypeKey, originUbSizePlatForm)) {
        return ge::GRAPH_SUCCESS;
    }

    // 尾轴场景：kValue 已正确设置为 outLastAxisNum
    if (IsBitonicSmallTopkMode(computeNowTileSizeInfo.kValue, topkTilingData.get_sortPolicy(),
                               computeNowTileSizeInfo.isSort)) {
        dataTypeKey += topkV2DataInfo::BITONIC_SORT_TILING_OFFSET;
    }

    const bool bf16InputSelectSupported = CanUseTopKBf16MediumInputSelect(
        dataType, indicesDType, lastAxisNum, unsortedDimNum, outLastAxisNum, topkTilingData.get_sortPolicy(),
        computeNowTileSizeInfo.isSort, computeNowTileSizeInfo.isLargest);
    const bool useSmallSizeMergeSort = IsSmallSizeMergeSortMode(dataType, lastAxisNum) && !bf16InputSelectSupported;
    topkTilingData.set_platformCoreNum(maxCoreNum);
    if (isAscend5162) {
        if (TileAscend5162TailAxis(context, topkTilingData, topkTileInfo, computeNowTileSizeInfo, inputShape,
                                   dataTypeKey, nowTileSize, useSmallSizeMergeSort) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    } else if (useSmallSizeMergeSort) {
        TileModeSmallSizeOptim(context, topkTilingData, topkTileInfo, computeNowTileSizeInfo);
        dataTypeKey += topkV2DataInfo::MERGE_SORT_TILING_OFFSET;
    } else if (IsSingleBlockMode(context, topkTilingData, nowTileSize, computeNowTileSizeInfo)) {
        TileModeSmallSize(context, topkTilingData, topkTileInfo, computeNowTileSizeInfo, nowTileSize);
    } else if (IsFp32MergeSortMode(computeNowTileSizeInfo)) {
        return TileModeFp32MergeSort(context, topkTilingData, computeNowTileSizeInfo);
    } else if (IsSingleCoreMode(context, topkTilingData, nowTileSize, computeNowTileSizeInfo)) {
        TileModeSingleCore(unsortedDimNum, maxCoreNum, lastAxisNum, topkTilingData, topkTileInfo, nowTileSize);
    } else if (IsMultiCoreOptimMode(context, nowTileSize, topkTilingData, computeNowTileSizeInfo)) {
        // topk核间模板优化，修改modeType, tilling不变
        TileMultiCoreOptimSize(topkTilingData, topkTileInfo, computeNowTileSizeInfo, nowTileSize);
    } else if (IsTopkRadixMoreCoreMode(context, topkTilingData, computeNowTileSizeInfo, nowTileSize)) {
        TileTopkMoreCoreMode(context, topkTilingData, topkTileInfo, computeNowTileSizeInfo, nowTileSize);
    } else {
        // sortAndTopk模板处理超大尾轴
        return TileModeSortAndTopK(context, topkTilingData, computeNowTileSizeInfo);
    }

    const uint32_t tileStride = topkTilingData.get_platformCoreNum();
    int64_t lastDimTileNumTimesValue = (topkTileInfo.lastDimTileNum + tileStride - 1) / tileStride;
    OP_LOGD("[TopKV2Tiling]", "lastAxisNum: %ld, int32Max: %ld, isInInt32Range: %u, nowTileSize: %u", lastAxisNum,
            int32Max, isInInt32Range, nowTileSize);

    context->SetTilingKey(dataTypeKey);
    context->SetBlockDim(topkTileInfo.coreNumNeed);
    context->SetScheduleMode(1);
    topkTilingData.set_isLargest(computeNowTileSizeInfo.isLargest);
    topkTilingData.set_isSort(computeNowTileSizeInfo.isSort);
    topkTilingData.set_isInInt32Range(isInInt32Range);
    topkTilingData.set_lastAxisNum(lastAxisNum);
    topkTilingData.set_unsortedDimNum(unsortedDimNum);
    topkTilingData.set_lastDimTileNumTimes(lastDimTileNumTimesValue);
    topkTilingData.set_topKRealValue(outLastAxisNum);
    topkTilingData.set_oneCoreRowNum(topkTileInfo.oneCoreRowNum);
    topkTilingData.set_outputLastDimValue(outLastAxisNum);
    topkTilingData.set_batchNumInUb(topkTileInfo.batchNumInUb);
    topkTilingData.set_tailLoopBatchNum(topkTileInfo.tailLoopBatchNum);
    topkTilingData.set_tailBatchNum(topkTileInfo.tailBatchNum);
    topkTilingData.set_tailTileNum(topkTileInfo.tailTileNum);
    OP_LOGI(
        context->GetNodeName(),
        "TopK V2 tilingData tilingKey is %u, isLargest is %u, modelType is %u,"
        "isSorted is %u, lastAxisNum is %ld, unsortedDimNum is %lu, lastDimTileNumTimesValue is %ld, outLastAxisNum is "
        "%ld,"
        "oneCoreRowNum is %lu, sortLoopTimes is %lu, lastDimTileNum is %ld, unsortedDimParallel is %u, modeType is %u,"
        "lastDimNeedCore is %u, numTileDataSize is %u, batchNumInUb is %u, tailLoopBatchNum is %u, tailBatchNum is %u,"
        "tailTileNum is %u, coreNumNeed is %u",
        dataTypeKey, topkTilingData.get_isLargest(), topkTilingData.get_modeType(), topkTilingData.get_isSort(),
        topkTilingData.get_lastAxisNum(), topkTilingData.get_unsortedDimNum(), topkTilingData.get_lastDimTileNumTimes(),
        topkTilingData.get_topKRealValue(), topkTilingData.get_oneCoreRowNum(), topkTilingData.get_sortLoopTimes(),
        topkTilingData.get_lastDimTileNum(), topkTilingData.get_unsortedDimParallel(), topkTilingData.get_modeType(),
        topkTilingData.get_lastDimNeedCore(), topkTilingData.get_numTileDataSize(), topkTilingData.get_batchNumInUb(),
        topkTilingData.get_tailLoopBatchNum(), topkTilingData.get_tailBatchNum(), topkTilingData.get_tailTileNum(),
        topkTileInfo.coreNumNeed);

    size_t usrSize = GetTopKWorkspaceSize(
        topkTileInfo, topkTilingData.get_modeType(), isInInt32Range, outLastAxisNum, dataType,
        useSmallSizeMergeSort && topkTilingData.get_modeType() == topkV2DataInfo::LEGACY_ROW_MODE);
    // sortWithIndex tiling&workspace计算流程，
    if (needSortWithIndex(topkTilingData, computeNowTileSizeInfo.isSort, dataType)) {
        OP_CHECK_IF(
            sortWithIndex::RadixSortTilingOfIdx(context, topkTilingData, maxCoreNum, &usrSize) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "RadixSortTilingOfIdx", "GRAPH_FAILED",
                                                  "The value of RadixSortTilingOfIdx must be GRAPH_SUCCESS."),
            return ge::GRAPH_FAILED);
    }

    topkTilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(topkTilingData.GetDataSize());

    size_t* userWorkSpaceSize = context->GetWorkspaceSizes(1);
    userWorkSpaceSize[0] = usrSize;
    OP_LOGI("[TopKV2Tiling]", "total WorkSpace Size is : %lu", userWorkSpaceSize[0]);
    context->SetLocalMemorySize(ubSizePlatForm);
    context->SetScheduleMode(1);
    OP_LOGI("TopKV2TilingForAscendC", "TopKV2Tiling end");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForTopKV2(gert::TilingParseContext* context)
{
    OP_LOGI(context->GetNodeName(), "AscendC Tiling starting GRAPH_SUCCESS");
    auto tilingCompileInfo = context->GetCompiledInfo<TopKV2CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingCompileInfo);
    auto platInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platInfo);
    platform_ascendc::PlatformAscendC ascendPlatform(platInfo);
    tilingCompileInfo->coreNum = ascendPlatform.GetCoreNumAiv();
    OP_CHECK_IF(tilingCompileInfo->coreNum <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "coreNum",
                                                      std::to_string(tilingCompileInfo->coreNum).c_str(),
                                                      "The value of coreNum must be greater than 0."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus Tiling4TopKV2(gert::TilingContext* context)
{
    auto compile_info = reinterpret_cast<const TopKV2CompileInfo*>(context->GetCompileInfo());
    OP_LOGI(context->GetNodeName(), "AscendC topk simd tiling");
    const auto status = TopKV2Tiling(context, compile_info->coreNum);
    OP_CHECK_IF(status != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "TopKV2Tiling failed, rc=%u", status),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(TopKV2).Tiling(Tiling4TopKV2).TilingParse<TopKV2CompileInfo>(TilingPrepareForTopKV2);
} // namespace topkV2
} // namespace optiling
