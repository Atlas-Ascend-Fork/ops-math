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
 * \file sort_with_index_tiling.h
 * \brief sort_with_index ac tiling impl
 */

#include "top_k_v2_tiling_arch35.h"
#include "top_k_v2_tiling_base.h"
#include "log/log.h"
#include "tiling/tiling_api.h"
#include "op_host/tiling_base_util.h"
#include "util/platform_util.h"

#include <string>

namespace optiling {
namespace sortWithIndex {
const uint32_t BIN_NUM = 256;
const uint32_t TILE_DATA_NUM = 4096;
const uint32_t UB_CONST_INT32 = 4096; // 输出idx为int32时kernel侧需要的固定ub大小
const uint32_t UB_CONST_INT64 = 7168; // 输出idx为int64时kernel侧需要的固定ub大小
const uint32_t MEDIUM_TILE_DATA_NUM = 2048;
const uint32_t SMALL_TILE_DATA_NUM = 1024;
const uint32_t TILE_DATA_NUM_B64 = 2048;
const uint32_t INT64_BYTE = 8;
const uint32_t INT32_BYTE = 4;
const uint32_t SIMT_UB = 32768;            // 预留了32k给simt使用
const uint32_t NEED_UB_SIZE_BYTE = 221184; // 预留了32k给simt使用
const uint32_t SMALL_SORT_MAX_DATA_SIZE = 512;
const uint32_t AGLIN_VALUE = 32;
const uint32_t MERGE_SORT_TILING_OFFSET = 10000;
// 排序轴在int32范围内的最大值, 超过这个值, cutsum，前缀和就要用int64数据范围表示
const uint32_t INT32_MAX_RANGE_VALUE = 1073741823;
const uint32_t SMALL_SIZE_OPTIM_MODE = 0;
const uint32_t SMALL_SIZE_MODE = 1;
const uint32_t MULT_CORE_MODE = 2;
const uint32_t TMP_UB = 1024; // 暂预留给sort高级api的大小
const uint32_t CONST_10 = 10; // int32索引时, 计算各种tensor的乘法因子
const uint32_t CONST_14 = 14; // int64索引时, 计算各种tensor的乘法因子
const uint32_t CONST_6 = 6;   // int64索引时, 计算各种tensor的乘法因子
const uint32_t CONST_1 = 1;
const uint32_t CONST_2 = 2;
struct SortTileInfo {
    uint32_t coreNumNeed = 0;
    uint32_t lastDimTileNum = 0;
    uint32_t unsortedDimParallel = 1;
    uint32_t blockUbSize = 0;
    uint32_t dtypeSize = 0;
    uint32_t y2DtypeSize = 0;
    uint32_t oneCoreRowNum = 1;
    uint32_t ubSize = 0;
    uint32_t maxCoreNum = 0;
    uint32_t numTileDataSize = 0;
    uint32_t sortLoopTimes = 0;
    uint32_t lastDimNeedCore = 0;
    uint32_t tmpUbSize = 0;
    bool isDescend = false;
    ge::DataType dataType = ge::DT_UINT8;
    uint32_t isInt32 = 0;
    uint32_t xDimNum = 0;
    int64_t sortAxisNum = 1;
    uint64_t unSortDimNum = 1;
    uint32_t keyParams0 = 0;
    uint32_t keyParams1 = 0;
    uint32_t keyParams2 = 0;
    uint32_t keyParams3 = 0;
    uint32_t keyParams4 = 0;
    uint32_t keyParams5 = 0;
};

static const std::map<ge::DataType, uint32_t> tilingDtypeKeyLookup = {
    {ge::DT_INT64, 1004},  {ge::DT_INT32, 1003},   {ge::DT_INT16, 1002},  {ge::DT_INT8, 1001},
    {ge::DT_UINT64, 2004}, {ge::DT_UINT32, 2003},  {ge::DT_UINT16, 2002}, {ge::DT_UINT8, 2001},
    {ge::DT_FLOAT, 3003},  {ge::DT_FLOAT16, 3002}, {ge::DT_BF16, 4002}};
static const std::map<ge::DataType, uint32_t> tilingDtypeBitWidthLookup = {
    {ge::DT_INT64, 8},  {ge::DT_INT32, 4},   {ge::DT_INT16, 2},  {ge::DT_INT8, 1},
    {ge::DT_UINT64, 8}, {ge::DT_UINT32, 4},  {ge::DT_UINT16, 2}, {ge::DT_UINT8, 1},
    {ge::DT_FLOAT, 4},  {ge::DT_FLOAT16, 2}, {ge::DT_BF16, 2}};
static const std::map<ge::DataType, uint32_t> optDtypeBitWidthLookup = {
    {ge::DT_FLOAT, 4}, {ge::DT_FLOAT16, 2}, {ge::DT_BF16, 2}};

inline uint32_t CeilDiv1(int64_t dividend, int64_t divisor)
{
    if (divisor == 0) {
        return static_cast<uint32_t>(dividend);
    }
    return static_cast<uint32_t>((dividend + divisor - 1) / divisor);
}

template <typename T>
auto CeilDivMul1(int64_t dividend, int64_t divisor) -> T const
{
    if (divisor == 0) {
        return static_cast<T>(dividend);
    }
    return static_cast<T>(((dividend + divisor - 1) / divisor) * divisor);
}

inline void SetSortTmpSizeOfIdx(ge::DataType dataType, int64_t lastAxisNum, uint32_t tileData, bool isDescend,
                                bool hasIndex, TopKV2TilingDataSimd& topkTilingData,
                                sortWithIndex::SortTileInfo& sortTileInfo)
{
    int64_t effSortLen = std::min(lastAxisNum, static_cast<int64_t>(tileData));
    std::vector<int64_t> sortShapeVec = {effSortLen};
    ge::Shape srcShape(sortShapeVec);
    AscendC::SortConfig sortApiConfig;
    sortApiConfig.type = AscendC::SortType::RADIX_SORT;
    sortApiConfig.isDescend = isDescend;
    // SortWithIndex and no need to cut axis
    sortApiConfig.hasSrcIndex = hasIndex && (effSortLen == lastAxisNum);
    sortApiConfig.hasDstIndex = true;
    uint32_t sortMaxTmpBytes = 0;
    uint32_t sortMinTmpBytes = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, sortApiConfig, sortMaxTmpBytes,
                                  sortMinTmpBytes);
    OP_LOGD("[SortWithIndexTilingForAscendC]", "Allocal buffer element len = %ld ac sort api", effSortLen);
    OP_LOGD("[SortWithIndexTilingForAscendC]", "Need tmp buffer %u byte for ac sort api", sortMaxTmpBytes);
    topkTilingData.set_sortAcApiNeedBufferSizeForSort(sortMaxTmpBytes);
    sortTileInfo.tmpUbSize = sortMaxTmpBytes;
}

inline void SetMergeSortTmpSizeOfIdx(gert::TilingContext* context, ge::DataType dataType, int64_t lastAxisNum,
                                     TopKV2TilingDataSimd& topkTilingData)
{
    uint32_t reanLen = 0;
    if ((lastAxisNum <= sortWithIndex::SMALL_SORT_MAX_DATA_SIZE) &&
        (sortWithIndex::optDtypeBitWidthLookup.count(dataType) != 0)) {
        reanLen = std::min(static_cast<uint32_t>(lastAxisNum), sortWithIndex::SMALL_SORT_MAX_DATA_SIZE);
    }
    uint32_t aglinDataSize = static_cast<uint32_t>((reanLen + sortWithIndex::AGLIN_VALUE - 1) /
                                                   sortWithIndex::AGLIN_VALUE * sortWithIndex::AGLIN_VALUE);
    uint32_t dataTypeSize = (dataType == ge::DT_BF16) ?
                                sortWithIndex::optDtypeBitWidthLookup.find(ge::DT_FLOAT)->second :
                                sortWithIndex::optDtypeBitWidthLookup.find(dataType)->second;
    auto platform_info = context->GetPlatformInfo();
    if (nullptr == platform_info) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "platform_info");
    }
    auto plat = platform_ascendc::PlatformAscendC(platform_info);
    uint32_t dataSizeNeed = AscendC::GetConcatTmpSize(plat, aglinDataSize, dataTypeSize);
    OP_LOGD("[SortWithIndexTilingForAscendC]", "Allocal buffer mergesort element len = %u ac sort api", reanLen);
    OP_LOGD("[SortWithIndexTilingForAscendC]", "Merge sort need tmp buffer %u byte for ac api", dataSizeNeed);
    topkTilingData.set_mergSortAcApiNeedBufferSizeForSort(dataSizeNeed);
}

inline void TileModeSmallSizeOptimOfIdx(uint64_t unsortedDimNum, uint32_t maxCoreNum, int64_t lastAxisNum,
                                        uint32_t tileData, SortTileInfo& sortTileInfo)
{
    uint32_t aglinNum = static_cast<uint32_t>((lastAxisNum + AGLIN_VALUE - 1) / AGLIN_VALUE * AGLIN_VALUE);
    uint32_t rowsPerCoreNum = static_cast<uint32_t>((tileData / 2) / aglinNum);
    rowsPerCoreNum = static_cast<uint32_t>(rowsPerCoreNum == 0 ? 1 : rowsPerCoreNum);
    uint32_t virUnsortedDimNum = static_cast<uint32_t>((unsortedDimNum + rowsPerCoreNum - 1) / rowsPerCoreNum);
    uint32_t coresRequired = 0;
    OP_CHECK_IF(maxCoreNum == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TileModeSmallSizeOptimOfIdx", "maxCoreNum",
                                                      std::to_string(maxCoreNum).c_str(),
                                                      "The value of maxCoreNum must be greater than 0."),
                return);
    uint32_t axisLoopCount = static_cast<uint32_t>((virUnsortedDimNum + maxCoreNum - 1) / maxCoreNum);
    if (axisLoopCount == 1u) {
        uint32_t realCoreNum = virUnsortedDimNum % maxCoreNum;
        if (realCoreNum == 0u) {
            realCoreNum = maxCoreNum;
        }
        coresRequired = realCoreNum;
    } else {
        coresRequired = maxCoreNum;
    }
    sortTileInfo.coreNumNeed = coresRequired;
    sortTileInfo.lastDimTileNum = 1U;
    sortTileInfo.unsortedDimParallel = coresRequired;
    sortTileInfo.oneCoreRowNum = rowsPerCoreNum;
    sortTileInfo.lastDimNeedCore = 1;
    sortTileInfo.sortLoopTimes = axisLoopCount;
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(lastAxisNum);
    OP_LOGI("[SortWithIndexTilingForAscendC]",
            "Small size opt mode coreNumNeed=%u, sortLoopTimes=%u, lastAxisNum=%ld, "
            "oneCoreRowNum=%u, ubsize=%u.",
            coresRequired, axisLoopCount, lastAxisNum, rowsPerCoreNum, sortTileInfo.ubSize);
}

inline void TileModeSmallSizeOfIdx(uint64_t unsortedDimNum, uint32_t maxCoreNum, int64_t lastAxisNum,
                                   sortWithIndex::SortTileInfo& sortTileInfo)
{
    uint32_t coreUseNum = 0;
    OP_CHECK_IF(maxCoreNum == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("TileModeSmallSizeOfIdx", "maxCoreNum",
                                                      std::to_string(maxCoreNum).c_str(),
                                                      "The value of maxCoreNum must be greater than 0."),
                return);
    uint32_t dimIterTimes = static_cast<uint32_t>((unsortedDimNum + maxCoreNum - 1) / maxCoreNum);
    if (dimIterTimes == 1u) {
        uint32_t activeCoreNum = unsortedDimNum % maxCoreNum;
        if (activeCoreNum == 0u) {
            activeCoreNum = maxCoreNum;
        }
        coreUseNum = activeCoreNum;
    } else {
        coreUseNum = maxCoreNum;
    }
    sortTileInfo.coreNumNeed = coreUseNum;
    sortTileInfo.lastDimTileNum = static_cast<uint32_t>(1);
    sortTileInfo.unsortedDimParallel = coreUseNum;
    sortTileInfo.lastDimNeedCore = 1;
    sortTileInfo.numTileDataSize = static_cast<uint32_t>(lastAxisNum);
    sortTileInfo.sortLoopTimes = dimIterTimes;
    OP_LOGI("[SortWithIndexTilingForAscendC]",
            "Small size mode coreNumNeed=%u sortLoopTimes=%u "
            "lastAxisNum=%ld",
            coreUseNum, dimIterTimes, lastAxisNum);
}

inline void PrintTilingDataOfIdx(sortWithIndex::SortTileInfo& sortTileInfo, TopKV2TilingDataSimd& topkTilingData)
{
    OP_LOGI("[Print SortWithIndexTilingForAscendC TilingData]",
            "coreNum is %u, lastAxisNum is %ld, isInInt32Range is %u, "
            "sortLoopTimes is %u, unsortedDimParallel is %u, unsortedDimNum is %lu, "
            "lastDimTileNum is %u, lastDimNeedCore is %u, numTileDataSize is %u, "
            "sortAcApiNeedBufferSize is %u, mergSortAcApiNeedBufferSize is %u, "
            "oneCoreRowNum is %u, outputLastDimValue is %u, tmp ub size is %u, "
            "keyParams0 is %lu, keyParams1 is %u, keyParams2 is %u, keyParams3 is %u, keyParams4 is %u, "
            "keyParams5 is %u, ub available size=%u, modeType=%u.",
            sortTileInfo.coreNumNeed, topkTilingData.get_lastAxisNumForSort(),
            topkTilingData.get_isInInt32RangeForSort(), topkTilingData.get_sortLoopTimesForSort(),
            topkTilingData.get_unsortedDimParallelForSort(), topkTilingData.get_unsortedDimNumForSort(),
            topkTilingData.get_lastDimTileNumForSort(), topkTilingData.get_lastDimNeedCoreForSort(),
            topkTilingData.get_numTileDataSizeForSort(), topkTilingData.get_sortAcApiNeedBufferSizeForSort(),
            topkTilingData.get_mergSortAcApiNeedBufferSizeForSort(), topkTilingData.get_oneCoreRowNumForSort(),
            topkTilingData.get_outputLastDimValueForSort(), topkTilingData.get_tmpUbSize(),
            topkTilingData.get_keyParams0(), topkTilingData.get_keyParams1(), topkTilingData.get_keyParams2(),
            topkTilingData.get_keyParams3(), topkTilingData.get_keyParams4(), topkTilingData.get_keyParams5(),
            sortTileInfo.ubSize, topkTilingData.get_modeTypeForSort());
    return;
}

inline void FillRadixSortTilingDataSort(sortWithIndex::SortTileInfo& sortTileInfo, TopKV2TilingDataSimd& topkTilingData)
{
    topkTilingData.set_numTileDataSizeForSort(sortTileInfo.numTileDataSize);
    topkTilingData.set_unsortedDimParallelForSort(sortTileInfo.unsortedDimParallel);
    topkTilingData.set_lastDimTileNumForSort(sortTileInfo.lastDimTileNum);
    topkTilingData.set_sortLoopTimesForSort(sortTileInfo.sortLoopTimes);
    topkTilingData.set_lastDimNeedCoreForSort(sortTileInfo.lastDimNeedCore);
    topkTilingData.set_keyParams0(sortTileInfo.keyParams0);
    topkTilingData.set_keyParams1(sortTileInfo.keyParams1);
    topkTilingData.set_keyParams2(sortTileInfo.keyParams2);
    topkTilingData.set_keyParams3(sortTileInfo.keyParams3);
    topkTilingData.set_keyParams4(sortTileInfo.keyParams4);
    topkTilingData.set_keyParams5(sortTileInfo.keyParams5);
    topkTilingData.set_tmpUbSize(sortTileInfo.tmpUbSize);
    topkTilingData.set_lastAxisNumForSort(sortTileInfo.sortAxisNum);
    topkTilingData.set_unsortedDimNumForSort(sortTileInfo.unSortDimNum);
    return;
}

inline void SetSortTmpSize1(ge::DataType dataType, uint32_t tileData, bool isDescend, SortTileInfo& sortTileInfo)
{
    int64_t tileSortLen = std::min(sortTileInfo.sortAxisNum, static_cast<int64_t>(tileData));
    std::vector<int64_t> tileShapeVec = {tileSortLen};
    ge::Shape srcShape(tileShapeVec);
    AscendC::SortConfig radixSortCfg;
    radixSortCfg.type = AscendC::SortType::RADIX_SORT;
    radixSortCfg.isDescend = isDescend;
    radixSortCfg.hasSrcIndex = false;
    radixSortCfg.hasDstIndex = true;
    uint32_t sortApiMaxUb = 0, sortApiMinUb = 0;
    AscendC::GetSortMaxMinTmpSize(srcShape, dataType, ge::DT_UINT32, false, radixSortCfg, sortApiMaxUb, sortApiMinUb);
    OP_LOGD("[SortWithIndexTilingForAscendC]", "api of sort shape is %ld, maxUb is %u", tileSortLen, sortApiMaxUb);
    sortTileInfo.tmpUbSize = sortApiMaxUb;
    return;
}

inline uint32_t ComputeRemainUb1(SortTileInfo& sortTileInfo, uint32_t tileData, uint32_t ubExtra, uint32_t tileFactor)
{
    uint32_t tmpUb = sortTileInfo.ubSize - (ubExtra + tileFactor * tileData);
    OP_LOGD("[SortWithIndexTilingForAscendC]",
            "ComputeRemainUb1 ubSize=%u, ubExtra=%u, tileFactor=%u, "
            "tileData=%u, tempUb=%u.",
            sortTileInfo.ubSize, ubExtra, tileFactor, tileData, tmpUb);
    return tmpUb;
}

inline void AdjTmpUb1(SortTileInfo& sortTileInfo, uint32_t tileData, uint32_t ubExtra, uint32_t tileFactor)
{
    uint32_t remainUbNew = ComputeRemainUb1(sortTileInfo, tileData, ubExtra, tileFactor) - sortTileInfo.tmpUbSize;
    remainUbNew = remainUbNew > sortTileInfo.blockUbSize ? (remainUbNew - sortTileInfo.blockUbSize) : uint32_t(0);
    uint32_t alignUbSize = (remainUbNew / sortTileInfo.blockUbSize) * sortTileInfo.blockUbSize;
    OP_LOGD("[SortWithIndexTilingForAscendC]",
            "alignUbSize %u, sortTileInfo.tmpUbSize=%u, "
            "sort tile info blockUbSize=%u.",
            alignUbSize, sortTileInfo.tmpUbSize, sortTileInfo.blockUbSize);
    sortTileInfo.tmpUbSize = sortTileInfo.tmpUbSize + alignUbSize; // 剩余的ub都给tmpUbsize
}

inline void ComputeTileDataOne1(SortTileInfo& sortTileInfo, uint32_t lastDimTileNum, uint32_t ubExtra,
                                uint32_t& tileElemNum, uint32_t tileFactor)
{
    uint32_t totalCoreNum = CeilDivMul1<uint32_t>(int64_t(lastDimTileNum), int64_t(sortTileInfo.maxCoreNum));
    uint32_t coreTileElemNum = CeilDiv1(sortTileInfo.sortAxisNum, int64_t(totalCoreNum));
    tileElemNum = CeilDivMul1<uint32_t>(int64_t(coreTileElemNum), int64_t(BIN_NUM));
    tileElemNum = std::max(tileElemNum, SMALL_TILE_DATA_NUM);
    SetSortTmpSize1(ge::DT_UINT8, tileElemNum, false, sortTileInfo);
    AdjTmpUb1(sortTileInfo, tileElemNum, ubExtra, tileFactor);
    return;
}

inline bool NeedAdjTileData1(SortTileInfo& sortTileInfo, uint32_t& tileElemNum, uint32_t axisTileCount,
                             uint32_t ubReserveSize, uint32_t ubTileFactor)
{
    if (sortTileInfo.unSortDimNum == 1U && axisTileCount == 1U) {
        OP_LOGI("[SortWithIndexTilingForAscendC]", "unSortDimNum and lastDimTileNum is 1");
        uint32_t tileElemRevised = CeilDiv1(sortTileInfo.sortAxisNum, int64_t(sortTileInfo.maxCoreNum));
        tileElemRevised = CeilDivMul1<uint32_t>(int64_t(tileElemRevised), int64_t(BIN_NUM));
        tileElemNum = std::max(tileElemRevised, SMALL_TILE_DATA_NUM);
        SetSortTmpSize1(ge::DT_UINT8, tileElemNum, false, sortTileInfo);
        AdjTmpUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum == 1U || (axisTileCount >= sortTileInfo.maxCoreNum)) {
        // b为1时，尽量均匀分核，同时保证处理的最小的tile_data为1024
        OP_LOGI("[SortWithIndexTilingForAscendC]", "unSortDimNum is 1 and lastDimTileNum greater than allCore");
        ComputeTileDataOne1(sortTileInfo, axisTileCount, ubReserveSize, tileElemNum, ubTileFactor);
        return true;
    }
    if (sortTileInfo.unSortDimNum > 1U && sortTileInfo.unSortDimNum < sortTileInfo.maxCoreNum && axisTileCount == 1U) {
        OP_LOGI("[SortWithIndexTilingForAscendC]",
                "unSortDimNum greater than 1,and unSortDimNum small and lastDimTileNum is one");
        uint32_t hAxisCoreNum = sortTileInfo.maxCoreNum / static_cast<uint32_t>(sortTileInfo.unSortDimNum);
        uint32_t hTileData = static_cast<uint32_t>(sortTileInfo.sortAxisNum) / hAxisCoreNum;
        tileElemNum = CeilDivMul1<uint32_t>(int64_t(hTileData), int64_t(BIN_NUM));
        SetSortTmpSize1(ge::DT_UINT8, tileElemNum, false, sortTileInfo);
        AdjTmpUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
        return tileElemNum;
    }
    if (sortTileInfo.unSortDimNum > 1U && axisTileCount > 1U) {
        // b大于1且h轴循环次数小于总核数，也就是b轴核数大于1
        OP_LOGI("[SortWithIndexTilingForAscendC]", "unSortDimNum is one, lastDimTileNum greater than one");
        int64_t tileElemRevised = sortTileInfo.sortAxisNum / int64_t(axisTileCount);
        tileElemNum = CeilDivMul1<uint32_t>(tileElemRevised, int64_t(BIN_NUM));
        axisTileCount = CeilDiv1(sortTileInfo.sortAxisNum, int64_t(tileElemNum));
        uint32_t bAxisCoreNum = axisTileCount == 0 ? sortTileInfo.maxCoreNum : sortTileInfo.maxCoreNum / axisTileCount;
        if (axisTileCount < sortTileInfo.maxCoreNum && sortTileInfo.unSortDimNum < sortTileInfo.maxCoreNum) {
            if (sortTileInfo.unSortDimNum < bAxisCoreNum) {
                bAxisCoreNum = static_cast<uint32_t>(sortTileInfo.unSortDimNum);
                uint32_t hAxisCoreNum = sortTileInfo.maxCoreNum / bAxisCoreNum;
                uint32_t tileElemAligned = CeilDiv1(int64_t(sortTileInfo.sortAxisNum), int64_t(hAxisCoreNum));
                tileElemNum = CeilDivMul1<uint32_t>(int64_t(tileElemAligned), int64_t(BIN_NUM));
            }
        }
        if (bAxisCoreNum == 1U && axisTileCount < sortTileInfo.maxCoreNum) {
            ComputeTileDataOne1(sortTileInfo, axisTileCount, ubReserveSize, tileElemNum, ubTileFactor);
        }
        SetSortTmpSize1(ge::DT_UINT8, tileElemNum, false, sortTileInfo);
        AdjTmpUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
        return true;
    }
    return false;
}

inline uint32_t ComputeTileData1(SortTileInfo& sortTileInfo)
{
    uint32_t ubReserveSize;
    uint32_t ubTileFactor;
    if (sortTileInfo.isInt32 == 0U) { // 数据范围超过int32, y2DtypeSize表示索引类型
        ubReserveSize = UB_CONST_INT64;
        ubTileFactor = CONST_6 + sortTileInfo.dtypeSize + sortTileInfo.y2DtypeSize;
    } else {
        ubReserveSize = UB_CONST_INT32;
        ubTileFactor = CONST_6 + sortTileInfo.dtypeSize + sortTileInfo.y2DtypeSize;
    }

    uint32_t tileElemNum = (sortTileInfo.ubSize - ubReserveSize) / ubTileFactor;
    tileElemNum = (tileElemNum / BIN_NUM) * BIN_NUM;
    OP_LOGI("[SortWithIndexTilingForAscendC]",
            "ubExtra=%u, tileFactor=%u, dtypeSize=%u, y2DtypeSize=%u, "
            "tileData=%u.",
            ubReserveSize, ubTileFactor, sortTileInfo.dtypeSize, sortTileInfo.y2DtypeSize, tileElemNum);
    uint32_t freeUbSize = ComputeRemainUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
    SetSortTmpSize1(ge::DT_UINT8, tileElemNum, false, sortTileInfo);

    uint32_t sortTmpUbSize = sortTileInfo.tmpUbSize;
    while (sortTmpUbSize > freeUbSize) {
        tileElemNum = tileElemNum - BIN_NUM;
        freeUbSize = ComputeRemainUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
        SetSortTmpSize1(ge::DT_UINT8, tileElemNum, false, sortTileInfo);
        sortTmpUbSize = sortTileInfo.tmpUbSize;
    }
    uint32_t axisTileCount = CeilDiv1(sortTileInfo.sortAxisNum, int64_t(tileElemNum));
    OP_LOGI("[SortWithIndexTilingForAscendC]", "tileData %u, lastDimTileNum %u, tmpUbSize %u", tileElemNum,
            axisTileCount, sortTmpUbSize);
    bool isSmallTile = (sortTileInfo.sortAxisNum <= static_cast<int64_t>(SMALL_TILE_DATA_NUM)) &&
                       axisTileCount == uint32_t(1);
    if ((axisTileCount % sortTileInfo.maxCoreNum == 0U) || isSmallTile) {
        OP_LOGI("[SortWithIndexTilingForAscendC]", "lastDimTileNum align or smallTile");
        AdjTmpUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
        return tileElemNum;
    }
    if (NeedAdjTileData1(sortTileInfo, tileElemNum, axisTileCount, ubReserveSize, ubTileFactor)) {
        return tileElemNum;
    }
    AdjTmpUb1(sortTileInfo, tileElemNum, ubReserveSize, ubTileFactor);
    return tileElemNum;
}

inline void ComputeWorkSpace1(sortWithIndex::SortTileInfo& sortTileInfo, size_t* usrSize)
{
    uint32_t dtypeSizeWk = static_cast<uint32_t>(sizeof(int32_t));
    if (sortTileInfo.isInt32 == 0U) {
        dtypeSizeWk = static_cast<uint32_t>(sizeof(int64_t));
    }
    size_t exclBinsWkSize = static_cast<size_t>(sortTileInfo.keyParams1) * sortTileInfo.keyParams4 * dtypeSizeWk;
    exclBinsWkSize = sortWithIndex::CeilDivMul1<size_t>(int64_t(exclBinsWkSize), int64_t(sortTileInfo.blockUbSize));

    size_t globHistWkSize = static_cast<size_t>(sortTileInfo.keyParams3) * sortTileInfo.keyParams2 *
                            sortTileInfo.keyParams0 * dtypeSizeWk;
    globHistWkSize = sortWithIndex::CeilDivMul1<size_t>(int64_t(globHistWkSize), int64_t(sortTileInfo.blockUbSize));

    size_t outIdxDbWK = static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel *
                        sortTileInfo.y2DtypeSize;
    outIdxDbWK = sortWithIndex::CeilDivMul1<size_t>(int64_t(outIdxDbWK), int64_t(sortTileInfo.blockUbSize));

    size_t histTileGmWk = static_cast<size_t>(sortTileInfo.lastDimTileNum) * sortWithIndex::BIN_NUM *
                          sortTileInfo.unsortedDimParallel * sizeof(int16_t) * sortWithIndex::CONST_2;

    size_t xB8GmWkSize = static_cast<size_t>(sortTileInfo.lastDimTileNum) * sortTileInfo.numTileDataSize *
                         sortTileInfo.unsortedDimParallel;
    xB8GmWkSize = sortWithIndex::CeilDivMul1<size_t>(int64_t(xB8GmWkSize), int64_t(sortTileInfo.blockUbSize));

    size_t outValueDbWKSize = static_cast<size_t>(sortTileInfo.sortAxisNum) * sortTileInfo.unsortedDimParallel *
                              sortTileInfo.dtypeSize;
    outValueDbWKSize = sortWithIndex::CeilDivMul1<size_t>(int64_t(outValueDbWKSize), int64_t(sortTileInfo.blockUbSize));
    *usrSize += exclBinsWkSize + globHistWkSize + outIdxDbWK + histTileGmWk + xB8GmWkSize + outValueDbWKSize;
    OP_LOGD("[SortWithIndexTilingForAscendC]",
            "excusiveBinsGmWkSize=%lu, globalHistGmWkSize=%lu, histTileGmWk=%lu,"
            " xB8GmWkSize=%lu, outValueDbWKSize=%lu, outIdxDbWK=%lu, usrSize=%lu.",
            exclBinsWkSize, globHistWkSize, histTileGmWk, xB8GmWkSize, outValueDbWKSize, outIdxDbWK, *usrSize);
    return;
}

inline void TileMoreCoreModeOfIdx(sortWithIndex::SortTileInfo& sortTileInfo, size_t* usrSize)
{
    uint32_t tileElemNum = sortWithIndex::ComputeTileData1(sortTileInfo);
    uint32_t axisTileCount = sortWithIndex::CeilDiv1(int64_t(sortTileInfo.sortAxisNum), int64_t(tileElemNum));
    if (sortTileInfo.maxCoreNum <= axisTileCount) {
        sortTileInfo.unsortedDimParallel = 1U;
    } else {
        sortTileInfo.unsortedDimParallel = axisTileCount == 0U ? sortTileInfo.maxCoreNum :
                                                                 sortTileInfo.maxCoreNum / axisTileCount;
        if (sortTileInfo.unSortDimNum < sortTileInfo.unsortedDimParallel) {
            sortTileInfo.unsortedDimParallel = static_cast<uint32_t>(sortTileInfo.unSortDimNum);
        }
    }
    sortTileInfo.numTileDataSize = tileElemNum;
    sortTileInfo.sortLoopTimes = sortWithIndex::CeilDiv1(int64_t(sortTileInfo.unSortDimNum),
                                                         int64_t(sortTileInfo.unsortedDimParallel));
    sortTileInfo.lastDimNeedCore = std::min(sortTileInfo.maxCoreNum, axisTileCount);
    sortTileInfo.coreNumNeed = sortTileInfo.unsortedDimParallel * sortTileInfo.lastDimNeedCore;
    sortTileInfo.lastDimTileNum = axisTileCount;

    uint32_t ubSizeNum = sortTileInfo.tmpUbSize / static_cast<uint32_t>(sizeof(uint32_t));
    if (sortTileInfo.isInt32 == 0U) {
        ubSizeNum = sortTileInfo.tmpUbSize / static_cast<uint32_t>(sizeof(int64_t));
    }
    uint32_t allNumGloblHist = sortWithIndex::BIN_NUM * axisTileCount * sortTileInfo.dtypeSize *
                               sortTileInfo.unsortedDimParallel;
    uint32_t allNumExcusiveBin = sortWithIndex::BIN_NUM * sortTileInfo.dtypeSize * sortTileInfo.unsortedDimParallel;
    uint32_t oneCoreSize = sortWithIndex::CeilDiv1(int64_t(allNumGloblHist), int64_t(sortTileInfo.coreNumNeed));
    sortTileInfo.keyParams5 = std::max(static_cast<int64_t>(oneCoreSize),
                                       static_cast<int64_t>(sortTileInfo.blockUbSize));
    sortTileInfo.keyParams3 = sortWithIndex::CeilDiv1(int64_t(sortTileInfo.keyParams5), int64_t(ubSizeNum));
    sortTileInfo.keyParams0 = sortWithIndex::CeilDiv1(int64_t(allNumGloblHist), int64_t(sortTileInfo.keyParams5));
    sortTileInfo.keyParams2 = sortTileInfo.keyParams5 > ubSizeNum ? ubSizeNum : sortTileInfo.keyParams5;

    uint32_t oneCoreSize1 = sortWithIndex::CeilDiv1(int64_t(allNumExcusiveBin), int64_t(sortTileInfo.coreNumNeed));
    sortTileInfo.keyParams4 = std::max(static_cast<int64_t>(oneCoreSize1),
                                       static_cast<int64_t>(sortTileInfo.blockUbSize));

    sortTileInfo.keyParams1 = sortWithIndex::CeilDiv1(int64_t(allNumExcusiveBin), int64_t(sortTileInfo.keyParams4));
    ComputeWorkSpace1(sortTileInfo, usrSize);
    return;
}

inline ge::graphStatus GetSortInputInfoOfIdx(gert::TilingContext* context, uint32_t& tilingKey,
                                             sortWithIndex::SortTileInfo& sortTileInfo)
{
    sortTileInfo.dataType = context->GetInputDesc(0)->GetDataType();
    const gert::Shape outStorageShape = context->GetOutputShape(0)->GetStorageShape();
    auto idxOutDtype = context->GetOutputDesc(1)->GetDataType();
    tilingKey = sortWithIndex::tilingDtypeKeyLookup.find(sortTileInfo.dataType)->second;
    sortTileInfo.dtypeSize = sortWithIndex::tilingDtypeBitWidthLookup.find(sortTileInfo.dataType)->second;
    sortTileInfo.y2DtypeSize = sortWithIndex::tilingDtypeBitWidthLookup.find(idxOutDtype)->second;

    auto const attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* isDescending = attrs->GetAttrPointer<bool>(topkV2::topkV2DataInfo::LARGEST_ATTR_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, isDescending);
    sortTileInfo.isDescend = *isDescending;
    sortTileInfo.xDimNum = outStorageShape.GetDimNum();
    sortTileInfo.sortAxisNum = outStorageShape.GetDim(sortTileInfo.xDimNum - 1);
    sortTileInfo.unSortDimNum = 1;
    for (uint32_t i = 0u; i < static_cast<uint32_t>(sortTileInfo.xDimNum - 1); i++) {
        sortTileInfo.unSortDimNum *= static_cast<uint64_t>(outStorageShape.GetDim(i));
    }
    OP_LOGI(context->GetNodeName(),
            "GetSortInputInfoOfIdx: isDescending=%d, dataType=%d, tilingKey=%u, dtypeSize=%u, y2DtypeSize=%u, "
            "xDimNum=%u, sortAxisNum=%ld, unSortDimNum=%lu.",
            *isDescending, sortTileInfo.dataType, tilingKey, sortTileInfo.dtypeSize, sortTileInfo.y2DtypeSize,
            sortTileInfo.xDimNum, sortTileInfo.sortAxisNum, sortTileInfo.unSortDimNum);
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus InitSortTileInfoOfIdx(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                             int32_t maxCoreNum, sortWithIndex::SortTileInfo& sortTileInfo)
{
    auto platformInfo = context->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint64_t totalUbBytes = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, totalUbBytes);
    OP_CHECK_IF(
        totalUbBytes <= static_cast<uint64_t>(sortWithIndex::SIMT_UB),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ubSize", std::to_string(totalUbBytes).c_str(),
                                              "The value of ubSize must be greater than SIMT_UB."),
        return ge::GRAPH_FAILED);
    std::string opType(context->GetNodeType());
    OP_LOGD(context->GetNodeName(), "Get op_type[%s]", opType.c_str());

    // 预留给SIMT使用
    sortTileInfo.ubSize = totalUbBytes - sortWithIndex::SIMT_UB;
    sortTileInfo.blockUbSize = Ops::Base::GetUbBlockSize(context);
    sortTileInfo.maxCoreNum = static_cast<uint32_t>(maxCoreNum);
    sortTileInfo.isInt32 = static_cast<uint32_t>(sortTileInfo.sortAxisNum <= sortWithIndex::INT32_MAX_RANGE_VALUE);
    topkTilingData.set_isInInt32RangeForSort(sortTileInfo.isInt32);

    uint32_t tileElemNum = sortWithIndex::TILE_DATA_NUM;
    if (sortTileInfo.dataType == ge::DT_UINT64 || sortTileInfo.dataType == ge::DT_INT64) {
        tileElemNum = sortWithIndex::TILE_DATA_NUM_B64;
    }
    sortTileInfo.numTileDataSize = tileElemNum;
    // 设置高级api tmpUbSize需要的空间
    SetSortTmpSizeOfIdx(sortTileInfo.dataType, sortTileInfo.sortAxisNum, tileElemNum, sortTileInfo.isDescend, true,
                        topkTilingData, sortTileInfo);
    return ge::GRAPH_SUCCESS;
}

inline void SelectSortModeOfIdx(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData, uint32_t& tilingKey,
                                size_t* usrSize, sortWithIndex::SortTileInfo& sortTileInfo)
{
    if (sortTileInfo.sortAxisNum <= sortWithIndex::SMALL_SORT_MAX_DATA_SIZE &&
        sortWithIndex::optDtypeBitWidthLookup.count(sortTileInfo.dataType) != 0) {
        topkTilingData.set_modeTypeForSort(sortWithIndex::SMALL_SIZE_OPTIM_MODE);
        TileModeSmallSizeOptimOfIdx(sortTileInfo.unSortDimNum, sortTileInfo.maxCoreNum, sortTileInfo.sortAxisNum,
                                    sortWithIndex::TILE_DATA_NUM, sortTileInfo);
        SetMergeSortTmpSizeOfIdx(context, sortTileInfo.dataType, sortTileInfo.sortAxisNum, topkTilingData);
        tilingKey += sortWithIndex::MERGE_SORT_TILING_OFFSET;
    } else if (sortTileInfo.sortAxisNum <= static_cast<int64_t>(sortTileInfo.numTileDataSize)) {
        topkTilingData.set_modeTypeForSort(sortWithIndex::SMALL_SIZE_MODE);
        TileModeSmallSizeOfIdx(sortTileInfo.unSortDimNum, sortTileInfo.maxCoreNum, sortTileInfo.sortAxisNum,
                               sortTileInfo);
    } else {
        // more core radix sort case
        topkTilingData.set_modeTypeForSort(sortWithIndex::MULT_CORE_MODE);
        TileMoreCoreModeOfIdx(sortTileInfo, usrSize);
    }
}

inline void SetSortFinalTilingOfIdx(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                    uint32_t tilingKey, size_t* usrSize, sortWithIndex::SortTileInfo& sortTileInfo)
{
    topkTilingData.set_tilingKeyForSort(tilingKey);
    topkTilingData.set_lastAxisNumForSort(sortTileInfo.sortAxisNum);
    topkTilingData.set_unsortedDimNumForSort(sortTileInfo.unSortDimNum);
    topkTilingData.set_oneCoreRowNumForSort(sortTileInfo.oneCoreRowNum);
    topkTilingData.set_outputLastDimValueForSort(sortTileInfo.sortAxisNum);
    FillRadixSortTilingDataSort(sortTileInfo, topkTilingData);
    PrintTilingDataOfIdx(sortTileInfo, topkTilingData);

    // add sortwithindex workspace
    int64_t outValGmBytes = CeilDivMul1<int64_t>(
        int64_t(sortTileInfo.sortAxisNum * static_cast<int64_t>(sortTileInfo.unSortDimNum) * sortTileInfo.dtypeSize),
        int64_t(AGLIN_VALUE));
    int64_t outIdxGmBytes = CeilDivMul1<int64_t>(
        int64_t(sortTileInfo.sortAxisNum * static_cast<int64_t>(sortTileInfo.unSortDimNum) * sortTileInfo.y2DtypeSize),
        int64_t(AGLIN_VALUE));
    *usrSize = *usrSize + outValGmBytes + outIdxGmBytes;
    OP_LOGI(context->GetNodeName(),
            "RadixSortTilingOfIdx final usrSize=%lu, topkValuesGmSize: %ld, topkIndicesGmSize: %ld.", *usrSize,
            outValGmBytes, outIdxGmBytes);
}

inline ge::graphStatus RadixSortTilingOfIdx(gert::TilingContext* context, TopKV2TilingDataSimd& topkTilingData,
                                            int32_t maxCoreNum, size_t* usrSize)
{
    OP_LOGI(context->GetNodeName(), "SortWithIndexTIling for topk start");
    sortWithIndex::SortTileInfo sortTileInfo;
    uint32_t tilingKey = 0;
    if (GetSortInputInfoOfIdx(context, tilingKey, sortTileInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    if (InitSortTileInfoOfIdx(context, topkTilingData, maxCoreNum, sortTileInfo) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    SelectSortModeOfIdx(context, topkTilingData, tilingKey, usrSize, sortTileInfo);
    OP_LOGI(context->GetNodeName(),
            "ubSize: %lu, ubAglinSize: %u, dtypeSize: %u, y2DtypeSize=%u,"
            " sortTileInfo.ubSize=%u, maxCoreNum=%d, usrSize=%lu, modeType=%u.",
            static_cast<uint64_t>(sortTileInfo.ubSize) + sortWithIndex::SIMT_UB, sortTileInfo.blockUbSize,
            sortTileInfo.dtypeSize, sortTileInfo.y2DtypeSize, sortTileInfo.ubSize, maxCoreNum, *usrSize,
            topkTilingData.get_modeTypeForSort());
    SetSortFinalTilingOfIdx(context, topkTilingData, tilingKey, usrSize, sortTileInfo);
    return ge::GRAPH_SUCCESS;
}
} // namespace sortWithIndex
} // namespace optiling
