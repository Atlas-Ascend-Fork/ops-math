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
 * \file one_hot_tiling_arch35.cpp
 * \brief
 */

#include <cmath>
#include "graph/utils/type_utils.h"
#include "one_hot_tiling.h"
#include "one_hot_tiling_arch35.h"

using namespace ge;

namespace optiling {

constexpr uint64_t TILING_KEY_WITHOUT_UB = 1000L;
constexpr uint64_t TILING_KEY_WITH_UB = 1001L;
constexpr uint64_t TILING_KEY_WRITE_ONCE = 1003L;
constexpr uint64_t TILING_KEY_DOUBLE_BUFFER = 1004L;
constexpr uint64_t TILING_KEY_DIRECT = 1002L;
// Direct SIMT write is routed for small outputs only; above this the DMA Write-Once paths
// win because they move the output through MTE3 at memory bandwidth.
constexpr int64_t DIRECT_MAX_BYTES = 512 * 1024;

// Magic-number divisor for 32-bit unsigned division:
//   q / divisor == (__umulhi(q, low32(pack)) + q) >> high32(pack)
static uint64_t PackDivisor(uint64_t divisor)
{
    uint32_t shift = 0;
    while ((1ULL << shift) < divisor) {
        ++shift;
    }
    uint32_t magic = static_cast<uint32_t>((((1ULL << shift) - divisor) << 32) / divisor + 1);
    return (static_cast<uint64_t>(shift) << 32) | magic;
}
constexpr int64_t SIMT_DCACHE_SIZE = static_cast<int64_t>(58 * 1024);
constexpr uint32_t MAX_DIM_CNT = 8;
constexpr uint32_t X_MAX_DIM_CNT = 7;

ge::graphStatus OneHotTilingBase::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = reinterpret_cast<const OneHotCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context_, "compile info is null"), return ge::GRAPH_FAILED);
        aivNum_ = static_cast<int32_t>(compileInfoPtr->core_num);
        ubSize_ = compileInfoPtr->ub_size;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        aivNum_ = static_cast<int32_t>(ascendcPlatform.GetCoreNumAiv());
        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<int64_t>(ubSizePlatform);
    }
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus OneHotTilingBase::GetShapeAttrsInfo()
{
    opName_ = context_->GetNodeName();
    OP_CHECK_IF(!AnalyzeDtypeAndFormat() || !AnalyzeInputs() || !AnalyzeAttrs(),
                OP_LOGE(opName_, "fail to analyze context_ info"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus OneHotTilingBase::CalUbTilingData(void)
{
    uint64_t totalNeedSize = inputTotalDimNum_ * static_cast<uint64_t>(depth_);
    uint64_t totalMinUbLoop = Ops::Base::CeilDiv(totalNeedSize, static_cast<uint64_t>(MIN_UB_CAL_SIZE));
    if (totalMinUbLoop < static_cast<uint64_t>(aivNum_)) {
        tilingData_.set_offValueUsedCoreNum(totalMinUbLoop);
        tilingData_.set_offValuePerCoreCalSize(MIN_UB_CAL_SIZE);
        tilingData_.set_offValueHasTail(totalNeedSize % MIN_UB_CAL_SIZE != 0);
    } else {
        tilingData_.set_offValueUsedCoreNum(aivNum_);
        int64_t singleCoreCalSize = Ops::Base::FloorDiv(totalNeedSize, static_cast<uint64_t>(aivNum_));
        tilingData_.set_offValuePerCoreCalSize(singleCoreCalSize);
        tilingData_.set_offValueHasTail(totalNeedSize % aivNum_ != 0);
    }
    return ge::GRAPH_SUCCESS;
}
int64_t OneHotTilingBase::UbBytes() const { return ubSize_ - SIMT_DCACHE_SIZE; }

bool OneHotTilingBase::GetTilingArgs(TilingArgs& args, bool requiresUb)
{
    args.prefix = tilingData_.get_prefixDim();
    args.suffix = tilingData_.get_suffixDim();
    args.depth = depth_;
    args.indexElemSize = ge::GetSizeByDataType(indicesType);
    args.outputElemSize = ge::GetSizeByDataType(outputType);
    args.ubBytes = UbBytes();
    return args.prefix > 0 && args.suffix > 0 && args.depth > 0 && args.indexElemSize > 0 && args.outputElemSize > 0 &&
           (!requiresUb || args.ubBytes > 0);
}

// Axis-last Write-Once tiling (keys 1003/1004): depth>0 and one depth row fits UB.
// Prefer double buffering (1004) when two output tiles plus the x buffer fit UB; otherwise
// fall back to single buffering (1003). The fit check includes 32B alignment and the input
// buffer so borderline row widths cannot fail tiling.
ge::graphStatus OneHotTilingBase::CalTiledTilingData(void)
{
    TilingArgs args;
    if (!GetTilingArgs(args, true)) {
        OP_LOGE(context_->GetNodeName(), "invalid tiled tiling input.");
        return ge::GRAPH_FAILED;
    }
    const int64_t outputElemSize = args.outputElemSize;
    const int64_t indexElemSize = args.indexElemSize;
    const int64_t ubBytes = args.ubBytes;
    const int64_t depth = args.depth;
    int64_t rowNum = args.prefix * args.suffix;
    if (rowNum <= 0) {
        OP_LOGE(context_->GetNodeName(), "invalid tiled tiling input.");
        return ge::GRAPH_FAILED;
    }
    if (depth * outputElemSize > ubBytes) {
        OP_LOGE(context_->GetNodeName(), "depth exceeds UB buffer capacity.");
        return ge::GRAPH_FAILED;
    }
    int64_t usedCoreNum = std::min<int64_t>(static_cast<int64_t>(aivNum_), rowNum);
    if (usedCoreNum < 1) {
        OP_LOGE(context_->GetNodeName(), "no available core for tiled tiling.");
        return ge::GRAPH_FAILED;
    }
    int64_t perCoreRows = Ops::Base::CeilDiv(rowNum, usedCoreNum);
    const int64_t rowOutputBytes = depth * outputElemSize;
    int64_t chunkRows = 0;
    int64_t tileBytes = 0;
    int64_t inBytes = 0;
    bool doubleBuffer = false;
    bool fits = false;
    for (int32_t mode = 0; mode < 2 && !fits; ++mode) {
        const int64_t buffers = (mode == 0) ? 2 : 1;
        int64_t maxChunkRows = ubBytes / (buffers * rowOutputBytes + indexElemSize);
        if (maxChunkRows < 1) {
            maxChunkRows = 1;
        }
        int64_t tBytes = 0;
        int64_t iBytes = 0;
        bool ok = false;
        for (int32_t iter = 0; iter < 8 && maxChunkRows >= 1; ++iter) {
            tBytes = (maxChunkRows * rowOutputBytes + 31) / 32 * 32;
            iBytes = (maxChunkRows * indexElemSize + 31) / 32 * 32;
            if (buffers * tBytes + iBytes <= ubBytes) {
                ok = true;
                break;
            }
            int64_t avail = ubBytes - iBytes;
            if (avail < buffers * rowOutputBytes) {
                break;
            }
            int64_t next = avail / (buffers * rowOutputBytes);
            if (next >= maxChunkRows) {
                next = maxChunkRows - 1;
            }
            if (next < 1) {
                break;
            }
            maxChunkRows = next;
        }
        if (!ok) {
            continue;
        }
        int64_t rows = std::min<int64_t>(maxChunkRows, perCoreRows);
        tBytes = (rows * rowOutputBytes + 31) / 32 * 32;
        iBytes = (rows * indexElemSize + 31) / 32 * 32;
        if (buffers * tBytes + iBytes > ubBytes) {
            continue;
        }
        chunkRows = rows;
        tileBytes = tBytes;
        inBytes = iBytes;
        doubleBuffer = (buffers == 2);
        fits = true;
    }
    if (!fits) {
        OP_LOGE(context_->GetNodeName(), "no UB chunk fits with input buffer.");
        return ge::GRAPH_FAILED;
    }
    tiledDoubleBuffer_ = doubleBuffer;
    tilingData_.set_tiledUsedCoreNum(static_cast<int32_t>(usedCoreNum));
    tilingData_.set_tiledPerCoreRows(perCoreRows);
    tilingData_.set_tiledChunkRows(chunkRows);
    tilingData_.set_tiledTileBytes(tileBytes);
    tilingData_.set_tiledInBytes(inBytes);
    tilingData_.set_tiledDepth(depth);
    return ge::GRAPH_SUCCESS;
}

// Direct SIMT compute-and-write tiling for key 1002. The output is split into `span`
// contiguous elements per core (span aligned so every core gets a whole number of aligned
// blocks), and each SIMT thread computes one element (or an adjacent pair when depth is even
// and the output is 32 bit or narrower).
ge::graphStatus OneHotTilingBase::CalDirectTiling(void)
{
    TilingArgs args;
    if (!GetTilingArgs(args, false)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t indexElemSize = args.indexElemSize;
    const int64_t outputElemSize = args.outputElemSize;
    const int64_t prefix = args.prefix;
    const int64_t suffix = args.suffix;
    const int64_t depth = args.depth;
    if (prefix > INT32_MAX / suffix) {
        return ge::GRAPH_FAILED;
    }
    int64_t ps = prefix * suffix;
    if (depth > INT32_MAX || ps > INT32_MAX / depth) {
        return ge::GRAPH_FAILED;
    }
    int64_t elements = ps * depth;
    int64_t limit = INT32_MAX / std::max(indexElemSize, outputElemSize);
    if (elements <= 0 || elements > limit) {
        return ge::GRAPH_FAILED;
    }
    bool pair = (suffix == 1) && ((depth % 2) == 0) && (outputElemSize <= 4);
    int64_t align = std::max<int64_t>(32, 128 / outputElemSize);
    int64_t spanFull = ((elements + static_cast<int64_t>(aivNum_) * align - 1) /
                        (static_cast<int64_t>(aivNum_) * align)) *
                       align;
    if (spanFull < 512) {
        spanFull = 512;
    }
    // Pair mode halves the task count (one task writes two adjacent outputs) and halves the
    // span as well, keeping the core count at the full grid instead of halving parallelism.
    int64_t tasks = pair ? (elements / 2) : elements;
    int64_t span = pair ? (spanFull / 2) : spanFull;
    if (span < 32) {
        span = 32;
    }
    int64_t blocks = (tasks + span - 1) / span;
    if (blocks > static_cast<int64_t>(aivNum_)) {
        // Keep the block count inside the grid (span rounding can push it just over).
        span = (tasks + static_cast<int64_t>(aivNum_) - 1) / static_cast<int64_t>(aivNum_);
        blocks = (tasks + span - 1) / span;
    }
    if (blocks < 1 || blocks > static_cast<int64_t>(aivNum_) || blocks > INT16_MAX) {
        return ge::GRAPH_FAILED;
    }
    tilingData_.set_dirUsedCoreNum(static_cast<int32_t>(blocks));
    tilingData_.set_dirSpan(span);
    tilingData_.set_dirTotal(tasks);
    tilingData_.set_dirDepth(depth);
    tilingData_.set_dirPair(pair ? 1 : 0);
    tilingData_.set_dirDepthMagic(static_cast<int64_t>(PackDivisor(static_cast<uint64_t>(depth))));
    tilingData_.set_dirSuffixMagic(static_cast<int64_t>(PackDivisor(static_cast<uint64_t>(suffix))));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus OneHotTilingBase::GetTilingParam(void)
{
    uint32_t blockFactor = MIN_FACTOR;
    uint32_t aivCoreNum = 1;
    uint16_t hasTail = 0;
    if (inputTotalDimNum_ <= MIN_FACTOR) {
        // use one core
        blockFactor = inputTotalDimNum_;
        aivCoreNum = 1U;
        hasTail = 0U;
    } else if (inputTotalDimNum_ <= static_cast<uint64_t>(aivNum_ * MIN_FACTOR)) {
        // use part of cores
        blockFactor = MIN_FACTOR;
        aivCoreNum = Ops::Base::CeilDiv(inputTotalDimNum_, static_cast<uint64_t>(MIN_FACTOR));
        if (inputTotalDimNum_ % MIN_FACTOR == 0) {
            hasTail = 0U;
        } else {
            hasTail = 1U;
        }
    } else {
        // use all cores
        aivCoreNum = static_cast<uint32_t>(aivNum_);
        blockFactor = Ops::Base::FloorDiv(inputTotalDimNum_, static_cast<uint64_t>(aivNum_));
        hasTail = (inputTotalDimNum_ % aivNum_ != 0) ? 1U : 0U;
    }
    tilingData_.set_usedCoreNum(aivCoreNum);
    tilingData_.set_perCoreCalSize(blockFactor);
    tilingData_.set_hasTail(hasTail);
    tilingData_.set_coreNum(aivNum_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GetShapes() { return ge::GRAPH_SUCCESS; }

ge::graphStatus OneHotTilingBase::MergeDims()
{
    int32_t dimNum = inputOriginShape.GetDimNum();
    int32_t tmpAbsAxis = axis_ == -1 ? dimNum : axis_;
    if (tmpAbsAxis < 0 || tmpAbsAxis > dimNum) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "axis", std::to_string(axis_).c_str(),
                                  "within the range [-1, the shape dim of x]");
        return ge::GRAPH_FAILED;
    }
    // Merge to 2D Shape(prefixdim, suffixdim)
    int64_t prefixDim = 1;
    int64_t suffixDim = 1;
    int32_t idx = 0;
    while (idx < tmpAbsAxis) {
        if (inputOriginShape[idx] != 0) {
            prefixDim *= inputOriginShape[idx];
        }
        idx++;
    }
    while (idx < dimNum) {
        if (inputOriginShape[idx] != 0) {
            suffixDim *= inputOriginShape[idx];
        }
        idx++;
    }
    tilingData_.set_prefixDim(prefixDim);
    tilingData_.set_suffixDim(suffixDim);
    inputTotalDimNum_ = static_cast<uint64_t>(prefixDim * suffixDim);
    return ge::GRAPH_SUCCESS;
}

// Routing table (first applicable key wins):
//   1002 Direct         : output <= 512KB, not a wide axis-0 slab
//   1003/1004 WriteOnce : axis-last, depth > 0, depth row fits UB
//                         1004 when two tiles + x buffer fit UB, 1003 otherwise
//   1001 WithUb         : fallback, depth > 3 and output > 1024 elements
//   1000 WithoutUb      : otherwise
bool OneHotTilingBase::CanUseDirect(bool isWideAxis0, uint64_t outputBytes, int64_t outputElemSize) const
{
    return !isWideAxis0 && depth_ > 0 && outputElemSize > 0 && outputBytes > 0 &&
           outputBytes <= static_cast<uint64_t>(DIRECT_MAX_BYTES);
}

bool OneHotTilingBase::CanUseAxisLastWriteOnce(bool isAxisLast, int64_t outputElemSize) const
{
    return isAxisLast && depth_ > 0 && outputElemSize > 0 && depth_ * outputElemSize + 64 <= UbBytes() &&
           inputTotalDimNum_ > 0 && inputTotalDimNum_ * static_cast<uint64_t>(depth_) > TOTALSIZE_THRESHHOLD;
}

// Fallback to the original kernels: 1001 (UB fill + sparse patch) when the output is large
// enough to benefit from UB initialization, otherwise 1000 (plain SIMT without UB).
ge::graphStatus OneHotTilingBase::RouteLegacy()
{
    if (depth_ > DEPTH_THRESHHOLD && inputTotalDimNum_ * static_cast<uint64_t>(depth_) > TOTALSIZE_THRESHHOLD) {
        if (CalUbTilingData() != ge::GRAPH_SUCCESS) {
            OP_LOGE(context_->GetNodeName(), "CalUbTiling failed.");
            return ge::GRAPH_FAILED;
        }
        isUsedUbInit_ = true;
    } else {
        tilingData_.set_offValueUsedCoreNum(0);
        isUsedUbInit_ = false;
    }
    if (GetTilingParam() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "Get TilingParam failed!.");
        return ge::GRAPH_FAILED;
    }
    tilingData_.set_ubSize(UbBytes());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus OneHotTilingBase::DoOpTiling()
{
    if (MergeDims() != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_->GetNodeName(), "MergeDims failed.");
        return ge::GRAPH_FAILED;
    }
    int64_t outputElemSize = ge::GetSizeByDataType(outputType);
    int32_t dimNum = static_cast<int32_t>(inputOriginShape.GetDimNum());
    // axis == rank has the same merged shape as axis == -1 (prefixDim = N, suffixDim = 1).
    // A middle axis whose trailing dims are all 1 also merges to suffixDim == 1 and has the
    // same contiguous [P, D] layout, so treat it as axis-last as well.
    bool isAxisLast = (axis_ == -1) || (axis_ == dimNum) || (tilingData_.get_suffixDim() == 1);
    bool isAxisMiddle = !isAxisLast;
    uint64_t totalElements = (depth_ > 0 && inputTotalDimNum_ <= UINT64_MAX / static_cast<uint64_t>(depth_)) ?
                                 inputTotalDimNum_ * static_cast<uint64_t>(depth_) :
                                 UINT64_MAX;
    uint64_t outputBytes = (outputElemSize > 0 && totalElements <= UINT64_MAX / static_cast<uint64_t>(outputElemSize)) ?
                               totalElements * static_cast<uint64_t>(outputElemSize) :
                               UINT64_MAX;
    // Wide axis-0 slabs (one prefix row, long suffix, depth >= 32) would re-read the label
    // for every output element in a direct write, so keep them on the original dense-fill path.
    bool isWideAxis0 = isAxisMiddle && tilingData_.get_prefixDim() == 1 && tilingData_.get_suffixDim() >= 4096 &&
                       depth_ >= 32;

    if (CanUseDirect(isWideAxis0, outputBytes, outputElemSize) && CalDirectTiling() == ge::GRAPH_SUCCESS) {
        isDirect_ = true;
        tilingData_.set_ubSize(UbBytes());
        return ge::GRAPH_SUCCESS;
    }
    if (CanUseAxisLastWriteOnce(isAxisLast, outputElemSize) && CalTiledTilingData() == ge::GRAPH_SUCCESS) {
        if (tiledDoubleBuffer_) {
            isDoubleBuffer_ = true;
        } else {
            isWriteOnce_ = true;
        }
        tilingData_.set_ubSize(UbBytes());
        return ge::GRAPH_SUCCESS;
    }
    return RouteLegacy();
}
ge::graphStatus OneHotTilingBase::PostTiling()
{
    uint64_t tilingKey = GetTilingKey();
    int32_t blockDim = std::max(tilingData_.get_usedCoreNum(), tilingData_.get_offValueUsedCoreNum());
    if (tilingKey == TILING_KEY_DIRECT) {
        blockDim = tilingData_.get_dirUsedCoreNum();
    } else if (tilingKey == TILING_KEY_WRITE_ONCE || tilingKey == TILING_KEY_DOUBLE_BUFFER) {
        blockDim = tilingData_.get_tiledUsedCoreNum();
    }
    context_->SetBlockDim(blockDim);
    context_->SetTilingKey(tilingKey);
    if (tilingKey == TILING_KEY_WRITE_ONCE || tilingKey == TILING_KEY_DOUBLE_BUFFER) {
        context_->SetLocalMemorySize(UbBytes());
    } else if (tilingKey == TILING_KEY_WITH_UB) {
        context_->SetLocalMemorySize(UbBytes());
        context_->SetScheduleMode(1); // 设置为batch mode模式，所有核同时启动
    }
    OP_LOGD(context_->GetNodeName(), "Get TilingParam TilingKey:%ld.", GetTilingKey());
    size_t* workspaces = context_->GetWorkspaceSizes(1); // set workspace
    workspaces[0] = workspaceSize_;
    tilingData_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData_.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus OneHotTilingBase::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }
ge::graphStatus OneHotTilingBase::GetWorkspaceSize()
{
    // set workspace
    workspaceSize_ = DEFAULT_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}
uint64_t OneHotTilingBase::GetTilingKey() const
{
    if (isDirect_) {
        return TILING_KEY_DIRECT;
    }
    if (isDoubleBuffer_) {
        return TILING_KEY_DOUBLE_BUFFER;
    }
    if (isWriteOnce_) {
        return TILING_KEY_WRITE_ONCE;
    }
    return isUsedUbInit_ ? TILING_KEY_WITH_UB : TILING_KEY_WITHOUT_UB;
}
bool OneHotTilingBase::AnalyzeDtypeAndFormat()
{
    auto indicesTypePtr = context_->GetInputDesc(INPUT_X_IDX);
    OP_CHECK_IF(indicesTypePtr == nullptr, OP_LOGE(context_, "Input x's desc is nullptr."), return false);
    indicesType = indicesTypePtr->GetDataType();
    auto depthTypePtr = context_->GetInputDesc(INPUT_DEPTH_IDX);
    OP_CHECK_IF(depthTypePtr == nullptr, OP_LOGE(context_, "Input depth's desc is nullptr."), return false);
    depthType = depthTypePtr->GetDataType();
    auto onValueTypePtr = context_->GetInputDesc(INPUT_ON_VALUE_IDX);
    OP_CHECK_IF(onValueTypePtr == nullptr, OP_LOGE(context_, "Input on_value's desc is nullptr."), return false);
    onValueType = onValueTypePtr->GetDataType();
    auto offValueTypePtr = context_->GetInputDesc(INPUT_OFF_VALUE_IDX);
    OP_CHECK_IF(offValueTypePtr == nullptr, OP_LOGE(context_, "Input off_value's desc is nullptr."), return false);
    offValueType = offValueTypePtr->GetDataType();
    auto outputPtr = context_->GetOutputDesc(OUTPUT_IDX);
    OP_CHECK_IF(outputPtr == nullptr, OP_LOGE(context_, "Output's desc is nullptr."), return false);
    outputType = outputPtr->GetDataType();
    OP_CHECK_IF(indicesType != ge::DT_INT32 && indicesType != ge::DT_INT64 && indicesType != ge::DT_UINT8,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", Ops::Base::ToString(indicesType).c_str(),
                                          "uint8, int32 or int64"),
                return false);
    OP_CHECK_IF(depthType != ge::DT_INT32 && depthType != ge::DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "depth", Ops::Base::ToString(depthType).c_str(),
                                          "int32 or int64"),
                return false);
    OP_CHECK_IF(((onValueType != offValueType) ||
                 (onValueType != ge::DT_FLOAT16 && onValueType != ge::DT_FLOAT && onValueType != ge::DT_INT32 &&
                  onValueType != ge::DT_INT64 && onValueType != ge::DT_INT8 && onValueType != ge::DT_UINT8)),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context_->GetNodeName(), "on_value and off_value",
                    (Ops::Base::ToString(onValueType) + " and " + Ops::Base::ToString(offValueType)).c_str(),
                    "The dtypes of on_value and off_value must be the same, and must be float16, float, int32, int64, "
                    "int8 or uint8"),
                return false);
    OP_CHECK_IF((outputType != onValueType),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                    context_->GetNodeName(), "y and on_value",
                    (Ops::Base::ToString(outputType) + " and " + Ops::Base::ToString(onValueType)).c_str(),
                    "The dtypes of y and on_value must be the same"),
                return false);
    return true;
}
bool OneHotTilingBase::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE(context_, "attrs is nullptr!"), return false);
    const auto axis = attrs->GetAttrPointer<int32_t>(ATTR_AXIS_IDX);
    OP_CHECK_IF(axis == nullptr, OP_LOGE(context_, "axis is nullptr!"), return false);
    axis_ = *axis;

    if (axis_ > static_cast<int32_t>(inputOriginShape.GetDimNum()) || (axis_ < 0 && axis_ != -1)) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "axis", std::to_string(axis_).c_str(),
                                  "within the range [-1, input x's dim size]");
        return false;
    }
    if (axis_ < 0 && axis_ != -1) {
        OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "axis", std::to_string(axis_).c_str(),
                                  "greater than or equal to -1");
        return false;
    }
    return true;
}

bool OneHotTilingBase::AnalyzeInputs()
{
    auto indicesShapePtr = context_->GetInputShape(INPUT_X_IDX);
    OP_CHECK_IF(indicesShapePtr == nullptr, OP_LOGE(context_, "Input x's shape is nullptr."), return false);
    auto depthTypePtr = context_->GetInputDesc(INPUT_DEPTH_IDX);
    auto depthDType = depthTypePtr->GetDataType();
    auto depthTensor = context_->GetInputTensor(INPUT_DEPTH_IDX);
    if (depthDType == ge::DT_INT32) {
        if (depthTensor->GetData<int32_t>() == nullptr) {
            OP_LOGE(context_->GetNodeName(), "depth data is nullptr");
            return false;
        }
        depth_ = static_cast<int64_t>(*(depthTensor->GetData<int32_t>()));
    } else if (depthDType == ge::DT_INT64) {
        if (depthTensor->GetData<int64_t>() == nullptr) {
            OP_LOGE(context_->GetNodeName(), "depth data is nullptr");
            return false;
        }
        depth_ = static_cast<int64_t>(*(depthTensor->GetData<int64_t>()));
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "depth", Ops::Base::ToString(depthDType).c_str(),
                                  "int32 or int64");
        return false;
    }
    auto depthShapePtr = context_->GetInputShape(INPUT_DEPTH_IDX);
    OP_CHECK_IF(depthShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "Input depth's shape is nullptr."),
                return false);
    auto onValueShapePtr = context_->GetInputShape(INPUT_ON_VALUE_IDX);
    OP_CHECK_IF(onValueShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "Input on_value's shape is nullptr."),
                return false);
    auto offValueShapePtr = context_->GetInputShape(INPUT_OFF_VALUE_IDX);
    OP_CHECK_IF(offValueShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "Input off_value's shape is nullptr."),
                return false);
    auto outShapePtr = context_->GetOutputShape(OUTPUT_IDX);
    OP_CHECK_IF(outShapePtr == nullptr, OP_LOGE(context_->GetNodeName(), "Output's shape is nullptr."), return false);
    inputOriginShape = Ops::Base::EnsureNotScalar(indicesShapePtr->GetOriginShape());
    OP_CHECK_IF(
        (inputOriginShape.GetDimNum() > X_MAX_DIM_CNT),
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x", std::to_string(inputOriginShape.GetDimNum()).c_str(),
                                     "less than or equal to 7"),
        return false);
    auto outShape = Ops::Base::EnsureNotScalar(outShapePtr->GetOriginShape());

    auto depthShape = Ops::Base::EnsureNotScalar(depthShapePtr->GetOriginShape());

    auto onValueShape = Ops::Base::EnsureNotScalar(onValueShapePtr->GetOriginShape());

    auto offValueShape = Ops::Base::EnsureNotScalar(offValueShapePtr->GetOriginShape());

    return CheckSingleShape(outShape, "Output") && CheckSingleShape(depthShape, "Input depth") &&
           CheckSingleShape(onValueShape, "Input on_value") && CheckSingleShape(offValueShape, "Input off_value");
}

bool OneHotTilingBase::CheckSingleShape(const gert::Shape& shape, const string name) const
{
    OP_CHECK_IF((shape.GetDimNum() > MAX_DIM_CNT),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), name, std::to_string(shape.GetDimNum()),
                    "The shape dims of " + name + " must be less than or equal to " + std::to_string(MAX_DIM_CNT)),
                return false);
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        OP_CHECK_IF(shape.GetDim(i) <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), name, Ops::Base::ToString(shape),
                                                          "All axes of " + name + " must be a positive number"),
                    return false);
    }
    return true;
}

ge::graphStatus OneHotTilingForAscendC(gert::TilingContext* context)
{
    optiling::OneHotTilingBase tilingInstance(context);
    return tilingInstance.DoTiling();
}
} // namespace optiling
