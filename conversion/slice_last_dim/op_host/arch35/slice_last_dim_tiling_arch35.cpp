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
#include "conversion/slice_last_dim/op_kernel/arch35/slice_last_dim_tiling_data.h"
#include "conversion/slice_last_dim/op_kernel/arch35/slice_last_dim_tiling_key.h"
#include "platform/platform_ascendc.h"
#include "op_host/util/platform_util.h"
#include "op_host/util/math_util.h"

namespace optiling {

static constexpr size_t INPUT_IDX_X = 0;
static constexpr size_t MAX_RANK = 8;
static constexpr uint32_t MAX_BUFFER_SIZE = 120 * 1024;
static constexpr uint32_t BUFFER_NUM = 2;
static constexpr double MIN_CORE_UTIL_RATIO = 0.8;
// DataCopyPad blockCount field is uint16_t; hardware limit is 4095.
static constexpr uint32_t MAX_BLOCK_COUNT = 4095;
// NdDma loopSrcStride is documented as uint64 in [0, 2^40); the kernel hands stride over to
// loopSrcStride[0] unchanged, so reject anything at or beyond the bound at the tiling entry.
static constexpr int64_t MAX_STRIDE = static_cast<int64_t>(1) << 40;

class SliceLastDimTiling {
public:
    explicit SliceLastDimTiling(gert::TilingContext* context) : context_(context) {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetSocInfo();
    ge::graphStatus GetParams();
    ge::graphStatus ComputeAndSetTiling();

    void InitElementSizes();
    void DoCacheLineTiling(int64_t alignedLast, int32_t& startAxis, int64_t& clInnerProduct, int64_t& minUbFactor,
                           int64_t& outerProduct);
    void DoTilingSearch(int64_t alignedLast, int32_t startAxis, int64_t minUbFactor, int64_t clInnerProduct,
                        int64_t outerProduct);
    ge::graphStatus SetTilingData();

    gert::TilingContext* context_;
    uint32_t ubSize_{0};
    uint32_t coreNum_{0};
    uint32_t ubBlockSize_{0};
    uint32_t cacheLineSize_{0};

    int64_t inShape_[MAX_RANK]{0};
    int64_t rank_{0};
    int64_t start_{0};
    int64_t end_{0};
    int64_t stride_{1};
    int32_t dSize_{0};

    int64_t outerSize_{0};
    int64_t lastDimIn_{0};
    int64_t lastDimOut_{0};

    uint32_t bufferSize_{0};
    uint32_t bufferSizeElements_{0};
    uint32_t ubBlockElements_{0};
    uint32_t cacheLineElements_{0};

    uint8_t ubAxis_{0};
    uint32_t ubFactor_{0};
    uint64_t totalCount_{0};
    uint64_t perCoreCount_{0};
    uint8_t copyMode_{0};
};

ge::graphStatus SliceLastDimTiling::GetSocInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(
        (coreNum_ == 0U),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "coreNum", std::to_string(coreNum_).c_str(),
                                              "The core num must be positive."),
        return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF((ubSize == 0U),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "ubSize", std::to_string(ubSize).c_str(),
                                                      "Failed to get ub size, ub size must be positive."),
                return ge::GRAPH_FAILED);
    ubSize_ = static_cast<uint32_t>(ubSize);
    cacheLineSize_ = Ops::Base::GetCacheLineSize(context_);
    OP_CHECK_IF((cacheLineSize_ == 0U),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "cacheLineSize", std::to_string(cacheLineSize_).c_str(),
                    "Failed to get cache line size, cache line size must be positive."),
                return ge::GRAPH_FAILED);
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF((ubBlockSize_ == 0U),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "ubBlockSize",
                                                      std::to_string(ubBlockSize_).c_str(),
                                                      "Failed to get block size, block size must be positive."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SliceLastDimTiling::GetParams()
{
    auto inputValueDesc = context_->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputValueDesc);
    auto inputDataType = inputValueDesc->GetDataType();
    // Whitelist matches the op definition (def baseDataType). The previous size-only check let
    // non-whitelist dtypes with a positive byte size (e.g. bool, complex128) reach the kernel.
    OP_CHECK_IF(
        inputDataType != ge::DT_INT8 && inputDataType != ge::DT_INT16 && inputDataType != ge::DT_INT32 &&
            inputDataType != ge::DT_INT64 && inputDataType != ge::DT_FLOAT16 && inputDataType != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            context_->GetNodeName(), "x", Ops::Base::ToString(inputDataType).c_str(),
            "The dtype of x must be within the range [DT_INT8, DT_INT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT]."),
        return ge::GRAPH_FAILED);
    dSize_ = ge::GetSizeByDataType(inputDataType);
    OP_CHECK_IF(dSize_ <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dSize", std::to_string(dSize_).c_str(),
                                                      "The data type size must be positive."),
                return ge::GRAPH_FAILED);

    auto xInputShape = context_->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputShape);
    auto xShape = xInputShape->GetStorageShape();
    rank_ = static_cast<int64_t>(xShape.GetDimNum());
    OP_CHECK_IF(rank_ < 1 || rank_ > static_cast<int64_t>(MAX_RANK),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(rank_).c_str(),
                                                         "The shape dim of x must be in [1, 8]."),
                return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < rank_; ++i) {
        inShape_[i] = xShape.GetDim(i);
    }

    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto startPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, startPtr);
    start_ = *startPtr;

    auto endPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, endPtr);
    end_ = *endPtr;

    auto stridePtr = attrs->GetAttrPointer<int64_t>(2);
    if (stridePtr != nullptr) {
        stride_ = *stridePtr;
    } else {
        stride_ = 1;
    }
    OP_CHECK_IF(
        stride_ < 1,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "stride", std::to_string(stride_).c_str(),
                                              "The value of stride must be >= 1."),
        return ge::GRAPH_FAILED);

    lastDimIn_ = inShape_[rank_ - 1];
    // Negative indices count from the end of the last dim (start_ += lastDimIn_ / end_ += lastDimIn_).
    // Compare before adding so that the normalization never overflows, and clamp both start_ and
    // end_ to [0, lastDimIn_] afterwards. This keeps (end_ - start_) within [-lastDimIn_, lastDimIn_]
    // so the CeilDiv below is free of signed overflow, mirroring the Infershape entry exactly.
    if (start_ < 0 && start_ >= -lastDimIn_) {
        start_ += lastDimIn_;
    }
    if (end_ < 0 && end_ >= -lastDimIn_) {
        end_ += lastDimIn_;
    }
    if (start_ < 0) {
        start_ = 0;
    }
    if (start_ > lastDimIn_) {
        start_ = lastDimIn_;
    }
    if (end_ < 0) {
        end_ = 0;
    }
    if (end_ > lastDimIn_) {
        end_ = lastDimIn_;
    }

    lastDimOut_ = Ops::Base::CeilDiv(end_ - start_, stride_);
    if (lastDimOut_ < 0) {
        lastDimOut_ = 0;
    }

    outerSize_ = 1;
    for (int64_t i = 0; i < rank_ - 1; ++i) {
        outerSize_ *= inShape_[i];
    }

    // The stride upper bound guards the strided NdDma copy only (loopSrcStride doc range [0, 2^40)):
    // a degenerate output (outerSize_ == 0 || lastDimOut_ == 0) never reaches the DMA, so an
    // oversized stride is inert there and must not reject otherwise-valid empty-output calls.
    OP_CHECK_IF(
        stride_ >= MAX_STRIDE && outerSize_ > 0 && lastDimOut_ > 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "stride", std::to_string(stride_).c_str(),
                                              "The value of stride must be < 2^40 (NdDma loopSrcStride limit)."),
        return ge::GRAPH_FAILED);

    copyMode_ = (stride_ == 1) ? SLICE_LAST_DIM_COPY_MODE_CONTINUOUS : SLICE_LAST_DIM_COPY_MODE_STRIDED;

    return ge::GRAPH_SUCCESS;
}

void SliceLastDimTiling::InitElementSizes()
{
    bufferSize_ = std::min(ubSize_ / BUFFER_NUM, MAX_BUFFER_SIZE);
    bufferSizeElements_ = bufferSize_ / static_cast<uint32_t>(dSize_);
    ubBlockElements_ = ubBlockSize_ / static_cast<uint32_t>(dSize_);
    cacheLineElements_ = cacheLineSize_ / static_cast<uint32_t>(dSize_);
}

void SliceLastDimTiling::DoCacheLineTiling(int64_t alignedLast, int32_t& startAxis, int64_t& clInnerProduct,
                                           int64_t& minUbFactor, int64_t& outerProduct)
{
    int64_t outShape[2];
    outShape[0] = outerSize_;
    outShape[1] = lastDimOut_;

    startAxis = 1;
    clInnerProduct = 1;
    for (int32_t ax = 1; ax >= 0; --ax) {
        int64_t dimSize = (ax == 1) ? alignedLast : outShape[ax];
        if (dimSize * clInnerProduct >= static_cast<int64_t>(cacheLineElements_)) {
            startAxis = ax;
            break;
        }
        clInnerProduct *= dimSize;
    }

    int64_t startAxisStep = (startAxis == 1) ? static_cast<int64_t>(ubBlockElements_) : 1;
    int64_t clMinFactor = Ops::Base::CeilDiv(static_cast<int64_t>(cacheLineElements_), clInnerProduct);
    minUbFactor = Ops::Base::CeilAlign(std::max(startAxisStep, clMinFactor), startAxisStep);

    outerProduct = 1;
    for (int32_t ax = 0; ax < startAxis; ++ax) {
        outerProduct *= outShape[ax];
    }
}

void SliceLastDimTiling::DoTilingSearch(int64_t alignedLast, int32_t startAxis, int64_t minUbFactor,
                                        int64_t clInnerProduct, int64_t outerProduct)
{
    int64_t outShape[2];
    outShape[0] = outerSize_;
    outShape[1] = lastDimOut_;

    uint8_t bestAxis = 0;
    uint32_t bestFactor = 1;
    uint64_t bestTotalCount = 1;
    uint64_t bestRealCore = 0;

    int64_t cumInnerProduct = clInnerProduct;
    for (int32_t ax = startAxis; ax >= 0; --ax) {
        int64_t dimSize = (ax == 1) ? alignedLast : outShape[ax];
        int64_t step = (ax == 1) ? static_cast<int64_t>(ubBlockElements_) : 1;
        int64_t factorStart = (ax == startAxis) ? minUbFactor : step;

        for (int64_t factor = factorStart; factor <= dimSize; factor += step) {
            int64_t blockSize = factor * cumInnerProduct;
            if (blockSize > static_cast<int64_t>(bufferSizeElements_)) {
                break;
            }
            // DataCopyPad blockCount is uint16_t with hardware limit 4095.
            // Only ax==0 uses blockCount = rowCount = min(factor, dimSize); ax==1 paths use
            // blockCount=1, so the check is only needed for ax==0.
            if (ax == 0 && factor > static_cast<int64_t>(MAX_BLOCK_COUNT)) {
                break;
            }
            uint64_t tc = static_cast<uint64_t>(outerProduct * Ops::Base::CeilDiv(dimSize, factor));
            uint64_t pcc = Ops::Base::CeilDiv(tc, static_cast<uint64_t>(coreNum_));
            uint64_t rcn = Ops::Base::CeilDiv(tc, pcc);

            if (static_cast<double>(rcn) >= static_cast<double>(coreNum_) * MIN_CORE_UTIL_RATIO || rcn > bestRealCore) {
                bestAxis = static_cast<uint8_t>(ax);
                bestFactor = static_cast<uint32_t>(factor);
                bestTotalCount = tc;
                if (rcn > bestRealCore) {
                    bestRealCore = rcn;
                }
            }
        }

        if (ax > 0) {
            outerProduct /= outShape[ax - 1];
            cumInnerProduct *= dimSize;
        }
    }

    ubAxis_ = bestAxis;
    ubFactor_ = bestFactor;
    totalCount_ = bestTotalCount;
}

ge::graphStatus SliceLastDimTiling::SetTilingData()
{
    perCoreCount_ = Ops::Base::CeilDiv(totalCount_, static_cast<uint64_t>(coreNum_));
    // Degenerate output keeps a single launch block: with totalCount_ == 0 the kernel
    // early-returns before consuming perCoreCount, while CeilDiv(0, 0) would report 0 blocks.
    uint64_t realCoreNum = (totalCount_ == 0U) ? 1U : Ops::Base::CeilDiv(totalCount_, perCoreCount_);

    OP_LOGI(context_,
            "SliceLastDim tiling: copyMode=%u ubAxis=%u ubFactor=%u totalCount=%lu perCoreCount=%lu realCoreNum=%lu",
            copyMode_, ubAxis_, ubFactor_, totalCount_, perCoreCount_, realCoreNum);

    auto tilingData = context_->GetTilingData<SliceLastDimTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    tilingData->outerSize = outerSize_;
    tilingData->lastDimIn = lastDimIn_;
    tilingData->lastDimOut = lastDimOut_;
    tilingData->start = start_;
    tilingData->stride = stride_;
    tilingData->totalCount = totalCount_;
    tilingData->perCoreCount = perCoreCount_;
    tilingData->ubFactor = ubFactor_;
    tilingData->bufferSize = bufferSize_;

    context_->SetTilingKey(GET_TPL_TILING_KEY(copyMode_, ubAxis_));
    context_->SetBlockDim(realCoreNum);

    OP_LOGI(context_,
            "SliceLastDim tilingData: outerSize=%ld lastDimIn=%ld lastDimOut=%ld start=%ld stride=%ld "
            "totalCount=%lu perCoreCount=%lu ubFactor=%u bufferSize=%u",
            tilingData->outerSize, tilingData->lastDimIn, tilingData->lastDimOut, tilingData->start, tilingData->stride,
            tilingData->totalCount, tilingData->perCoreCount, tilingData->ubFactor, tilingData->bufferSize);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SliceLastDimTiling::ComputeAndSetTiling()
{
    InitElementSizes();

    // Degenerate-output shortcut: outerSize_ == 0 (a non-last dim is zero) or lastDimOut_ == 0
    // (an empty slice, e.g. end <= start) leaves nothing to move, and the kernel already
    // early-returns on exactly these two fields. The search below assumes both output axes are
    // positive: outerSize_ == 0 turns the trailing `outerProduct /= outShape[ax - 1]` into a
    // 0/0 division (SIGFPE), and lastDimOut_ == 0 keeps the ax=0 factor loop exit condition
    // unreachable (an O(outerSize) spin). Skip the search and emit a minimal valid tiling:
    // one block with zero total count, real outer/last-dim fields and a valid bufferSize.
    if (outerSize_ == 0 || lastDimOut_ == 0) {
        ubAxis_ = SLICE_LAST_DIM_UB_AXIS_0;
        ubFactor_ = 1;
        totalCount_ = 0;
        return SetTilingData();
    }

    // Contiguous fast path: when the selected elements form a contiguous block in GM
    // (no gap between rows, no element skipped within a row), the kernel can use a
    // simple 1D copy instead of NdDma + DataCopyPad with 32-byte UB padding.
    // Condition: lastDimIn == lastDimOut (no gap between rows) AND
    //            (stride == 1 (no element skipped) OR lastDimOut == 1 (trivially contiguous)).
    // A fast path that moves full rows in one transfer is only legal when one row fits
    // inside a single buffer; otherwise fall through to the axis-split search below,
    // which streams the last dim in blocks that always fit.
    int64_t rowBytes = lastDimOut_ * static_cast<int64_t>(dSize_);
    bool contiguous = (lastDimIn_ == lastDimOut_ && (stride_ == 1 || lastDimOut_ == 1)) &&
                      (rowBytes <= static_cast<int64_t>(bufferSize_));
    if (contiguous) {
        copyMode_ = SLICE_LAST_DIM_COPY_MODE_MEMCPY;
        ubAxis_ = SLICE_LAST_DIM_UB_AXIS_0;
        // Elements per block: bufferSize / sizeof(T), no padding.
        int64_t elemsPerBlock = static_cast<int64_t>(bufferSizeElements_);
        // Rows per block: elemsPerBlock / lastDimOut.
        int64_t ubFactor = elemsPerBlock / lastDimOut_;
        // Ensure at least one row per block.
        ubFactor = std::max(ubFactor, static_cast<int64_t>(1));
        // Cap by outerSize to avoid zero-padded blocks.
        ubFactor = std::min(ubFactor, outerSize_);
        // Ensure good core utilization: if totalCount < coreNum, reduce ubFactor.
        int64_t minFactorForCores = Ops::Base::CeilDiv(outerSize_, static_cast<int64_t>(coreNum_));
        ubFactor = std::min(ubFactor, minFactorForCores);
        ubFactor_ = static_cast<uint32_t>(std::max(ubFactor, static_cast<int64_t>(1)));
        totalCount_ = static_cast<uint64_t>(Ops::Base::CeilDiv(outerSize_, static_cast<int64_t>(ubFactor_)));
        return SetTilingData();
    }

    // ReadFullRow fast path: when stride == 1 and lastDimIn > lastDimOut,
    // read full rows (lastDimIn elements) contiguously from GM to maximize cache
    // line utilization, then extract the selected elements in UB with a vector
    // Gather during copy-out. Beneficial when the output row is smaller than a
    // cache line (e.g. int8 lastDimOut=1: 1 useful byte out of 32 fetched).
    if (stride_ == 1 && lastDimIn_ > lastDimOut_ && lastDimOut_ == 1 &&
        lastDimOut_ * static_cast<int64_t>(dSize_) < static_cast<int64_t>(cacheLineSize_)) {
        // The Gather stage needs extra UB beyond the ping-pong data buffers
        // (SLICE_LAST_DIM_GATHER_SUB_ROWS uint32 offsets + the same number of output
        // elements, per buffer). Reserve that headroom before sizing the data chunks,
        // otherwise 64-bit dtypes overflow the UB budget (PREC-8).
        uint32_t gatherReserve = static_cast<uint32_t>(SLICE_LAST_DIM_GATHER_SUB_ROWS) *
                                 (static_cast<uint32_t>(sizeof(uint32_t)) + static_cast<uint32_t>(dSize_));
        uint32_t usableUb = (ubSize_ > gatherReserve) ? (ubSize_ - gatherReserve) : 0U;
        uint32_t gatherBufferSize = std::min(usableUb / BUFFER_NUM, MAX_BUFFER_SIZE);
        int64_t rowBytesIn = lastDimIn_ * static_cast<int64_t>(dSize_);
        // int8 Gather encodes byte offsets in a 16-bit window relative to the sub-chunk
        // base, so a single row wider than 64 KiB can never be gathered.
        bool gatherIndexable = (dSize_ != 1) ||
                               (rowBytesIn < static_cast<int64_t>(SLICE_LAST_DIM_GATHER_B8_WINDOW_BYTES));
        // The strided path already fetches a sector per row, while read-full-row streams
        // the whole row to produce one output element. Measured on 1M-row slices, the
        // sequential read wins for rows up to half a cache line (128B: 1.5x faster) and
        // loses at one cache line (256B: 1.25x slower), so gate on the sector size.
        bool rowNarrow = rowBytesIn * 2 <= static_cast<int64_t>(cacheLineSize_);
        // A single row must fit in one buffer, else the transfer would write past it.
        if (gatherIndexable && rowNarrow && rowBytesIn <= static_cast<int64_t>(gatherBufferSize)) {
            bufferSize_ = gatherBufferSize;
            bufferSizeElements_ = bufferSize_ / static_cast<uint32_t>(dSize_);
            copyMode_ = SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW;
            ubAxis_ = SLICE_LAST_DIM_UB_AXIS_0;
            // Chunk covers whole rows: ubFactor rows * lastDimIn elements must fit.
            int64_t elemsPerBlock = static_cast<int64_t>(bufferSizeElements_);
            int64_t ubFactor = elemsPerBlock / lastDimIn_;
            ubFactor = std::max(ubFactor, static_cast<int64_t>(1));
            ubFactor = std::min(ubFactor, outerSize_);
            int64_t minFactorForCores = Ops::Base::CeilDiv(outerSize_, static_cast<int64_t>(coreNum_));
            ubFactor = std::min(ubFactor, minFactorForCores);
            ubFactor_ = static_cast<uint32_t>(std::max(ubFactor, static_cast<int64_t>(1)));
            totalCount_ = static_cast<uint64_t>(Ops::Base::CeilDiv(outerSize_, static_cast<int64_t>(ubFactor_)));
            return SetTilingData();
        }
    }

    int64_t alignedLast = Ops::Base::CeilAlign(lastDimOut_, static_cast<int64_t>(ubBlockElements_));
    int32_t startAxis;
    int64_t clInnerProduct, minUbFactor, outerProduct;
    DoCacheLineTiling(alignedLast, startAxis, clInnerProduct, minUbFactor, outerProduct);

    DoTilingSearch(alignedLast, startAxis, minUbFactor, clInnerProduct, outerProduct);
    return SetTilingData();
}

ge::graphStatus SliceLastDimTiling::DoTiling()
{
    auto ret = GetSocInfo();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "SliceLastDim GetSocInfo failed; stage rc=%u", ret),
                return ret);
    ret = GetParams();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "SliceLastDim GetParams failed; stage rc=%u", ret),
                return ret);
    ret = ComputeAndSetTiling();
    OP_CHECK_IF(
        ret != ge::GRAPH_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "SliceLastDim ComputeAndSetTiling failed; stage rc=%u", ret),
        return ret);

    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SliceLastDimTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    SliceLastDimTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingParseForSliceLastDim([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SliceLastDim)
    .Tiling(SliceLastDimTilingFunc)
    .TilingParse<SliceLastDimCompileInfo>(TilingParseForSliceLastDim);
} // namespace optiling
