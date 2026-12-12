/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "register/op_impl_registry.h"
#include "conversion/space_to_batch_nd/op_kernel/arch35/space_to_batch_nd_tiling_data.h"
#include "conversion/space_to_batch_nd/op_kernel/arch35/space_to_batch_nd_tiling_key.h"
#include "platform/platform_ascendc.h"
#include "platform/soc_spec.h"
#include "common/inc/op_host/tiling_util.h"
#include "op_host/util/platform_util.h"
#include "op_host/util/math_util.h"
#include "op_host/util/const_util.h"
#include "common/inc/op_host/math_log.h"

namespace optiling {

namespace {
// Checked arithmetic helpers: return false on overflow.
inline bool SafeAddI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_add_overflow(a, b, &r); }
inline bool SafeMulI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_mul_overflow(a, b, &r); }
inline bool SafeMulU64(uint64_t a, uint64_t b, uint64_t& r) { return !__builtin_mul_overflow(a, b, &r); }

inline bool IsSupportedXDataType(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_INT16:
        case ge::DT_UINT16:
        case ge::DT_INT32:
        case ge::DT_UINT32:
        case ge::DT_INT64:
        case ge::DT_UINT64:
        case ge::DT_BF16:
        case ge::DT_FLOAT16:
        case ge::DT_FLOAT:
        case ge::DT_DOUBLE:
        case ge::DT_BOOL:
        case ge::DT_COMPLEX32:
        case ge::DT_COMPLEX64:
            return true;
        default:
            return false;
    }
}
} // namespace

static constexpr size_t INPUT_IDX_X = 0;
static constexpr size_t INPUT_IDX_BS = 1;
static constexpr size_t INPUT_IDX_PADS = 2;
static constexpr size_t OUTPUT_IDX_Y = 0;
static constexpr uint32_t MAX_BUFFER_SIZE = 64 * 1024;
static constexpr uint32_t BUFFER_NUM = 2;
static constexpr double MIN_CORE_UTIL_RATIO = 0.8;
static constexpr uint8_t SIMT_MAX_SPATIAL_DIMS = 4;
static constexpr int64_t SIMT_MAX_INNER_BYTES = 256;
static constexpr int64_t SIMT_MAX_COLLAPSED_INNER_BYTES = 512;
static constexpr uint64_t SIMT_MIN_ELEMENTS = 2048;
static constexpr uint64_t SIMT_512_MIN_WORK_ITEMS = 1024;
static constexpr uint64_t SIMT_512_MAX_WORK_ITEMS = 16384;
static constexpr uint32_t STRIDED_DMA_UB_ALIGNMENT = 32;
static constexpr uint64_t WIDTH_GATHER_VECTOR_BYTES = 256;
static constexpr uint64_t DMA_LENGTH_LIMIT = 1ULL << 21;
static constexpr uint64_t DMA_SOURCE_STRIDE_LIMIT = 1ULL << 40;

class SpaceToBatchNDTiling {
public:
    explicit SpaceToBatchNDTiling(gert::TilingContext* context) : context_(context) {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetSocInfo();
    ge::graphStatus GetParams();
    ge::graphStatus ComputeShapes();
    ge::graphStatus ComputeAndSetTiling();
    bool IsEmptyOutput() const;
    bool IsContiguousCopy() const;
    bool IsAllOutOne() const;
    bool TrySimtTiling(int64_t maxInnerBytes = SIMT_MAX_INNER_BYTES);
    bool SupportsSimtPacket() const;
    bool SupportsSimt512(uint64_t parentKey) const;
    bool SupportsStridedDma() const;
    bool SupportsWidthGather() const;
    bool TrySetWidthReuseTiling(SpaceToBatchNDTilingData& tilingData, uint64_t& activeCores) const;

    void InitElementSizes();
    ge::graphStatus DoCacheLineTiling(int64_t alignedInner, int32_t& startAxis, int64_t& clInnerProduct,
                                      int64_t& minUbFactor, int64_t& outerProduct);
    ge::graphStatus DoTiling(int64_t alignedInner, int32_t startAxis, int64_t minUbFactor, int64_t clInnerProduct,
                             int64_t outerProduct);
    ge::graphStatus SetTilingData();

    gert::TilingContext* context_;
    uint32_t ubSize_{0};
    uint32_t coreNum_{0};
    uint32_t ubBlockSize_{0};
    uint32_t cacheLineSize_{0};

    int64_t inShape_[MAX_RANK]{0};
    int64_t outShape_[MAX_RANK]{0};
    uint8_t rank_{0};
    uint8_t numSpatialDims_{0};
    int64_t blockShape_[MAX_SPATIAL]{0};
    int64_t padTop_[MAX_SPATIAL]{0};
    int64_t padBottom_[MAX_SPATIAL]{0};
    int64_t paddedShape_[MAX_SPATIAL]{0};
    int64_t batchProd_{0};
    int64_t innerSize_{0};
    int32_t dSize_{0};

    uint32_t bufferSize_{0};
    uint32_t bufferSizeElements_{0};
    uint32_t ubBlockElements_{0};
    uint32_t cacheLineElements_{0};

    uint8_t ubAxis_{0};
    uint32_t ubFactor_{0};
    uint64_t totalCount_{0};
    uint64_t perCoreCount_{0};
    int64_t contiguousCopy_{0};
    bool supportsSimt_{false};
    bool useSimt_{false};
    bool useCollapsedSimt_{false};
};

ge::graphStatus SpaceToBatchNDTiling::GetSocInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    supportsSimt_ = ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_3510 &&
                    Ops::Math::OpTiling::IsSimtSupported(context_);
    OP_CHECK_IF((coreNum_ == 0U), OP_LOGE(context_, "coreNum is 0"), return ge::GRAPH_FAILED);
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF((ubSize == 0U), OP_LOGE(context_, "ubSize is 0"), return ge::GRAPH_FAILED);
    ubSize_ = static_cast<uint32_t>(ubSize);
    cacheLineSize_ = Ops::Base::GetCacheLineSize(context_);
    OP_CHECK_IF((cacheLineSize_ == 0U), OP_LOGE(context_, "Failed to get cache line size."), return ge::GRAPH_FAILED);
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);
    OP_CHECK_IF((ubBlockSize_ == 0U), OP_LOGE(context_, "Failed to get ub block size."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchNDTiling::GetParams()
{
    auto inputValueDesc = context_->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputValueDesc);
    auto inputDataType = inputValueDesc->GetDataType();
    OP_CHECK_IF(!IsSupportedXDataType(inputDataType),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x",
                                                      ge::TypeUtils::DataTypeToSerialString(inputDataType).c_str(),
                                                      "The dtype of x is not supported"),
                return ge::GRAPH_FAILED);
    dSize_ = ge::GetSizeByDataType(inputDataType);
    OP_CHECK_IF(
        dSize_ <= 0,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(inputDataType).c_str(),
                                              "The dtype of x is not supported"),
        return ge::GRAPH_FAILED);

    // The kernel writes elements with the input dtype. If y declares another
    // dtype, the output buffer is sized with a different element width and the
    // kernel overruns it, so y dtype must match x dtype (DT_UNDEFINED is left to
    // the graph-side InferDataType callback).
    auto outputDesc = context_->GetOutputDesc(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    OP_CHECK_IF(
        outputDesc->GetDataType() != inputDataType && outputDesc->GetDataType() != ge::DT_UNDEFINED,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "x, y", ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType()).c_str(),
            ("The dtype of y must match the dtype of x, but got x [" +
             std::string(ge::TypeUtils::DataTypeToSerialString(inputDataType)) + "] and y [" +
             std::string(ge::TypeUtils::DataTypeToSerialString(outputDesc->GetDataType())) + "]")
                .c_str()),
        return ge::GRAPH_FAILED);

    auto xInputShape = context_->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputShape);
    auto xShape = xInputShape->GetStorageShape();
    const size_t inputRank = xShape.GetDimNum();
    OP_CHECK_IF(inputRank < 2 || inputRank > static_cast<size_t>(MAX_INPUT_RANK),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(inputRank).c_str(),
                    "The rank of x must be in [2, " + std::to_string(MAX_INPUT_RANK) + "]"),
                return ge::GRAPH_FAILED);

    auto bsTensor = context_->GetInputTensor(INPUT_IDX_BS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, bsTensor);
    const int64_t blockShapeLen = bsTensor->GetShapeSize();
    OP_CHECK_IF(blockShapeLen < 1 || blockShapeLen > static_cast<int64_t>(MAX_SPATIAL),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context_->GetNodeName(), "block_shape", std::to_string(blockShapeLen).c_str(),
                    "The element count of block_shape must be in [1, " + std::to_string(MAX_SPATIAL) + "]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(blockShapeLen >= static_cast<int64_t>(inputRank),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "block_shape", std::to_string(blockShapeLen).c_str(),
                    ("The length of block_shape must be less than the rank of x, but got block_shape length " +
                     std::to_string(blockShapeLen) + " and x rank " + std::to_string(inputRank))
                        .c_str()),
                return ge::GRAPH_FAILED);

    rank_ = static_cast<uint8_t>(inputRank);
    numSpatialDims_ = static_cast<uint8_t>(blockShapeLen);

    gert::Shape bsVec;
    OP_CHECK_IF(!Ops::Base::GetConstIntToShape(context_, INPUT_IDX_BS, bsVec),
                OP_LOGE(context_, "get block_shape const data failed"), return ge::GRAPH_FAILED);

    auto padsShape = context_->GetInputShape(INPUT_IDX_PADS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padsShape);
    auto padsStorageShape = padsShape->GetStorageShape();
    OP_CHECK_IF(padsStorageShape.GetDimNum() != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "paddings",
                                                         std::to_string(padsStorageShape.GetDimNum()).c_str(),
                                                         "The rank of paddings must be 2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(padsStorageShape.GetDim(0) != static_cast<int64_t>(numSpatialDims_),
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "paddings", std::to_string(padsStorageShape.GetDim(0)).c_str(),
                    "The dim 0 of paddings must be " + std::to_string(numSpatialDims_)),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(padsStorageShape.GetDim(1) != 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "paddings",
                                                         std::to_string(padsStorageShape.GetDim(1)).c_str(),
                                                         "The dim 1 of paddings must be 2"),
                return ge::GRAPH_FAILED);

    gert::Shape padsVec;
    OP_CHECK_IF(!Ops::Base::GetConstIntToShape(context_, INPUT_IDX_PADS, padsVec),
                OP_LOGE(context_, "get paddings const data failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(padsVec.GetDimNum() < static_cast<size_t>(numSpatialDims_) * 2,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context_->GetNodeName(), "paddings", std::to_string(padsVec.GetDimNum()).c_str(),
                    "The element count of paddings must be 2 * " + std::to_string(numSpatialDims_)),
                return ge::GRAPH_FAILED);

    for (size_t i = 0; i < numSpatialDims_; i++) {
        blockShape_[i] = bsVec.GetDim(i);
        OP_CHECK_IF(blockShape_[i] <= 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_shape",
                                                          std::to_string(blockShape_[i]).c_str(),
                                                          "Each value of block_shape must be greater than 0"),
                    return ge::GRAPH_FAILED);
        padTop_[i] = padsVec.GetDim(i * 2);
        padBottom_[i] = padsVec.GetDim(i * 2 + 1);
        OP_CHECK_IF(
            padTop_[i] < 0 || padBottom_[i] < 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "paddings",
                                                  std::to_string(padTop_[i] < 0 ? padTop_[i] : padBottom_[i]).c_str(),
                                                  "Each value of paddings must be non-negative"),
            return ge::GRAPH_FAILED);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchNDTiling::ComputeShapes()
{
    auto xInputShape = context_->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputShape);
    auto xShape = xInputShape->GetStorageShape();

    int64_t batch = xShape.GetDim(0);
    batchProd_ = batch;
    for (size_t i = 0; i < numSpatialDims_; i++) {
        int64_t spatial = xShape.GetDim(i + 1);
        inShape_[i + 1] = spatial;
        int64_t paddedDim = 0;
        if (!SafeAddI64(spatial, padTop_[i], paddedDim) || !SafeAddI64(paddedDim, padBottom_[i], paddedDim)) {
            OP_LOGE(context_, "padded spatial overflow at axis %zu: spatial=%ld padTop=%ld padBottom=%ld", i, spatial,
                    padTop_[i], padBottom_[i]);
            return ge::GRAPH_FAILED;
        }
        paddedShape_[i] = paddedDim;
        OP_CHECK_IF(paddedShape_[i] % blockShape_[i] != 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context_->GetNodeName(), "paddings", std::to_string(paddedShape_[i]).c_str(),
                        ("The padded spatial dim must be divisible by block_shape, but got axis " + std::to_string(i) +
                         ": paddedShape=" + std::to_string(paddedShape_[i]) +
                         " and blockShape=" + std::to_string(blockShape_[i]))
                            .c_str()),
                    return ge::GRAPH_FAILED);
        if (!SafeMulI64(batchProd_, blockShape_[i], batchProd_)) {
            OP_LOGE(context_, "batch product overflow at axis %zu: batchProd=%ld blockShape=%ld", i, batchProd_,
                    blockShape_[i]);
            return ge::GRAPH_FAILED;
        }
    }

    innerSize_ = 1;
    for (size_t i = numSpatialDims_ + 1; i < rank_; i++) {
        int64_t dim = xShape.GetDim(i);
        if (!SafeMulI64(innerSize_, dim, innerSize_)) {
            OP_LOGE(context_, "inner size overflow at axis %zu: innerSize=%ld dim=%ld", i, innerSize_, dim);
            return ge::GRAPH_FAILED;
        }
    }

    inShape_[0] = batch;
    inShape_[numSpatialDims_ + 1] = innerSize_;

    outShape_[0] = batchProd_;
    for (size_t i = 0; i < numSpatialDims_; i++) {
        outShape_[i + 1] = paddedShape_[i] / blockShape_[i];
    }
    outShape_[numSpatialDims_ + 1] = innerSize_;

    // rank_ here is the internal flattened rank (batch + M spatial dims + merged inner dim),
    // not the rank of the input/output tensors.
    rank_ = numSpatialDims_ + 2;

    return ge::GRAPH_SUCCESS;
}

bool SpaceToBatchNDTiling::IsEmptyOutput() const
{
    // Judge by outShape_ rather than inShape_: when a spatial dim of the input is 0 but padding
    // makes the output non-empty, the zero-padded region still has to be written out.
    for (uint8_t i = 0; i < rank_; i++) {
        if (outShape_[i] == 0) {
            return true;
        }
    }
    return false;
}

bool SpaceToBatchNDTiling::IsContiguousCopy() const
{
    // Degenerate case: every spatial dim collapses to a single output block (padded == block)
    // and there is no zero padding (input spatial == block). Under these conditions the output
    // buffer is a bit-exact flattening of the input buffer, so the whole op is a plain
    // contiguous copy and must not fall back to one-element DataCopy per row.
    for (uint8_t i = 0; i < numSpatialDims_; i++) {
        if (outShape_[i + 1] != 1 || padTop_[i] != 0 || padBottom_[i] != 0) {
            return false;
        }
    }
    return numSpatialDims_ > 0;
}

bool SpaceToBatchNDTiling::IsAllOutOne() const
{
    // Every spatial dim is a single output block (padded == block), padding allowed. The valid
    // region then reduces to contiguous runs of spatial_last*inner elements (contiguous in both
    // input and output), with the rest being zero padding. Allows run-based copy + zero fill
    // instead of one element per row.
    for (uint8_t i = 0; i < numSpatialDims_; i++) {
        if (outShape_[i + 1] != 1) {
            return false;
        }
    }
    return numSpatialDims_ > 0;
}

void SpaceToBatchNDTiling::InitElementSizes()
{
    bufferSize_ = std::min(ubSize_ / BUFFER_NUM, MAX_BUFFER_SIZE);
    bufferSizeElements_ = bufferSize_ / static_cast<uint32_t>(dSize_);
    ubBlockElements_ = ubBlockSize_ / static_cast<uint32_t>(dSize_);
    cacheLineElements_ = cacheLineSize_ / static_cast<uint32_t>(dSize_);
}

ge::graphStatus SpaceToBatchNDTiling::DoCacheLineTiling(int64_t alignedInner, int32_t& startAxis,
                                                        int64_t& clInnerProduct, int64_t& minUbFactor,
                                                        int64_t& outerProduct)
{
    int32_t lastAxis = static_cast<int32_t>(rank_) - 1;
    startAxis = lastAxis;
    clInnerProduct = 1;
    bool stopped = false;
    for (int32_t ax = lastAxis; ax >= 0; --ax) {
        int64_t dimSize = (ax == lastAxis) ? alignedInner : outShape_[ax];
        int64_t clProduct = 0;
        if (!SafeMulI64(dimSize, clInnerProduct, clProduct)) {
            // 溢出代表乘积已远超 cache line，直接以当前轴作为 startAxis
            startAxis = ax;
            stopped = true;
            break;
        }
        if (clProduct >= static_cast<int64_t>(cacheLineElements_)) {
            startAxis = ax;
            stopped = true;
            break;
        }
        if (!SafeMulI64(clInnerProduct, dimSize, clInnerProduct)) {
            OP_LOGE(context_, "clInnerProduct overflow at axis %d: clInnerProduct=%ld dimSize=%ld", ax, clInnerProduct,
                    dimSize);
            return ge::GRAPH_FAILED;
        }
    }

    if (!stopped) {
        // 全轴乘积仍小于 cacheline：startAxis 保持 lastAxis，其后方没有轴，inner 乘积应为 1
        startAxis = lastAxis;
        clInnerProduct = 1;
    }

    int64_t startAxisStep = (startAxis == lastAxis) ? static_cast<int64_t>(ubBlockElements_) : 1;
    int64_t clMinFactor = Ops::Base::CeilDiv(static_cast<int64_t>(cacheLineElements_), clInnerProduct);
    minUbFactor = Ops::Base::CeilAlign(std::max(startAxisStep, clMinFactor), startAxisStep);

    outerProduct = 1;
    for (int32_t ax = 0; ax < startAxis; ++ax) {
        if (!SafeMulI64(outerProduct, outShape_[ax], outerProduct)) {
            OP_LOGE(context_, "outerProduct overflow at axis %d: outerProduct=%ld dim=%ld", ax, outerProduct,
                    outShape_[ax]);
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchNDTiling::DoTiling(int64_t alignedInner, int32_t startAxis, int64_t minUbFactor,
                                               int64_t clInnerProduct, int64_t outerProduct)
{
    int32_t lastAxis = static_cast<int32_t>(rank_) - 1;
    uint8_t bestAxis = 0;
    uint32_t bestFactor = 1;
    uint64_t bestTotalCount = 1;
    int64_t bestEpc = 0; // elements moved per DataCopy tile; prefer larger to cut DMA call count
    uint8_t rcAxis = 0;
    uint32_t rcFactor = 1;
    uint64_t rcTotalCount = 1;
    uint64_t rcBestCore = 1;

    int64_t cumInnerProduct = clInnerProduct;
    for (int32_t ax = startAxis; ax >= 1; --ax) { // Only tile on spatial dimensions (ax >= 1)
        int64_t dimSize = (ax == lastAxis) ? alignedInner : outShape_[ax];
        int64_t step = (ax == lastAxis) ? static_cast<int64_t>(ubBlockElements_) : 1;
        int64_t factorStart = (ax == startAxis) ? minUbFactor : step;

        for (int64_t factor = factorStart; factor <= dimSize;) {
            // 统一公式：cumInnerProduct 含 tail axis align, × dSize 即得每 factor 占用的字节数
            int64_t bufferBytesUsed = 0;
            if (!SafeMulI64(factor, cumInnerProduct, bufferBytesUsed) ||
                !SafeMulI64(bufferBytesUsed, static_cast<int64_t>(dSize_), bufferBytesUsed)) {
                // factor 越大占用只会更多，溢出即视为该 factor 超 UB，后续候选无需再试
                break;
            }
            if (bufferBytesUsed > static_cast<int64_t>(bufferSize_)) {
                break;
            }
            uint64_t totalCount = 0;
            if (SafeMulU64(static_cast<uint64_t>(outerProduct),
                           static_cast<uint64_t>(Ops::Base::CeilDiv(dimSize, factor)), totalCount)) {
                uint64_t perCoreCount = Ops::Base::CeilDiv(totalCount, static_cast<uint64_t>(coreNum_));
                uint64_t realCoreNum = Ops::Base::CeilDiv(totalCount, perCoreCount);
                if (static_cast<double>(realCoreNum) >= static_cast<double>(coreNum_) * MIN_CORE_UTIL_RATIO) {
                    int64_t epc = 0;
                    if (SafeMulI64(factor, cumInnerProduct, epc) && (bestAxis == 0 || epc > bestEpc)) {
                        bestAxis = static_cast<uint8_t>(ax);
                        bestFactor = static_cast<uint32_t>(factor);
                        bestTotalCount = totalCount;
                        bestEpc = epc;
                    }
                }
                if (realCoreNum > rcBestCore) {
                    rcBestCore = realCoreNum;
                    rcAxis = static_cast<uint8_t>(ax);
                    rcFactor = static_cast<uint32_t>(factor);
                    rcTotalCount = totalCount;
                }
            }
            // totalCount 溢出时跳过该候选，继续尝试更大的 factor
            if (step > dimSize - factor) {
                break;
            }
            factor += step;
        }

        if (ax > 1) {
            outerProduct /= outShape_[ax - 1];
            if (!SafeMulI64(cumInnerProduct, dimSize, cumInnerProduct)) {
                OP_LOGE(context_, "cumInnerProduct overflow at axis %d: cumInnerProduct=%ld dimSize=%ld", ax,
                        cumInnerProduct, dimSize);
                return ge::GRAPH_FAILED;
            }
        }
    }

    if (bestAxis == 0 && rcAxis != 0) {
        bestAxis = rcAxis;
        bestFactor = rcFactor;
        bestTotalCount = rcTotalCount;
    }

    if (bestAxis == 0) {
        uint64_t fallbackTotalCount = 1;
        for (int32_t ax = 0; ax < lastAxis; ++ax) {
            if (!SafeMulU64(fallbackTotalCount, static_cast<uint64_t>(outShape_[ax]), fallbackTotalCount)) {
                OP_LOGE(context_, "fallback total count overflow at axis %d: totalCount=%lu dim=%ld", ax,
                        fallbackTotalCount, outShape_[ax]);
                return ge::GRAPH_FAILED;
            }
        }
        ubAxis_ = static_cast<uint8_t>(lastAxis);
        ubFactor_ = static_cast<uint32_t>(alignedInner);
        totalCount_ = fallbackTotalCount;
        return ge::GRAPH_SUCCESS;
    }

    ubAxis_ = bestAxis;
    ubFactor_ = bestFactor;
    totalCount_ = bestTotalCount;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchNDTiling::SetTilingData()
{
    if (totalCount_ == 0) {
        perCoreCount_ = 1;
    } else if (useSimt_) {
        const auto cacheLineElements = static_cast<uint64_t>(cacheLineSize_) / static_cast<uint64_t>(dSize_);
        perCoreCount_ = Ops::Base::CeilAlign(Ops::Base::CeilDiv(totalCount_, static_cast<uint64_t>(coreNum_)),
                                             cacheLineElements);
    } else {
        perCoreCount_ = Ops::Base::CeilDiv(totalCount_, static_cast<uint64_t>(coreNum_));
    }
    uint64_t realCoreNum = (totalCount_ == 0) ? 1 : Ops::Base::CeilDiv(totalCount_, perCoreCount_);

    const uint64_t kInt64Max = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    OP_CHECK_IF(
        totalCount_ > kInt64Max || perCoreCount_ > kInt64Max,
        OP_LOGE(context_, "tiling count exceeds int64: totalCount=%lu perCoreCount=%lu", totalCount_, perCoreCount_),
        return ge::GRAPH_FAILED);

    OP_LOGI(context_, "SpaceToBatchND tiling: ubAxis=%u ubFactor=%u totalCount=%lu perCoreCount=%lu realCoreNum=%lu",
            ubAxis_, ubFactor_, totalCount_, perCoreCount_, realCoreNum);

    auto tilingData = context_->GetTilingData<SpaceToBatchNDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);

    tilingData->rank = rank_;
    for (size_t i = 0; i < rank_; i++) {
        tilingData->inShape[i] = inShape_[i];
        tilingData->outShape[i] = outShape_[i];
    }
    tilingData->totalCount = static_cast<int64_t>(totalCount_);
    tilingData->perCoreCount = static_cast<int64_t>(perCoreCount_);
    tilingData->ubAxis = ubAxis_;
    tilingData->ubFactor = ubFactor_;
    tilingData->bufferSize = bufferSize_;
    tilingData->numSpatialDims = numSpatialDims_;
    for (size_t i = 0; i < numSpatialDims_; i++) {
        tilingData->blockShape[i] = blockShape_[i];
        tilingData->padTop[i] = padTop_[i];
        tilingData->padBottom[i] = padBottom_[i];
    }
    tilingData->contiguousCopy = contiguousCopy_;

    OP_LOGI(context_,
            "SpaceToBatchND TilingData: rank=%ld inShape=[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld] "
            "outShape=[%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld] totalCount=%ld perCoreCount=%ld ubAxis=%ld "
            "ubFactor=%ld bufferSize=%ld numSpatialDims=%ld blockShape=[%ld,%ld,%ld,%ld,%ld,%ld,%ld] "
            "padTop=[%ld,%ld,%ld,%ld,%ld,%ld,%ld] padBottom=[%ld,%ld,%ld,%ld,%ld,%ld,%ld]",
            tilingData->rank, tilingData->inShape[0], tilingData->inShape[1], tilingData->inShape[2],
            tilingData->inShape[3], tilingData->inShape[4], tilingData->inShape[5], tilingData->inShape[6],
            tilingData->inShape[7], tilingData->inShape[8], tilingData->outShape[0], tilingData->outShape[1],
            tilingData->outShape[2], tilingData->outShape[3], tilingData->outShape[4], tilingData->outShape[5],
            tilingData->outShape[6], tilingData->outShape[7], tilingData->outShape[8], tilingData->totalCount,
            tilingData->perCoreCount, tilingData->ubAxis, tilingData->ubFactor, tilingData->bufferSize,
            tilingData->numSpatialDims, tilingData->blockShape[0], tilingData->blockShape[1], tilingData->blockShape[2],
            tilingData->blockShape[3], tilingData->blockShape[4], tilingData->blockShape[5], tilingData->blockShape[6],
            tilingData->padTop[0], tilingData->padTop[1], tilingData->padTop[2], tilingData->padTop[3],
            tilingData->padTop[4], tilingData->padTop[5], tilingData->padTop[6], tilingData->padBottom[0],
            tilingData->padBottom[1], tilingData->padBottom[2], tilingData->padBottom[3], tilingData->padBottom[4],
            tilingData->padBottom[5], tilingData->padBottom[6]);

    OP_CHECK_IF(ubAxis_ >= rank_,
                OP_LOGE(context_, "invalid ubAxis %u for rank %u", static_cast<uint32_t>(ubAxis_),
                        static_cast<uint32_t>(rank_)),
                return ge::GRAPH_FAILED);
    // key = rank - ubAxis: KeyN means CopyInKeyN handles the N consecutive axes from ubAxis to inner.
    // key=1 corresponds to ubAxis=rank-1 (the inner axis), which is a reachable fallback path.
    uint64_t key = static_cast<uint64_t>(rank_) - static_cast<uint64_t>(ubAxis_);
    if (useSimt_) {
        key = useCollapsedSimt_ ? SPACE_TO_BATCH_ND_COLLAPSED_SIMT_KEY : SPACE_TO_BATCH_ND_SIMT_KEY;
        if (SupportsSimtPacket()) {
            key = SPACE_TO_BATCH_ND_PACKED_SIMT_KEY;
        }
        if (SupportsSimt512(key)) {
            // The 512 key uses the existing ubFactor field to retain its parent transfer mode.
            tilingData->ubFactor = static_cast<int64_t>(key);
            if (key == SPACE_TO_BATCH_ND_SIMT_KEY && SupportsStridedDma()) {
                tilingData->bufferSize = Ops::Base::CeilAlign(perCoreCount_,
                                                              static_cast<uint64_t>(STRIDED_DMA_UB_ALIGNMENT));
                key = SPACE_TO_BATCH_ND_STRIDED_DMA_KEY;
            } else {
                key = SPACE_TO_BATCH_ND_SIMT_512_KEY;
            }
        }
        if (key == SPACE_TO_BATCH_ND_PACKED_SIMT_KEY && SupportsWidthGather()) {
            key = TrySetWidthReuseTiling(*tilingData, realCoreNum) ? SPACE_TO_BATCH_ND_WIDTH_REUSE_KEY :
                                                                     SPACE_TO_BATCH_ND_WIDTH_GATHER_KEY;
        }
    }
    uint64_t tilingKey = GET_TPL_TILING_KEY(key);

    OP_LOGI(context_, "tilingKey is %lu, ubAxis %u", tilingKey, ubAxis_);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(realCoreNum);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchNDTiling::ComputeAndSetTiling()
{
    InitElementSizes();
    OP_CHECK_IF(bufferSizeElements_ == 0U || ubBlockElements_ == 0U || cacheLineElements_ == 0U,
                OP_LOGE(context_,
                        "dSize %d is too large for UB buffer/block/cacheline, ubBlockElements=%u, "
                        "cacheLineElements=%u",
                        dSize_, ubBlockElements_, cacheLineElements_),
                return ge::GRAPH_FAILED);

    int64_t alignedInner = Ops::Base::CeilAlign(outShape_[rank_ - 1], static_cast<int64_t>(ubBlockElements_));
    int32_t startAxis;
    int64_t clInnerProduct, minUbFactor, outerProduct;
    auto ret = DoCacheLineTiling(alignedInner, startAxis, clInnerProduct, minUbFactor, outerProduct);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "DoCacheLineTiling failed"), return ret);
    if (startAxis == 0 && rank_ >= 3) {
        // When the cache-line span crosses the (large) batch axis, startAxis collapses to 0 and the
        // spatial-only loop in DoTiling never runs, so ubAxis falls back to the inner axis and each
        // DataCopy moves a single element (the dominant perf failure when inner == 1). Re-anchor on
        // the first spatial axis so the existing Key2/3/4 multi-block paths batch several spatial
        // outputs into one DMA.
        int64_t lastAxis = static_cast<int64_t>(rank_) - 1;
        int64_t axis1Dim = outShape_[1];
        if (axis1Dim > 0 && clInnerProduct % axis1Dim == 0) {
            startAxis = 1;
            clInnerProduct /= axis1Dim; // product of axes [2..last]
            if (clInnerProduct <= 0) {
                clInnerProduct = 1;
            }
            outerProduct = outShape_[0]; // product of axes [0..0]
            int64_t startAxisStep = (1 == lastAxis) ? static_cast<int64_t>(ubBlockElements_) : 1;
            int64_t clMinFactor = Ops::Base::CeilDiv(static_cast<int64_t>(cacheLineElements_), clInnerProduct);
            int64_t cand = std::max(startAxisStep, clMinFactor);
            if (cand > axis1Dim) {
                cand = axis1Dim; // axis too small to reach a cache line; still batch what we can
            }
            minUbFactor = Ops::Base::CeilAlign(cand, startAxisStep);
        }
    }
    ret = DoTiling(alignedInner, startAxis, minUbFactor, clInnerProduct, outerProduct);
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "DoTiling failed"), return ret);
    return SetTilingData();
}

bool SpaceToBatchNDTiling::SupportsStridedDma() const
{
    const int64_t block = blockShape_[0];
    if (numSpatialDims_ != 1 || dSize_ != 1 || padTop_[0] != 0 || padBottom_[0] != 0 || block <= 1 ||
        inShape_[0] <= 0 || outShape_[1] <= 0 || inShape_[1] % block != 0 || inShape_[1] / block != outShape_[1] ||
        innerSize_ <= 1 || innerSize_ >= ubBlockSize_) {
        return false;
    }
    const auto rowBytes = static_cast<uint32_t>(innerSize_);
    if (static_cast<uint64_t>(block) > std::numeric_limits<uint32_t>::max() / rowBytes) {
        return false;
    }
    const auto bufferBytes = Ops::Base::CeilAlign(perCoreCount_, static_cast<uint64_t>(STRIDED_DMA_UB_ALIGNMENT));
    return bufferBytes <= ubSize_;
}

bool SpaceToBatchNDTiling::SupportsWidthGather() const
{
    if (useCollapsedSimt_ || numSpatialDims_ != 3 || dSize_ != static_cast<int32_t>(sizeof(uint32_t)) ||
        outShape_[1] != 1 || blockShape_[2] < 2 || blockShape_[2] > 4 || ubBlockSize_ != STRIDED_DMA_UB_ALIGNMENT ||
        Ops::Base::GetVRegSize(context_) != WIDTH_GATHER_VECTOR_BYTES) {
        return false;
    }
    for (uint8_t axis = 0; axis < numSpatialDims_; ++axis) {
        const auto block = blockShape_[axis];
        const auto inputExtent = inShape_[axis + 1];
        if (padTop_[axis] != 0 || padBottom_[axis] != 0 || block <= 0 || inputExtent % block != 0 ||
            inputExtent / block != outShape_[axis + 1]) {
            return false;
        }
    }

    // Checked SIMT geometry bounds every positive shape product by INT32_MAX.
    constexpr uint64_t tileWords = WIDTH_GATHER_VECTOR_BYTES / sizeof(uint32_t);
    const uint64_t outputTileWords = static_cast<uint64_t>(outShape_[2]) * outShape_[3] * innerSize_;
    if (outputTileWords != tileWords || perCoreCount_ < 2 * tileWords || perCoreCount_ % tileWords != 0 ||
        totalCount_ % tileWords != 0) {
        return false;
    }

    const auto inputWidthBytes = static_cast<uint64_t>(inShape_[3]) * innerSize_ * sizeof(uint32_t);
    const auto inputBatchBytes = static_cast<uint64_t>(inShape_[1]) * inShape_[2] * inputWidthBytes;
    const auto sourceRowGap = static_cast<uint64_t>(blockShape_[1] - 1) * inputWidthBytes;
    const auto stagedBatchBytes = static_cast<uint64_t>(outShape_[2]) * inputWidthBytes;
    const auto coreTiles = perCoreCount_ / tileWords;
    return outShape_[2] <= 4095 && inputWidthBytes < DMA_LENGTH_LIMIT && inputWidthBytes % ubBlockSize_ == 0 &&
           stagedBatchBytes < DMA_LENGTH_LIMIT && sourceRowGap < DMA_SOURCE_STRIDE_LIMIT &&
           inputBatchBytes < DMA_SOURCE_STRIDE_LIMIT && coreTiles <= std::numeric_limits<uint16_t>::max() &&
           coreTiles * WIDTH_GATHER_VECTOR_BYTES < DMA_LENGTH_LIMIT &&
           coreTiles * (stagedBatchBytes + WIDTH_GATHER_VECTOR_BYTES) <= ubSize_;
}

bool SpaceToBatchNDTiling::TrySetWidthReuseTiling(SpaceToBatchNDTilingData& tilingData, uint64_t& activeCores) const
{
    // The preceding width-gather guard checked positive shapes, dimensions and the
    // single-vector tile, including byte and DMA bounds for its input rows and strides.
    constexpr uint64_t tileWords = WIDTH_GATHER_VECTOR_BYTES / sizeof(uint32_t);
    const uint64_t outerGroups = static_cast<uint64_t>(blockShape_[0]) * blockShape_[1];
    const auto batchCount = static_cast<uint64_t>(inShape_[0]);
    const auto widthBlock = static_cast<uint64_t>(blockShape_[2]);
    if (outerGroups > coreNum_) {
        return false;
    }

    uint64_t shards = std::min(batchCount, coreNum_ / outerGroups);
    while (batchCount % shards != 0) {
        --shards;
    }
    const uint64_t shardBatches = batchCount / shards;
    const uint64_t cores = outerGroups * shards;
    const uint64_t perCoreWords = shardBatches * widthBlock * tileWords;
    const uint64_t planeBytes = shardBatches * WIDTH_GATHER_VECTOR_BYTES;
    const uint64_t outputGap = (batchCount - shardBatches) * WIDTH_GATHER_VECTOR_BYTES;
    const auto inputWidthBytes = static_cast<uint64_t>(inShape_[3]) * innerSize_ * sizeof(uint32_t);
    const auto stagedBatchBytes = static_cast<uint64_t>(outShape_[2]) * inputWidthBytes;
    const uint64_t scratchBytes = shardBatches * stagedBatchBytes + widthBlock * planeBytes;
    if (shardBatches > std::numeric_limits<uint16_t>::max() || planeBytes >= DMA_LENGTH_LIMIT ||
        outputGap >= DMA_SOURCE_STRIDE_LIMIT || scratchBytes > ubSize_ || planeBytes % cacheLineSize_ != 0 ||
        planeBytes % ubBlockSize_ != 0 || cores * perCoreWords != totalCount_) {
        return false;
    }

    tilingData.ubFactor = static_cast<int64_t>(shards);
    tilingData.perCoreCount = static_cast<int64_t>(perCoreWords);
    activeCores = cores;
    return true;
}

bool SpaceToBatchNDTiling::SupportsSimt512(uint64_t parentKey) const
{
    if (useCollapsedSimt_) {
        return false;
    }
    uint64_t workItems = perCoreCount_;
    if (parentKey == SPACE_TO_BATCH_ND_PACKED_SIMT_KEY) {
        const auto rowBytes = static_cast<uint32_t>(innerSize_ * dSize_);
        const auto elementBytes = static_cast<uint32_t>(dSize_);
        for (uint32_t packetBytes = SPACE_TO_BATCH_ND_MAX_PACKET_BYTES; packetBytes > elementBytes; packetBytes /= 2) {
            if (rowBytes % packetBytes == 0 && cacheLineSize_ % packetBytes == 0) {
                const uint32_t elementsPerPacket = packetBytes / elementBytes;
                if (totalCount_ % elementsPerPacket != 0 || perCoreCount_ % elementsPerPacket != 0) {
                    return false;
                }
                workItems /= elementsPerPacket;
                break;
            }
        }
    }
    return workItems >= SIMT_512_MIN_WORK_ITEMS && workItems <= SIMT_512_MAX_WORK_ITEMS;
}

bool SpaceToBatchNDTiling::SupportsSimtPacket() const
{
    const auto rowBytes = static_cast<uint32_t>(innerSize_ * dSize_);
    const auto elementBytes = static_cast<uint32_t>(dSize_);
    for (uint32_t packetBytes = SPACE_TO_BATCH_ND_MAX_PACKET_BYTES; packetBytes > elementBytes; packetBytes /= 2) {
        if (rowBytes % packetBytes == 0 && cacheLineSize_ % packetBytes == 0) {
            return true;
        }
    }
    return false;
}

bool SpaceToBatchNDTiling::TrySimtTiling(int64_t maxInnerBytes)
{
    if (!supportsSimt_ || numSpatialDims_ == 0 || numSpatialDims_ > SIMT_MAX_SPATIAL_DIMS ||
        (dSize_ != 1 && dSize_ != 2 && dSize_ != 4) || cacheLineSize_ % static_cast<uint32_t>(dSize_) != 0 ||
        innerSize_ <= 0 || innerSize_ > maxInnerBytes / dSize_) {
        return false;
    }

    constexpr auto countLimit = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
    uint64_t inputCount = 1;
    uint64_t outputCount = 1;
    for (uint8_t axis = 0; axis < rank_; ++axis) {
        if (inShape_[axis] <= 0 || outShape_[axis] <= 0 ||
            !SafeMulU64(inputCount, static_cast<uint64_t>(inShape_[axis]), inputCount) ||
            !SafeMulU64(outputCount, static_cast<uint64_t>(outShape_[axis]), outputCount) || inputCount > countLimit ||
            outputCount > countLimit) {
            return false;
        }
    }
    bool hasNonUnitBlock = false;
    for (uint8_t axis = 0; axis < numSpatialDims_; ++axis) {
        if (paddedShape_[axis] <= 0 || static_cast<uint64_t>(paddedShape_[axis]) > countLimit) {
            return false;
        }
        hasNonUnitBlock |= blockShape_[axis] > 1;
    }
    if (!hasNonUnitBlock || outputCount < SIMT_MIN_ELEMENTS) {
        return false;
    }

    useSimt_ = true;
    ubAxis_ = rank_ - 1;
    ubFactor_ = 1;
    totalCount_ = outputCount;
    return true;
}

ge::graphStatus SpaceToBatchNDTiling::DoTiling()
{
    auto ret = GetSocInfo();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "GetSocInfo failed"), return ret);
    ret = GetParams();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "GetParams failed"), return ret);
    ret = ComputeShapes();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ComputeShapes failed"), return ret);
    if (IsEmptyOutput()) {
        ubAxis_ = static_cast<uint8_t>(rank_ - 1);
        ubFactor_ = 1;
        totalCount_ = 0;
        InitElementSizes();
        ret = SetTilingData();
    } else if (inShape_[0] == 1 && IsContiguousCopy()) {
        // Whole tensor is a bit-exact contiguous copy: move large chunks per core instead of
        // one element per row (the generic path collapses to single-element DataCopy when
        // inner == 1, which is the dominant performance failure on this op).
        InitElementSizes();
        contiguousCopy_ = 1;
        ubAxis_ = static_cast<uint8_t>(rank_ - 1);
        ubFactor_ = bufferSizeElements_;
        int64_t totalElems = 1;
        for (uint8_t i = 0; i < rank_; i++) {
            totalElems *= inShape_[i];
        }
        totalCount_ = Ops::Base::CeilDiv(static_cast<uint64_t>(totalElems), static_cast<uint64_t>(ubFactor_));
        if (totalCount_ == 0) {
            totalCount_ = 1;
        }
        ret = SetTilingData();
    } else if (supportsSimt_ && IsAllOutOne() && !IsContiguousCopy() && TrySimtTiling(SIMT_MAX_COLLAPSED_INNER_BYTES)) {
        useCollapsedSimt_ = true;
        ret = SetTilingData();
    } else if (inShape_[0] == 1 && IsAllOutOne()) {
        // every spatial out dim == 1 (padding allowed): run-based copy + zero fill.
        InitElementSizes();
        contiguousCopy_ = 2;
        ubAxis_ = static_cast<uint8_t>(rank_ - 1);
        ubFactor_ = bufferSizeElements_;
        // One task per prefix block of the single input batch. The last block axis forms the run.
        int64_t combos = 1;
        for (uint8_t i = 0; i + 1 < numSpatialDims_; i++) {
            combos *= blockShape_[i];
        }
        totalCount_ = (combos > 0) ? static_cast<uint64_t>(combos) : 1;
        ret = SetTilingData();
    } else {
        ret = TrySimtTiling() ? SetTilingData() : ComputeAndSetTiling();
    }
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ComputeAndSetTiling failed"), return ret);

    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus SpaceToBatchNDTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    SpaceToBatchNDTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingParseForSpaceToBatchND([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SpaceToBatchND)
    .Tiling(SpaceToBatchNDTilingFunc)
    .TilingInputsDataDependency({INPUT_IDX_BS, INPUT_IDX_PADS})
    .TilingParse<SpaceToBatchNDCompileInfo>(TilingParseForSpaceToBatchND);
} // namespace optiling
