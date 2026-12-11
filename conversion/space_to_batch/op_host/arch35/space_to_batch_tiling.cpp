/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <sstream>
#include <graph/utils/type_utils.h>
#include "register/op_impl_registry.h"
#include "conversion/space_to_batch/op_kernel/arch35/space_to_batch_tiling_data.h"
#include "conversion/space_to_batch/op_kernel/arch35/space_to_batch_tiling_key.h"
#include "platform/platform_ascendc.h"
#include "op_host/util/platform_util.h"
#include "op_host/util/math_util.h"
#include "op_host/util/const_util.h"

namespace optiling {

namespace {
// Checked arithmetic helpers: return false on overflow.
inline bool SafeAddI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_add_overflow(a, b, &r); }
inline bool SafeMulI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_mul_overflow(a, b, &r); }
} // namespace

static constexpr size_t INPUT_IDX_X = 0;
static constexpr size_t INPUT_IDX_PADDINGS = 1;
static constexpr size_t OUTPUT_IDX_Y = 0;
static constexpr int64_t ATTR_IDX_BLOCK_SIZE = 0;
static constexpr size_t PADDINGS_ROWS = 2;
static constexpr size_t PADDINGS_COLS = 2;
static constexpr size_t PADDINGS_ELEM_COUNT = PADDINGS_ROWS * PADDINGS_COLS;
static constexpr uint32_t BUFFER_NUM = 2;
static constexpr uint32_t MAX_BUFFER_SIZE = 64 * 1024U;

class SpaceToBatchTiling {
public:
    explicit SpaceToBatchTiling(gert::TilingContext* context) : context_(context) {};
    ~SpaceToBatchTiling() = default;

    ge::graphStatus DoTiling();

private:
    ge::graphStatus ParamCheck();
    ge::graphStatus GetSocInfo();
    ge::graphStatus ComputeOutShape();
    ge::graphStatus DoOpTiling();

    int32_t dSize_{0};

    // input shapes
    int64_t inShape_[STB_AXIS_COUNT]{};
    int64_t outShape_[STB_AXIS_COUNT]{};
    int64_t blockSize_{0};
    int64_t paddings_[PADDINGS_ROWS][PADDINGS_COLS]{};

    // soc info
    uint32_t ubSize_{0};
    uint32_t ubBlockSize_{0};
    uint32_t coreNum_{0};
    uint32_t cacheLineSize_{0};
    uint32_t ubBlockElements_{0};
    uint32_t cacheLineElements_{0};

    // tiling result
    uint32_t realCoreNum_{0};
    uint8_t ubAxis_{0};
    uint32_t ubFactor_{0};
    uint64_t totalCount_{0};
    uint32_t bufferSize_{0};

    gert::TilingContext* context_;
};

template <typename T>
static std::string ArrToStr(const T* v, size_t size)
{
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < size; ++i) {
        if (i > 0)
            oss << ", ";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

ge::graphStatus SpaceToBatchTiling::ParamCheck()
{
    // x
    auto inputDesc = context_->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    auto xDtype = inputDesc->GetDataType();
    OP_CHECK_IF(xDtype != ge::DT_INT8 && xDtype != ge::DT_UINT8 && xDtype != ge::DT_INT16 && xDtype != ge::DT_UINT16 &&
                    xDtype != ge::DT_INT32 && xDtype != ge::DT_UINT32 && xDtype != ge::DT_INT64 &&
                    xDtype != ge::DT_UINT64 && xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT &&
                    xDtype != ge::DT_DOUBLE && xDtype != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(xDtype).c_str(),
                    "The dtype of x must be int8/uint8/int16/uint16/int32/uint32/int64/uint64/fp16/fp32/fp64/bf16"),
                return ge::GRAPH_FAILED);
    dSize_ = ge::GetSizeByDataType(xDtype);
    OP_CHECK_IF(dSize_ <= 0,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(),
                                                      "The dtype of x is not supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(inputDesc->GetOriginFormat() != ge::FORMAT_NHWC,
                OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context_->GetNodeName(), "x",
                                                       Ops::Base::ToString(inputDesc->GetOriginFormat()).c_str(),
                                                       "The format of x must be NHWC"),
                return ge::GRAPH_FAILED);

    auto paddingsDesc = context_->GetInputDesc(INPUT_IDX_PADDINGS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, paddingsDesc);
    OP_CHECK_IF(paddingsDesc->GetDataType() != ge::DT_INT32 && paddingsDesc->GetDataType() != ge::DT_INT64,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeName(), "paddings",
                    ge::TypeUtils::DataTypeToSerialString(paddingsDesc->GetDataType()).c_str(),
                    "The dtype of paddings must be int32 or int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(paddingsDesc->GetOriginFormat() != ge::FORMAT_ND,
                OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context_->GetNodeName(), "paddings",
                                                       Ops::Base::ToString(paddingsDesc->GetOriginFormat()).c_str(),
                                                       "The format of paddings must be ND"),
                return ge::GRAPH_FAILED);

    auto yDesc = context_->GetOutputDesc(OUTPUT_IDX_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    OP_CHECK_IF(
        yDesc->GetDataType() != xDtype,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeName(), "x, y", ge::TypeUtils::DataTypeToSerialString(yDesc->GetDataType()).c_str(),
            ("The dtype of y must be the same as the dtype of x, but got x [" +
             std::string(ge::TypeUtils::DataTypeToSerialString(xDtype)) + "] and y [" +
             std::string(ge::TypeUtils::DataTypeToSerialString(yDesc->GetDataType())) + "]")
                .c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        yDesc->GetOriginFormat() != ge::FORMAT_NHWC,
        OP_LOGE(context_, "y only supports format NHWC, but got %d", static_cast<int32_t>(yDesc->GetOriginFormat())),
        return ge::GRAPH_FAILED);

    auto xShape = context_->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = xShape->GetStorageShape();
    OP_CHECK_IF(
        xStorageShape.GetDimNum() != STB_AXIS_COUNT,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            context_->GetNodeName(), "x", std::to_string(xStorageShape.GetDimNum()).c_str(), "The rank of x must be 4"),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i < STB_AXIS_COUNT; ++i) {
        inShape_[i] = xStorageShape.GetDim(i);
        OP_CHECK_IF(
            inShape_[i] < 0,
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(inShape_[i]).c_str(),
                                                  "Each dim of x must be non-negative"),
            return ge::GRAPH_FAILED);
    }

    // kernel 侧用 uint32 计算通道/拷贝长度，C >= 2^32 会回绕导致越界，host 直接拦截
    constexpr int64_t kMaxChannel = static_cast<int64_t>(UINT32_MAX);
    OP_CHECK_IF(inShape_[STB_AXIS_C] > kMaxChannel,
                OP_LOGE(context_, "x channel size C=%ld is too large (max %ld), exceeds uint32 tiling/copy limit",
                        inShape_[STB_AXIS_C], kMaxChannel),
                return ge::GRAPH_FAILED);

    // block_size attribute
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto blockSizePtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_BLOCK_SIZE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, blockSizePtr);
    blockSize_ = *blockSizePtr;
    OP_CHECK_IF(
        blockSize_ <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_size", std::to_string(blockSize_).c_str(),
                                              "The value of block_size must be positive"),
        return ge::GRAPH_FAILED);

    // paddings
    gert::Shape paddings;
    OP_CHECK_IF(!Ops::Base::GetConstIntToShape(context_, INPUT_IDX_PADDINGS, paddings),
                OP_LOGE(context_, "get paddings tensor failed"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(paddings.GetDimNum() != PADDINGS_ELEM_COUNT,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "paddings",
                                                          std::to_string(paddings.GetDimNum()).c_str(),
                                                          "The element count of paddings must be 4"),
                return ge::GRAPH_FAILED);
    for (size_t i = 0; i < PADDINGS_ROWS; ++i) {
        for (size_t j = 0; j < PADDINGS_COLS; ++j) {
            paddings_[i][j] = paddings[i * PADDINGS_COLS + j];
            OP_CHECK_IF(paddings_[i][j] < 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "paddings",
                                                              std::to_string(paddings_[i][j]).c_str(),
                                                              "Each value of paddings must be non-negative"),
                        return ge::GRAPH_FAILED);
        }
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchTiling::ComputeOutShape()
{
    int64_t padTop = paddings_[0][0];
    int64_t padBottom = paddings_[0][1];
    int64_t padLeft = paddings_[1][0];
    int64_t padRight = paddings_[1][1];

    int64_t hPadded = 0;
    OP_CHECK_IF(!SafeAddI64(inShape_[STB_AXIS_H], padTop, hPadded) || !SafeAddI64(hPadded, padBottom, hPadded),
                OP_LOGE(context_, "H_padded overflow: H_in=%ld pad_top=%ld pad_bottom=%ld", inShape_[STB_AXIS_H],
                        padTop, padBottom),
                return ge::GRAPH_FAILED);
    int64_t wPadded = 0;
    OP_CHECK_IF(!SafeAddI64(inShape_[STB_AXIS_W], padLeft, wPadded) || !SafeAddI64(wPadded, padRight, wPadded),
                OP_LOGE(context_, "W_padded overflow: W_in=%ld pad_left=%ld pad_right=%ld", inShape_[STB_AXIS_W],
                        padLeft, padRight),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        hPadded % blockSize_ != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(hPadded).c_str(),
                                              ("The padded H of x (" + std::to_string(hPadded) +
                                               ") must be divisible by block_size (" + std::to_string(blockSize_) + ")")
                                                  .c_str()),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        wPadded % blockSize_ != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(wPadded).c_str(),
                                              ("The padded W of x (" + std::to_string(wPadded) +
                                               ") must be divisible by block_size (" + std::to_string(blockSize_) + ")")
                                                  .c_str()),
        return ge::GRAPH_FAILED);

    int64_t outN = 0;
    OP_CHECK_IF(!SafeMulI64(inShape_[STB_AXIS_N], blockSize_, outN) || !SafeMulI64(outN, blockSize_, outN),
                OP_LOGE(context_, "output N overflow: N=%ld * block_size=%ld * block_size=%ld", inShape_[STB_AXIS_N],
                        blockSize_, blockSize_),
                return ge::GRAPH_FAILED);
    outShape_[STB_AXIS_N] = outN;
    outShape_[STB_AXIS_H] = hPadded / blockSize_;
    outShape_[STB_AXIS_W] = wPadded / blockSize_;
    outShape_[STB_AXIS_C] = inShape_[STB_AXIS_C];

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchTiling::GetSocInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    realCoreNum_ = coreNum_;
    OP_CHECK_IF(coreNum_ == 0U, OP_LOGE(context_, "coreNum is 0"), return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0U, OP_LOGE(context_, "ubSize is 0"), return ge::GRAPH_FAILED);
    ubSize_ = static_cast<uint32_t>(ubSize);

    cacheLineSize_ = Ops::Base::GetCacheLineSize(context_);
    ubBlockSize_ = Ops::Base::GetUbBlockSize(context_);

    cacheLineElements_ = cacheLineSize_ / static_cast<uint32_t>(dSize_);
    ubBlockElements_ = ubBlockSize_ / static_cast<uint32_t>(dSize_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchTiling::DoOpTiling()
{
    bufferSize_ = ubSize_ / BUFFER_NUM;
    bufferSize_ = std::min(bufferSize_, MAX_BUFFER_SIZE);
    uint32_t maxUBElements = bufferSize_ / static_cast<uint32_t>(dSize_);

    for (size_t i = 0; i < STB_AXIS_COUNT; ++i) {
        if (outShape_[i] == 0) {
            ubAxis_ = STB_AXIS_N;
            ubFactor_ = 1;
            totalCount_ = 0;
            return ge::GRAPH_SUCCESS;
        }
    }

    // Align tail axis to ubBlock
    int64_t alignedC = Ops::Base::CeilAlign(outShape_[STB_AXIS_C], static_cast<int64_t>(ubBlockElements_));

    // Step 1: find startAxis (first axis from C where dimSize * clInnerProduct >= cacheLineElements)
    int32_t startAxis = STB_AXIS_C;
    int64_t clInnerProduct = 1;
    for (int32_t ax = STB_AXIS_C; ax >= 0; --ax) {
        int64_t dimSize = (ax == STB_AXIS_C) ? alignedC : outShape_[ax];
        int64_t clProduct = 0;
        if (!SafeMulI64(dimSize, clInnerProduct, clProduct)) {
            startAxis = ax;
            break;
        }
        if (clProduct >= static_cast<int64_t>(cacheLineElements_)) {
            startAxis = ax;
            break;
        }
        OP_CHECK_IF(!SafeMulI64(clInnerProduct, dimSize, clInnerProduct),
                    OP_LOGE(context_, "clInnerProduct overflow at axis %d: clInnerProduct=%ld dimSize=%ld", ax,
                            clInnerProduct, dimSize),
                    return ge::GRAPH_FAILED);
    }

    int64_t step = (startAxis == STB_AXIS_C) ? static_cast<int64_t>(ubBlockElements_) : 1;
    int64_t minUbFactor = Ops::Base::CeilAlign(
        std::max(step, Ops::Base::CeilDiv(static_cast<int64_t>(cacheLineElements_), clInnerProduct)), step);

    // outerProduct = product of outShape[0 .. startAxis-1]
    int64_t outerProduct = 1;
    for (int32_t i = 0; i < startAxis; ++i) {
        OP_CHECK_IF(!SafeMulI64(outerProduct, outShape_[i], outerProduct),
                    OP_LOGE(context_, "outerProduct overflow at axis %d: outerProduct=%ld dimSize=%ld", i, outerProduct,
                            outShape_[i]),
                    return ge::GRAPH_FAILED);
    }

    // Step 2: traverse from startAxis outward
    int64_t cumInnerProduct = clInnerProduct;
    int32_t bestAxis = STB_AXIS_N;
    int64_t bestFactor = 1;
    uint64_t bestTotalCount = 1;
    uint32_t bestRealCore = 1;

    bool found = false;
    for (int32_t ax = startAxis; ax >= 0; --ax) {
        int64_t dimSize = (ax == STB_AXIS_C) ? alignedC : outShape_[ax];
        int64_t factorStep = (ax == STB_AXIS_C) ? static_cast<int64_t>(ubBlockElements_) : 1;
        int64_t factorStart = (ax == startAxis) ? minUbFactor : factorStep;

        for (int64_t factor = factorStart; factor <= dimSize; factor += factorStep) {
            int64_t blockSize = 0;
            OP_CHECK_IF(!SafeMulI64(factor, cumInnerProduct, blockSize),
                        OP_LOGE(context_, "blockSize overflow: ax=%d, factor=%ld, cumInnerProduct=%ld", ax, factor,
                                cumInnerProduct),
                        return ge::GRAPH_FAILED);
            if (blockSize > static_cast<int64_t>(maxUBElements)) {
                break;
            }

            int64_t totalCountI64 = 0;
            OP_CHECK_IF(!SafeMulI64(outerProduct, Ops::Base::CeilDiv(dimSize, factor), totalCountI64),
                        OP_LOGE(context_, "totalCount overflow: ax=%d, outerProduct=%ld, dimSize=%ld, factor=%ld", ax,
                                outerProduct, dimSize, factor),
                        return ge::GRAPH_FAILED);
            uint64_t totalCount = static_cast<uint64_t>(totalCountI64);
            uint64_t perCoreCount = Ops::Base::CeilDiv(totalCount, static_cast<uint64_t>(coreNum_));
            OP_CHECK_IF(perCoreCount == 0U, OP_LOGE(context_, "perCoreCount is 0, totalCount=%lu", totalCount),
                        return ge::GRAPH_FAILED);
            uint32_t realCoreNum = static_cast<uint32_t>(Ops::Base::CeilDiv(totalCount, perCoreCount));

            double coreRatio = static_cast<double>(realCoreNum) / static_cast<double>(coreNum_);
            if (coreRatio >= 0.8 || realCoreNum > bestRealCore) {
                bestAxis = ax;
                bestFactor = factor;
                bestTotalCount = totalCount;
                found = true;
                if (realCoreNum > bestRealCore) {
                    bestRealCore = realCoreNum;
                }
            }
        }

        if (ax > 0) {
            outerProduct /= outShape_[ax - 1];
            OP_CHECK_IF(!SafeMulI64(cumInnerProduct, dimSize, cumInnerProduct),
                        OP_LOGE(context_, "cumInnerProduct overflow at axis %d: cumInnerProduct=%ld dimSize=%ld", ax,
                                cumInnerProduct, dimSize),
                        return ge::GRAPH_FAILED);
        }
    }

    if (!found) {
        // Fallback: cut N axis, factor=1, totalCount=1
        bestAxis = STB_AXIS_N;
        bestFactor = 1;
        bestTotalCount = 1;
    }

    ubAxis_ = static_cast<uint8_t>(bestAxis);
    ubFactor_ = static_cast<uint32_t>(bestFactor);
    totalCount_ = bestTotalCount;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SpaceToBatchTiling::DoTiling()
{
    auto ret = ParamCheck();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ParamCheck failed"), return ret);

    ret = ComputeOutShape();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ComputeOutShape failed"), return ret);

    ret = GetSocInfo();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "GetSocInfo failed"), return ret);

    ret = DoOpTiling();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "DoOpTiling failed"), return ret);

    // Fill TilingData
    auto tilingData = context_->GetTilingData<SpaceToBatchTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    for (size_t i = 0; i < STB_AXIS_COUNT; ++i) {
        tilingData->inShape[i] = inShape_[i];
        tilingData->outShape[i] = outShape_[i];
    }
    tilingData->blockSize = blockSize_;
    for (size_t i = 0; i < PADDINGS_ROWS; ++i) {
        for (size_t j = 0; j < PADDINGS_COLS; ++j) {
            tilingData->paddings[i][j] = paddings_[i][j];
        }
    }
    tilingData->totalCount = totalCount_;
    tilingData->bufferSize = bufferSize_;
    tilingData->ubAxis = ubAxis_;
    tilingData->ubFactor = ubFactor_;

    uint64_t perCoreCount = 0;
    if (totalCount_ == 0) {
        realCoreNum_ = 1;
    } else {
        perCoreCount = Ops::Base::CeilDiv(totalCount_, static_cast<uint64_t>(coreNum_));
        OP_CHECK_IF(perCoreCount == 0U, OP_LOGE(context_, "perCoreCount is 0, totalCount=%lu", totalCount_),
                    return ge::GRAPH_FAILED);
        realCoreNum_ = static_cast<uint32_t>(Ops::Base::CeilDiv(totalCount_, perCoreCount));
    }
    tilingData->perCoreCount = perCoreCount;

    const uint64_t tilingKey = GET_TPL_TILING_KEY(ubAxis_);
    OP_LOGI(context_, "tilingKey=%lu, ubAxis=%u, ubFactor=%u, totalCount=%lu, perCoreCount=%lu, bufferSize=%u",
            tilingKey, ubAxis_, ubFactor_, totalCount_, perCoreCount, bufferSize_);
    OP_LOGI(context_, "inShape=%s, outShape=%s, blockSize=%ld, paddings=[%ld,%ld,%ld,%ld]",
            ArrToStr(inShape_, STB_AXIS_COUNT).c_str(), ArrToStr(outShape_, STB_AXIS_COUNT).c_str(), blockSize_,
            paddings_[0][0], paddings_[0][1], paddings_[1][0], paddings_[1][1]);
    OP_LOGI(context_->GetNodeName(),
            "SpaceToBatch TilingData: inShape=%s outShape=%s blockSize=%ld paddings=[%ld,%ld,%ld,%ld] "
            "totalCount=%lu perCoreCount=%lu ubAxis=%u ubFactor=%u bufferSize=%u",
            ArrToStr(inShape_, STB_AXIS_COUNT).c_str(), ArrToStr(outShape_, STB_AXIS_COUNT).c_str(), blockSize_,
            paddings_[0][0], paddings_[0][1], paddings_[1][0], paddings_[1][1], tilingData->totalCount,
            tilingData->perCoreCount, tilingData->ubAxis, tilingData->ubFactor, tilingData->bufferSize);

    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(realCoreNum_);

    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4SpaceToBatch(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    SpaceToBatchTiling tiling{context};
    return tiling.DoTiling();
}

static ge::graphStatus TilingPrepareForSpaceToBatch([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SpaceToBatch)
    .Tiling(Tiling4SpaceToBatch)
    .TilingInputsDataDependency({INPUT_IDX_PADDINGS})
    .TilingParse<SpaceToBatchCompileInfo>(TilingPrepareForSpaceToBatch);

} // namespace optiling
