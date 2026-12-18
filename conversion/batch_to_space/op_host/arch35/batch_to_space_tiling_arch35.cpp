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
#include "conversion/batch_to_space/op_kernel/arch35/batch_to_space_tiling_data.h"
#include "conversion/batch_to_space/op_kernel/arch35/batch_to_space_tiling_key.h"
#include "platform/platform_ascendc.h"
#include "op_host/util/platform_util.h"
#include "op_host/util/math_util.h"
#include "op_host/util/const_util.h"
#include "common/inc/op_host/math_log.h"

namespace optiling {

static constexpr size_t INPUT_IDX_X = 0;
static constexpr size_t INPUT_IDX_CROPS = 1;
static constexpr size_t CROPS_SIZE = 4;
static constexpr size_t AXIS_N = 0;
static constexpr size_t AXIS_H = 1;
static constexpr size_t AXIS_W = 2;
static constexpr size_t AXIS_C = 3;
static constexpr uint32_t MAX_BUFFER_SIZE = 64 * 1024;
static constexpr uint32_t BUFFER_NUM = 2;
static constexpr double MIN_CORE_UTIL_RATIO = 0.8;

inline bool SafeMulI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_mul_overflow(a, b, &r); }
inline bool SafeSubI64(int64_t a, int64_t b, int64_t& r) { return !__builtin_sub_overflow(a, b, &r); }

class BatchToSpaceTiling {
public:
    explicit BatchToSpaceTiling(gert::TilingContext* context) : context_(context) {}
    ge::graphStatus DoTiling();

private:
    ge::graphStatus GetSocInfo();
    ge::graphStatus GetParams();
    ge::graphStatus ComputeAndSetTiling();

    void InitElementSizes();
    void DoCacheLineTiling(int64_t alignedC, int32_t& startAxis, int64_t& clInnerProduct, int64_t& minUbFactor,
                           int64_t& outerProduct);
    void DoTiling(int64_t alignedC, int32_t startAxis, int64_t minUbFactor, int64_t clInnerProduct,
                  int64_t outerProduct);
    ge::graphStatus SetTilingData();
    ge::graphStatus SetEmptyTilingData();

    gert::TilingContext* context_;
    uint32_t ubSize_{0};
    uint32_t coreNum_{0};
    uint32_t ubBlockSize_{0};
    uint32_t cacheLineSize_{0};

    int64_t inShape_[AXIS_COUNT]{0};
    int64_t outShape_[AXIS_COUNT]{0};
    int64_t blockSize_{0};
    int64_t crops_[CROPS_SIZE]{0};
    int32_t dSize_{0};

    uint32_t bufferSize_{0};
    uint32_t bufferSizeElements_{0};
    uint32_t ubBlockElements_{0};
    uint32_t cacheLineElements_{0};

    uint8_t ubAxis_{0};
    uint32_t ubFactor_{0};
    uint64_t totalCount_{0};
    uint64_t perCoreCount_{0};
};

ge::graphStatus BatchToSpaceTiling::GetSocInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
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

ge::graphStatus BatchToSpaceTiling::GetParams()
{
    // get data type size
    auto inputValueDesc = context_->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputValueDesc);
    auto inputDataType = inputValueDesc->GetDataType();
    dSize_ = ge::GetSizeByDataType(inputDataType);
    OP_CHECK_IF(
        dSize_ <= 0,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(inputDataType).c_str(),
                                              "The dtype of x is not supported"),
        return ge::GRAPH_FAILED);

    // get input shape
    auto xInputShape = context_->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xInputShape);
    auto xShape = xInputShape->GetStorageShape();
    OP_CHECK_IF(
        xShape.GetDimNum() != AXIS_COUNT,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                 std::to_string(xShape.GetDimNum()).c_str(), "The rank of x must be 4"),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i < AXIS_COUNT; ++i) {
        inShape_[i] = xShape.GetDim(i);
    }

    // get block_size attribute
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto blockSizePtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, blockSizePtr);
    blockSize_ = *blockSizePtr;
    OP_CHECK_IF(
        blockSize_ <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_size", std::to_string(blockSize_).c_str(),
                                              "The value of block_size must be positive"),
        return ge::GRAPH_FAILED);

    // get crops values (default to 0 if const data not available, e.g. TTK const mode)
    const gert::Tensor* cropsTensor = context_->GetInputTensor(INPUT_IDX_CROPS);
    gert::Shape cropsShape;
    if (cropsTensor != nullptr) {
        OP_CHECK_IF(static_cast<size_t>(cropsTensor->GetShapeSize()) != CROPS_SIZE,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "crops",
                                                              std::to_string(cropsTensor->GetShapeSize()).c_str(),
                                                              "The element count of crops must be 4"),
                    return ge::GRAPH_FAILED);
    }
    // kernel 模式下 crops 是运行期输入（非 const）时 GetData 为空，共享 helper
    // GetConstIntToShape 会打 ERROR（"const tensor GetData is nullptr"），GE 编译会把
    // tiling 的错误日志判为算子编译失败。此处仅在 const 数据可取时读取，否则按 0
    // 处理（与既有 fallback 一致，与 infershape 的 IsConstTensor 门控同口径）。
    const bool cropsHasData = cropsTensor != nullptr && cropsTensor->GetData<int64_t>() != nullptr;
    if (cropsHasData && Ops::Base::GetConstIntToShape(context_, INPUT_IDX_CROPS, cropsShape)) {
        for (size_t i = 0; i < CROPS_SIZE; ++i) {
            crops_[i] = cropsShape[i];
            OP_CHECK_IF(crops_[i] < 0,
                        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "crops",
                                                              std::to_string(crops_[i]).c_str(),
                                                              "Each value of crops must be non-negative"),
                        return ge::GRAPH_FAILED);
        }
    } else {
        for (size_t i = 0; i < CROPS_SIZE; ++i) {
            crops_[i] = 0;
        }
    }

    // derive outShape
    int64_t bs2 = 0;
    OP_CHECK_IF(
        !SafeMulI64(blockSize_, blockSize_, bs2),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_size", std::to_string(blockSize_).c_str(),
                                              "block_size^2 overflows int64"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        inShape_[AXIS_N] % bs2 != 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(inShape_[AXIS_N]).c_str(),
                                              "The N of x must be divisible by block_size^2"),
        return ge::GRAPH_FAILED);
    outShape_[AXIS_N] = inShape_[AXIS_N] / bs2;
    int64_t hExpanded = 0;
    int64_t wExpanded = 0;
    OP_CHECK_IF(
        !SafeMulI64(inShape_[AXIS_H], blockSize_, hExpanded),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_size", std::to_string(blockSize_).c_str(),
                                              "H*block_size overflows int64"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        !SafeMulI64(inShape_[AXIS_W], blockSize_, wExpanded),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "block_size", std::to_string(blockSize_).c_str(),
                                              "W*block_size overflows int64"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeSubI64(hExpanded, crops_[0], hExpanded) || !SafeSubI64(hExpanded, crops_[1], outShape_[AXIS_H]),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "crops", "overflow",
                                                      "The H of y overflows int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!SafeSubI64(wExpanded, crops_[2], wExpanded) || !SafeSubI64(wExpanded, crops_[3], outShape_[AXIS_W]),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "crops", "overflow",
                                                      "The W of y overflows int64"),
                return ge::GRAPH_FAILED);
    outShape_[AXIS_C] = inShape_[AXIS_C];

    OP_CHECK_IF(outShape_[AXIS_N] < 0, OP_LOGE(context_, "N_out must not be negative"), return ge::GRAPH_FAILED);
    // H_out/W_out 允许为 0：crops 恰好裁剪至空是合法语义（仅负值非法）。
    OP_CHECK_IF(
        outShape_[AXIS_H] < 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "output_size",
                                              std::to_string(outShape_[AXIS_H]).c_str(), "H_out must not be negative"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(outShape_[AXIS_W] < 0, OP_LOGE(context_, "W_out must not be negative"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(outShape_[AXIS_C] < 0, OP_LOGE(context_, "C must not be negative"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

void BatchToSpaceTiling::InitElementSizes()
{
    bufferSize_ = std::min(ubSize_ / BUFFER_NUM, MAX_BUFFER_SIZE);
    bufferSizeElements_ = bufferSize_ / static_cast<uint32_t>(dSize_);
    ubBlockElements_ = ubBlockSize_ / static_cast<uint32_t>(dSize_);
    cacheLineElements_ = cacheLineSize_ / static_cast<uint32_t>(dSize_);
}

void BatchToSpaceTiling::DoCacheLineTiling(int64_t alignedC, int32_t& startAxis, int64_t& clInnerProduct,
                                           int64_t& minUbFactor, int64_t& outerProduct)
{
    // find startAxis: first axis (from tail) where contiguous data ≥ CacheLine
    // clInnerProduct = product of axes AFTER startAxis (rolled up during search)
    startAxis = static_cast<int32_t>(AXIS_COUNT) - 1;
    clInnerProduct = 1;
    for (int32_t ax = static_cast<int32_t>(AXIS_COUNT) - 1; ax >= 0; --ax) {
        int64_t dimSize = (ax == static_cast<int32_t>(AXIS_C)) ? alignedC : outShape_[ax];
        if (dimSize * clInnerProduct >= static_cast<int64_t>(cacheLineElements_)) {
            startAxis = ax;
            break;
        }
        clInnerProduct *= dimSize;
    }

    // minUbFactor: minimum elements on startAxis to fill one CacheLine
    int64_t startAxisStep = (startAxis == static_cast<int32_t>(AXIS_C)) ? static_cast<int64_t>(ubBlockElements_) : 1;
    int64_t clMinFactor = Ops::Base::CeilDiv(static_cast<int64_t>(cacheLineElements_), clInnerProduct);
    minUbFactor = Ops::Base::CeilAlign(std::max(startAxisStep, clMinFactor), startAxisStep);

    // outerProduct: product of all axes before startAxis
    outerProduct = 1;
    for (int32_t ax = 0; ax < startAxis; ++ax) {
        outerProduct *= outShape_[ax];
    }
}

void BatchToSpaceTiling::DoTiling(int64_t alignedC, int32_t startAxis, int64_t minUbFactor, int64_t clInnerProduct,
                                  int64_t outerProduct)
{
    uint8_t bestAxis = AXIS_N;
    uint32_t bestFactor = 1;
    // bestRealCore 初始化为 0 而非 1：保证首个可行候选必然被记录。
    // 否则当全部候选 realCoreNum == 1（小 shape）时无候选被记录，回退初值
    // totalCount=1 会漏拷后续数据块（如 N=2 只拷第 1 帧）。
    uint64_t bestRealCore = 0;

    int64_t cumInnerProduct = clInnerProduct;
    for (int32_t ax = startAxis; ax >= 0; --ax) {
        int64_t dimSize = (ax == static_cast<int32_t>(AXIS_C)) ? alignedC : outShape_[ax];
        int64_t step = (ax == static_cast<int32_t>(AXIS_C)) ? static_cast<int64_t>(ubBlockElements_) : 1;
        int64_t factorStart = (ax == startAxis) ? minUbFactor : step;

        for (int64_t factor = factorStart; factor <= dimSize; factor += step) {
            int64_t blockSize = factor * cumInnerProduct;
            if (blockSize > static_cast<int64_t>(bufferSizeElements_)) {
                break;
            }
            uint64_t totalCount = static_cast<uint64_t>(outerProduct * Ops::Base::CeilDiv(dimSize, factor));
            uint64_t perCoreCount = Ops::Base::CeilDiv(totalCount, static_cast<uint64_t>(coreNum_));
            uint64_t realCoreNum = Ops::Base::CeilDiv(totalCount, perCoreCount);
            if (static_cast<double>(realCoreNum) >= static_cast<double>(coreNum_) * MIN_CORE_UTIL_RATIO ||
                realCoreNum > bestRealCore) {
                bestAxis = static_cast<uint8_t>(ax);
                bestFactor = static_cast<uint32_t>(factor);
                if (realCoreNum > bestRealCore) {
                    bestRealCore = realCoreNum;
                }
            }
        }

        if (ax > 0) {
            outerProduct /= outShape_[ax - 1];
            cumInnerProduct *= dimSize;
        }
    }

    // totalCount 依据最终选定的 (bestAxis, bestFactor) 对齐重算：
    // 与搜索记录值公式一致；当搜索未记录任何候选（回退初值 N 轴/factor=1）时，
    // totalCount 必须为 CeilDiv(N, 1) 而非 1，否则 kernel 只处理第一个数据块。
    {
        int64_t outer = 1;
        for (int32_t ax = 0; ax < static_cast<int32_t>(bestAxis); ++ax) {
            outer *= outShape_[ax];
        }
        int64_t dim = (bestAxis == AXIS_C) ? alignedC : outShape_[bestAxis];
        totalCount_ = static_cast<uint64_t>(outer * Ops::Base::CeilDiv(dim, static_cast<int64_t>(bestFactor)));
    }

    ubAxis_ = bestAxis;
    ubFactor_ = bestFactor;
}

ge::graphStatus BatchToSpaceTiling::SetTilingData()
{
    perCoreCount_ = Ops::Base::CeilDiv(totalCount_, static_cast<uint64_t>(coreNum_));
    uint64_t realCoreNum = Ops::Base::CeilDiv(totalCount_, perCoreCount_);

    OP_LOGI(context_, "BatchToSpace tiling: ubAxis=%u ubFactor=%u totalCount=%lu perCoreCount=%lu realCoreNum=%lu",
            ubAxis_, ubFactor_, totalCount_, perCoreCount_, realCoreNum);

    auto tilingData = context_->GetTilingData<BatchToSpaceTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    for (size_t i = 0; i < AXIS_COUNT; ++i) {
        tilingData->inShape[i] = inShape_[i];
        tilingData->outShape[i] = outShape_[i];
    }
    tilingData->totalCount = totalCount_;
    tilingData->perCoreCount = perCoreCount_;
    tilingData->ubFactor = ubFactor_;
    tilingData->bufferSize = bufferSize_;
    tilingData->blockSize = blockSize_;
    tilingData->cropTop = crops_[0];
    tilingData->cropBottom = crops_[1];
    tilingData->cropLeft = crops_[2];
    tilingData->cropRight = crops_[3];

    OP_LOGI(context_,
            "TilingData: inShape=[%ld,%ld,%ld,%ld] outShape=[%ld,%ld,%ld,%ld] totalCount=%lu "
            "perCoreCount=%lu ubFactor=%u bufferSize=%u blockSize=%ld cropTop=%ld cropBottom=%ld "
            "cropLeft=%ld cropRight=%ld",
            tilingData->inShape[0], tilingData->inShape[1], tilingData->inShape[2], tilingData->inShape[3],
            tilingData->outShape[0], tilingData->outShape[1], tilingData->outShape[2], tilingData->outShape[3],
            tilingData->totalCount, tilingData->perCoreCount, tilingData->ubFactor, tilingData->bufferSize,
            tilingData->blockSize, tilingData->cropTop, tilingData->cropBottom, tilingData->cropLeft,
            tilingData->cropRight);

    const uint64_t tilingKey = GET_TPL_TILING_KEY(ubAxis_);
    OP_LOGI(context_, "tilingKey is %lu, ubAxis %u", tilingKey, ubAxis_);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(realCoreNum);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceTiling::SetEmptyTilingData()
{
    // 空输出（N_out 或 C 为 0）：kernel 在 Process 入口对 outShape 任一维为 0 直接返回，
    // 跳过切分搜索以避免零维参与 CacheLine/UB 计算。
    InitElementSizes();
    auto tilingData = context_->GetTilingData<BatchToSpaceTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);
    for (size_t i = 0; i < AXIS_COUNT; ++i) {
        tilingData->inShape[i] = inShape_[i];
        tilingData->outShape[i] = outShape_[i];
    }
    // 对齐 batch_to_space_nd SIMT 空输出策略（"防止输出为空，至少要1"）：
    // 空输出时仍给出发散的块数 1（而非 0），避免全 0 的退化 tiling 在
    // 动态/二进制下发时导致 tiling 数据拷贝异常（kernel 读取 tiling 触发核异常）。
    // kernel 侧由 Process 入口的 outShape 零维检查直接短路，不会发生任何搬运。
    tilingData->totalCount = 1;
    tilingData->perCoreCount = 1;
    tilingData->ubFactor = 1;
    tilingData->bufferSize = bufferSize_;
    tilingData->blockSize = blockSize_;
    tilingData->cropTop = crops_[0];
    tilingData->cropBottom = crops_[1];
    tilingData->cropLeft = crops_[2];
    tilingData->cropRight = crops_[3];

    OP_LOGI(context_, "BatchToSpace tiling: empty output, outShape=[%ld,%ld,%ld,%ld]", outShape_[AXIS_N],
            outShape_[AXIS_H], outShape_[AXIS_W], outShape_[AXIS_C]);
    context_->SetTilingKey(GET_TPL_TILING_KEY(AXIS_N));
    context_->SetBlockDim(1);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchToSpaceTiling::ComputeAndSetTiling()
{
    InitElementSizes();

    int64_t alignedC = Ops::Base::CeilAlign(outShape_[AXIS_C], static_cast<int64_t>(ubBlockElements_));
    int32_t startAxis;
    int64_t clInnerProduct, minUbFactor, outerProduct;
    DoCacheLineTiling(alignedC, startAxis, clInnerProduct, minUbFactor, outerProduct);

    DoTiling(alignedC, startAxis, minUbFactor, clInnerProduct, outerProduct);
    return SetTilingData();
}

ge::graphStatus BatchToSpaceTiling::DoTiling()
{
    auto ret = GetSocInfo();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "GetSocInfo failed"), return ret);
    ret = GetParams();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "GetParams failed"), return ret);

    // workspace：空/非空路径统一在分发前设置（对齐 batch_to_space_nd 的执行顺序）。
    // 空输出路径若提前 return 跳过此处，workspace 大小将保持未初始化值，
    // 动态/二进制下发时参数编组异常，kernel 读取 tiling 会触发 VECTOR_CORE_EXCEPTION。
    size_t* workSpaceSize = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workSpaceSize);
    workSpaceSize[0] = 0;

    // 任一输出维为 0 均走空输出路径（kernel Process 入口对 4 维统一短路）
    if (outShape_[AXIS_N] == 0 || outShape_[AXIS_H] == 0 || outShape_[AXIS_W] == 0 || outShape_[AXIS_C] == 0) {
        return SetEmptyTilingData();
    }
    ret = ComputeAndSetTiling();
    OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_, "ComputeAndSetTiling failed"), return ret);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BatchToSpaceTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for Arch35 architecture");
    BatchToSpaceTiling tiling(context);
    return tiling.DoTiling();
}

static ge::graphStatus TilingParseForBatchToSpace([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BatchToSpace)
    .Tiling(BatchToSpaceTilingFunc)
    .TilingInputsDataDependency({INPUT_IDX_CROPS})
    .TilingParse<BatchToSpaceCompileInfo>(TilingParseForBatchToSpace);
} // namespace optiling
