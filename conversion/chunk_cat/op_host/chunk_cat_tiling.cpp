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
 * \file chunk_cat_tiling.cpp
 * \brief
 */

#include <string>
#include <vector>

#include "chunk_cat_tiling.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_host/tiling_base_util.h"

namespace optiling {

static void ReportTilingFailure(const char* opName, const char* reason)
{
    // GetNodeName() may return nullptr when node name is missing; fall back to "nil"
    // to keep UB-safe string construction and still report EZ1008.
    const std::string opNameStr(opName == nullptr ? "nil" : opName);
    const std::string reasonStr(reason);
    const std::string msg = "Failed to execute operator " + opNameStr + ". Reason: " + reasonStr + ".";
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opNameStr.c_str(), reasonStr.c_str()};
    OP_LOGE_WITHOUT_REPORT(opNameStr.c_str(), "%s", msg.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", msgKey, msgValue);
}

constexpr uint32_t UB_BLOCK_SIZE = 32;    // UB块大小
constexpr uint32_t TRANS_BLOCK = 16;      // 转置行数
constexpr uint32_t RESERVE_UB = 256;      // 接口获取UB的预留空间
constexpr uint32_t HALF = 2;              // 半对齐/UB对半切分
constexpr uint32_t ONETHIRD = 3;          // UB对三切分
constexpr uint32_t DEFAUL_TILING_KEY = 0; // 默认tiling key
constexpr uint32_t NUM_THIRTY_TWO = 32;
constexpr int64_t PIPE_DEPTH = CHUNK_CAT_PIPE_DEPTH; // ping-pong UB buffers of the arch35 kernel
constexpr int64_t PIPE_MIN_BLOCK_ELEMS = 65536;      // below this the extra scalar work costs more than it saves

static const std::set<ge::DataType> supportedDtype = {ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16};

std::string ChunkCatTiling::TilingDataToString() const
{
    return "blockRowNum = " + std::to_string(blockRowNum_) + ", blockColNum = " + std::to_string(blockColNum_) +
           ", dim = " + std::to_string(dim_) + ", numChunk = " + std::to_string(numChunk_) +
           ", outputRow = " + std::to_string(outputRow_) + ", outputCol = " + std::to_string(outputCol_) +
           ", blockRowFactor = " + std::to_string(blockRowFactor_) +
           ", blockColFactor = " + std::to_string(blockColFactor_) +
           ", tailBlockRowFactor = " + std::to_string(tailBlockRowFactor_) +
           ", tailBlockColFactor = " + std::to_string(tailBlockColFactor_) +
           ", ubRowFactor = " + std::to_string(ubRowFactor_) + ", ubColFactor = " + std::to_string(ubColFactor_) +
           ", inputNum = " + std::to_string(inputNum_) + ", inUbSize = " + std::to_string(inUbSize_) +
           ", outUbSize = " + std::to_string(outUbSize_) + ", isAllAlign = " + std::to_string(isAllAlign_) +
           ", isHalfAlign = " + std::to_string(isHalfAlign_) + ", isOneConcat = " + std::to_string(isOneConcat_) +
           ", isAscend960dt = " + std::to_string(isAscend960dt_) + ", usedCoreNum = " + std::to_string(usedCoreNum_) +
           ", usePipeline = " + std::to_string(usePipeline_) + ", bypassL2 = " + std::to_string(bypassL2_);
}

// 获取硬件信息
ge::graphStatus ChunkCatTiling::GetPlatformInfo()
{
    // 获取ubsize coreNum_
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        ReportTilingFailure(context_->GetNodeName(), "ChunkCatTiling failed because platform info is null");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum_ = ascendcPlatform.GetCoreNumAiv();
    if (coreNum_ == 0) {
        std::string reason = "ChunkCatTiling failed to get AIV core number, actual=" + std::to_string(coreNum_);
        ReportTilingFailure(context_->GetNodeName(), reason.c_str());
        return ge::GRAPH_FAILED;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    if (ubSize_ == 0) {
        std::string reason = "ChunkCatTiling failed to get UB size, actual=" + std::to_string(ubSize_);
        ReportTilingFailure(context_->GetNodeName(), reason.c_str());
        return ge::GRAPH_FAILED;
    }
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, l2Size_);
    sysWorkspaceSize_ = ascendcPlatform.GetLibApiWorkSpaceSize();
    isRegBase = Ops::Base::IsRegbaseSocVersion(context_);
    pipeDepth_ = isRegBase ? PIPE_DEPTH : 1; // the arch35 kernel is the only pipelined one
    // Ascend960 (DAV_9201/9202) 共用同一套 tiling 适配逻辑
    isAscend960dt_ = ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9201 ||
                     ascendcPlatform.GetCurNpuArch() == NpuArch::DAV_9202;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ChunkCatTiling::GetAttrParams()
{
    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    const int64_t* dimPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(dimPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "dim"), return ge::GRAPH_FAILED);
    dim_ = static_cast<int64_t>(*dimPtr);
    OP_CHECK_IF(dim_ != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dim", std::to_string(dim_).c_str(),
                                                      "only dim = 0 is supported"),
                return ge::GRAPH_FAILED);
    const int64_t* numChunkPtr = attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_IF(numChunkPtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "num_chunks"),
                return ge::GRAPH_FAILED);
    numChunk_ = static_cast<int64_t>(*numChunkPtr);
    OP_CHECK_IF(
        numChunk_ <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "num_chunks", std::to_string(numChunk_).c_str(),
                                              "num_chunks must be greater than 0"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ChunkCatTiling::GetDtypeUbInfo()
{
    // 获取数据类型
    auto inputDesc = context_->GetDynamicInputDesc(0, 0);
    if (inputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x[0].desc");
        return ge::GRAPH_FAILED;
    }
    auto inputDataType = inputDesc->GetDataType();
    auto outputDesc = context_->GetOutputDesc(0);
    if (outputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "y.desc");
        return ge::GRAPH_FAILED;
    }
    auto outputDataType = outputDesc->GetDataType();
    OP_CHECK_IF(
        supportedDtype.count(inputDataType) == 0,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(inputDataType).c_str(),
                                              "supported dtypes are float32, float16 and bfloat16"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        supportedDtype.count(outputDataType) == 0,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(outputDataType).c_str(),
                                              "supported dtypes are float32, float16 and bfloat16"),
        return ge::GRAPH_FAILED);
    if (inputDataType == ge::DT_FLOAT && outputDataType != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(outputDataType).c_str(),
                                              "y must be float32 when x is float32");
        return ge::GRAPH_FAILED;
    }
    srcDtypeSize_ = ge::GetSizeByDataType(inputDataType);
    OP_CHECK_IF(srcDtypeSize_ == 0,
                ReportTilingFailure(context_->GetNodeName(), "ChunkCatTiling failed because input dtype size is 0"),
                return ge::GRAPH_FAILED);
    srcEleUbBlock_ = UB_BLOCK_SIZE / srcDtypeSize_;
    dstDtypeSize_ = ge::GetSizeByDataType(outputDataType);
    uint32_t reserveUb = isRegBase ? 0 : RESERVE_UB;
    if (inputDataType != outputDataType) {
        inUbSize_ = (ubSize_ + reserveUb) / ONETHIRD;
    } else {
        inUbSize_ = (ubSize_ + reserveUb) / HALF;
    }
    outUbSize_ = (ubSize_ + reserveUb) - inUbSize_;
    inUbSizeRaw_ = inUbSize_;
    outUbSizeRaw_ = outUbSize_;
    AlignUbSizeForPipeline();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ChunkCatTiling::GetInputInfo()
{
    // 获取属性
    if (GetAttrParams() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto computeNodeInfo = context_->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        ReportTilingFailure(context_->GetNodeName(), "ChunkCatTiling failed because compute node info is null");
        return ge::GRAPH_FAILED;
    }
    auto anchorInstanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    if (anchorInstanceInfo == nullptr) {
        ReportTilingFailure(context_->GetNodeName(), "ChunkCatTiling failed because anchor instance info is null");
        return ge::GRAPH_FAILED;
    }
    inputNum_ = anchorInstanceInfo->GetInstanceNum();
    OP_CHECK_IF(inputNum_ == 0, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    // 获取数据类型
    if (GetDtypeUbInfo() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ChunkCatTiling::CalculateOutputInfo()
{
    tensorCols_.clear();
    for (int64_t i = 0; i < inputNum_; i++) {
        auto inputTensorShapePtr = context_->GetDynamicInputShape(0, i);
        if (inputTensorShapePtr == nullptr) {
            OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), ("x[" + std::to_string(i) + "].shape").c_str());
            return ge::GRAPH_FAILED;
        }
        gert::Shape inputTensorShape = inputTensorShapePtr->GetStorageShape();

        int64_t chunkDimSize = inputTensorShape.GetDim(dim_);
        int64_t chunkCol = (chunkDimSize + numChunk_ - 1) / numChunk_;

        int64_t dim0Size = numChunk_;
        int64_t dim1Size = chunkCol;
        int64_t inputTensorDimNum = inputTensorShape.GetDimNum();
        for (int64_t j = 0; j < dim_; j++) {
            dim0Size *= inputTensorShape.GetDim(j);
        }
        for (int64_t j = dim_ + 1; j < inputTensorDimNum; j++) {
            dim1Size *= inputTensorShape.GetDim(j);
        }
        if (i == 0) {
            outputRow_ = dim0Size;
        } else if (outputRow_ != dim0Size) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(dim0Size).c_str(),
                                                  "op expects same sizes of 0,...,dim-1 dimensions for all tensors");
            return ge::GRAPH_FAILED;
        }
        if (dim1Size % srcEleUbBlock_ != 0) {
            isAllAlign_ = false;
        }
        if (dim1Size % (srcEleUbBlock_ / 2) != 0) {
            isHalfAlign_ = false;
        }
        outputCol_ += dim1Size;
        tensorCols_.push_back(dim1Size);
    }
    isOneConcat_ = (outputRow_ == 1) && (!isAllAlign_);
    DecideL2Bypass();
    return ge::GRAPH_SUCCESS;
}

bool ChunkCatTiling::IsEmptyOutput() const { return outputRow_ == 0 || outputCol_ == 0; }

void ChunkCatTiling::SetEmptyTiling()
{
    // Empty output must not enter DoUbSplit/DoBlockSplit (integer div-by-zero when
    // outputCol_/outputRow_ is 0). Keep ub factors non-zero so kernel Process() does
    // GetAlign(0, 1) / 1 == 0 loops and skips work; blockColNum_/blockRowNum_ stay 1
    // so InitCommon never divides by zero.
    OP_LOGD(context_, "ChunkCat empty output (outputRow=%ld, outputCol=%ld), skip split", outputRow_, outputCol_);
    blockRowNum_ = 1;
    blockColNum_ = 1;
    blockRowFactor_ = outputRow_;
    blockColFactor_ = outputCol_;
    tailBlockRowFactor_ = outputRow_;
    tailBlockColFactor_ = outputCol_;
    ubRowFactor_ = 1;
    ubColFactor_ = 1;
    usedCoreNum_ = 1;
    usePipeline_ = false;
}

void ChunkCatTiling::DoUbSplit()
{
    if (isRegBase) {
        // 列切
        uint32_t colLimit = inUbSize_ / pipeDepth_ / srcDtypeSize_;
        colLimit = colLimit - NUM_THIRTY_TWO * srcEleUbBlock_;
        int64_t ubColLoop = (outputCol_ + colLimit - 1) / colLimit;
        ubColFactor_ = (outputCol_ + ubColLoop - 1) / ubColLoop;
        ubColFactor_ = (ubColFactor_ + srcEleUbBlock_ - 1) / srcEleUbBlock_ * srcEleUbBlock_;
        ubColFactor_ = ubColFactor_ > colLimit ? colLimit : ubColFactor_;
        // 行切
        uint32_t rowLimit = ubColLoop == 1 ? colLimit / ubColFactor_ : 1;
        int64_t ubRowLoop = (outputRow_ + rowLimit - 1) / rowLimit;
        ubRowFactor_ = (outputRow_ + ubRowLoop - 1) / ubRowLoop;
    } else if (isAllAlign_ || isOneConcat_) {
        // 列切
        uint32_t colLimit = inUbSize_ / srcDtypeSize_;
        colLimit = (isOneConcat_) ? colLimit - 32 * (srcEleUbBlock_ - 1) : colLimit;
        int64_t ubColLoop = (outputCol_ + colLimit - 1) / colLimit;
        ubColFactor_ = (outputCol_ + ubColLoop - 1) / ubColLoop;
        ubColFactor_ = (ubColFactor_ + srcEleUbBlock_ - 1) / srcEleUbBlock_ * srcEleUbBlock_;
        ubColFactor_ = ubColFactor_ > colLimit ? colLimit : ubColFactor_;
        // 行切
        uint32_t rowLimit = ubColLoop == 1 ? colLimit / ubColFactor_ : 1;
        int64_t ubRowLoop = (outputRow_ + rowLimit - 1) / rowLimit;
        ubRowFactor_ = (outputRow_ + ubRowLoop - 1) / ubRowLoop;
    } else {
        // 行切
        uint32_t rowLimit = isHalfAlign_ ? TRANS_BLOCK * HALF : TRANS_BLOCK * srcEleUbBlock_;
        int64_t ubRowLoop = (outputRow_ + rowLimit - 1) / rowLimit;
        ubRowFactor_ = (outputRow_ + ubRowLoop - 1) / ubRowLoop;
        // 列切
        uint32_t colLimit = inUbSize_ / rowLimit / srcDtypeSize_ - 2 * srcEleUbBlock_;
        int64_t ubColLoop = (outputCol_ + colLimit - 1) / colLimit;
        ubColFactor_ = (outputCol_ + ubColLoop - 1) / ubColLoop;
        ubColFactor_ = (ubColFactor_ + srcEleUbBlock_ - 1) / srcEleUbBlock_ * srcEleUbBlock_;
        ubColFactor_ = ubColFactor_ > colLimit ? colLimit : ubColFactor_;
    }
}

void ChunkCatTiling::DoBlockSplit()
{
    // 行切
    blockRowFactor_ = (outputRow_ + coreNum_ - 1) / coreNum_;
    blockRowFactor_ = (blockRowFactor_ + ubRowFactor_ - 1) / ubRowFactor_ * ubRowFactor_;
    blockRowNum_ = (outputRow_ + blockRowFactor_ - 1) / blockRowFactor_;
    tailBlockRowFactor_ = outputRow_ - blockRowFactor_ * (blockRowNum_ - 1);
    tailBlockRowFactor_ = tailBlockRowFactor_ == 0 ? blockRowFactor_ : tailBlockRowFactor_;
    int64_t leftCoreNum = coreNum_ / blockRowNum_;
    // 列切
    blockColFactor_ = (outputCol_ + leftCoreNum - 1) / leftCoreNum;
    blockColFactor_ = (blockColFactor_ + ubColFactor_ - 1) / ubColFactor_ * ubColFactor_;
    blockColNum_ = (outputCol_ + blockColFactor_ - 1) / blockColFactor_;
    tailBlockColFactor_ = outputCol_ - blockColFactor_ * (blockColNum_ - 1);
    tailBlockColFactor_ = tailBlockColFactor_ == 0 ? blockColFactor_ : tailBlockColFactor_;
    usedCoreNum_ = blockRowNum_ * blockColNum_;
}

// 先切核：优先沿行方向把核铺满，行数不足时再沿列方向补足，最后才考虑UB切分
void ChunkCatTiling::DoBlockSplitFirst()
{
    // 行切：尽量让每个核都能参与计算
    blockRowFactor_ = (outputRow_ + coreNum_ - 1) / coreNum_;
    blockRowNum_ = (outputRow_ + blockRowFactor_ - 1) / blockRowFactor_;
    tailBlockRowFactor_ = outputRow_ - blockRowFactor_ * (blockRowNum_ - 1);
    tailBlockRowFactor_ = tailBlockRowFactor_ == 0 ? blockRowFactor_ : tailBlockRowFactor_;

    // 列切：行方向切分不足以铺满核时，剩余核沿列方向继续切分
    int64_t leftCoreNum = coreNum_ / blockRowNum_;
    blockColFactor_ = (outputCol_ + leftCoreNum - 1) / leftCoreNum;
    blockColFactor_ = (blockColFactor_ + static_cast<int64_t>(srcEleUbBlock_) - 1) /
                      static_cast<int64_t>(srcEleUbBlock_) * static_cast<int64_t>(srcEleUbBlock_);
    blockColNum_ = (outputCol_ + blockColFactor_ - 1) / blockColFactor_;
    tailBlockColFactor_ = outputCol_ - blockColFactor_ * (blockColNum_ - 1);
    tailBlockColFactor_ = tailBlockColFactor_ == 0 ? blockColFactor_ : tailBlockColFactor_;
    usedCoreNum_ = blockRowNum_ * blockColNum_;
}

void ChunkCatTiling::DoUbSplitByBlock()
{
    const int64_t align = static_cast<int64_t>(srcEleUbBlock_);
    int64_t rowAlign = 1;
    // 列切：UB能容纳的最大列数，各分支与DoUbSplit保持一致
    int64_t colLimit = static_cast<int64_t>(inUbSize_) / pipeDepth_ / static_cast<int64_t>(srcDtypeSize_);
    colLimit -= NUM_THIRTY_TWO * align;

    int64_t colCap = blockColFactor_ < colLimit ? blockColFactor_ : colLimit;
    ubColFactor_ = FindMaxAlignedDivisor(colCap, colLimit, align);
    if (ubColFactor_ == 0) {
        ubColFactor_ = FindMaxAlignedFactor(colCap, colLimit, align);
    }

    // 行切：行方向尽量取block行数的因子，使UB行循环无尾块
    int64_t colLoop = (blockColFactor_ + ubColFactor_ - 1) / ubColFactor_;
    int64_t rowLimit = static_cast<int64_t>(inUbSize_) / pipeDepth_ / colLoop / static_cast<int64_t>(srcDtypeSize_) /
                       ubColFactor_;
    int64_t rowCap = blockRowFactor_ < rowLimit ? blockRowFactor_ : rowLimit;
    ubRowFactor_ = FindMaxAlignedDivisor(rowCap, rowLimit, rowAlign);
    if (ubRowFactor_ < 1) {
        ubRowFactor_ = rowCap > 0 ? rowCap : 1;
    }
}

int64_t ChunkCatTiling::FindMaxAlignedDivisor(int64_t block, int64_t limit, int64_t align) const
{
    if (block <= 0 || limit <= 0 || align <= 0) {
        return 0;
    }
    int64_t upper = block < limit ? block : limit;
    upper = upper / align * align;
    for (int64_t factor = upper; factor >= align; factor -= align) {
        if (block % factor == 0) {
            return factor;
        }
    }
    return 0;
}

int64_t ChunkCatTiling::FindMaxAlignedFactor(int64_t block, int64_t limit, int64_t align) const
{
    int64_t factor = block < limit ? block : limit;
    if (factor <= 0) {
        return 1;
    }
    if (align <= 0 || factor < align) {
        return factor;
    }
    return factor / align * align;
}

void ChunkCatTiling::SetTilingData(ChunkCatTilingData* tilingData)
{
    tilingData->isAllAlign = isAllAlign_;
    tilingData->isHalfAlign = isHalfAlign_;
    tilingData->isOneConcat = isOneConcat_;
    tilingData->bypassL2 = bypassL2_;
    tilingData->usePipeline = usePipeline_;
    tilingData->dim = dim_;
    tilingData->numChunk = numChunk_;
    tilingData->outputRow = outputRow_;
    tilingData->outputCol = outputCol_;
    tilingData->blockRowFactor = blockRowFactor_;
    tilingData->blockColFactor = blockColFactor_;
    tilingData->tailBlockRowFactor = tailBlockRowFactor_;
    tilingData->tailBlockColFactor = tailBlockColFactor_;
    tilingData->ubRowFactor = ubRowFactor_;
    tilingData->ubColFactor = ubColFactor_;
    tilingData->inputNum = inputNum_;
    tilingData->inUbSize = inUbSize_;
    tilingData->outUbSize = outUbSize_;
    tilingData->blockRowNum = blockRowNum_;
    tilingData->blockColNum = blockColNum_;

    size_t* workspaceSize = context_->GetWorkspaceSizes(1);
    *workspaceSize = sysWorkspaceSize_;
    context_->SetTilingKey(DEFAUL_TILING_KEY);
    context_->SetBlockDim(usedCoreNum_);
}

void ChunkCatTiling::AlignUbSizeForPipeline()
{
    inUbSize_ = inUbSizeRaw_;
    outUbSize_ = outUbSizeRaw_;
    if (pipeDepth_ <= 1) {
        return;
    }
    // Every ping-pong buffer has to start at a 32B aligned address.
    int64_t unit = pipeDepth_ * static_cast<int64_t>(UB_BLOCK_SIZE);
    inUbSize_ = inUbSize_ / unit * unit;
    outUbSize_ = outUbSize_ / unit * unit;
}

bool ChunkCatTiling::PipelineFeasible() const
{
    // A tile holds at most two partial pieces of tensors that are not narrower than a tile, plus
    // every tensor narrower than a tile. The pipelined kernel does not support the mid-tile flush
    // the serial kernel does after NUM_THIRTY_ONE pieces, so keep the bound below that.
    int64_t narrowNum = 0;
    for (int64_t tensorCol : tensorCols_) {
        if (tensorCol > 0 && tensorCol < ubColFactor_) {
            narrowNum++;
        }
    }
    if (!PipelinePieceLimitOk(narrowNum)) {
        return false;
    }
    return blockRowFactor_ * blockColFactor_ >= PIPE_MIN_BLOCK_ELEMS;
}

void ChunkCatTiling::DisablePipeline()
{
    pipeDepth_ = 1;
    usePipeline_ = false;
    AlignUbSizeForPipeline();
}

bool ChunkCatTiling::FinalizePipeline()
{
    usePipeline_ = PipelineEnabled() && PipelineFeasible();
    if (PipelineEnabled() && !usePipeline_) {
        // too many narrow tensors or too little data per block
        DisablePipeline();
        return true;
    }
    return false;
}

void ChunkCatTiling::DecideL2Bypass()
{
    // The output is written once and never read back. Once input and output together do not fit
    // into L2, caching the output evicts the input stream, so the kernel writes it with L2 bypass.
    bypassL2_ = false;
    // only the arch35 kernel evaluates the flag
    if (!isRegBase || srcDtypeSize_ == 0 || dstDtypeSize_ == 0 || outputRow_ == 0) {
        return;
    }
    int64_t totalElements = outputRow_ * outputCol_;
    int64_t totalBytes = totalElements * (static_cast<int64_t>(srcDtypeSize_) + static_cast<int64_t>(dstDtypeSize_));
    bypassL2_ = NeedBypassL2(totalBytes, l2Size_);
}

static ge::graphStatus Tiling4ChunkCat(gert::TilingContext* context)
{
    OP_LOGD(context, "ChunkCatTiling");
    ChunkCatTiling tiling(context);
    OP_CHECK_IF(tiling.GetPlatformInfo() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "GetPlatformInfo error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tiling.GetInputInfo() != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(context, "GetInputInfo error"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(tiling.CalculateOutputInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context, "CalculateOutputInfo error"), return ge::GRAPH_FAILED);
    // Empty output must short-circuit before any split path (both 960 and non-960
    // divide by derived factors that become 0 when outputRow_/outputCol_ is 0).
    if (tiling.IsEmptyOutput()) {
        tiling.SetEmptyTiling();
    } else {
        if (tiling.IsAscend960()) {
            tiling.DoBlockSplitFirst();
            tiling.DoUbSplitByBlock();
        } else {
            tiling.DoUbSplit();
            tiling.DoBlockSplit();
        }
        if (tiling.FinalizePipeline()) {
            // keep the single-buffer kernel and split again with the full UB buffers
            if (tiling.IsAscend960()) {
                tiling.DoBlockSplitFirst();
                tiling.DoUbSplitByBlock();
            } else {
                tiling.DoUbSplit();
                tiling.DoBlockSplit();
            }
        }
    }

    ChunkCatTilingData* tilingData = context->GetTilingData<ChunkCatTilingData>();
    if (tilingData == nullptr) {
        ReportTilingFailure(context->GetNodeName(), "ChunkCatTiling failed because tiling data is null");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(memset_s(tilingData, sizeof(ChunkCatTilingData), 0, sizeof(ChunkCatTilingData)) != EOK,
                ReportTilingFailure(context->GetNodeName(), "ChunkCatTiling failed to set tiling data"),
                return ge::GRAPH_FAILED);
    tiling.SetTilingData(tilingData);
    OP_LOGD(context, "tiling data: %s", tiling.TilingDataToString().c_str());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4ChunkCat([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkCat).Tiling(Tiling4ChunkCat).TilingParse<ChunkCatCompileInfo>(TilingPrepare4ChunkCat);
} // namespace optiling
