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
 * \file add_n_tiling_arch35.cpp
 * \brief
 */
#include "add_n_tiling_arch35.h"
#include "log/log.h"
#include <algorithm>
#include <iostream>

namespace optiling {
constexpr int64_t ASCEND_WORKSPACE = 0;
constexpr int64_t ADDN_BUFFER_NUM = 6; // db: 2 input + 1 output
constexpr int64_t GROUP_SIZE = 8;
constexpr int64_t ALINE_SIZE = 32;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr uint64_t TILINGKEY = 100ULL;
constexpr uint64_t TILINGKEY_FULLLOAD = 101ULL;
constexpr uint64_t TILINGKEY_OPT = 102ULL;
constexpr uint64_t TILINGKEY_NSPLIT = 103ULL;
constexpr int64_t ADDN_UNIFIED_FULLLOAD_UB_SIZE = 184LL * 1024LL;
// Admission for the N-split kernel (tiling key 103, add_n_regbase_nsplit.h).
// The kernel splits the inputs along N at the baseline group boundaries
// (first group + loopN * 8) and keeps the M tiles of the ElewiseTiling, so
// every block handles (M tile, group) units instead of all N inputs.  It is
// selected only when
//  - every block owns a single tile along M (blockFormer <= ubFormer) and
//    there are at most ADDN_NSPLIT_MAX_BLOCK_NUM such tiles: with more the
//    inputs are large enough for the base / opt kernels to reach the HBM
//    bandwidth, and the extra pass over the group sums would cost more than
//    the N split saves,
//  - the baseline has between ADDN_NSPLIT_MIN_GROUPS and
//    ADDN_NSPLIT_MAX_GROUPS groups; a block may process several of them, and
//    the upper bound keeps the group count inside the uint16 fields of the
//    reduce copies (DataCopyParams.blockCount is limited to 4095),
//  - the workspace for the group sums (groups * align32(M * sizeof(T)))
//    stays below ADDN_NSPLIT_MAX_WORKSPACE.
// The number of launched blocks is min(coreNum, tiles * groups).
// The arithmetic is unchanged (one row per group, reduced in the baseline
// order), so the result is bitwise identical to the base kernel.
// Other shapes keep their previous tiling key.
constexpr int64_t ADDN_NSPLIT_MIN_GROUPS = 8LL;
constexpr int64_t ADDN_NSPLIT_MAX_GROUPS = 4095LL;
constexpr int64_t ADDN_NSPLIT_MAX_BLOCK_NUM = 16LL;
constexpr int64_t ADDN_NSPLIT_MAX_WORKSPACE = 4LL << 20;
// Schedule mode of the N-split kernel: SyncAll() parks every block until all
// of them have arrived, so every block has to be resident at the same time.
// Batch mode launches them together; CanUseNSplit keeps blockDim <= coreNum.
constexpr uint32_t ADDN_NSPLIT_SCHEDULE_MODE_BATCH = 1;
// Admission guard for the 102 kernel, calibrated on Ascend950 with TTK
// (msprof Task Duration):
//  - 87-case N/T sweep (5 runs/case) and 0.25MB-24MB total sweep (10 runs/case),
//  - at least two full groups must fit (2-stage ping-pong),
//  - 2B/4B dtypes: no fixed T<=8KB performance cap. The earlier 8KB guard
//    was conservative for low-bandwidth calibration; T>8KB is allowed as
//    long as two stages fit in UB (cases with T=9-12KB are blocked by base
//    MLP=1 on 4T/7.5T NPUs),
//  - 8B dtypes: T<=8KB needs N>=48; 8KB<T<=12KB needs N>=64. Below these
//    group counts the 2-stage prefetch cannot amortize its overhead and
//    measured slower than the base kernel. T>12KB does not fit two stages.
// T is the per-core tile bytes after tiling:
//   T = min(ubFormer, blockFormer) * dtypeSize
// There is intentionally no N upper bound: the calibrated N=98/105/128
// 2B cases were 1.07-1.64x faster than the base kernel.
// There is intentionally no total-bytes lower bound: total 0.25MB-16MB
// high-N/T-small cases were 1.6-2.9x faster, while full-load (101) already
// handles the tiny-total UB-resident cases.
constexpr int64_t ADDN_OPT_8B_TILE_BYTES = 8192LL;
constexpr int64_t ADDN_OPT_8B_EXT_TILE_BYTES = 12288LL;
constexpr int64_t ADDN_OPT_8B_MIN_N_SMALL_TILE = 48LL;
constexpr int64_t ADDN_OPT_8B_MIN_N_EXT_TILE = 64LL;
// N < GROUP_SIZE: one group per tile, so the 102 kernel continues the stream
// across the tiles of a block (next tile issued while the current one is
// consumed, output double buffered).  Selected only when a block owns at least
// ADDN_OPT_SMALL_N_MIN_TILES tiles.  UB layout is 2 stages x N inputs + 2
// outputs, so ubFormer is recomputed from the platform UB as
// (ubSize - ADDN_OPT_UB_RESERVE) / (2N + 2); blockFormer/blockNum keep the
// ElewiseTiling result.  Other N < 8 shapes keep the base kernel.
// 8B dtypes: only N <= ADDN_OPT_SMALL_N_8B_MAX_N.  Calibrated with TTK on
// Ascend950 (3 alternating rounds): int64 N=4 measured 1.00-1.04x vs the base
// kernel, N=5 0.94-1.05x, N=6/N=7 0.94-0.98x, so N >= 5 keeps the base kernel.
constexpr int64_t ADDN_OPT_SMALL_N_MIN = 2LL;
constexpr int64_t ADDN_OPT_SMALL_N_MIN_TILES = 2LL;
constexpr int64_t ADDN_OPT_SMALL_N_8B_MAX_N = 4LL;
constexpr int64_t ADDN_OPT_UB_RESERVE = 512LL;

class AddNTiling {
public:
    explicit AddNTiling(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus RunTiling();
    AddNTilingData tiling;

protected:
    ge::graphStatus CheckDtype();
    ge::graphStatus CheckShape();
    ge::graphStatus SetTilingData();
    ge::graphStatus SetTilingKey();
    ge::graphStatus GetCompileInfo();
    ge::graphStatus CalcTiling();
    ge::graphStatus WriteTilingData(const Ops::Base::ElewiseTilingData& elewiseTilingData);
    ge::graphStatus CheckOpParam();
    bool IsFullLoad() const;
    bool CanUseOpt();
    bool CanUseNSplit();
    ge::graphStatus CalcSmallNOptTiling(const Ops::Base::ElewiseTilingData& elewiseTilingData);

private:
    gert::TilingContext* tilingContext = nullptr;
    int64_t coreNum_{0};
    int64_t ubSize_{0};
    int64_t sysWorkspaceSize_{0};

    int64_t dtypeSize_ = 0;
    int64_t sizeN_ = 0;
    int64_t firstN_ = 0;
    int64_t loopN_ = 0;
    gert::Shape shape_;

    // N < GROUP_SIZE cross-tile stream (tiling key 102); valid when smallNOpt_.
    bool smallNOpt_{false};
    int64_t smallNUbFormer_{0};
    int64_t smallNLoopFormer_{0};
    int64_t smallNLoopTail_{0};
    int64_t smallNTailFormer_{0};
    int64_t smallNTailTail_{0};

    // N-split kernel (tiling key 103): workspace bytes for the group sums and
    // the number of launched blocks.
    int64_t nsplitWorkspaceBytes_{0};
    int64_t nsplitBlockDim_{1};
};

ge::graphStatus AddNTiling::SetTilingData()
{
    OP_LOGD(tilingContext->GetNodeName(), "AddNTiling SetTilingData enter.");
    if (tilingContext->GetRawTilingData() == nullptr) {
        OP_LOGE(tilingContext->GetNodeName(), "SetTilingData failed, GetRawTilingData is nullptr.");
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
    currentWorkspace[0] = ASCEND_WORKSPACE;

    return ge::GRAPH_SUCCESS;
}

bool AddNTiling::IsFullLoad() const
{
    int64_t sum2 = 1;
    for (size_t i = 0; i < shape_.GetDimNum(); i++) {
        sum2 = shape_.GetDim(i) * sum2;
    }
    sum2 = (sum2 * dtypeSize_ + ALINE_SIZE - 1) / ALINE_SIZE * ALINE_SIZE / dtypeSize_;
    const int64_t fullLoadUbSize = std::min(ubSize_, ADDN_UNIFIED_FULLLOAD_UB_SIZE);
    return (sizeN_ + 1) * sum2 * dtypeSize_ < fullLoadUbSize;
}

bool AddNTiling::CanUseOpt()
{
    // Opt is only used when two full groups fit (2-stage ping-pong).
    // Keep the base kernel for tiles where that does not hold.
    // N < GROUP_SIZE uses the cross-tile stream only when CalcSmallNOptTiling
    // has sized ubFormer for it; everything else keeps the base kernel.
    if (sizeN_ < GROUP_SIZE) {
        return smallNOpt_;
    }

    const int64_t maxGroup = (loopN_ > 0 && firstN_ < GROUP_SIZE) ? GROUP_SIZE : firstN_;
    const int64_t ubFormer = tiling.get_ubFormer();
    const int64_t blockFormer = tiling.get_blockFormer();
    const int64_t tileElems = ubFormer > blockFormer ? blockFormer : ubFormer;
    const int64_t tileBytes = tileElems * dtypeSize_;
    const int64_t ubBudget = ADDN_BUFFER_NUM * ubFormer * dtypeSize_;
    const int64_t twoGroupBytes = maxGroup * 2 * tileBytes + tileBytes;
    if (twoGroupBytes > ubBudget) {
        return false;
    }
    if (dtypeSize_ == 8) {
        if (tileBytes <= ADDN_OPT_8B_TILE_BYTES) {
            if (sizeN_ < ADDN_OPT_8B_MIN_N_SMALL_TILE) {
                return false;
            }
        } else if (tileBytes <= ADDN_OPT_8B_EXT_TILE_BYTES) {
            if (sizeN_ < ADDN_OPT_8B_MIN_N_EXT_TILE) {
                return false;
            }
        } else {
            return false;
        }
    }

    OP_LOGD(tilingContext->GetNodeName(),
            "AddN opt check: N=%ld firstN=%ld loopN=%ld maxGroup=%ld tileElems=%ld tileBytes=%ld "
            "twoGroupBytes=%ld ubBudget=%ld totalBytes=%ld",
            sizeN_, firstN_, loopN_, maxGroup, tileElems, tileBytes, twoGroupBytes, ubBudget,
            tiling.get_dim0() * (sizeN_ + 1) * dtypeSize_);
    return true;
}

bool AddNTiling::CanUseNSplit()
{
    // The M tiles of the ElewiseTiling stay as they are; every block must own
    // a single tile, and only few tiles are worth splitting along N.
    const int64_t blockNum = tiling.get_blockNum();
    if (blockNum < 1 || blockNum > ADDN_NSPLIT_MAX_BLOCK_NUM) {
        return false;
    }
    if (tiling.get_blockFormer() > tiling.get_ubFormer()) {
        return false;
    }
    if (sizeN_ <= GROUP_SIZE + 1) {
        return false;
    }
    const int64_t groups = 1 + loopN_;
    if (groups < ADDN_NSPLIT_MIN_GROUPS || groups > ADDN_NSPLIT_MAX_GROUPS) {
        return false;
    }
    const int64_t rowBytes = (tiling.get_dim0() * dtypeSize_ + ALINE_SIZE - 1) / ALINE_SIZE * ALINE_SIZE;
    nsplitWorkspaceBytes_ = groups * rowBytes;
    if (nsplitWorkspaceBytes_ > ADDN_NSPLIT_MAX_WORKSPACE) {
        nsplitWorkspaceBytes_ = 0;
        return false;
    }
    nsplitBlockDim_ = blockNum * groups < coreNum_ ? blockNum * groups : coreNum_;
    OP_LOGD(tilingContext->GetNodeName(),
            "AddN nsplit check: N=%ld firstN=%ld loopN=%ld groups=%ld M=%ld tiles=%ld blockDim=%ld rowBytes=%ld "
            "workspace=%ld",
            sizeN_, firstN_, loopN_, groups, tiling.get_dim0(), blockNum, nsplitBlockDim_, rowBytes,
            nsplitWorkspaceBytes_);
    return true;
}

// N < GROUP_SIZE: size ubFormer for the cross-tile stream, i.e.
// 2 stages x N inputs + 2 output buffers, and re-derive the per-block
// loop/tail fields from it.  blockFormer/blockNum are the ElewiseTiling
// result and are not changed.  The stream is only selected when a block owns
// at least ADDN_OPT_SMALL_N_MIN_TILES tiles; otherwise the base kernel stays.
ge::graphStatus AddNTiling::CalcSmallNOptTiling(const Ops::Base::ElewiseTilingData& elewiseTilingData)
{
    smallNOpt_ = false;

    if (dtypeSize_ == 8 && sizeN_ > ADDN_OPT_SMALL_N_8B_MAX_N) {
        return ge::GRAPH_SUCCESS;
    }
    const int64_t bufNum = 2 * sizeN_ + 2;
    int64_t ubTileBytes = (ubSize_ - ADDN_OPT_UB_RESERVE) / bufNum;
    ubTileBytes = ubTileBytes / ALINE_SIZE * ALINE_SIZE;
    const int64_t ubFormerOpt = ubTileBytes / dtypeSize_;
    const int64_t blockFormer = elewiseTilingData.blockFormer;
    const int64_t blockNum = elewiseTilingData.blockNum;
    if (ubFormerOpt <= 0 || blockFormer <= 0 || blockNum <= 0) {
        return ge::GRAPH_SUCCESS;
    }

    const int64_t tailBlockElems = elewiseTilingData.dim0 - (blockNum - 1) * blockFormer;
    if (tailBlockElems <= 0) {
        return ge::GRAPH_SUCCESS;
    }

    const int64_t loopFormer = (blockFormer + ubFormerOpt - 1) / ubFormerOpt;
    // Spread a block evenly over its tiles instead of full tiles plus a tiny
    // trailing one: every tile pays the same per-tile handshake, so a very
    // small last tile would cost a full handshake for little data.
    const int64_t alignElems = ALINE_SIZE / dtypeSize_;
    int64_t ubFormerBal = (blockFormer + loopFormer - 1) / loopFormer;
    ubFormerBal = (ubFormerBal + alignElems - 1) / alignElems * alignElems;
    if (ubFormerBal > ubFormerOpt) {
        ubFormerBal = ubFormerOpt;
    }
    int64_t tailFormer = blockFormer - (loopFormer - 1) * ubFormerBal;
    if (tailFormer <= 0 || tailFormer > ubFormerBal) {
        ubFormerBal = ubFormerOpt;
        tailFormer = blockFormer - (loopFormer - 1) * ubFormerBal;
    }
    const int64_t loopTail = (tailBlockElems + ubFormerBal - 1) / ubFormerBal;
    const int64_t tailTail = tailBlockElems - (loopTail - 1) * ubFormerBal;
    if (loopFormer < ADDN_OPT_SMALL_N_MIN_TILES) {
        return ge::GRAPH_SUCCESS;
    }

    smallNUbFormer_ = ubFormerBal;
    smallNLoopFormer_ = loopFormer;
    smallNTailFormer_ = tailFormer;
    smallNLoopTail_ = loopTail;
    smallNTailTail_ = tailTail;
    smallNOpt_ = true;

    OP_LOGD(tilingContext->GetNodeName(),
            "AddN opt small-N check: N=%ld firstN=%ld loopN=%ld ubFormer=%ld blockFormer=%ld blockNum=%ld "
            "loopFormer=%ld tailFormer=%ld loopTail=%ld tailTail=%ld ubBytes=%ld",
            sizeN_, firstN_, loopN_, ubFormerBal, blockFormer, blockNum, loopFormer, tailFormer, loopTail, tailTail,
            (2 * sizeN_ + 2) * ubFormerBal * dtypeSize_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::SetTilingKey()
{
    if (IsFullLoad()) {
        OP_LOGD(tilingContext->GetNodeName(), "AddN tiling key=%llu (full-load)",
                static_cast<unsigned long long>(TILINGKEY_FULLLOAD));
        tilingContext->SetTilingKey(TILINGKEY_FULLLOAD);
        tilingContext->SetBlockDim(tiling.get_blockNum());
        return ge::GRAPH_SUCCESS;
    }

    // N-split: one row per baseline group, reduced in the baseline order.
    // Checked before the opt kernel because both need the same shapes and the
    // split removes the serial copy stream of every core.
    nsplitWorkspaceBytes_ = 0;
    if (CanUseNSplit()) {
        // SyncAll() needs the system workspace in front of the user workspace;
        // the kernel takes the group sums from GetUserWorkspace().
        size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(1);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, currentWorkspace);
        currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize_) + static_cast<size_t>(nsplitWorkspaceBytes_);
        OP_LOGD(tilingContext->GetNodeName(), "AddN tiling key=%llu (nsplit)",
                static_cast<unsigned long long>(TILINGKEY_NSPLIT));
        tilingContext->SetTilingKey(TILINGKEY_NSPLIT);
        tilingContext->SetBlockDim(nsplitBlockDim_);
        OP_CHECK_IF(tilingContext->SetScheduleMode(ADDN_NSPLIT_SCHEDULE_MODE_BATCH) != ge::GRAPH_SUCCESS,
                    OP_LOGE(tilingContext, "SetScheduleMode failed."), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    // The optimized streaming kernel keeps the original arithmetic order
    // (firstN + loopN * GROUP_SIZE) and only changes the DMA issue order.
    if (CanUseOpt()) {
        OP_LOGD(tilingContext->GetNodeName(), "AddN tiling key=%llu (opt)",
                static_cast<unsigned long long>(TILINGKEY_OPT));
        tilingContext->SetTilingKey(TILINGKEY_OPT);
        tilingContext->SetBlockDim(tiling.get_blockNum());
        return ge::GRAPH_SUCCESS;
    }

    OP_LOGD(tilingContext->GetNodeName(), "AddN tiling key=%llu (base)", static_cast<unsigned long long>(TILINGKEY));
    tilingContext->SetTilingKey(TILINGKEY);
    tilingContext->SetBlockDim(tiling.get_blockNum());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::GetCompileInfo()
{
    auto compileInfo = tilingContext->GetCompileInfo<AddNCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, compileInfo);
    coreNum_ = compileInfo->coreNum;
    ubSize_ = compileInfo->ubSize;
    sysWorkspaceSize_ = compileInfo->sysWorkspaceSize;
    OP_CHECK_IF((coreNum_ <= 0 || ubSize_ <= 0),
                OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(tilingContext->GetNodeName(), "coreNum,ubSize",
                                                       std::to_string(coreNum_) + "," + std::to_string(ubSize_),
                                                       "The values of coreNum,ubSize must be greater than 0"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::CheckDtype()
{
    auto x1Desc = tilingContext->GetDynamicInputDesc(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, x1Desc);
    auto x1Dtype = x1Desc->GetDataType();

    for (int64_t i = 1; i < sizeN_; i++) {
        auto x2Desc = tilingContext->GetDynamicInputDesc(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, x2Desc);
        auto x2Dtype = x2Desc->GetDataType();

        OP_CHECK_IF(x1Dtype != x2Dtype,
                    OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(tilingContext->GetNodeName(), "x[0], x[i]",
                                                           ge::TypeUtils::DataTypeToSerialString(x1Dtype) + ", " +
                                                               ge::TypeUtils::DataTypeToSerialString(x2Dtype),
                                                           "The dtypes of x[0] and x[i] must be the same"),
                    return ge::GRAPH_FAILED);
    }

    auto yDesc = tilingContext->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, yDesc);
    auto yDtype = yDesc->GetDataType();
    OP_CHECK_IF(x1Dtype != yDtype,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(tilingContext->GetNodeName(), "x,y",
                                                      ge::TypeUtils::DataTypeToSerialString(x1Dtype) + ", " +
                                                          ge::TypeUtils::DataTypeToSerialString(yDtype),
                                                      "The dtypes of x and y must be the same"),
                return ge::GRAPH_FAILED);

    dtypeSize_ = ge::GetSizeByDataType(yDtype);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::CheckShape()
{
    // get first input shape
    auto xTensorShape1Ptr = tilingContext->GetDynamicInputShape(0, 0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xTensorShape1Ptr);
    auto xTensorShape1 = xTensorShape1Ptr->GetStorageShape();

    // check input shapes
    for (int64_t i = 1; i < sizeN_; i++) {
        auto xTensorShape2Ptr = tilingContext->GetDynamicInputShape(0, i);
        OP_CHECK_NULL_WITH_CONTEXT(tilingContext, xTensorShape2Ptr);
        auto xTensorShape2 = xTensorShape2Ptr->GetStorageShape();
        OP_CHECK_IF(xTensorShape2 != xTensorShape1,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        tilingContext->GetNodeName(), "x[0], x[i]",
                        (Ops::Base::ToString(xTensorShape1) + ", " + Ops::Base::ToString(xTensorShape2)).c_str(),
                        "The shapes of x[0] and x[i] must be the same"),
                    return ge::GRAPH_FAILED);
    }

    // check output shape
    auto yShapePtr = tilingContext->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, yShapePtr);
    auto yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(xTensorShape1 != yShape,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    tilingContext->GetNodeName(), "x,y",
                    (Ops::Base::ToString(xTensorShape1) + ", " + Ops::Base::ToString(yShape)).c_str(),
                    "The shapes of x and y must be the same"),
                return ge::GRAPH_FAILED);
    shape_ = yShape;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::CalcTiling()
{
    Ops::Base::ComputeParams params;
    params.maxDtypeBits = dtypeSize_ * Ops::Base::BITS_NUM;
    params.minDtypeBits = dtypeSize_ * Ops::Base::BITS_NUM;
    params.extraSize = {0};
    params.bufferDivisor = {ADDN_BUFFER_NUM * params.maxDtypeBits};

    Ops::Base::ElewiseTilingParams elewiseTilingParams;
    elewiseTilingParams.shape = shape_;
    elewiseTilingParams.coreNum = coreNum_;
    elewiseTilingParams.ubSize = ubSize_;
    elewiseTilingParams.computeMap = {{0, params}};
    Ops::Base::ElewiseTilingData elewiseTilingData;
    if (Ops::Base::ElewiseTiling(elewiseTilingParams, elewiseTilingData) != ge::GRAPH_SUCCESS) {
        OP_LOGE(tilingContext, "Do elewise tiling failed.");
        return ge::GRAPH_FAILED;
    }

    if (sizeN_ <= GROUP_SIZE + 1) {
        firstN_ = sizeN_;
        loopN_ = 0;
    } else {
        int64_t firstSize = sizeN_ % GROUP_SIZE;
        firstN_ = (firstSize <= 1) ? firstSize + GROUP_SIZE : firstSize;
        loopN_ = (sizeN_ - firstN_) / GROUP_SIZE;
    }
    OP_CHECK_IF((WriteTilingData(elewiseTilingData) != ge::GRAPH_SUCCESS),
                OP_LOGE(tilingContext->GetNodeName(), "Do AddNTiling WriteTilingData Failed."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::WriteTilingData(const Ops::Base::ElewiseTilingData& elewiseTilingData)
{
    // N < GROUP_SIZE: decide the cross-tile stream before the tiling data is
    // written, because it replaces ubFormer and the per-block loop/tail fields.
    // Full-load shapes are handled by key 101 and never come here.
    smallNOpt_ = false;
    if (!IsFullLoad() && sizeN_ >= ADDN_OPT_SMALL_N_MIN && sizeN_ < GROUP_SIZE) {
        OP_CHECK_IF((CalcSmallNOptTiling(elewiseTilingData) != ge::GRAPH_SUCCESS),
                    OP_LOGE(tilingContext->GetNodeName(), "Do AddNTiling CalcSmallNOptTiling Failed."),
                    return ge::GRAPH_FAILED);
    }

    OP_LOGD(tilingContext->GetNodeName(),
            "tilingdata is dim0:%ld, blockFormer:%ld, blockNum:%ld, ubFormer:%ld,"
            "ubLoopOfFormerBlock:%ld, ubLoopOfTailBlock:%ld, ubTailOfFormerBlock:%ld, ubTailOfTailBlock:%ld,"
            "elemNum:%ld, sizeN:%ld, firstN:%ld, loopN:%ld",
            elewiseTilingData.dim0, elewiseTilingData.blockFormer, elewiseTilingData.blockNum,
            elewiseTilingData.ubFormer, elewiseTilingData.ubLoopOfFormerBlock, elewiseTilingData.ubLoopOfTailBlock,
            elewiseTilingData.ubTailOfFormerBlock, elewiseTilingData.ubTailOfTailBlock, elewiseTilingData.elemNum,
            sizeN_, firstN_, loopN_);
    if (smallNOpt_) {
        OP_LOGD(tilingContext->GetNodeName(),
                "AddN small-N stream tiling: ubFormer:%ld, ubLoopOfFormerBlock:%ld, ubLoopOfTailBlock:%ld,"
                "ubTailOfFormerBlock:%ld, ubTailOfTailBlock:%ld",
                smallNUbFormer_, smallNLoopFormer_, smallNLoopTail_, smallNTailFormer_, smallNTailTail_);
    }

    tiling.set_dim0(elewiseTilingData.dim0);
    tiling.set_blockFormer(elewiseTilingData.blockFormer);
    tiling.set_blockNum(elewiseTilingData.blockNum);
    tiling.set_ubFormer(smallNOpt_ ? smallNUbFormer_ : elewiseTilingData.ubFormer);
    tiling.set_ubLoopOfFormerBlock(smallNOpt_ ? smallNLoopFormer_ : elewiseTilingData.ubLoopOfFormerBlock);
    tiling.set_ubLoopOfTailBlock(smallNOpt_ ? smallNLoopTail_ : elewiseTilingData.ubLoopOfTailBlock);
    tiling.set_ubTailOfFormerBlock(smallNOpt_ ? smallNTailFormer_ : elewiseTilingData.ubTailOfFormerBlock);
    tiling.set_ubTailOfTailBlock(smallNOpt_ ? smallNTailTail_ : elewiseTilingData.ubTailOfTailBlock);
    tiling.set_elemNum(smallNOpt_ ? smallNUbFormer_ : elewiseTilingData.elemNum);
    tiling.set_sizeN(sizeN_);
    tiling.set_firstN(firstN_);
    tiling.set_loopN(loopN_);

    OP_CHECK_IF((SetTilingData() != ge::GRAPH_SUCCESS),
                OP_LOGE(tilingContext->GetNodeName(), "Do AddNTiling SetTilingData Failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF((SetTilingKey() != ge::GRAPH_SUCCESS),
                OP_LOGE(tilingContext->GetNodeName(), "Do AddNTiling SetTilingKey Failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::CheckOpParam()
{
    // get input num
    auto computeNodeInfo = tilingContext->GetComputeNodeInfo();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, computeNodeInfo);
    auto anchorInstanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, anchorInstanceInfo);
    uint32_t inputNum = anchorInstanceInfo->GetInstanceNum();
    OP_CHECK_IF(inputNum == 0, OP_LOGE_FOR_INVALID_VALUE(tilingContext->GetNodeName(), "x", "0", ">= 1"),
                return ge::GRAPH_FAILED);

    // get attr N
    auto attrs = tilingContext->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrs);
    const auto* attrN = attrs->GetAttrPointer<int32_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(tilingContext, attrN);
    sizeN_ = static_cast<int64_t>(*attrN);
    OP_CHECK_IF(sizeN_ != static_cast<int64_t>(inputNum),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    tilingContext->GetNodeName(), "N",
                    std::to_string(sizeN_) + "," + std::to_string(static_cast<int64_t>(inputNum)),
                    "The value of N must be the tensor number of x"),
                return ge::GRAPH_FAILED);

    // check shape
    OP_CHECK_IF(CheckShape() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "check shape failed"),
                return ge::GRAPH_FAILED);
    // check dtype
    OP_CHECK_IF(CheckDtype() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "check dtype failed"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AddNTiling::RunTiling()
{
    OP_CHECK_IF((GetCompileInfo() != ge::GRAPH_SUCCESS),
                OP_LOGE(tilingContext->GetNodeName(), "Do AddNTiling GetCompileInfo Failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF((CheckOpParam() != ge::GRAPH_SUCCESS),
                OP_LOGE(tilingContext->GetNodeName(), "Do AddNTiling CheckOpParam Failed."), return ge::GRAPH_FAILED);

    OP_CHECK_IF(CalcTiling() != ge::GRAPH_SUCCESS, OP_LOGE(tilingContext->GetNodeName(), "calculate tiling failed"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4AddN(gert::TilingContext* tilingContextGen)
{
    OP_LOGD(tilingContextGen->GetNodeName(), "Tiling4AddN rt2.0 is running.");

    auto platformInfo = tilingContextGen->GetPlatformInfo();
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    AddNTiling addNOpTiling(tilingContextGen);
    return addNOpTiling.RunTiling();
}

ge::graphStatus TilingPrepareForAddN(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<AddNCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfoPtr);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    compileInfoPtr->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(AddN).Tiling(Tiling4AddN).TilingParse<AddNCompileInfo>(TilingPrepareForAddN);
} // namespace optiling
