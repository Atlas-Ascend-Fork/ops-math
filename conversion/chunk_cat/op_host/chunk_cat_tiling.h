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
 * \file chunk_cat_tiling.h
 * \brief
 */

#ifndef CHUNK_CAT_TILING_H
#define CHUNK_CAT_TILING_H

#include <string>
#include <vector>
#include "log/log.h"
#include "register/tilingdata_base.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "../op_kernel/chunk_cat_tiling_data.h"

namespace optiling {

struct ChunkCatCompileInfo {};

// True when the bytes one call streams (input plus output) no longer fit into L2.
inline bool NeedBypassL2(int64_t totalBytes, uint64_t l2Size)
{
    return l2Size != 0 && totalBytes >= static_cast<int64_t>(l2Size);
}

constexpr int64_t MAX_PIECES_PER_TILE = CHUNK_CAT_MAX_PIECES_PER_TILE; // single definition in chunk_cat_tiling_data.h

// A tile holds at most two partial pieces of tensors that are not narrower than a tile plus
// every tensor narrower than a tile. The pipelined kernel has no mid-tile flush, so it needs
// this bound.
inline bool PipelinePieceLimitOk(int64_t narrowNum) { return narrowNum + 2 <= MAX_PIECES_PER_TILE; }

class ChunkCatTiling {
public:
    explicit ChunkCatTiling(gert::TilingContext* context) : context_(context) {};
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetInputInfo();
    ge::graphStatus CalculateOutputInfo();
    bool IsEmptyOutput() const;
    void SetEmptyTiling();
    void DoUbSplit();
    void DoBlockSplit();
    void DoUbSplitByBlock();
    void DoBlockSplitFirst();
    void SetTilingData(ChunkCatTilingData* tilingData);
    bool IsAscend960() const { return isAscend960dt_; }
    bool PipelineEnabled() const { return pipeDepth_ > 1; }
    // True when the pipelined kernel can be used: at most MAX_PIECES_PER_TILE tensor pieces per tile
    // and enough data per block to amortize its extra scalar work.
    bool PipelineFeasible() const;
    // Turns the pipeline on when feasible, otherwise back to the single-buffer kernel.
    // Returns true when the caller has to split again.
    bool FinalizePipeline();
    // Fall back to the single-buffer kernel: restore the unaligned UB sizes.
    void DisablePipeline();
    std::string TilingDataToString() const;

private:
    ge::graphStatus GetAttrParams();
    ge::graphStatus GetDtypeUbInfo();
    void DecideL2Bypass();
    void AlignUbSizeForPipeline();
    int64_t FindMaxAlignedDivisor(int64_t block, int64_t limit, int64_t align) const;
    int64_t FindMaxAlignedFactor(int64_t block, int64_t limit, int64_t align) const;
    gert::TilingContext* context_;
    bool isRegBase{false};
    int32_t coreNum_{0};
    uint64_t ubSize_{0};
    uint64_t sysWorkspaceSize_{0};
    int32_t usedCoreNum_{0};
    uint32_t srcEleUbBlock_{0};
    uint32_t srcDtypeSize_{0};
    uint32_t dstDtypeSize_{0};
    uint64_t l2Size_{0};

    bool isAllAlign_{true};
    bool isHalfAlign_{true};
    bool isOneConcat_{false};
    bool bypassL2_{false};
    std::vector<int64_t> tensorCols_;
    int64_t pipeDepth_{1};
    bool usePipeline_{false};
    int64_t inUbSizeRaw_{0};
    int64_t outUbSizeRaw_{0};
    bool isAscend960dt_{false};
    int64_t inputNum_{0};
    int64_t dim_{0};
    int64_t numChunk_{0};
    int64_t outputRow_{0};
    int64_t outputCol_{0};
    int64_t inUbSize_{0};
    int64_t outUbSize_{0};
    int64_t blockRowNum_{0};
    int64_t blockColNum_{0};
    int64_t ubRowFactor_{0};
    int64_t ubColFactor_{0};
    int64_t blockRowFactor_{0};
    int64_t blockColFactor_{0};
    int64_t tailBlockRowFactor_{0};
    int64_t tailBlockColFactor_{0};
};
} // namespace optiling
#endif
