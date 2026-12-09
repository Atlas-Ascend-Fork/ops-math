/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Tiling for SnakeBeta.
 *
 *   y[b, c, t] = x[b, c, t] + inv_beta[c] * sin(alpha[c] * x[b, c, t])^2
 *
 * Layout: x is contiguous [B, C, T]; each (b, c) channel is a run of T ==
 * rowLen elements and the per-channel scalar indexes as c = row % C. Rows are
 * split across AIV cores; each row is processed in UB-bounded tiles.
 *
 * Two regimes:
 *   - Small T (rowLen <= maxTileElems): a tile spans whole channels.
 *   - Large T (rowLen >  maxTileElems): a tile is a single in-channel chunk.
 *
 * UB budget. Per tile the kernel allocates: inQueueX (2 x fp16), outQueueY (2 x fp16), xf (fp32),
 * t (fp32) and the Sin sharedTmpBuffer. The Sin scratch is *not* a fixed multiple of the tile:
 * AscendC::Sin silently computes wrong values when its scratch is below the value reported by
 * GetSinMaxMinTmpSize, so the size is computed here with that API and handed to the kernel through
 * the tiling struct. The same per-element numbers drive the UB budget below, so the tile bound and
 * the actual allocation cannot drift apart.
 */

#include <algorithm>
#include <cstdint>

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "lib/math/sin_tiling.h" // GetSinMaxMinTmpSize
#include "../../op_kernel/snake_beta_tiling_data.h"

struct SnakeBetaCompileInfo {};

static ge::graphStatus TilingParseForSnakeBeta([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

namespace {

using namespace gert;

// UB budget headroom. The real UB size is queried from the platform at tiling time
// (GetCoreMemSize); this constant only reserves slack for framework bookkeeping. Both copy queues are
// double-buffered and their footprint is already counted explicitly in kLargeTPerElemBytes /
// kSmallTPerElemBytes below, so this reserve stays purely as slack.
constexpr uint32_t kUbHeadroomBytes = 16U * 1024U;
// Queue depth of inQueueX / outQueueY in the kernel's large-T pipeline; must match kQueueDepth in
// op_kernel/snake_beta.cpp.
constexpr int64_t kQueueDepth = 2;
// Per-element UB footprint of a large-T tile: fp16 x in-queue (2 buffers x 2B) + fp16 y out-queue
// (2 buffers x 2B) + fp32 xf (4B) + fp32 t (4B). The Sin scratch is added separately.
constexpr int64_t kLargeTPerElemBytes = kQueueDepth * 2 + kQueueDepth * 2 + 4 + 4;
// Per-element UB footprint of a small-T tile: one fp16 buffer (the result is cast back into it) +
// fp32 xf (4B) + fp32 t (4B). The small-T path has one chunk per core, so double buffering would have
// nothing to overlap and measurably slowed the smallest shape down.
constexpr int64_t kSmallTPerElemBytes = 2 + 4 + 4;
// Rows are laid out 32B-aligned (16 fp16 elements) so a channel segment stays aligned when T is not
// a multiple of 16.
constexpr int32_t kRowAlignElems = 16;
// AscendC Sin sizes its in-tile working chunk as scratchFloats / SIN_*_CALC_PROCEDURE rounded *down*
// to a 32B block. A tile that is a multiple of 32 elements yields chunk == tile (one pass); any other
// tile length loses up to 31 elements per pass and needs a second, near-empty pass. Tiles are
// therefore kept on a 32-element grid, which is also a multiple of kRowAlignElems.
constexpr int32_t kTileAlignElems = 32;
// AscendC Sin sizes its in-tile working chunk as scratchFloats / SIN_*_CALC_PROCEDURE rounded down to
// a 32B block. Fewer than one block yields a zero-length chunk and a division by zero inside Sin, so
// a tile must hold at least 32 elements.
constexpr int32_t kMinTileElems = 32;
// The kernel calls Sin<T, false>(dst, src, scratch, n) from the default template argument, i.e. the
// source is *not* declared reusable; that is the 3-floats-per-element scratch variant. Must match the
// kernel call, or the reserved scratch would be wrong.
constexpr bool kSinReuseSource = false;
constexpr uint32_t kTypeSizeF32 = 4U;

// Sin sharedTmpBuffer bytes AscendC requires for `elems` fp32 elements. Returns 0 when the API reports
// nothing, and the caller then rejects the shape instead of allocating a zero-length scratch (Sin
// would divide by zero on a zero-length chunk).
uint32_t SinTmpSize(int64_t elems)
{
    uint32_t maxSize = 0;
    uint32_t minSize = 0;
    AscendC::GetSinMaxMinTmpSize(ge::Shape({elems}), kTypeSizeF32, kSinReuseSource, maxSize, minSize);
    // maxSize, not minSize: minSize is merely "just enough", and Sin would then walk the tile in many
    // small passes, trading a few KB of UB for a large slowdown.
    return maxSize;
}

// Largest tile (a multiple of kTileAlignElems, at least kMinTileElems) whose per-element footprint
// plus Sin scratch fits `availBytes`. `perElem * E + SinTmp(E)` is strictly increasing in E, so a
// binary search over tile multiples is exact. Returns -1 when even kMinTileElems does not fit.
int64_t LargestTileElems(int64_t availBytes, int64_t perElem)
{
    if (availBytes <= 0) {
        return -1;
    }
    const int64_t minElems = kMinTileElems;
    if (perElem * minElems + static_cast<int64_t>(SinTmpSize(minElems)) > availBytes) {
        return -1;
    }
    // Upper bound ignoring the Sin scratch; the search then only has to move down.
    int64_t lo = minElems / kTileAlignElems;
    int64_t hi = availBytes / perElem / kTileAlignElems;
    int64_t best = -1;
    while (lo <= hi) {
        const int64_t mid = lo + (hi - lo) / 2;
        const int64_t elems = mid * kTileAlignElems;
        const int64_t needed = perElem * elems + static_cast<int64_t>(SinTmpSize(elems));
        if (needed <= availBytes) {
            best = elems;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best;
}

ge::graphStatus TilingFuncSnakeBeta(TilingContext* context)
{
    const auto* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    if (xShape->GetStorageShape().GetDimNum() != 3) {
        OP_LOGE(context, "SnakeBeta: x must be 3-D [B, C, T], got rank %zu", xShape->GetStorageShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    const int64_t bDim = xShape->GetStorageShape().GetDim(0);
    const int64_t cDim = xShape->GetStorageShape().GetDim(1);
    const int64_t tDim = xShape->GetStorageShape().GetDim(2);
    if (bDim <= 0 || cDim <= 0 || tDim <= 0) {
        OP_LOGE(context, "SnakeBeta: non-positive shape [%ld, %ld, %ld]", bDim, cDim, tDim);
        return ge::GRAPH_FAILED;
    }
    const int64_t totalRows64 = bDim * cDim;
    if (totalRows64 > INT32_MAX || cDim > INT32_MAX || tDim > INT32_MAX) {
        OP_LOGE(context, "SnakeBeta: shape [%ld, %ld, %ld] exceeds the int32 tiling range", bDim, cDim, tDim);
        return ge::GRAPH_FAILED;
    }

    const auto* alphaShape = context->GetInputShape(1);
    const auto* invBetaShape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, alphaShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, invBetaShape);
    if (alphaShape->GetStorageShape().GetDimNum() != 1 || invBetaShape->GetStorageShape().GetDimNum() != 1 ||
        alphaShape->GetStorageShape().GetDim(0) != cDim || invBetaShape->GetStorageShape().GetDim(0) != cDim) {
        OP_LOGE(context, "SnakeBeta: alpha/inv_beta must be 1-D with length C = %ld", cDim);
        return ge::GRAPH_FAILED;
    }

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    if (aivNum < 1U) {
        aivNum = 1U;
    }

    const int64_t totalNum = bDim * cDim * tDim;
    const int32_t channels = static_cast<int32_t>(cDim);
    const int32_t rowLen = static_cast<int32_t>(tDim);
    const int32_t totalRows = static_cast<int32_t>(totalRows64);

    int32_t blockDim = static_cast<int32_t>(std::min<uint64_t>(aivNum, static_cast<uint64_t>(totalRows64)));
    if (blockDim < 1) {
        blockDim = 1;
    }

    // The two per-channel coefficient vectors are resident in UB for the whole kernel.
    const int64_t fixedBytes = 2LL * static_cast<int64_t>(channels) * 4LL;
    // Query the real UB size instead of hard-coding it, so a chip with a smaller UB (or a different
    // framework bookkeeping footprint) cannot silently overflow. GetCoreMemSize returns 0 if the
    // platform info is unavailable, in which case there is no safe budget to derive.
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (ubSize <= static_cast<uint64_t>(kUbHeadroomBytes)) {
        OP_LOGE(context, "SnakeBeta: platform reports UB size %lu B, not enough for the %u B reserve", ubSize,
                kUbHeadroomBytes);
        return ge::GRAPH_FAILED;
    }
    const int64_t ubBudgetBytes = static_cast<int64_t>(ubSize) - static_cast<int64_t>(kUbHeadroomBytes);
    const int64_t availBytes = ubBudgetBytes - fixedBytes;

    // The two copy paths have different UB footprints, so each has its own largest legal tile.
    //   small (single fp16 buffer)  -> 10 B/elem   (kernel: one tile per core)
    //   pipelined (2x2 fp16 queues) -> 16 B/elem   (kernel: overlap MTE2 / V / MTE3)
    // Layout and buffer strategy are decided separately:
    //   whole-row  <=> rowLen fits a small-T tile (a tile holds whole channels)
    //   single-buffer <=> whole-row AND exactly one tile per core (otherwise there is nothing to
    //                     overlap, and the extra buffer only costs UB / rotation overhead)
    const int64_t maxTileSmall = LargestTileElems(availBytes, kSmallTPerElemBytes);
    const int64_t maxTilePipe = LargestTileElems(availBytes, kLargeTPerElemBytes);
    // Only the layout this shape actually takes has to be usable; a shape that fits whole rows never
    // touches the pipelined footprint, so rejecting it because *that* one is too small for a huge C
    // would be wrong (the two have different per-element costs).
    const bool wholeRow = (static_cast<int64_t>(rowLen) <= maxTileSmall);
    const int64_t maxTileForShape = wholeRow ? maxTileSmall : maxTilePipe;
    if (maxTileForShape < kMinTileElems) {
        // C is so large that the resident coefficient vectors plus the smallest legal Sin scratch do
        // not leave a usable tile. Reject instead of emitting a kernel whose Sin scratch has no chunk.
        OP_LOGE(context,
                "SnakeBeta: C = %d leaves no usable tile (need %d elements plus one Sin scratch); the "
                "per-channel coefficient vectors do not fit in UB with T = %d",
                channels, kMinTileElems, rowLen);
        return ge::GRAPH_FAILED;
    }

    // rowLenAlign is only used by the whole-row layout, so it is derived inside that branch only:
    // computing `rowLen + kRowAlignElems - 1` unconditionally overflows int32 for T near INT32_MAX.
    // The chunk layout gets a place-holder the kernel never reads.
    int32_t rowLenAlign = kRowAlignElems;
    bool smallT = false;
    int64_t tileElems = maxTilePipe;
    if (wholeRow) {
        const int64_t rowLenAlign64 = ((static_cast<int64_t>(rowLen) + kRowAlignElems - 1) / kRowAlignElems) *
                                      kRowAlignElems;
        if (rowLenAlign64 > maxTileSmall || rowLenAlign64 > INT32_MAX) {
            // Cannot happen for rowLen <= maxTileSmall, but keeps the narrowing below provably safe.
            OP_LOGE(context, "SnakeBeta: T = %d aligns to %ld, outside the tile budget %ld", rowLen, rowLenAlign64,
                    maxTileSmall);
            return ge::GRAPH_FAILED;
        }
        rowLenAlign = static_cast<int32_t>(rowLenAlign64);
        const int64_t rowsPerCoreTmp = (static_cast<int64_t>(totalRows64) + blockDim - 1) / blockDim;
        const int64_t tileRowsSmall = maxTileSmall / rowLenAlign; // >= 1 by wholeRow
        const int64_t chunksSmall = (rowsPerCoreTmp + tileRowsSmall - 1) / tileRowsSmall;
        // Single buffer when a core gets one tile, or when T does not fit a pipelined tile at all (then
        // it is the only option: still correct, just serialized within the core).
        smallT = (chunksSmall == 1) || (static_cast<int64_t>(rowLen) > maxTilePipe) || (maxTilePipe < kMinTileElems);
        tileElems = smallT ? maxTileSmall : maxTilePipe;
        // Keep tileElems a whole number of aligned channel rows so the loop covers the tile exactly,
        // and a multiple of kTileAlignElems so Sin needs a single pass.
        tileElems = (tileElems / static_cast<int64_t>(rowLenAlign)) * static_cast<int64_t>(rowLenAlign);
        while (tileElems % kTileAlignElems != 0 && tileElems - rowLenAlign >= kMinTileElems) {
            tileElems -= rowLenAlign; // rowLenAlign is a multiple of 16: at most one step is needed
        }
    }
    const int64_t perElemBytes = smallT ? kSmallTPerElemBytes : kLargeTPerElemBytes;

    const uint32_t sinTmpSize = SinTmpSize(tileElems);
    // Guard the budget contract the kernel relies on: it allocates exactly these bytes, so a violation
    // here would be a silent UB overrun on device.
    if (sinTmpSize == 0U || perElemBytes * tileElems + static_cast<int64_t>(sinTmpSize) > availBytes) {
        OP_LOGE(context,
                "SnakeBeta: tile %ld elem + Sin scratch %u exceeds the UB budget %ld (C = %d); refusing to "
                "emit a kernel that would overrun UB",
                tileElems, sinTmpSize, availBytes, channels);
        return ge::GRAPH_FAILED;
    }

    SnakeBetaTilingData* tiling = context->GetTilingData<SnakeBetaTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->channels = channels;
    tiling->rowLen = rowLen;
    tiling->totalRows = totalRows;
    tiling->blockDim = blockDim;
    tiling->tileElems = static_cast<int32_t>(tileElems);
    tiling->rowLenAlign = rowLenAlign;
    tiling->smallTPath = smallT ? 1 : 0;
    tiling->tmpBufferSize = sinTmpSize;
    tiling->totalNum = totalNum;

    context->SetBlockDim(static_cast<uint32_t>(blockDim));

    size_t* ws = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, ws);
    ws[0] = 0U;

    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_OPTILING(SnakeBeta).Tiling(TilingFuncSnakeBeta).TilingParse<SnakeBetaCompileInfo>(TilingParseForSnakeBeta);
