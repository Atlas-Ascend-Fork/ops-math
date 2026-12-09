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
 * \file test_snake_beta_tiling.cpp
 * \brief SnakeBeta tiling UT: row split across AIV cores, UB-bounded tile, and the C upper bound.
 */

#include <iostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"
#include "lib/math/sin_tiling.h" // GetSinMaxMinTmpSize

#include "../../../op_kernel/snake_beta_tiling_data.h"

using namespace std;
using namespace ge;

class SnakeBetaTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SnakeBetaTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SnakeBetaTiling TearDown" << std::endl; }
};

namespace {
// AIV count and UB size handed to the mock platform; both are what the tiling divide/multiply by.
// The 256 B offset compensates a TilingContextPara platform-faker quirk: GetCoreMemSize(UB) reports
// (argument - 256), so passing 196608 + 256 makes the tiling see the real 196608 B of an
// ascend910b / ascend910_93. Verified by a negative probe that logged "platform reports UB size
// 196608 B" for a 196864 argument.
constexpr uint64_t kMockAivNum = 64;
constexpr uint64_t kMockUbSize = 196608 + 256;

gert::TilingContextPara MakePara(int64_t b, int64_t c, int64_t t, void* compileInfo)
{
    return gert::TilingContextPara("SnakeBeta",
                                   {
                                       {{{b, c, t}, {b, c, t}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                       {{{c}, {c}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                       {{{c}, {c}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                   },
                                   {
                                       {{{b, c, t}, {b, c, t}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                   },
                                   compileInfo, kMockAivNum, kMockUbSize);
}
} // namespace

// Small T and few rows: one core per row, one tile holds a whole channel, no in-row chunking.
TEST_F(SnakeBetaTiling, small_t_whole_channel_tiles)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 8, 16, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());

    EXPECT_EQ(info.blockNum, 8); // min(AIV, B*C) = 8 rows
    EXPECT_EQ(td.channels, 8);
    EXPECT_EQ(td.rowLen, 16);
    EXPECT_EQ(td.totalRows, 8);
    EXPECT_EQ(td.blockDim, 8);
    EXPECT_EQ(td.rowLenAlign, 16);
    EXPECT_EQ(td.totalNum, 1 * 8 * 16);
    // tileElems is a whole number of 16-aligned rows and covers at least one row.
    EXPECT_GE(td.tileElems, 16);
    EXPECT_EQ(td.tileElems % 16, 0);
    EXPECT_GE(info.workspaceSizes[0], 0U);
}

// Non-16-multiple real-audio T: rowLenAlign rounds up to 32B, blockDim saturates at the AIV count.
TEST_F(SnakeBetaTiling, non_aligned_t_rounds_up)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 128, 308, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());

    EXPECT_EQ(info.blockNum, 64); // 128 rows > 64 AIVs -> every core busy
    EXPECT_EQ(td.rowLen, 308);
    EXPECT_EQ(td.rowLenAlign, 320); // ceil(308/16)*16
    EXPECT_EQ(td.totalRows, 128);
    EXPECT_EQ(td.blockDim, 64);
    EXPECT_EQ(td.tileElems % td.rowLenAlign, 0);
}

// Large T: a single channel exceeds the UB tile, so the kernel chunks inside the row.
TEST_F(SnakeBetaTiling, large_t_chunks_within_row)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 512, 16384, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());

    EXPECT_EQ(info.blockNum, 64);
    EXPECT_EQ(td.rowLen, 16384);
    EXPECT_LT(td.tileElems, td.rowLen); // chunking regime
    EXPECT_GE(td.tileElems, 32);        // Sin needs a usable chunk
    EXPECT_EQ(td.tileElems % 16, 0);
    EXPECT_EQ(td.totalNum, 1L * 512L * 16384L);
}

// The C ceiling depends on which copy layout the shape selects, because they cost different bytes per
// tile element (10 B single-buffer vs 16 B pipelined) and the budget is 8*C + perElem*tile + SinTmp(tile)
// <= 192KB - 16KB headroom. With T = 32 the whole-row single-buffer layout is picked: ceiling 22392.
TEST_F(SnakeBetaTiling, max_channels_still_tiles_whole_row)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kMaxC = 22392;
    gert::TilingContextPara para = MakePara(1, kMaxC, 32, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.channels, kMaxC);
    EXPECT_EQ(td.tileElems, 32); // one minimal tile: 8*C + 10*32 + SinTmp(32) == 192KB - 16KB
}

// One channel past that ceiling is rejected rather than emitting a kernel whose Sin scratch has no chunk.
TEST_F(SnakeBetaTiling, over_max_channels_whole_row_rejected)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kOverMaxC = 22393;
    gert::TilingContextPara para = MakePara(1, kOverMaxC, 32, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// With T = 308 the chunk layout is selected (T exceeds the whole-row tile), and its 16 B/elem footprint
// lowers the ceiling to 22368. Both numbers must come out of the real Sin scratch, not a fixed multiple.
// (Verified: GetSinMaxMinTmpSize(32) = 768 B, so 8*C + 16*32 + 768 <= 180224 => C <= 22368.)
TEST_F(SnakeBetaTiling, max_channels_still_tiles_chunk_layout)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kMaxC = 22368;
    gert::TilingContextPara para = MakePara(1, kMaxC, 308, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.channels, kMaxC);
    EXPECT_EQ(td.tileElems, 32);
    EXPECT_EQ(td.smallTPath, 0); // chunk layout, not the single-buffer whole-row path
}

TEST_F(SnakeBetaTiling, over_max_channels_chunk_layout_rejected)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kOverMaxC = 22369;
    gert::TilingContextPara para = MakePara(1, kOverMaxC, 308, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// The old ceiling (~22440) came from a hand-written 3x tile scratch rather than the real
// GetSinMaxMinTmpSize value; it must be rejected for both layouts, otherwise UB would be overrun.
TEST_F(SnakeBetaTiling, old_ceiling_now_rejected)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kOldMaxC = 22440;
    gert::TilingContextPara wholeRow = MakePara(1, kOldMaxC, 32, &compileInfo);
    TilingInfo infoA;
    EXPECT_FALSE(ExecuteTiling(wholeRow, infoA));

    gert::TilingContextPara chunk = MakePara(1, kOldMaxC, 308, &compileInfo);
    TilingInfo infoB;
    EXPECT_FALSE(ExecuteTiling(chunk, infoB));
}

// The Sin scratch handed to the kernel must be the exact GetSinMaxMinTmpSize maximum, and the whole
// tile footprint (per-element buffers + that scratch) must stay inside the UB budget. Both are
// independent of the shape, so any accepted case can be checked.
TEST_F(SnakeBetaTiling, sin_scratch_matches_api_and_fits_ub)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 128, 308, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());

    uint32_t maxSize = 0;
    uint32_t minSize = 0;
    AscendC::GetSinMaxMinTmpSize(ge::Shape({td.tileElems}), 4U, /*isReuseSource=*/false, maxSize, minSize);
    EXPECT_EQ(td.tmpBufferSize, maxSize);

    // Per-element footprint depends on the copy path the tiling selected:
    //   single buffer (smallTPath)  : 1 fp16 buffer + xf + t  = 2 + 4 + 4 = 10 B
    //   pipelined (2x2 fp16 queues) : 2*2 + 2*2 + 4 + 4       = 16 B
    const int64_t perElem = (td.smallTPath != 0) ? 10LL : 16LL;
    const int64_t fixedBytes = 2LL * td.channels * 4LL;
    const int64_t usedBytes = fixedBytes + perElem * td.tileElems + static_cast<int64_t>(td.tmpBufferSize);
    // The tiling derives its budget from the platform query minus kUbHeadroomBytes (16KB), so the
    // invariant to check is the same one on the real 192KB: used <= 192KB - 16KB.
    EXPECT_LE(usedBytes, 196608LL - 16384LL);
}

// T = INT32_MAX used to overflow int32 in the rowLenAlign computation (rowLen + 16) and yield a
// negative aligned length. Large-T shapes never need rowLenAlign, so they must tile successfully with
// a safe place-holder instead of wrapping.
TEST_F(SnakeBetaTiling, t_int32_max_tiles_without_overflow)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kMaxT = 2147483647; // INT32_MAX
    gert::TilingContextPara para = MakePara(1, 64, kMaxT, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());

    EXPECT_EQ(td.rowLen, kMaxT);
    // Large T: one tile is an in-channel chunk, and rowLenAlign is the documented place-holder.
    EXPECT_LT(td.tileElems, td.rowLen);
    EXPECT_GE(td.tileElems, 32);
    EXPECT_EQ(td.tileElems % 16, 0);
    EXPECT_EQ(td.rowLenAlign, 16);
    EXPECT_EQ(td.totalNum, 1L * 64L * kMaxT);
}

// T = INT32_MAX with C = 1 as well: the same overflow path with the smallest coefficient vector.
TEST_F(SnakeBetaTiling, t_int32_max_single_channel_tiles_without_overflow)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    constexpr int64_t kMaxT = 2147483647;
    gert::TilingContextPara para = MakePara(1, 1, kMaxT, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.rowLenAlign, 16);
    EXPECT_GE(td.tileElems, 32);
}

// alpha/inv_beta length must equal C == x.dim1.
TEST_F(SnakeBetaTiling, coef_length_mismatch_rejected)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para("SnakeBeta",
                                 {
                                     {{{1, 64, 128}, {1, 64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {{{32}, {32}}, ge::DT_FLOAT, ge::FORMAT_ND}, // should be 64
                                     {{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                 },
                                 {
                                     {{{1, 64, 128}, {1, 64, 128}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                 },
                                 &compileInfo, kMockAivNum, kMockUbSize);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

// One tile per core -> single-buffer whole-row path (double buffering would have nothing to overlap).
TEST_F(SnakeBetaTiling, single_tile_per_core_picks_single_buffer)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 64, 308, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    const int64_t rowsPerCore = (td.totalRows + td.blockDim - 1) / td.blockDim;
    const int64_t tileRows = td.tileElems / td.rowLenAlign;
    ASSERT_GE(tileRows, 1);
    const int64_t chunks = (rowsPerCore + tileRows - 1) / tileRows;
    // The flag must agree with the rule: single buffer exactly when one tile per core (or when T is
    // too large for a pipelined tile at all).
    EXPECT_EQ(td.smallTPath, chunks == 1 ? 1 : 0);
}

// A core that needs >= 2 whole-row tiles -> pipelined path, so MTE2 / V / MTE3 can overlap.
// (C = 4096, T = 308 gives 64 rows per core and ~20 rows per tile, i.e. 4 tiles per core.)
TEST_F(SnakeBetaTiling, many_tiles_per_core_picks_pipeline)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 4096, 308, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.smallTPath, 0);
    const int64_t rowsPerCore = (td.totalRows + td.blockDim - 1) / td.blockDim;
    const int64_t tileRows = td.tileElems / td.rowLenAlign;
    ASSERT_GE(tileRows, 1);
    EXPECT_GE((rowsPerCore + tileRows - 1) / tileRows, 2); // really is multi-tile per core
    EXPECT_EQ(td.tileElems % td.rowLenAlign, 0);
    EXPECT_EQ(td.tileElems % 32, 0);
}

// Whole-row but only one tile per core is the case the single buffer exists for: C = 512, T = 308
// gives 8 rows per core and ~25 rows per tile, i.e. exactly one tile per core.
TEST_F(SnakeBetaTiling, one_tile_per_core_picks_single_buffer)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 512, 308, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.smallTPath, 1);
    const int64_t rowsPerCore = (td.totalRows + td.blockDim - 1) / td.blockDim;
    const int64_t tileRows = td.tileElems / td.rowLenAlign;
    ASSERT_GE(tileRows, 1);
    EXPECT_EQ((rowsPerCore + tileRows - 1) / tileRows, 1);
}

// T larger than the single-buffer bound but still fitting a pipelined tile is impossible: the
// pipelined per-element footprint is larger, so once T exceeds the small-T bound the chunk layout is
// the only option. This documents that the flag stays 0 there.
TEST_F(SnakeBetaTiling, chunk_layout_for_large_t)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 8, 65536, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.smallTPath, 0);
    EXPECT_LT(td.tileElems, td.rowLen);
}

// T above the pipelined tile but still whole-row: the single-buffer path then loops several times per
// core (one row per tile). That is exactly the case where the buffer is recycled by the next copy-in
// while the previous copy-out may still be reading it, so the kernel guards it with MTE3->MTE2. This
// pins the tiling side of that configuration: single buffer + several iterations per core.
TEST_F(SnakeBetaTiling, multi_iteration_single_buffer)
{
    struct SnakeBetaCompileInfo {
    } compileInfo;
    gert::TilingContextPara para = MakePara(1, 512, 7000, &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    const auto& td = *reinterpret_cast<const SnakeBetaTilingData*>(info.tilingData.get());
    EXPECT_EQ(td.smallTPath, 1);
    EXPECT_EQ(td.tileElems, td.rowLenAlign); // one whole row per tile
    const int64_t rowsPerCore = (td.totalRows + td.blockDim - 1) / td.blockDim;
    EXPECT_GE(rowsPerCore, 2); // multiple iterations of the single-buffer loop
}
