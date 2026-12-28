/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "math/sort/op_host/arch35/sort_tiling.h"
#include "math/sort/op_host/arch35/sort_tiling_common.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_kernel/arch35/sort_tiling_data.h"

using namespace std;
using namespace ge;

class SortTilingTest : public testing::Test {};

namespace {
optiling::SortCompileInfo g_compileInfo = {64, 1, 0, 4};

gert::TilingContextPara MakeSortTilingContext(const gert::StorageShape& storageShape, ge::DataType xDtype,
                                              ge::DataType y2Dtype, int64_t dim = -1, bool descending = false,
                                              bool stable = false)
{
    return gert::TilingContextPara(
        "Sort",
        {
            {storageShape, xDtype, ge::FORMAT_ND},
        },
        {
            {storageShape, xDtype, ge::FORMAT_ND},
            {storageShape, y2Dtype, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(dim)),
            gert::TilingContextPara::OpAttr("descending", Ops::Math::AnyValue::CreateFrom<bool>(descending)),
            gert::TilingContextPara::OpAttr("stable", Ops::Math::AnyValue::CreateFrom<bool>(stable)),
        },
        &g_compileInfo);
}
} // namespace

TEST_F(SortTilingTest, test_sort_single_row_int64_parallel_radix_across_ub_sizes)
{
    for (auto ubSize : {192U * 1024U, 384U * 1024U}) {
        SCOPED_TRACE(ubSize);
        auto ctx = MakeSortTilingContext({{8192}, {8192}}, ge::DT_INT64, ge::DT_INT32);
        ctx.coreNum_ = 64;
        ctx.ubSize_ = ubSize;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(info.tilingKey, 258U);
        EXPECT_EQ(info.blockNum, 16U);
        ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
        const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->numTileDataSize, 512U);
        EXPECT_EQ(data->lastDimTileNum, 16U);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_GT(info.workspaceSizes[0], 0U);
    }
}

TEST_F(SortTilingTest, test_sort_radix_splits_aligned_and_tail_rows)
{
    for (int64_t length : {6058, 6059, 6144}) {
        SCOPED_TRACE(length);
        auto ctx = MakeSortTilingContext({{length}, {length}}, DT_INT64, DT_INT32);
        ctx.coreNum_ = 56;
        ctx.ubSize_ = 248U * 1024U;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(info.tilingKey, 258U);
        EXPECT_EQ(info.blockNum, 12U);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_GT(info.workspaceSizes[0], 0U);
    }
}

TEST_F(SortTilingTest, test_sort_radix_accounts_for_concurrent_rows)
{
    for (auto dtype : {DT_INT8, DT_UINT8}) {
        for (int64_t rows : {1, 16}) {
            auto ctx = MakeSortTilingContext({{rows, 19712}, {rows, 19712}}, dtype, DT_INT32);
            ctx.coreNum_ = 56;
            ctx.ubSize_ = 248U * 1024U;
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(ctx, info));
            EXPECT_EQ(info.tilingKey, 258U);
            EXPECT_EQ(info.blockNum, rows == 1 ? 20U : 48U);
        }
    }
}

TEST_F(SortTilingTest, test_sort_radix_cost_accounts_for_key_width_and_tile_load)
{
    struct Case {
        ge::DataType key;
        ge::DataType index;
        int64_t length;
        uint32_t cores;
        uint32_t blocks;
    };
    const Case cases[] = {
        {DT_INT32, DT_INT64, 8192, 64, 8},  {DT_UINT32, DT_INT32, 8192, 64, 1},  {DT_UINT64, DT_INT64, 8192, 64, 16},
        {DT_INT64, DT_INT32, 5120, 64, 10}, {DT_INT64, DT_INT32, 8191, 64, 16},  {DT_INT64, DT_INT32, 8192, 4, 4},
        {DT_INT64, DT_INT32, 8192, 2, 2},   {DT_INT32, DT_INT32, 12288, 64, 12},
    };
    for (const auto& item : cases) {
        SCOPED_TRACE(testing::Message() << item.key << " length=" << item.length << " cores=" << item.cores);
        auto ctx = MakeSortTilingContext({{item.length}, {item.length}}, item.key, item.index);
        ctx.coreNum_ = item.cores;
        ctx.ubSize_ = 384U * 1024U;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(ctx, info));
        EXPECT_EQ(info.tilingKey, item.blocks == 1 ? 257U : 258U);
        EXPECT_EQ(info.blockNum, item.blocks);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_EQ(info.workspaceSizes[0] == 0, item.blocks == 1);
    }
}

TEST_F(SortTilingTest, test_sort_radix_int32_key_keeps_1024_with_int64_index)
{
    auto ctx = MakeSortTilingContext({{8192}, {8192}}, DT_INT32, DT_INT64, -1, false, true);
    ctx.coreNum_ = 56;
    ctx.ubSize_ = 248U * 1024U;
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(ctx, info));
    EXPECT_EQ(info.tilingKey, 258U);
    EXPECT_EQ(info.blockNum, 8U);
    ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->numTileDataSize, 1024U);
    EXPECT_EQ(data->lastDimTileNum, 8U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 118784U);
}

TEST_F(SortTilingTest, test_radix_minimum_tile_depends_on_input_type)
{
    for (auto dtype :
         {DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_UINT32, DT_INT64, DT_UINT64, DT_FLOAT16, DT_BF16}) {
        const uint32_t grain = (dtype == DT_INT64 || dtype == DT_UINT64) ? 512U : 1024U;
        for (int64_t rows : {1, 2}) {
            SCOPED_TRACE(testing::Message() << dtype << " rows=" << rows);
            auto ctx = MakeSortTilingContext({{rows, 16384}, {rows, 16384}}, dtype, DT_INT32, -1, false, true);
            ctx.coreNum_ = 64;
            ctx.ubSize_ = 384U * 1024U;
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(ctx, info));
            ASSERT_EQ(info.tilingKey, 258U);
            ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
            const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
            EXPECT_EQ(data->numTileDataSize, grain);
            EXPECT_EQ(info.blockNum, rows * (16384U / grain));
        }
    }
}

TEST_F(SortTilingTest, test_sort_radix_covers_rows_within_core_budget)
{
    constexpr uint32_t axisLength = 8192U;
    constexpr uint32_t coreBudget = 64U;
    constexpr uint32_t ubBytes = 384U * 1024U;
    constexpr uint64_t oneCoreRadixKey = 257U;
    constexpr uint64_t multiCoreRadixKey = 258U;
    constexpr uint64_t descendingKeyOffset = 65536U;
    for (uint32_t rows : {1U, 2U, 3U, 4U, 8U, 12U, 16U, 24U}) {
        for (bool desc : {false, true}) {
            SCOPED_TRACE(testing::Message() << "rows=" << rows << " desc=" << desc);
            const gert::StorageShape shape{{rows, axisLength}, {rows, axisLength}};
            auto ctx = MakeSortTilingContext(shape, DT_INT64, DT_INT32, -1, desc, true);
            ctx.coreNum_ = coreBudget;
            ctx.ubSize_ = ubBytes;
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(ctx, info));
            const uint64_t keyOffset = desc ? descendingKeyOffset : 0U;
            ASSERT_TRUE(info.tilingKey == oneCoreRadixKey + keyOffset ||
                        info.tilingKey == multiCoreRadixKey + keyOffset)
                << info.tilingKey;
            ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
            const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
            ASSERT_GT(data->numTileDataSize, 0U);
            EXPECT_EQ(data->lastDimTileNum, 1U + (axisLength - 1U) / data->numTileDataSize);
            ASSERT_GT(data->unsortedDimParallel, 0U);
            EXPECT_LE(data->unsortedDimParallel, rows);
            EXPECT_EQ(data->sortLoopTimes, 1U + (rows - 1U) / data->unsortedDimParallel);
            EXPECT_GT(data->lastDimNeedCore, 0U);
            EXPECT_LE(data->lastDimNeedCore, data->lastDimTileNum);
            EXPECT_LE(info.blockNum, coreBudget);
            EXPECT_EQ(info.blockNum, static_cast<uint64_t>(data->lastDimNeedCore) * rows);
        }
    }
}

TEST_F(SortTilingTest, test_sort_radix_preserves_row_parallelism_at_saturation)
{
    auto ctx = MakeSortTilingContext({{64, 8192}, {64, 8192}}, DT_INT64, DT_INT32);
    ctx.coreNum_ = 64;
    ctx.ubSize_ = 384U * 1024U;
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(ctx, info));
    EXPECT_EQ(info.tilingKey, 257U);
    EXPECT_EQ(info.blockNum, 64U);
}

TEST_F(SortTilingTest, test_sort_merge_sort_fp32_basic_2x1024)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort_fp32_1d_512)
{
    auto tilingContextPara = MakeSortTilingContext({{512}, {512}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort_bf16_32x1024)
{
    auto tilingContextPara = MakeSortTilingContext({{32, 1024}, {32, 1024}}, ge::DT_BF16, ge::DT_INT64);

    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort_fp32_3d_8x16x1024)
{
    auto tilingContextPara = MakeSortTilingContext({{8, 16, 1024}, {8, 16, 1024}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort_fp32_outidx_int32_2x1024)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::DT_INT32);

    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort_fp32_desc_2x1024)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::DT_INT64, -1, true);

    uint64_t expectTilingKey = 65792;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort32_small_axis_fp32_2x32)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 264;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_axis_one_copy_fp32_outidx_int64_4096x1)
{
    auto tilingContextPara = MakeSortTilingContext({{4096, 1}, {4096, 1}}, ge::DT_FLOAT, ge::DT_INT64, 1);

    uint64_t expectTilingKey = 263;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_axis_one_copy_int8_outidx_int32_desc_8192x1)
{
    auto tilingContextPara = MakeSortTilingContext({{8192, 1}, {8192, 1}}, ge::DT_INT8, ge::DT_INT32, 1, true);

    uint64_t expectTilingKey = 65799;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_sort_fp32_boundary_4096)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 4096}, {2, 4096}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_big_size_fp32_boundary_4097)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 4097}, {2, 4097}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 268;
    constexpr size_t expectedWorkspaceBytes = 163880;
    std::vector<size_t> expectWorkspaces = {expectedWorkspaceBytes};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_merge_intra_core_precedes_radix_one_core_fp32_128x8192)
{
    auto tilingContextPara = MakeSortTilingContext({{128, 8192}, {128, 8192}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 260;
    constexpr size_t expectedWorkspaceBytes = 12484608;
    std::vector<size_t> expectWorkspaces = {expectedWorkspaceBytes};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_fp32_whole_row_merge_repeat_boundary)
{
    auto atLimit = MakeSortTilingContext({{240, 8160}, {240, 8160}}, ge::DT_FLOAT, ge::DT_INT32);
    auto aboveLimit = MakeSortTilingContext({{240, 8161}, {240, 8161}}, ge::DT_FLOAT, ge::DT_INT32);
    atLimit.ubSize_ = 512 * 1024;
    aboveLimit.ubSize_ = atLimit.ubSize_;

    TilingInfo wholeRowInfo;
    ASSERT_TRUE(ExecuteTiling(atLimit, wholeRowInfo));
    EXPECT_EQ(wholeRowInfo.tilingKey, 256U);

    TilingInfo splitRowInfo;
    ASSERT_TRUE(ExecuteTiling(aboveLimit, splitRowInfo));
    EXPECT_EQ(splitRowInfo.tilingKey, 260U);
}

TEST_F(SortTilingTest, test_sort_fp32_8x30x11325_large_ub_uses_bounded_merge_blocks)
{
    auto tilingContextPara = MakeSortTilingContext({{8, 30, 11325}, {8, 30, 11325}}, ge::DT_FLOAT, ge::DT_INT32, -1,
                                                   false, true);
    tilingContextPara.coreNum_ = 56;
    tilingContextPara.ubSize_ = 768 * 1024;

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 260U);
    EXPECT_EQ(tilingInfo.blockNum, 48U);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->numTileDataSize, 4064U);
    EXPECT_EQ(tilingData->lastDimTileNum, 3U);
    EXPECT_EQ(tilingData->keyParams4, 8160U);
}

TEST_F(SortTilingTest, test_sort_processes_nine_fp32_rows_in_one_round)
{
    constexpr uint32_t rows = 9U;
    constexpr int64_t axisLength = 32768;
    constexpr uint32_t coreBudget = 64U;
    constexpr uint64_t radixTilingKey = 258U;
    constexpr uint64_t syncMergeTilingKey = 259U;
    const gert::StorageShape shape{{rows, axisLength}, {rows, axisLength}};
    auto ctx = MakeSortTilingContext(shape, DT_FLOAT, DT_INT64);
    ctx.coreNum_ = coreBudget;
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(ctx, info));
    // The SDK scratch size can affect whether the radix split fits in one round.
    ASSERT_TRUE(info.tilingKey == radixTilingKey || info.tilingKey == syncMergeTilingKey) << info.tilingKey;
    EXPECT_LE(info.blockNum, coreBudget);
    ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
    EXPECT_GT(data->lastDimNeedCore, 1U);
    EXPECT_EQ(data->unsortedDimParallel, rows);
    EXPECT_EQ(data->sortLoopTimes, 1U);
    EXPECT_EQ(info.blockNum, static_cast<uint64_t>(data->lastDimNeedCore) * rows);
}

TEST_F(SortTilingTest, test_sort_uses_sync_merge_with_limited_core_budget)
{
    auto tilingContextPara = MakeSortTilingContext({{9, 32768}, {9, 32768}}, ge::DT_FLOAT, ge::DT_INT64);
    // Six available cores per row match the sync-merge split.
    tilingContextPara.coreNum_ = 56;

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 259);
    EXPECT_EQ(tilingInfo.blockNum, 54);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->lastDimNeedCore, 6U);
    EXPECT_EQ(tilingData->unsortedDimParallel, 9U);
    EXPECT_EQ(tilingData->sortLoopTimes, 1U);
    EXPECT_EQ(tilingData->keyParams1, 6144U);
}

TEST_F(SortTilingTest, test_sort_prefers_row_parallel_merge_over_multi_round_merge)
{
    auto tilingContextPara = MakeSortTilingContext({{65, 32768}, {65, 32768}}, ge::DT_FLOAT, ge::DT_INT64);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 260);
    EXPECT_EQ(tilingInfo.blockNum, 33);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->keyParams0, 2U);
    EXPECT_EQ(tilingData->numTileDataSize, 4064U);
    EXPECT_EQ(tilingData->unsortedDimParallel, 33U);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    constexpr size_t expectedWorkspaceBytes = 19312128;
    EXPECT_EQ(tilingInfo.workspaceSizes[0], expectedWorkspaceBytes);
}

TEST_F(SortTilingTest, test_sort_keeps_row_parallel_merge_across_multi_round_plan_boundary)
{
    auto belowThreshold = MakeSortTilingContext({{65, 7 * 4096}, {65, 7 * 4096}}, ge::DT_FLOAT, ge::DT_INT64);
    auto atThreshold = MakeSortTilingContext({{65, 7 * 4096 + 1}, {65, 7 * 4096 + 1}}, ge::DT_FLOAT, ge::DT_INT64);

    TilingInfo belowThresholdInfo;
    ASSERT_TRUE(ExecuteTiling(belowThreshold, belowThresholdInfo));
    EXPECT_EQ(belowThresholdInfo.tilingKey, 260);

    TilingInfo atThresholdInfo;
    ASSERT_TRUE(ExecuteTiling(atThreshold, atThresholdInfo));
    EXPECT_EQ(atThresholdInfo.tilingKey, 260);
}

TEST_F(SortTilingTest, test_sort_merge_intra_core_fp32_64x16384)
{
    auto tilingContextPara = MakeSortTilingContext({{64, 16384}, {64, 16384}}, ge::DT_FLOAT, ge::DT_INT64);

    uint64_t expectTilingKey = 260;
    constexpr size_t expectedWorkspaceBytes = 20807680;
    std::vector<size_t> expectWorkspaces = {expectedWorkspaceBytes};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_insertion_int64_outidx_int64_256x12)
{
    auto tilingContextPara = MakeSortTilingContext({{256, 12}, {256, 12}}, ge::DT_INT64, ge::DT_INT64);

    uint64_t expectTilingKey = 261;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_insertion_int64_outidx_int64_desc_448x12)
{
    auto tilingContextPara = MakeSortTilingContext({{448, 12}, {448, 12}}, ge::DT_INT64, ge::DT_INT64, -1, true);

    uint64_t expectTilingKey = 65797;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_insertion_fp16_boundary_3072x8)
{
    auto tilingContextPara = MakeSortTilingContext({{3072, 8}, {3072, 8}}, ge::DT_FLOAT16, ge::DT_INT32);

    uint64_t expectTilingKey = 261;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_insertion_bf16_boundary_1024x4)
{
    auto tilingContextPara = MakeSortTilingContext({{1024, 4}, {1024, 4}}, ge::DT_BF16, ge::DT_INT32);

    uint64_t expectTilingKey = 261;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_insertion_int32_boundary_256x11)
{
    auto tilingContextPara = MakeSortTilingContext({{256, 11}, {256, 11}}, ge::DT_INT32, ge::DT_INT32);

    uint64_t expectTilingKey = 261;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_insertion_uint32_boundary_256x11)
{
    auto tilingContextPara = MakeSortTilingContext({{256, 11}, {256, 11}}, ge::DT_UINT32, ge::DT_INT32);

    uint64_t expectTilingKey = 261;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_int32_boundary_256x13)
{
    auto tilingContextPara = MakeSortTilingContext({{256, 13}, {256, 13}}, ge::DT_INT32, ge::DT_INT32);

    uint64_t expectTilingKey = 262;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_fp16_boundary_4096x54)
{
    auto tilingContextPara = MakeSortTilingContext({{4096, 54}, {4096, 54}}, ge::DT_FLOAT16, ge::DT_INT32);

    uint64_t expectTilingKey = 262;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_uint64_boundary_512x128)
{
    auto tilingContextPara = MakeSortTilingContext({{512, 128}, {512, 128}}, ge::DT_UINT64, ge::DT_INT64);

    uint64_t expectTilingKey = 262;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_uint16_boundary_1024x192)
{
    auto tilingContextPara = MakeSortTilingContext({{1024, 192}, {1024, 192}}, ge::DT_UINT16, ge::DT_INT32);

    uint64_t expectTilingKey = 262;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_rank_inverse_int64_outidx_int32_4096x16)
{
    auto tilingContextPara = MakeSortTilingContext({{4096, 16}, {4096, 16}}, ge::DT_INT64, ge::DT_INT32);

    uint64_t expectTilingKey = 262;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_rank_inverse_int64_outidx_int64_desc_4096x16)
{
    auto tilingContextPara = MakeSortTilingContext({{4096, 16}, {4096, 16}}, ge::DT_INT64, ge::DT_INT64, -1, true);

    uint64_t expectTilingKey = 65798;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_no_rank_inverse_int8_outidx_int32_1024x96)
{
    auto tilingContextPara = MakeSortTilingContext({{1024, 96}, {1024, 96}}, ge::DT_INT8, ge::DT_INT32);

    uint64_t expectTilingKey = 262;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_two_stage_uint8_7524x127_balances_batch_size)
{
    auto tilingContextPara = MakeSortTilingContext({{7524, 127}, {7524, 127}}, ge::DT_UINT8, ge::DT_INT64);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 262);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->numTileDataSize, 127);
    EXPECT_EQ(tilingData->keyParams0, 20);
    EXPECT_EQ(tilingData->keyParams1, 377);
    EXPECT_EQ(tilingData->keyParams2, 0);
    EXPECT_EQ(tilingData->keyParams4, 0);
    EXPECT_EQ(tilingData->lastAxisNum, 127);
    EXPECT_EQ(tilingData->unsortedDimNum, 7524);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_small_axis_fallback_radix_one_core_int8_outidx_int32_768x96)
{
    auto tilingContextPara = MakeSortTilingContext({{768, 96}, {768, 96}}, ge::DT_INT8, ge::DT_INT32);

    uint64_t expectTilingKey = 257;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_small_axis_fallback_radix_one_core_int64_outidx_int64_2x16)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 16}, {2, 16}}, ge::DT_INT64, ge::DT_INT64);

    uint64_t expectTilingKey = 257;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_large_batch_falls_back_when_small_axis_batching_overflows)
{
    int64_t largeBatch = (static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1) * static_cast<int64_t>(32);
    auto tilingContextPara = MakeSortTilingContext({{largeBatch, 512}, {largeBatch, 512}}, ge::DT_INT64, ge::DT_INT64);

    uint64_t expectTilingKey = 257;
    std::vector<size_t> expectWorkspaces = {0U};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(SortTilingTest, test_sort_radix_counter_range_boundary)
{
    constexpr int64_t radixUint32ValueMax = 0x3fffffff;

    EXPECT_TRUE(optiling::IsRadixUint32CounterRange(radixUint32ValueMax));
    EXPECT_FALSE(optiling::IsRadixUint32CounterRange(radixUint32ValueMax + 1));
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_insertion_fp32_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::DT_INT64, 0);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 261);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->keyParams3, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 1);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_two_stage_int32_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{8, 13, 64}, {8, 13, 64}}, ge::DT_INT32, ge::DT_INT32, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 267);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->keyParams0, 8);
    EXPECT_EQ(tilingData->keyParams1, 64);
    EXPECT_EQ(tilingData->keyParams3, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 8);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_two_stage_balances_tail_load_with_large_ub)
{
    const gert::StorageShape shape{{3192, 2, 8776}, {3192, 2, 8776}};
    auto ctx = MakeSortTilingContext(shape, ge::DT_INT8, ge::DT_INT64, 1, true, true);
    ctx.coreNum_ = 56;
    ctx.ubSize_ = 376U * 1024U;

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(ctx, info));
    EXPECT_EQ(info.tilingKey, 65803U);
    EXPECT_EQ(info.blockNum, 56U);
    ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->keyParams4, 0U);
    ASSERT_EQ(data->innerLoopNum, 2U);
    // The alternating inner tiles execute on disjoint sets of cores.
    EXPECT_EQ(data->keyParams0, data->innerSize / data->innerLoopNum);
}

TEST_F(SortTilingTest, test_sort_non_last_two_stage_preserves_byte_batch_alignment)
{
    const gert::StorageShape shape{{226, 2, 84288}, {226, 2, 84288}};
    auto ctx = MakeSortTilingContext(shape, ge::DT_UINT8, ge::DT_INT64, 1, true, true);
    ctx.coreNum_ = 56;
    ctx.ubSize_ = 248U * 1024U;

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(ctx, info));
    EXPECT_EQ(info.tilingKey, 65803U);
    EXPECT_EQ(info.blockNum, 56U);
    ASSERT_GE(info.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* data = reinterpret_cast<const SortRegBaseTilingData*>(info.tilingData.get());
    constexpr uint32_t blockBytes = 32;
    EXPECT_EQ(data->keyParams4, 0U);
    EXPECT_EQ(data->keyParams0 % blockBytes, 0U);
    // The temporary UB estimate varies by platform. One fewer block must
    // require another tile, otherwise an aligned batch could balance the tail better.
    ASSERT_GE(data->keyParams0, blockBytes);
    ASSERT_GT(data->innerLoopNum, 0U);
    EXPECT_GE(static_cast<uint64_t>(data->keyParams0) * data->innerLoopNum, data->innerSize);
    EXPECT_LT(static_cast<uint64_t>(data->keyParams0 - blockBytes) * data->innerLoopNum, data->innerSize);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_with_unit_inner_uses_contiguous_batching)
{
    auto tilingContextPara = MakeSortTilingContext({{2075274, 2, 1}, {2075274, 2, 1}}, ge::DT_FLOAT16, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 262);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_GT(tilingData->keyParams0, 1);
    EXPECT_EQ(tilingData->keyParams3, 0);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_groups_complete_outer_slices)
{
    auto tilingContextPara = MakeSortTilingContext({{11, 15, 4, 10, 2, 15}, {11, 15, 4, 10, 2, 15}}, ge::DT_INT32,
                                                   ge::DT_INT64, 4);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 267);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_GT(tilingData->keyParams4, 1);
    EXPECT_EQ(tilingData->keyParams0, tilingData->keyParams4 * tilingData->innerSize);
    EXPECT_EQ(tilingData->keyParams3, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 1);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_compact_index_groups_at_least_three_outer_slices)
{
    auto tilingContextPara = MakeSortTilingContext({{27, 43, 32, 64}, {27, 43, 32, 64}}, ge::DT_INT32, ge::DT_INT64, 2,
                                                   false, true);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 267);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerSize, 64);
    EXPECT_EQ(tilingData->outerSize, 1161);
    EXPECT_GE(tilingData->keyParams4, 3);
    EXPECT_EQ(tilingData->keyParams0, tilingData->keyParams4 * tilingData->innerSize);
    EXPECT_EQ(tilingData->keyParams1, (tilingData->outerSize + tilingData->keyParams4 - 1) / tilingData->keyParams4);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_int32_desc_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{4, 128, 17}, {4, 128, 17}}, ge::DT_INT32, ge::DT_INT32, 1, true);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 65802);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 17);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_fp32_unaligned_axis_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 31, 5}, {2, 31, 5}}, ge::DT_FLOAT, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 265);
    EXPECT_EQ(tilingInfo.blockNum, 10);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 5);
    EXPECT_EQ(tilingData->valueAxisBytes, 288);
    EXPECT_EQ(tilingData->indexAxisBytes, 160);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_fp32_sort32_uses_wide_inner_tile)
{
    auto tilingContextPara = MakeSortTilingContext({{28, 26, 27, 29, 26}, {28, 26, 27, 29, 26}}, ge::DT_FLOAT,
                                                   ge::DT_INT64, 0);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 265);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 32);
    EXPECT_EQ(tilingData->innerLoopNum, 16541);
    EXPECT_EQ(tilingData->valueAxisBytes, 288);
    EXPECT_EQ(tilingData->indexAxisBytes, 160);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_uint16_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{3, 192, 9}, {3, 192, 9}}, ge::DT_UINT16, ge::DT_INT32, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 27);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 9);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_uint8_inner_smaller_than_preferred_chunk)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 7, 3}, {2, 7, 3}}, ge::DT_UINT8, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 6);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 3);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_uint8_axis2048_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 2048, 1}, {2, 2048, 1}}, ge::DT_UINT8, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 2);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 1);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_rejects_non_last_uint8_axis2049_for_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 2049, 1}, {2, 2049, 1}}, ge::DT_UINT8, ge::DT_INT64, 1);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_uint16_axis2048_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 2048, 1}, {2, 2048, 1}}, ge::DT_UINT16, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 2);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 1);
    EXPECT_EQ(tilingData->valueAxisBytes, 4096);
    EXPECT_EQ(tilingData->indexAxisBytes, 8192);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_rejects_non_last_uint16_axis2049_for_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 2049, 1}, {2, 2049, 1}}, ge::DT_UINT16, ge::DT_INT64, 1);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_fp16_axis1840_uses_radix)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 2, 1840, 1610, 2, 2}, {2, 2, 1840, 1610, 2, 2}}, ge::DT_FLOAT16,
                                                   ge::DT_INT64, 2, true, true);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 65802);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_GT(tilingData->innerChunk, 1);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_bf16_uses_merge_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 16, 32}, {2, 16, 32}}, ge::DT_BF16, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 265);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 32);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_bf16_axis1840_uses_radix)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 1840, 1}, {2, 1840, 1}}, ge::DT_BF16, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 2);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 1);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_int64_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 16, 32}, {2, 16, 32}}, ge::DT_INT64, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 32);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_non_last_small_axis_uint64_uses_no_transpose)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 16, 32}, {2, 16, 32}}, ge::DT_UINT64, ge::DT_INT64, 1);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 266);
    EXPECT_EQ(tilingInfo.blockNum, 64);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(SortRegBaseTilingData));
    const auto* tilingData = reinterpret_cast<const SortRegBaseTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->innerChunk, 1);
    EXPECT_EQ(tilingData->innerLoopNum, 32);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(SortTilingTest, test_sort_rejects_non_last_axis_above_no_transpose_threshold)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 4096, 8}, {2, 4096, 8}}, ge::DT_FLOAT, ge::DT_INT64, 1);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SortTilingTest, test_sort_rejects_invalid_index_output_dtype)
{
    auto tilingContextPara = MakeSortTilingContext({{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::DT_FLOAT);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SortTilingTest, test_sort_rejects_empty_input_shape)
{
    auto tilingContextPara = MakeSortTilingContext({{0, 1024}, {0, 1024}}, ge::DT_FLOAT, ge::DT_INT64);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(SortTilingTest, test_sort_rejects_missing_workspace)
{
    std::vector<gert::TilingContextPara> cases = {
        MakeSortTilingContext({{4096, 1}, {4096, 1}}, ge::DT_FLOAT, ge::DT_INT64, 1),
        MakeSortTilingContext({{256, 12}, {256, 12}}, ge::DT_INT64, ge::DT_INT64),
        MakeSortTilingContext({{64, 2049}, {64, 2049}}, ge::DT_FLOAT16, ge::DT_INT32),
        MakeSortTilingContext({{2, 32767}, {2, 32767}}, ge::DT_FLOAT16, ge::DT_INT64),
        MakeSortTilingContext({{2, 1024}, {2, 1024}}, ge::DT_FLOAT, ge::DT_INT64),
        MakeSortTilingContext({{2, 4097}, {2, 4097}}, ge::DT_FLOAT, ge::DT_INT64),
        MakeSortTilingContext({{128, 8191}, {128, 8191}}, ge::DT_FLOAT, ge::DT_INT64),
        MakeSortTilingContext({{8, 13, 64}, {8, 13, 64}}, ge::DT_INT32, ge::DT_INT32, 1),
    };

    for (size_t i = 0; i < cases.size(); ++i) {
        auto bundle = BuildTilingContext(cases[i], false);
        ASSERT_EQ(bundle.context->GetWorkspaceSizes(1), nullptr) << "case index: " << i;
        EXPECT_EQ(RunTiling(bundle, cases[i]), ge::GRAPH_FAILED) << "case index: " << i;
    }
}

TEST_F(SortTilingTest, test_sort_radix_one_core_int64_index_buffer_size_boundary)
{
    constexpr uint32_t firstOverflowingSize = uint32_t{1} << 31;
    constexpr uint32_t blockBytes = 32U;
    uint32_t indexUbSize = firstOverflowingSize - blockBytes;
    ASSERT_TRUE(optiling::TryExpandRadixOneCoreIndexUbForInt64(indexUbSize));
    EXPECT_EQ(indexUbSize, (static_cast<uint64_t>(firstOverflowingSize) - blockBytes) * 2U);

    indexUbSize = firstOverflowingSize;
    EXPECT_FALSE(optiling::TryExpandRadixOneCoreIndexUbForInt64(indexUbSize));
    EXPECT_EQ(indexUbSize, firstOverflowingSize);
}
