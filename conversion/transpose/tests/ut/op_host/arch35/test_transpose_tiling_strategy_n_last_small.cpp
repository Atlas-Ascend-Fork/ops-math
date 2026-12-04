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
 * \file test_transpose_tiling_strategy_n_last_small.cpp
 * \brief TK_N_LAST_SMALL(10014) 策略 UT
 *
 * 覆盖：普通/关联入口统一 80B TransposeNLastSmallTilingData，
 * 以及 3/4 维尾轴不变小搬运的命中场景。
 */

#include <cstddef>
#include <limits>

#include "test_transpose_tiling_strategy_common.h"
#include "../../../../op_host/arch35/transpose_tiling_strategy_n_last_small.h"

using namespace transpose_strategy_ut;

namespace {
gert::TilingContextPara MakePara(optiling::TransposeCompilerInfo& compileInfo)
{
    static int64_t permValue[3] = {1, 0, 2};
    gert::TilingContextPara::TensorDescription x({{100, 200, 64}, {100, 200, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, &permValue);
    gert::TilingContextPara::TensorDescription out({{200, 100, 64}, {200, 100, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    return gert::TilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);
}
} // namespace

// 普通入口 3D 尾轴不变 → 10014，80B 紧凑结构
TEST(TransposeNLastSmallStrategy, e2e_hits_n_last_small)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakePara(compileInfo);
    TilingInfo e2e;
    ASSERT_TRUE(ExecuteTiling(para, e2e));
    EXPECT_EQ(e2e.tilingKey, static_cast<uint64_t>(TK_N_LAST_SMALL));
    EXPECT_EQ(e2e.blockNum, 34);
    const auto* data = GetTilingData<TransposeNLastSmallTilingData>(e2e);
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(sizeof(TransposeNLastSmallTilingData), 80U);
    EXPECT_EQ(offsetof(TransposeNLastSmallTilingData, tileA), 60U);
    EXPECT_EQ(offsetof(TransposeNLastSmallTilingData, extraBlocks), 68U);
    EXPECT_EQ(offsetof(TransposeNLastSmallTilingData, outerTiles), 72U);
    EXPECT_EQ(offsetof(TransposeNLastSmallTilingData, tileOuter), 76U);
    EXPECT_EQ(offsetof(TransposeNLastSmallTilingData, tailOuter), 78U);
    EXPECT_EQ(data->rowBytes, 64U * 4U);
    EXPECT_EQ(data->outerTiles * data->aTiles * data->bTiles * data->cTiles,
              data->blocksPerCore * e2e.blockNum + data->extraBlocks);
}

// 关联入口 3D 尾轴不变：允许命中 10014，写 80B TransposeNLastSmallTilingData
TEST(TransposeNLastSmallStrategy, related_entry_hits_n_last_small_compact)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakePara(compileInfo);
    ShapeInfo si = MakeShape({100, 200, 64}, {1, 0, 2}, 4);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeNLastSmallStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si, true));
    ASSERT_TRUE(strategy.IsSupport());
    ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), static_cast<uint64_t>(TK_N_LAST_SMALL));
    EXPECT_EQ(bundle.context->GetBlockDim(), 34);
    const auto* data = GetTilingData<TransposeNLastSmallTilingData>(bundle.context);
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->rowBytes, 64U * 4U);
}

TEST(TransposeNLastSmallStrategy, transpose_tiling_n_last_4d_no_last_transpose)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 196608;

    // perm = {1, 0, 2, 3}: 只交换前两轴, 尾轴保持不转置。MergeAxis 后尾轴 (30*64=1920)
    // 仍不参与转置且 >= 32; 总量 <= int32 max（约 2GiB）→ 10014。
    int64_t perm_value[4] = {1, 0, 2, 3};
    gert::TilingContextPara::TensorDescription x({{30, 20, 30, 64}, {30, 20, 30, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{20, 30, 30, 64}, {20, 30, 30, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_N_LAST_SMALL));
    EXPECT_EQ(tilingInfo.tilingDataSize, sizeof(TransposeNLastSmallTilingData));
}

TEST(TransposeNLastSmallStrategy, transpose_tiling_n_last_large_3d)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 196608;

    int64_t perm_value[3] = {1, 0, 2};
    gert::TilingContextPara::TensorDescription x({{100, 200, 64}, {100, 200, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{200, 100, 64}, {200, 100, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_N_LAST_SMALL));
}

TEST(TransposeNLastSmallStrategy, transpose_tiling_n_last_large_4d)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 196608;

    int64_t perm_value[4] = {1, 0, 2, 3};
    gert::TilingContextPara::TensorDescription x({{200, 100, 64, 128}, {200, 100, 64, 128}}, ge::DT_FLOAT,
                                                 ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{100, 200, 64, 128}, {100, 200, 64, 128}}, ge::DT_FLOAT,
                                                   ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_N_LAST_SMALL));
}

TEST(TransposeNLastSmallStrategy, transpose_tiling_n_last_multiples_split)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 196608;

    int64_t perm_value[3] = {1, 0, 2};
    gert::TilingContextPara::TensorDescription x({{500, 400, 64}, {500, 400, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{400, 500, 64}, {400, 500, 64}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_N_LAST_SMALL));
}

TEST(TransposeNLastSmallStrategy, transpose_tiling_n_last_small_corenum)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 4;
    compileInfo.ubSize = 196608;

    int64_t perm_value[3] = {1, 0, 2};
    gert::TilingContextPara::TensorDescription x({{10, 5, 128}, {10, 5, 128}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{5, 10, 128}, {5, 10, 128}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_N_LAST_SMALL));
}

/* ============================================================================
 * N_LAST_SMALL(10014)：int32 总字节上界 + 单块/分块 UB 占用
 * ========================================================================== */
TEST(TransposeNLastSmallStrategy, n_last_small_byte_boundary)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto bundle = BuildTilingContext(para);
    const int64_t eleLen = 4;
    const int64_t maxElems = (static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 1) / eleLen;

    ShapeInfo hit = MakeShape({1, 1, 32}, {0, 1, 2}, eleLen);
    hit.totalVolumeActual = maxElems;
    optiling::TransposeNLastSmallStrategy hitStrategy(bundle.context, MakePlatformInfo(), MakeOpParam(hit));
    EXPECT_TRUE(hitStrategy.IsSupport());

    ShapeInfo miss = hit;
    miss.totalVolumeActual = maxElems + 1;
    optiling::TransposeNLastSmallStrategy missStrategy(bundle.context, MakePlatformInfo(), MakeOpParam(miss));
    EXPECT_FALSE(missStrategy.IsSupport());
}

TEST(TransposeNLastSmallStrategy, n_last_small_ub_budget)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto bundle = BuildTilingContext(para);

    // 单块模式：srcLoopStrideBytes != 0，仅一块 srcTileStride 大小的 buffer。
    ShapeInfo single = MakeShape({100, 200, 64}, {1, 0, 2}, 4);
    optiling::TransposeNLastSmallStrategy singleStrategy(bundle.context, MakePlatformInfo(), MakeOpParam(single));
    ASSERT_TRUE(singleStrategy.IsSupport());
    ASSERT_EQ(singleStrategy.Execute(), TilingStatus::SUCCESS);
    const auto* singleData = GetTilingData<TransposeNLastSmallTilingData>(bundle.context);
    ASSERT_NE(singleData, nullptr);
    EXPECT_EQ(singleData->bufferOffset, 0U);
    EXPECT_NE(singleData->srcLoopStrideBytes, 0U);
    EXPECT_LE(singleData->srcTileStride, static_cast<uint32_t>(kUbSize));
    EXPECT_LE(singleData->tailSrcBytes, singleData->srcTileStride);

    // 分块模式：双缓冲，每块 bufferOffset 字节。
    auto bundle2 = BuildTilingContext(para);
    ShapeInfo multi = MakeShape({1000, 1000, 64}, {1, 0, 2}, 4);
    optiling::TransposeNLastSmallStrategy multiStrategy(bundle2.context, MakePlatformInfo(), MakeOpParam(multi));
    ASSERT_TRUE(multiStrategy.IsSupport());
    ASSERT_EQ(multiStrategy.Execute(), TilingStatus::SUCCESS);
    const auto* multiData = GetTilingData<TransposeNLastSmallTilingData>(bundle2.context);
    ASSERT_NE(multiData, nullptr);
    EXPECT_GT(multiData->bufferOffset, 0U);
    EXPECT_EQ(multiData->bufferOffset % kUbBlockSize, 0U);
    EXPECT_LE(static_cast<int64_t>(multiData->bufferOffset) * 2, kUbSize);
    EXPECT_LE(multiData->tileA, multiData->aTiles);
    EXPECT_LE(multiData->tileB, 1000U);
    const int64_t tileRowBytes = AlignUp(multiData->tileBytes, kUbBlockSize);
    EXPECT_LE(static_cast<int64_t>(multiData->tileOuter) * multiData->tileA * multiData->tileB * tileRowBytes,
              static_cast<int64_t>(multiData->bufferOffset));
}

TEST(TransposeNLastSmallStrategy, n_last_small_4d_outer_packing)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 4D 小平面 [3072, 8, 6, 64] FP16：按 outer 合并打包，显著减少 tile 数量与 DMA 次数
    auto bundle = BuildTilingContext(para);
    ShapeInfo smallPlane = MakeShape({3072, 8, 6, 64}, {0, 2, 1, 3}, 2);
    optiling::TransposeNLastSmallStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(smallPlane));
    ASSERT_TRUE(strategy.IsSupport());
    ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS);
    const auto* data = GetTilingData<TransposeNLastSmallTilingData>(bundle.context);
    ASSERT_NE(data, nullptr);
    EXPECT_GT(data->bufferOffset, 0U);
    EXPECT_EQ(data->aTiles, 1U);
    EXPECT_EQ(data->bTiles, 1U);
    EXPECT_EQ(data->cTiles, 1U);
    EXPECT_EQ(data->tileA, 8U);
    EXPECT_EQ(data->tileB, 6U);
    EXPECT_GT(data->tileOuter, 1U);
    EXPECT_LT(data->outerTiles, 3072U);
    EXPECT_EQ(data->outerTiles,
              static_cast<uint32_t>(Ops::Base::CeilDiv(int64_t{3072}, static_cast<int64_t>(data->tileOuter))));
    EXPECT_EQ(data->tailOuter, static_cast<uint16_t>(3072U - (data->outerTiles - 1U) * data->tileOuter));
    const int64_t rowBytes = AlignUp(data->tileBytes, kUbBlockSize);
    EXPECT_LE(static_cast<int64_t>(data->tileOuter) * data->tileA * data->tileB * rowBytes,
              static_cast<int64_t>(data->bufferOffset));

    // 4D 大平面 [14349, 4, 9, 456] FP32：单平面已占约 64KB，应退化为 tileOuter=1，不超 UB
    auto bundleLarge = BuildTilingContext(para);
    ShapeInfo largePlane = MakeShape({14349, 4, 9, 456}, {2, 1, 0, 3}, 4);
    optiling::TransposeNLastSmallStrategy largeStrategy(bundleLarge.context, MakePlatformInfo(),
                                                        MakeOpParam(largePlane));
    ASSERT_TRUE(largeStrategy.IsSupport());
    ASSERT_EQ(largeStrategy.Execute(), TilingStatus::SUCCESS);
    const auto* largeData = GetTilingData<TransposeNLastSmallTilingData>(bundleLarge.context);
    ASSERT_NE(largeData, nullptr);
    EXPECT_EQ(largeData->outerTiles, 14349U);
    EXPECT_EQ(largeData->tileOuter, 1U);
    EXPECT_EQ(largeData->tailOuter, 1U);
}

TEST(TransposeNLastSmallStrategy, n_last_small_shallow_wave_load_balance)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto bundle = BuildTilingContext(para);

    // [8, 800, 300] perm={1, 0, 2} FP32 在 48 核上：原始切分会产生 64 个 tile（16 核 2 tile、32 核 1 tile）；
    // 浅波次均衡后应重切为 96 个 tile（恰好 2 波满载，每核 2 个更小 tile，单核最大行数从 208 降为 134）。
    ShapeInfo shape = MakeShape({8, 800, 300}, {1, 0, 2}, 4);
    optiling::TransposeNLastSmallStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(shape));
    ASSERT_TRUE(strategy.IsSupport());
    ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS);
    const auto* data = GetTilingData<TransposeNLastSmallTilingData>(bundle.context);
    ASSERT_NE(data, nullptr);
    EXPECT_GT(data->bufferOffset, 0U);
    EXPECT_EQ(data->outerTiles, 1U);
    EXPECT_EQ(data->aTiles, 8U);
    EXPECT_EQ(data->bTiles, 12U);
    EXPECT_EQ(data->tileB, 67U);
    EXPECT_EQ(data->tailB, 63U);
    EXPECT_EQ(data->blocksPerCore, 2U);
    EXPECT_EQ(data->extraBlocks, 0U);

    // [1500, 25, 62] perm={1, 0, 2} FP32 在 48 核上：原始切分 aTiles=79 (tileA=19, 31 核跑 38 行)；
    // a 轴浅波次均衡后细分至 aTiles=94 (tileA=16, 最慢核降为 32 行)。
    auto bundleA3d = BuildTilingContext(para);
    ShapeInfo shapeA3d = MakeShape({1500, 25, 62}, {1, 0, 2}, 4);
    optiling::TransposeNLastSmallStrategy strategyA3d(bundleA3d.context, MakePlatformInfo(), MakeOpParam(shapeA3d));
    ASSERT_TRUE(strategyA3d.IsSupport());
    ASSERT_EQ(strategyA3d.Execute(), TilingStatus::SUCCESS);
    const auto* dataA3d = GetTilingData<TransposeNLastSmallTilingData>(bundleA3d.context);
    ASSERT_NE(dataA3d, nullptr);
    EXPECT_EQ(dataA3d->outerTiles, 1U);
    EXPECT_EQ(dataA3d->aTiles, 94U);
    EXPECT_EQ(dataA3d->tileA, 16U);
    EXPECT_EQ(dataA3d->tailA, 12U);
    EXPECT_EQ(dataA3d->blocksPerCore, 1U);
    EXPECT_EQ(dataA3d->extraBlocks, 46U);

    // [4, 1024, 20, 128] perm={0, 2, 1, 3} FP16 在 48 核上：原始 172 块 (tileA=24, 最慢核 96 行)；
    // a 轴浅波次均衡后重切为 188 块 (tileA=22, 最慢核降为 88 行)。
    auto bundleA4d = BuildTilingContext(para);
    ShapeInfo shapeA4d = MakeShape({4, 1024, 20, 128}, {0, 2, 1, 3}, 2);
    optiling::TransposeNLastSmallStrategy strategyA4d(bundleA4d.context, MakePlatformInfo(), MakeOpParam(shapeA4d));
    ASSERT_TRUE(strategyA4d.IsSupport());
    ASSERT_EQ(strategyA4d.Execute(), TilingStatus::SUCCESS);
    const auto* dataA4d = GetTilingData<TransposeNLastSmallTilingData>(bundleA4d.context);
    ASSERT_NE(dataA4d, nullptr);
    EXPECT_EQ(dataA4d->outerTiles, 4U);
    EXPECT_EQ(dataA4d->tileOuter, 1U);
    EXPECT_EQ(dataA4d->aTiles, 47U);
    EXPECT_EQ(dataA4d->tileA, 22U);
    EXPECT_EQ(dataA4d->blocksPerCore, 3U);
    EXPECT_EQ(dataA4d->extraBlocks, 44U);

    // [3072, 8, 6, 64] perm={0, 2, 1, 3} FP32 在 48 核上：原始 308 块 (tileOuter=10, 7 波最慢核 70 平面)；
    // 有界跨波次均衡后重切为 384 块 (tileOuter=8, 恰好 8 波满载，最慢核降为 64 平面，降幅 >= 5%)。
    auto bundleOuterCross = BuildTilingContext(para);
    ShapeInfo shapeOuterCross = MakeShape({3072, 8, 6, 64}, {0, 2, 1, 3}, 4);
    optiling::TransposeNLastSmallStrategy strategyOuterCross(bundleOuterCross.context, MakePlatformInfo(),
                                                             MakeOpParam(shapeOuterCross));
    ASSERT_TRUE(strategyOuterCross.IsSupport());
    ASSERT_EQ(strategyOuterCross.Execute(), TilingStatus::SUCCESS);
    const auto* dataOuterCross = GetTilingData<TransposeNLastSmallTilingData>(bundleOuterCross.context);
    ASSERT_NE(dataOuterCross, nullptr);
    EXPECT_EQ(dataOuterCross->outerTiles, 384U);
    EXPECT_EQ(dataOuterCross->tileOuter, 8U);
    EXPECT_EQ(dataOuterCross->tailOuter, 8U);
    EXPECT_EQ(dataOuterCross->blocksPerCore, 8U);
    EXPECT_EQ(dataOuterCross->extraBlocks, 0U);

    // [512, 8, 16, 64] perm={2, 1, 0, 3} FP16 在 48 核上：原始 74 块 (tileOuter=7, 2 波)；
    // 在保持最慢核总工作量 12 平面不变的前提下，双缓冲流水细分至 4 波 (tileOuter=3, 单块 48KiB >= 32KiB)。
    auto bundleOuterOverlap = BuildTilingContext(para);
    ShapeInfo shapeOuterOverlap = MakeShape({512, 8, 16, 64}, {2, 1, 0, 3}, 2);
    optiling::TransposeNLastSmallStrategy strategyOuterOverlap(bundleOuterOverlap.context, MakePlatformInfo(),
                                                               MakeOpParam(shapeOuterOverlap));
    ASSERT_TRUE(strategyOuterOverlap.IsSupport());
    ASSERT_EQ(strategyOuterOverlap.Execute(), TilingStatus::SUCCESS);
    const auto* dataOuterOverlap = GetTilingData<TransposeNLastSmallTilingData>(bundleOuterOverlap.context);
    ASSERT_NE(dataOuterOverlap, nullptr);
    EXPECT_EQ(dataOuterOverlap->outerTiles, 171U);
    EXPECT_EQ(dataOuterOverlap->tileOuter, 3U);
    EXPECT_EQ(dataOuterOverlap->tailOuter, 2U);
    EXPECT_EQ(dataOuterOverlap->blocksPerCore, 3U);
    EXPECT_EQ(dataOuterOverlap->extraBlocks, 27U);
}
