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
 * \file test_transpose_tiling_strategy_transto5hd_10_perf.cpp
 * \brief TRANSTO5HD_10_PERF(10017) 策略 UT：端到端命中 + tile 几何/回落
 */

#include <limits>

#include "test_transpose_tiling_strategy_common.h"
#include "../../../../op_host/arch35/transpose_tiling_strategy_transto5hd_10_perf.h"

using namespace transpose_strategy_ut;

namespace {
// NDDMA_BIG_DIM path: 6D with isLastAxisTranspose=true, GATHER may fail then NDDMA_BIG_DIM

/* ==================== 准入/回落分支补充用例 ==================== */
gert::TilingContextPara Make2DPara(optiling::TransposeCompilerInfo& compileInfo)
{
    static int64_t permValue[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &permValue);
    gert::TilingContextPara::TensorDescription out({{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    return gert::TilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);
}
} // namespace

// related（融合内联）场景不命中
TEST(TransposeTransTo5HD10PerfStrategy, direct_related_not_support)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({512, 512}, {1, 0}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si, true));
    EXPECT_FALSE(strategy.IsSupport());
}

// 架构不限制准入：非 DAV_3510 走 4MB 数据量门槛（512×512 fp16 不足 → 拒绝，2048×2048 达标 → 接受）
TEST(TransposeTransTo5HD10PerfStrategy, direct_legacy_arch_volume_threshold)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    auto bundle = BuildTilingContext(para);
    auto platform = MakePlatformInfo(static_cast<int64_t>(Ops::Base::DAV_9201));

    ShapeInfo small = MakeShape({512, 512}, {1, 0}, 2);
    optiling::TransposeTransTo5HD10PerfStrategy smallStrategy(bundle.context, platform, MakeOpParam(small));
    EXPECT_FALSE(smallStrategy.IsSupport());

    ShapeInfo large = MakeShape({2048, 2048}, {1, 0}, 2);
    optiling::TransposeTransTo5HD10PerfStrategy largeStrategy(bundle.context, platform, MakeOpParam(large));
    EXPECT_TRUE(largeStrategy.IsSupport());
}

// DAV_9201 大 shape（满足 4MB 门槛）端到端路由到 10017
TEST(TransposeTransTo5HD10PerfStrategy, dav9201_large_shape_route)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 253952;

    int64_t perm_value[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{2048, 2048}, {2048, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{2048, 2048}, {2048, 2048}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    auto bundle = BuildTilingContext(tilingContextPara);
    std::map<std::string, std::string> socVersions = {{"NpuArch", "9201"}, {"Short_SoC_version", "Ascend960DT"}};
    bundle.platformInfo->SetPlatformRes("version", socVersions);
    ASSERT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), static_cast<uint64_t>(TK_TRANSTO5HD_10_PERF));
    auto* tilingData = bundle.context->GetTilingData<TransposeTransTo5HD10PerfTilingData>();
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->m, 2048);
    EXPECT_EQ(tilingData->n, 2048);
}

// 准入（IsSupport）：dim != 2
TEST(TransposeTransTo5HD10PerfStrategy, direct_reject_dim)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({16, 32, 32}, {1, 0, 2}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

// 准入（IsSupport）：dim==2 但 perm 非 [1,0]
TEST(TransposeTransTo5HD10PerfStrategy, direct_reject_perm)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({512, 512}, {0, 1}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

// 准入（IsSupport）：dtype 位宽非 16/32bit（8bit）
TEST(TransposeTransTo5HD10PerfStrategy, direct_reject_dtype)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({512, 512}, {1, 0}, 1);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

// 准入（IsSupport）：m 非 16 对齐
TEST(TransposeTransTo5HD10PerfStrategy, direct_reject_not_aligned)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({510, 512}, {1, 0}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

// 准入（IsSupport）：m 非正
TEST(TransposeTransTo5HD10PerfStrategy, direct_reject_non_positive_m)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({0, 512}, {1, 0}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

// 准入（IsSupport）：总数据量未达 DAV_3510 门槛（16x16 fp16 = 512B < 512KB）
TEST(TransposeTransTo5HD10PerfStrategy, direct_reject_small_volume)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({16, 16}, {1, 0}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

TEST(TransposeTransTo5HD10PerfStrategy, transto5hd_10_perf_route)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 253952;

    int64_t perm_value[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{512, 512}, {512, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_TRANSTO5HD_10_PERF));
    EXPECT_EQ(tilingInfo.blockNum, 40U);
    const auto* tilingData = GetTilingData<TransposeTransTo5HD10PerfTilingData>(tilingInfo);
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->m, 512);
    EXPECT_EQ(tilingData->n, 512);
    // m=512 > cap(256): tileM 取 256; 双缓冲下 UB 收紧 tileN, 且核数均衡要求 tile 数 > coreNum
    // (2 行 tile × 列 tile > 40) → tileN 收紧到 16
    EXPECT_EQ(tilingData->tileM, 256);
    EXPECT_EQ(tilingData->tileN, 16);
}

// 2D perm [1, 0], fp16, m=16: tileM 跟随 m, 避免 tile 退化成 16x128 的 4KB 小块
TEST(TransposeTransTo5HD10PerfStrategy, transto5hd_10_perf_small_m_tile)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 253952;

    int64_t perm_value[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{16, 262144}, {16, 262144}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{262144, 16}, {262144, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_TRANSTO5HD_10_PERF));
    const auto* tilingData = GetTilingData<TransposeTransTo5HD10PerfTilingData>(tilingInfo);
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->m, 16);
    EXPECT_EQ(tilingData->n, 262144);
    EXPECT_EQ(tilingData->tileM, 16);
    EXPECT_EQ(tilingData->tileN, 1296);
}

// 2D perm [1, 0], fp16, 窄列 (m=131072, n=16): 收起多余 tileN, 改为行方向切分,
// tileM 按 "行块数≈k*coreNum" 放大以保证多核负载均衡
TEST(TransposeTransTo5HD10PerfStrategy, transto5hd_10_perf_narrow_n_tile)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 253952;

    int64_t perm_value[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{131072, 16}, {131072, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{16, 131072}, {16, 131072}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_TRANSTO5HD_10_PERF));
    const auto* tilingData = GetTilingData<TransposeTransTo5HD10PerfTilingData>(tilingInfo);
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->m, 131072);
    EXPECT_EQ(tilingData->n, 16);
    EXPECT_EQ(tilingData->tileM, 1648);
    EXPECT_EQ(tilingData->tileN, 16);
}

// 2D perm [1, 0], fp16, m/n 均 16 对齐但不是 tile 整数倍 (1040x1040):
// 行、列方向均产生尾块, 覆盖 kernel 非 full-tile 的搬运/转置路径
TEST(TransposeTransTo5HD10PerfStrategy, transto5hd_10_perf_tail_tile)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 253952;

    int64_t perm_value[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{1040, 1040}, {1040, 1040}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{1040, 1040}, {1040, 1040}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
    EXPECT_EQ(tilingInfo.tilingKey, static_cast<uint64_t>(TK_TRANSTO5HD_10_PERF));
    EXPECT_EQ(tilingInfo.blockNum, 40U);
    const auto* tilingData = GetTilingData<TransposeTransTo5HD10PerfTilingData>(tilingInfo);
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->m, 1040);
    EXPECT_EQ(tilingData->n, 1040);
    // tileM=256 / tileN=48: 1040 既不是 256 也不是 48 的整数倍, 行/列均有尾块
    EXPECT_EQ(tilingData->tileM, 256);
    EXPECT_EQ(tilingData->tileN, 48);
}

// 2D perm [1, 0] 但 n 非 16 对齐: 10017 不适用, 回落主流程
TEST(TransposeTransTo5HD10PerfStrategy, transto5hd_10_perf_not_aligned_fallback)
{
    optiling::TransposeCompilerInfo compileInfo;
    compileInfo.coreNum = 40;
    compileInfo.ubSize = 253952;

    int64_t perm_value[2] = {1, 0};
    gert::TilingContextPara::TensorDescription x({{512, 510}, {512, 510}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription perm({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &perm_value);
    gert::TilingContextPara::TensorDescription out({{510, 512}, {510, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Transpose", {x, perm}, {out}, &compileInfo);

    // n=510 非 16 对齐 → 10017 准入拒绝（不再验证其他模板兜底）。
    ShapeInfo si = MakeShape({512, 510}, {1, 0}, 2);
    auto bundle = BuildTilingContext(tilingContextPara);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    EXPECT_FALSE(strategy.IsSupport());
}

// UB 预算不足以容纳一个 16x16 tile → 回落
TEST(TransposeTransTo5HD10PerfStrategy, direct_ub_budget_fallback)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    ShapeInfo si = MakeShape({512, 512}, {1, 0}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposePlatformInfo platform = MakePlatformInfo();
    platform.ubSize = 8192;
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, platform, MakeOpParam(si));
    ASSERT_TRUE(strategy.IsSupport());
    EXPECT_EQ(strategy.Execute(), TilingStatus::FALLBACK);
}

// TilingData 容量不足 → SetTilingData 失败 → FAILURE（硬错误）
TEST(TransposeTransTo5HD10PerfStrategy, direct_tiling_data_insufficient)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = Make2DPara(compileInfo);
    para.tilingDataSize_ = 4;
    ShapeInfo si = MakeShape({512, 512}, {1, 0}, 2);
    auto bundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(bundle.context, MakePlatformInfo(), MakeOpParam(si));
    ASSERT_TRUE(strategy.IsSupport());
    EXPECT_EQ(strategy.Execute(), TilingStatus::FAILURE);
}

/* ============================================================================
 * TRANSTO5HD_10_PERF(10017)：512KB / int32 边界 + tile 几何 UB 占用
 * ========================================================================== */
TEST(TransposeTransTo5HD10PerfStrategy, transto5hd_10_perf_boundary_and_ub_budget)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto bundle = BuildTilingContext(para);
    const int64_t arch = static_cast<int64_t>(Ops::Base::DAV_3510);
    const int64_t eleLen = 2;

    ShapeInfo hit = MakeShape({512, 512}, {1, 0}, eleLen); // 512KB
    optiling::TransposeTransTo5HD10PerfStrategy hitStrategy(bundle.context, MakePlatformInfo(arch), MakeOpParam(hit));
    EXPECT_TRUE(hitStrategy.IsSupport());

    ShapeInfo below = MakeShape({496, 512}, {1, 0}, eleLen); // 496KB
    optiling::TransposeTransTo5HD10PerfStrategy belowStrategy(bundle.context, MakePlatformInfo(arch),
                                                              MakeOpParam(below));
    EXPECT_FALSE(belowStrategy.IsSupport());

    // m 超出 int32：tiling data 的 m/n 为 int32，必须拒绝而不是静默截断。
    ShapeInfo overInt32 = MakeShape({static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 16, 16}, {1, 0},
                                    eleLen);
    optiling::TransposeTransTo5HD10PerfStrategy overStrategy(bundle.context, MakePlatformInfo(arch),
                                                             MakeOpParam(overInt32));
    EXPECT_FALSE(overStrategy.IsSupport());

    ShapeInfo shape = MakeShape({512, 512}, {1, 0}, eleLen);
    auto runBundle = BuildTilingContext(para);
    optiling::TransposeTransTo5HD10PerfStrategy strategy(runBundle.context, MakePlatformInfo(arch), MakeOpParam(shape));
    ASSERT_TRUE(strategy.IsSupport());
    ASSERT_EQ(strategy.Execute(), TilingStatus::SUCCESS);
    const auto* data = GetTilingData<TransposeTransTo5HD10PerfTilingData>(runBundle.context);
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->m, 512);
    EXPECT_EQ(data->n, 512);
    EXPECT_GT(data->tileM, 0);
    EXPECT_GT(data->tileN, 0);

    // kernel：2×tileM×(tileN+pad) [输入双缓冲] + 2×tileN×(tileM+pad) [输出双缓冲]，另预留 4096B。
    const int64_t pad = kUbBlockSize / eleLen;
    const int64_t ubElems = 2LL * data->tileM * (data->tileN + pad) + 2LL * data->tileN * (data->tileM + pad);
    EXPECT_LE(ubElems * eleLen + 4096, kUbSize);
}
