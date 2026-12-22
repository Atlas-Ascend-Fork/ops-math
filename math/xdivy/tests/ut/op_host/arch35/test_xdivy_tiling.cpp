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
 * \file test_xdivy_tiling.cpp
 * \brief Xdivy Tiling UT — 2入1出 broadcast
 */
#include "math/xdivy/op_host/arch35/xdivy_tiling_arch35.h"
#include "math/xdivy/op_kernel/arch35/xdivy_struct.h"
#include <gtest/gtest.h>
#include <cstring>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;
using namespace ge;

class XdivyTilingTest : public testing::Test {};

// 断言 tiling 失败且 ErrorManager 恰好产生一条指定错误码的首报（首错唯一性）。
static void ExpectTilingError(const gert::TilingContextPara& context, const char* errorCode)
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(context, tilingInfo));
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, errorCode);
}

// ============================================================
// PadAndSqueeze (2 cases)
// ============================================================

// case1: 同形 2D — 无 broadcast, shape=(4,8)
TEST_F(XdivyTilingTest, case1_same_shape_2d)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}, {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "2 4 1 4 1 1 1 0 2 87360 1 1 4 8 0 0 2 1 1 1 4 8 1 1 4 8 0 0 8 1 0 0 8 1 1 1 4 8 0 0 8 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case2: broadcast — x=(4,1), y=(1,8) → max_bro=(4,8)
TEST_F(XdivyTilingTest, case2_broadcast_2d)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 1}, {4, 1}}, DT_FLOAT, FORMAT_ND}, {{{1, 8}, {1, 8}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "2 4 1 4 1 1 1 0 2 87360 1 1 4 8 0 0 2 1 1 1 4 1 1 1 1 8 0 0 1 0 0 0 0 1 1 1 4 8 0 0 8 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// ============================================================
// FindSplitAxis (2 cases)
// ============================================================

// case3: 末轴溢出 — shape=(100000,), FP32 P=3, per_buf_elems=21840
TEST_F(XdivyTilingTest, case3_last_dim_split_fp32)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx(
        "Xdivy", {{{{{100000}, {100000}}, DT_FLOAT, FORMAT_ND}, {{{100000}, {100000}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{100000}, {100000}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string
        expect = "3 21840 5 12640 5 5 1 0 1 87360 1 1 1 100000 0 0 2 1 1 1 1 100000 1 1 1 100000 0 0 0 1 0 0 0 1 1 1 1 "
                 "100000 0 0 0 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case4: 全量入UB — shape=(64,32,8), FP32 P=3, 16384≤21840
TEST_F(XdivyTilingTest, case4_no_split_fp32)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx(
        "Xdivy",
        {{{{{64, 32, 8}, {64, 32, 8}}, DT_FLOAT, FORMAT_ND}, {{{64, 32, 8}, {64, 32, 8}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{64, 32, 8}, {64, 32, 8}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "1 64 1 64 1 1 1 0 3 87360 1 64 32 8 0 0 2 1 1 64 32 8 1 64 32 8 0 256 8 1 0 256 8 1 1 64 32 8 0 "
                    "256 8 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// ============================================================
// MultiCoreSplit (1 case)
// ============================================================

// case5: 多核 — shape=(7,13,200,100), axis=2
TEST_F(XdivyTilingTest, case5_multi_core)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{7, 13, 200, 100}, {7, 13, 200, 100}}, DT_FLOAT, FORMAT_ND},
                                  {{{7, 13, 200, 100}, {7, 13, 200, 100}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{7, 13, 200, 100}, {7, 13, 200, 100}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string
        expect = "1 1 13 1 56 91 1 35 4 87360 7 13 200 100 0 0 2 1 7 13 200 100 7 13 200 100 260000 20000 100 1 260000 "
                 "20000 100 1 7 13 200 100 260000 20000 100 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// ============================================================
// dtype (2 cases)
// ============================================================

// case6: FP16 — P=4, per_buf_bytes=65536, per_buf_elems=16384
TEST_F(XdivyTilingTest, case6_fp16_split)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx(
        "Xdivy", {{{{{50000}, {50000}}, DT_FLOAT16, FORMAT_ND}, {{{50000}, {50000}}, DT_FLOAT16, FORMAT_ND}}},
        {{{{{50000}, {50000}}, DT_FLOAT16, FORMAT_ND}}}, &ci);
    string expect = "3 16384 4 848 4 4 1 0 1 65536 1 1 1 50000 0 0 2 1 1 1 1 50000 1 1 1 50000 0 0 0 1 0 0 0 1 1 1 1 "
                    "50000 "
                    "0 0 0 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// case7: 标量 broadcast — x=(), y=(100,) → max_bro=(100,)
TEST_F(XdivyTilingTest, case7_scalar_broadcast)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy", {{{{{}, {}}, DT_FLOAT, FORMAT_ND}, {{{100}, {100}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{100}, {100}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string
        expect = "3 100 1 100 1 1 1 0 1 87360 1 1 1 100 0 0 2 1 1 1 1 1 1 1 1 100 0 0 0 0 0 0 0 1 1 1 1 100 0 0 0 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, 0, expect, {{16777216}});
}

// ============================================================
// 加固校验 (8 cases): 空 Tensor / dtype 一致性 / rank 上限 / 负维 / 溢出 / 广播
// ============================================================

// case8: 空 Tensor 同形 — (0,100000)：输出 0 元素走空分支，
// 覆盖原 MultiCoreSplit total_tiles=0、num_cores=0 时的 0/0 整除零缺陷
TEST_F(XdivyTilingTest, case8_empty_tensor_same_shape)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx(
        "Xdivy",
        {{{{{0, 100000}, {0, 100000}}, DT_FLOAT, FORMAT_ND}, {{{0, 100000}, {0, 100000}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{0, 100000}, {0, 100000}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_4, XDIVY_USER_DEF_EMPTY), "0 ", {{16777216}});
}

// case9: 空 Tensor 0-vs-1 广播 — x1=(0,), x2=(1,) → 广播结果 (0,)。
// 覆盖原 PadAndSqueeze max(0,1)=1 导致 Kernel 对 0 元素张量越界读写的缺陷
TEST_F(XdivyTilingTest, case9_empty_tensor_zero_vs_one_broadcast)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy", {{{{{0}, {0}}, DT_FLOAT, FORMAT_ND}, {{{1}, {1}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{0}, {0}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_4, XDIVY_USER_DEF_EMPTY), "0 ", {{16777216}});
}

// case10: 混合 dtype — x1=FLOAT, x2=FLOAT16：README 要求 x1/x2/y dtype 一致，
// Kernel 以 DTYPE_X1 单模板实例化两输入，混合组合需在 Tiling 入口拒绝
TEST_F(XdivyTilingTest, case10_mixed_dtype_rejected)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}, {{{4, 8}, {4, 8}}, DT_FLOAT16, FORMAT_ND}}},
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_FAILED);
}

TEST_F(XdivyTilingTest, high_rank_broadcast_checked_before_axis_merging)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    const gert::Shape dense{2, 2, 2, 2, 2, 2, 2, 2, 2};
    const gert::Shape mergeable{1, 1, 2, 1, 2, 1, 2, 1, 2};
    const gert::Shape alternating{2, 1, 2, 1, 2, 1, 2, 1, 2};
    const gert::Shape invalid{1, 4, 2, 1, 2, 1, 2, 1, 2};
    auto makeContext = [&](const gert::Shape& data, const gert::Shape& range, const gert::Shape& result) {
        auto storageShape = [](const gert::Shape& shape) {
            gert::StorageShape result;
            result.MutableOriginShape() = shape;
            result.MutableStorageShape() = shape;
            return result;
        };
        const auto dataShape = storageShape(data);
        const auto rangeShape = storageShape(range);
        const auto resultShape = storageShape(result);
        return gert::TilingContextPara("Xdivy", {{dataShape, DT_FLOAT, FORMAT_ND}, {rangeShape, DT_FLOAT, FORMAT_ND}},
                                       {{resultShape, DT_FLOAT, FORMAT_ND}}, &ci);
    };

    const gert::Shape mergedData{4, 2, 2, 2, 2, 2, 2, 2};
    const gert::Shape mergedRange{1, 2, 1, 2, 1, 2, 1, 2};
    TilingInfo highRank;
    TilingInfo rank8;
    ASSERT_TRUE(ExecuteTiling(makeContext(dense, mergeable, dense), highRank));
    ASSERT_TRUE(ExecuteTiling(makeContext(mergedData, mergedRange, mergedData), rank8));
    EXPECT_EQ(highRank.tilingKey, rank8.tilingKey);
    EXPECT_EQ(highRank.blockNum, rank8.blockNum);
    ASSERT_EQ(highRank.tilingDataSize, rank8.tilingDataSize);
    EXPECT_EQ(std::memcmp(highRank.tilingData.get(), rank8.tilingData.get(), rank8.tilingDataSize), 0);

    ExecuteTestCase(makeContext(dense, alternating, dense), GRAPH_FAILED);
    ExecuteTestCase(makeContext(dense, invalid, dense), GRAPH_FAILED);

    const gert::Shape empty{0, 0, 0, 0, 0, 0, 0, 0, 0};
    const gert::Shape alternatingEmpty{0, 1, 0, 1, 0, 1, 0, 1, 0};
    ExecuteTestCase(makeContext(alternatingEmpty, empty, empty), GRAPH_SUCCESS,
                    GET_TPL_TILING_KEY(XDIVY_RANK_4, XDIVY_USER_DEF_EMPTY), "0 ", {{16777216}});
    ExecuteTestCase(makeContext(dense, empty, empty), GRAPH_FAILED);

    const gert::Shape rank10{2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
    TilingInfo flat;
    ASSERT_TRUE(ExecuteTiling(makeContext(rank10, rank10, rank10), flat));
    EXPECT_EQ(flat.tilingKey, GET_TPL_TILING_KEY(XDIVY_RANK_4, XDIVY_USER_DEF_NORMAL));
}

// case12: 负维度 — (-1,4)：未知维不应以负值进入 Tiling 算术
TEST_F(XdivyTilingTest, case12_negative_dim_rejected)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{-1, 4}, {-1, 4}}, DT_FLOAT, FORMAT_ND}, {{{4, 4}, {4, 4}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{-1, 4}, {-1, 4}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_FAILED);
}

// case13: 元素总数溢出 — (2^62,2)：单输入可分配描述但 numel 超 int64，
// 覆盖原 FindSplitAxis/MultiCoreSplit 无保护乘加产生负值计划参数的缺陷
TEST_F(XdivyTilingTest, case13_numel_overflow_rejected)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4611686018427387904, 2}, {4611686018427387904, 2}}, DT_FLOAT, FORMAT_ND},
                                  {{{4611686018427387904, 2}, {4611686018427387904, 2}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4611686018427387904, 2}, {4611686018427387904, 2}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_FAILED);
}

// case14: 广播结果不一致 — x1=(4,1), x2=(1,8) 广播应为 (4,8)，伪造 y=(4,4) 需拒绝
TEST_F(XdivyTilingTest, case14_broadcast_result_mismatch_rejected)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 1}, {4, 1}}, DT_FLOAT, FORMAT_ND}, {{{1, 8}, {1, 8}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4, 4}, {4, 4}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_FAILED);
}

// case15: 输入不可广播 — x1=(4,2), x2=(3,2)
TEST_F(XdivyTilingTest, case15_incompatible_broadcast_rejected)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 2}, {4, 2}}, DT_FLOAT, FORMAT_ND}, {{{3, 2}, {3, 2}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4, 2}, {4, 2}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExecuteTestCase(ctx, GRAPH_FAILED);
}

// ============================================================
// 错误码负向用例（Excel 筛选行 6678/6680 对应整改）
// ============================================================

// case16: 不支持 dtype — x1/x2/y=DT_DOUBLE：CheckDtype（整改行 396 的同码兜底前置于此）
// 以 OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON 首报 EZ0020，全链路仅一条正式首错。
TEST_F(XdivyTilingTest, case16_unsupported_dtype_reports_ez0020)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 8}, {4, 8}}, DT_DOUBLE, FORMAT_ND}, {{{4, 8}, {4, 8}}, DT_DOUBLE, FORMAT_ND}}},
                                {{{{{4, 8}, {4, 8}}, DT_DOUBLE, FORMAT_ND}}}, &ci);
    ExpectTilingError(ctx, "EZ0020");
}

// case17: 编译信息 UB 配置无效 — ubSize=0 时 per_buf_bytes 对齐后为 0，
// FindSplitAxis 无法形成有效缓冲，以 OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON 首报 EZ0033。
TEST_F(XdivyTilingTest, case17_invalid_ub_config_reports_ez0033)
{
    optiling::XdivyCompileInfo ci = {56, 0};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}, {{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4, 8}, {4, 8}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    ExpectTilingError(ctx, "EZ0033");
}

// ============================================================
// 方案2 CopyIn 策略 (性能修复): rank≥6 → RANK=8 模板, 切分轴距内侧 >5 维
// ============================================================

// case18: 平面路径 — rank 6 双稠密输入 (100000,2,2,2,2,2): 切分轴 0 距内侧 6 维,
// 现状每 tile 发 a_i=682 条微 NDDMA; [k..7] 无广播 → 双输入均 FLAT(单条 DataCopyPad)。
TEST_F(XdivyTilingTest, case18_flat_both_rank6)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{100000, 2, 2, 2, 2, 2}, {100000, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
                                  {{{100000, 2, 2, 2, 2, 2}, {100000, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{100000, 2, 2, 2, 2, 2}, {100000, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "2 682 147 428 56 147 2 35 6 87360 1 1 100000 2 2 2 2 2 1 1 2 1 1 1 100000 2 2 2 2 2 1 "
                    "1 100000 2 2 2 2 2 0 0 32 16 8 4 2 1 0 0 32 16 8 4 2 1 1 1 100000 2 2 2 2 2 0 0 32 16 8 "
                    "4 2 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_8, XDIVY_USER_DEF_NORMAL), expect, {{16777216}});
}

// case19: 合并广播维路径 — rank 6, x1 稠密(FLAT), x2=(2,) 尾部广播: 广播维与切分轴
// 合并为 stride-0 层, 单条 NDDMA 覆盖整 tile (strategies=FLAT/MERGED)。
TEST_F(XdivyTilingTest, case19_merged_trailing_bcast)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx(
        "Xdivy",
        {{{{{50000, 2, 2, 2, 2, 2}, {50000, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}, {{{2}, {2}}, DT_FLOAT, FORMAT_ND}}},
        {{{{{50000, 2, 2, 2, 2, 2}, {50000, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "2 682 74 214 56 74 1 18 6 87360 1 1 50000 2 2 2 2 2 1 2 2 1 1 1 50000 2 2 2 2 2 1 1 "
                    "1 1 1 1 1 2 0 0 32 16 8 4 2 1 0 0 0 0 0 0 0 1 1 1 50000 2 2 2 2 2 0 0 32 16 8 4 2 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_8, XDIVY_USER_DEF_NORMAL), expect, {{16777216}});
}

// case20: 现状已单条不切换 — rank 6 (4,16,3,5,7,13): inner=21840 逼满缓冲, a_i=1,
// 现状本就每 tile 单条 NDDMA → 策略保持 LEGACY (零风险原则, kernel 走原路径)。
TEST_F(XdivyTilingTest, case20_legacy_single_ndma)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{4, 16, 3, 5, 7, 13}, {4, 16, 3, 5, 7, 13}}, DT_FLOAT, FORMAT_ND},
                                  {{{4, 16, 3, 5, 7, 13}, {4, 16, 3, 5, 7, 13}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{4, 16, 3, 5, 7, 13}, {4, 16, 3, 5, 7, 13}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "2 1 4 1 4 4 1 0 6 87360 1 1 4 16 3 5 7 13 0 0 2 1 1 1 4 16 3 5 7 13 1 1 4 16 3 5 7 13 "
                    "0 0 21840 1365 455 91 13 1 0 0 21840 1365 455 91 13 1 1 1 4 16 3 5 7 13 0 0 21840 1365 "
                    "455 91 13 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_8, XDIVY_USER_DEF_NORMAL), expect, {{16777216}});
}

// case21: 层数超限回退 — rank 8 全稠密 x1=(2^8) 走 FLAT; x2=(2,1,2,1,2,1,2,1) 广播与
// 稠密维交替, 合并层数 8 > 5 → 保持 LEGACY (strategies=FLAT/LEGACY)。
TEST_F(XdivyTilingTest, case21_legacy_too_many_levels)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
                                  {{{2, 1, 2, 1, 2, 1, 2, 1}, {2, 1, 2, 1, 2, 1, 2, 1}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "0 2 1 2 1 1 1 0 8 87360 2 2 2 2 2 2 2 2 1 0 2 1 2 2 2 2 2 2 2 2 2 1 2 1 2 1 2 1 128 64 "
                    "32 16 8 4 2 1 8 0 4 0 2 0 1 0 2 2 2 2 2 2 2 2 128 64 32 16 8 4 2 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_8, XDIVY_USER_DEF_NORMAL), expect, {{16777216}});
}

// case22: 稠密/广播交错合并 — rank 6, x1 稠密(FLAT), x2=(1024,1,1,2,1,1) 中部含真实维:
// 相邻同 stride 维并层后 4 层 ≤ 5 → 单条 NDDMA (strategies=FLAT/MERGED)。
TEST_F(XdivyTilingTest, case22_merged_interleaved_bcast)
{
    optiling::XdivyCompileInfo ci = {56, 256 * 1024};
    gert::TilingContextPara ctx("Xdivy",
                                {{{{{1024, 2, 2, 2, 2, 2}, {1024, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND},
                                  {{{1024, 1, 1, 2, 1, 1}, {1024, 1, 1, 2, 1, 1}}, DT_FLOAT, FORMAT_ND}}},
                                {{{{{1024, 2, 2, 2, 2, 2}, {1024, 2, 2, 2, 2, 2}}, DT_FLOAT, FORMAT_ND}}}, &ci);
    string expect = "2 682 2 342 2 2 1 0 6 87360 1 1 1024 2 2 2 2 2 1 2 2 1 1 1 1024 2 2 2 2 2 1 1 1024 1 1 2 "
                    "1 1 0 0 32 16 8 4 2 1 0 0 2 0 0 1 0 0 1 1 1024 2 2 2 2 2 0 0 32 16 8 4 2 1 ";
    ExecuteTestCase(ctx, GRAPH_SUCCESS, GET_TPL_TILING_KEY(XDIVY_RANK_8, XDIVY_USER_DEF_NORMAL), expect, {{16777216}});
}
