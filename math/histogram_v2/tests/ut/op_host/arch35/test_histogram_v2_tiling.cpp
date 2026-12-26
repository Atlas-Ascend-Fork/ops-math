/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// arch35 (RegBase / ascend950) tiling UT. Each case fakes a RegBase SoC ("ascend950") via the
// histogram_v2_ut::RunTilingWithSoc helper, so IsRegbaseSocVersion() is true and the
// HistogramV2SimtTiling template is selected. Registered only for arch35 builds via the
// TILING_DIR declared in the op CMakeLists.txt, matching the SIMT tiling source compiled into
// the shared tiling obj.

#include "op_common/op_host/util/op_const_def.h"
#include <iostream>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

#include "../histogram_v2_tiling_ut_util.h"
#include "../../../../op_host/histogram_v2_tiling_common.h"
#include "../../../../op_kernel/arch35/histogram_v2_tiling_key.h"

using namespace ge;
using namespace std;

namespace {
using AV = Ops::Math::AnyValue;
using TD = gert::TilingContextPara::TensorDescription;

class HistogramV2SimtTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "HistogramV2SimtTilingTest (arch35/SIMT) SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "HistogramV2SimtTilingTest (arch35/SIMT) TearDown" << std::endl; }
};

// Fake a RegBase SoC ("ascend950") so IsRegbaseSocVersion() is true and HistogramV2SimtTiling is
// selected regardless of the build SoC — lets the SIMT tiling be covered in a single build.
static bool RunTiling(const gert::TilingContextPara& para, uint64_t& tilingKey)
{
    return histogram_v2_ut::RunTilingWithSoc(para, "ascend950", tilingKey);
}

static bool RunTiling(const gert::TilingContextPara& para)
{
    uint64_t key = 0;
    return RunTiling(para, key);
}

// Build a HistogramV2 tiling param with 3 inputs (x, min, max) + 1 output (y).
static gert::TilingContextPara MakePara(void* compileInfo, const std::vector<int64_t>& xDims, ge::DataType xDtype,
                                        const std::vector<int64_t>& mmDims, ge::DataType mmDtype,
                                        const std::vector<int64_t>& yDims, ge::DataType yDtype, int64_t bins)
{
    gert::StorageShape xShape;
    for (auto d : xDims) {
        xShape.MutableOriginShape().AppendDim(d);
        xShape.MutableStorageShape().AppendDim(d);
    }
    gert::StorageShape mmShape;
    for (auto d : mmDims) {
        mmShape.MutableOriginShape().AppendDim(d);
        mmShape.MutableStorageShape().AppendDim(d);
    }
    gert::StorageShape yShape;
    for (auto d : yDims) {
        yShape.MutableOriginShape().AppendDim(d);
        yShape.MutableStorageShape().AppendDim(d);
    }
    auto para = gert::TilingContextPara("HistogramV2",
                                        {
                                            TD(xShape, xDtype, ge::FORMAT_ND),
                                            TD(mmShape, mmDtype, ge::FORMAT_ND),
                                            TD(mmShape, mmDtype, ge::FORMAT_ND),
                                        },
                                        {
                                            TD(yShape, yDtype, ge::FORMAT_ND),
                                        },
                                        {
                                            gert::TilingContextPara::OpAttr("bins", AV::CreateFrom<int64_t>(bins)),
                                        },
                                        compileInfo);
    return para;
}

static optiling::HistogramV2CompileInfo MakeCompileInfo(int64_t coreNum = 64, NpuArch arch = Ops::Base::DAV_2201)
{
    optiling::HistogramV2CompileInfo ci;
    ci.totalCoreNum = static_cast<int32_t>(coreNum);
    ci.ubSizePlatForm = 262144;
    ci.sysWorkspaceSize = 16 * 1024 * 1024;
    ci.npuArch = arch;
    return ci;
}

// ---------------------- valid cases ----------------------

// 100 个桶可全部放入 UB，覆盖 FP32 输入的 UB_FULL 分支。
TEST_F(HistogramV2SimtTilingTest, tiling_rank_boundaries)
{
    auto ci = MakeCompileInfo();
    std::vector<int64_t> rankEight(8, 1);
    for (size_t i = 0; i < 3; ++i) {
        auto para = MakePara(&ci, rankEight, ge::DT_FLOAT, rankEight, ge::DT_FLOAT, {100}, ge::DT_INT32, 100);
        ASSERT_TRUE(RunTiling(para));
        auto& shape = para.inputTensorDesc_[i].shape_;
        shape.MutableOriginShape().AppendDim(1);
        EXPECT_FALSE(RunTiling(para)) << "input " << i;
    }
}
TEST_F(HistogramV2SimtTilingTest, tiling_fp32_ub_full)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_fp16)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT16, {1}, ge::DT_FLOAT16, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_bf16)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_BF16, {1}, ge::DT_BF16, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_bf16_out_fp32)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_BF16, {1}, ge::DT_BF16, {100}, ge::DT_FLOAT, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_int32)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_INT32, {1}, ge::DT_INT32, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_int8)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_INT8, {1}, ge::DT_INT8, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_uint8)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_UINT8, {1}, ge::DT_UINT8, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_int16)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_INT16, {1}, ge::DT_INT16, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

// int64 exercises the SIMT dtype val 6 path.
TEST_F(HistogramV2SimtTilingTest, tiling_int64)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_INT64, {1}, ge::DT_INT64, {100}, ge::DT_INT32, 100);
    EXPECT_TRUE(RunTiling(para));
}

// fp32 output for fp16 input (SIMT fp32-out key offset path).
TEST_F(HistogramV2SimtTilingTest, tiling_fp16_out_fp32)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT16, {1}, ge::DT_FLOAT16, {100}, ge::DT_FLOAT, 100);
    EXPECT_TRUE(RunTiling(para));
}

// fp32 output for fp32 input.
TEST_F(HistogramV2SimtTilingTest, tiling_fp32_out_fp32)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {100}, ge::DT_FLOAT, 100);
    EXPECT_TRUE(RunTiling(para));
}

// bins >= ubNumCanUse and totalLength > bins/100 -> SIMT UB_NOT_FULL branch.
TEST_F(HistogramV2SimtTilingTest, tiling_ub_not_full)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {1000}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {60000}, ge::DT_INT32, 60000);
    EXPECT_TRUE(RunTiling(para));
}

// bins >= ubNumCanUse and totalLength <= bins/100 -> SIMT UB_NOT_FULL_SIMT branch.
TEST_F(HistogramV2SimtTilingTest, tiling_ub_not_full_simt)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {100}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {60000}, ge::DT_INT32, 60000);
    EXPECT_TRUE(RunTiling(para));
}

// ---------------------- failure cases (SIMT GetShapeAttrsInfo validation) ----------------------

TEST_F(HistogramV2SimtTilingTest, tiling_bins_non_positive)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {1}, ge::DT_INT32, -1);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_minmax_shape_invalid)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {2}, ge::DT_FLOAT, {100}, ge::DT_INT32, 100);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_minmax_dtype_mismatch)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT16, {100}, ge::DT_INT32, 100);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_unsupported_dtype)
{
    auto ci = MakeCompileInfo();
    // fp64 不在支持集内(bf16 自 2026-11 起支持, 反面用例改用 fp64)
    auto para = MakePara(&ci, {256}, ge::DT_DOUBLE, {1}, ge::DT_DOUBLE, {100}, ge::DT_INT32, 100);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_out_size_ne_bins)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {50}, ge::DT_INT32, 100);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_fp32_out_int_input)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_INT32, {1}, ge::DT_INT32, {100}, ge::DT_FLOAT, 100);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_out_dtype_invalid)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_INT32, {1}, ge::DT_INT32, {100}, ge::DT_FLOAT16, 100);
    EXPECT_FALSE(RunTiling(para));
}

TEST_F(HistogramV2SimtTilingTest, tiling_core_num_zero)
{
    auto ci = MakeCompileInfo(0);
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {100}, ge::DT_INT32, 100);
    EXPECT_FALSE(RunTiling(para));
}

// Deterministic + fp32-out maps to schId = base mode + TPL_SCH_ID_UB_FULL_DET (3).
// The SIMD dhistv2 path (legacy keys 2111/2117) was removed in the arch35 rewrite;
// bins<=127 is no longer special-cased.
TEST_F(HistogramV2SimtTilingTest, tiling_det_fp32_ub_full)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {4096}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {100}, ge::DT_FLOAT, 100);
    uint64_t key = 0;
    EXPECT_TRUE(histogram_v2_ut::RunTilingWithSoc(para, "ascend950", key, 1));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_UB_FULL_DET));
}

TEST_F(HistogramV2SimtTilingTest, tiling_det_fp16_ub_full)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT16, {1}, ge::DT_FLOAT16, {31}, ge::DT_FLOAT, 31);
    uint64_t key = 0;
    EXPECT_TRUE(histogram_v2_ut::RunTilingWithSoc(para, "ascend950", key, 1));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_UB_FULL_DET));
}

// bins > 127 stays on UB_FULL_DET (ubNumCanUse = 229376/4 = 57344 >> 200).
TEST_F(HistogramV2SimtTilingTest, tiling_det_bins_over_127)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {200}, ge::DT_FLOAT, 200);
    uint64_t key = 0;
    EXPECT_TRUE(histogram_v2_ut::RunTilingWithSoc(para, "ascend950", key, 1));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_UB_FULL_DET));
}

// Non-deterministic fp32-out keeps the plain UB_FULL schId.
TEST_F(HistogramV2SimtTilingTest, tiling_nondet_fp32_out)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {256}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {100}, ge::DT_FLOAT, 100);
    uint64_t key = 0;
    EXPECT_TRUE(RunTiling(para, key));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_UB_FULL));
}

// det + fp32-out + bins >= ubNumCanUse + long input -> UB_WINDOW det schId.
TEST_F(HistogramV2SimtTilingTest, tiling_det_ub_window)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {1000}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {60000}, ge::DT_FLOAT, 60000);
    uint64_t key = 0;
    EXPECT_TRUE(histogram_v2_ut::RunTilingWithSoc(para, "ascend950", key, 1));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_UB_WINDOW_DET));
}

TEST_F(HistogramV2SimtTilingTest, tiling_det_clear_slice_capacity)
{
    constexpr int64_t cores = 56;
    constexpr int64_t ubBytes = 253952;
    constexpr int64_t binsAtLimit = cores * ((ubBytes - 32 * 1024) / sizeof(int32_t));
    auto ci = MakeCompileInfo(cores);
    for (int64_t bins : {binsAtLimit, binsAtLimit + 1, int64_t{4194313}}) {
        auto para = MakePara(&ci, {65537}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {bins}, ge::DT_FLOAT, bins);
        para.coreNum_ = cores;
        para.ubSize_ = ubBytes;
        uint64_t key = 0;
        ASSERT_TRUE(histogram_v2_ut::RunTilingWithSoc(para, "ascend950", key, 1));
        auto expected = bins == binsAtLimit ? TPL_SCH_ID_UB_WINDOW_DET : TPL_SCH_ID_GM_ATOMIC_DET;
        EXPECT_EQ(key, GET_TPL_TILING_KEY(expected)) << "bins " << bins;
    }
}

// det + fp32-out + huge bins + short input -> GM_ATOMIC det schId (true deterministic,
// closes the legacy 1311/1317 hole that silently ran the non-deterministic path).
TEST_F(HistogramV2SimtTilingTest, tiling_det_gm_atomic)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {100}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {60000}, ge::DT_FLOAT, 60000);
    uint64_t key = 0;
    EXPECT_TRUE(histogram_v2_ut::RunTilingWithSoc(para, "ascend950", key, 1));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_GM_ATOMIC_DET));
}

// Non-deterministic mode selection: UB_WINDOW / GM_ATOMIC schIds.
TEST_F(HistogramV2SimtTilingTest, tiling_nondet_ub_window_key)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {1000}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {60000}, ge::DT_INT32, 60000);
    uint64_t key = 0;
    EXPECT_TRUE(RunTiling(para, key));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_UB_WINDOW));
}

TEST_F(HistogramV2SimtTilingTest, tiling_nondet_gm_atomic_key)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {100}, ge::DT_FLOAT, {1}, ge::DT_FLOAT, {60000}, ge::DT_INT32, 60000);
    uint64_t key = 0;
    EXPECT_TRUE(RunTiling(para, key));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_GM_ATOMIC));
}

TEST_F(HistogramV2SimtTilingTest, tiling_int32_fast_ub_full_threshold)
{
    auto ci = MakeCompileInfo();
    for (const auto& [length, expected] : std::vector<std::pair<int64_t, uint64_t>>{
             {1023 * 64, TPL_SCH_ID_UB_FULL}, {1024 * 64, TPL_SCH_ID_INT32_FAST + TPL_SCH_ID_UB_FULL}}) {
        auto para = MakePara(&ci, {length}, ge::DT_INT32, {1}, ge::DT_INT32, {100}, ge::DT_INT32, 100);
        uint64_t key = 0;
        ASSERT_TRUE(RunTiling(para, key));
        EXPECT_EQ(key, GET_TPL_TILING_KEY(expected)) << "length " << length;
    }
}

TEST_F(HistogramV2SimtTilingTest, tiling_int32_fast_ub_window_threshold)
{
    auto ci = MakeCompileInfo();
    for (const auto& [length, expected] : std::vector<std::pair<int64_t, uint64_t>>{
             {8191 * 64, TPL_SCH_ID_UB_WINDOW}, {8192 * 64, TPL_SCH_ID_INT32_FAST + TPL_SCH_ID_UB_WINDOW}}) {
        auto para = MakePara(&ci, {length}, ge::DT_INT32, {1}, ge::DT_INT32, {60000}, ge::DT_INT32, 60000);
        uint64_t key = 0;
        ASSERT_TRUE(RunTiling(para, key));
        EXPECT_EQ(key, GET_TPL_TILING_KEY(expected)) << "length " << length;
    }
}

TEST_F(HistogramV2SimtTilingTest, tiling_int32_fast_gm_atomic_threshold)
{
    auto ci = MakeCompileInfo();
    constexpr int64_t bins = 1024 * 64 * 100;
    for (const auto& [length, expected] : std::vector<std::pair<int64_t, uint64_t>>{
             {1023 * 64, TPL_SCH_ID_GM_ATOMIC}, {1024 * 64, TPL_SCH_ID_INT32_FAST + TPL_SCH_ID_GM_ATOMIC}}) {
        auto para = MakePara(&ci, {length}, ge::DT_INT32, {1}, ge::DT_INT32, {bins}, ge::DT_INT32, bins);
        uint64_t key = 0;
        ASSERT_TRUE(RunTiling(para, key));
        EXPECT_EQ(key, GET_TPL_TILING_KEY(expected)) << "length " << length;
    }
}

TEST_F(HistogramV2SimtTilingTest, tiling_int64_fast_ub_full)
{
    auto ci = MakeCompileInfo();
    auto para = MakePara(&ci, {1024 * 64}, ge::DT_INT64, {1}, ge::DT_INT64, {100}, ge::DT_INT32, 100);
    uint64_t key = 0;
    ASSERT_TRUE(RunTiling(para, key));
    EXPECT_EQ(key, GET_TPL_TILING_KEY(TPL_SCH_ID_INT32_FAST + TPL_SCH_ID_UB_FULL));
}

TEST_F(HistogramV2SimtTilingTest, tiling_int_large_bins_mode_selection)
{
    auto ci = MakeCompileInfo();
    for (ge::DataType dtype : {ge::DT_INT32, ge::DT_INT64}) {
        auto windowPara = MakePara(&ci, {8192 * 64}, dtype, {1}, dtype, {262144}, ge::DT_INT32, 262144);
        uint64_t windowKey = 0;
        ASSERT_TRUE(RunTiling(windowPara, windowKey));
        EXPECT_EQ(windowKey, GET_TPL_TILING_KEY(TPL_SCH_ID_INT32_FAST + TPL_SCH_ID_UB_WINDOW));

        auto gmPara = MakePara(&ci, {1024 * 64}, dtype, {1}, dtype, {1048576}, ge::DT_INT32, 1048576);
        uint64_t gmKey = 0;
        ASSERT_TRUE(RunTiling(gmPara, gmKey));
        EXPECT_EQ(gmKey, GET_TPL_TILING_KEY(TPL_SCH_ID_INT32_FAST + TPL_SCH_ID_GM_ATOMIC));
    }
    auto otherPara = MakePara(&ci, {1024 * 64}, ge::DT_INT16, {1}, ge::DT_INT16, {1048576}, ge::DT_INT32, 1048576);
    uint64_t otherKey = 0;
    ASSERT_TRUE(RunTiling(otherPara, otherKey));
    EXPECT_EQ(otherKey, GET_TPL_TILING_KEY(TPL_SCH_ID_GM_ATOMIC));
}

} // namespace
