/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_drop_out_v3_tiling.cpp
 * \brief DropOutV3 SIMD tiling UT（arch35，基于 ExecuteTiling 按字段解码校验）
 *
 * DropOutV3SimdTilingData 字段（RandomSimdTilingDataBase + prob）：
 *   公共：usedCoreNum / outputSize / totalThreads / vec / randNum
 *   vec 非连续（vec==1）：totalRows / perCoreRows / ubFactorRows
 *   vec 连续（vec>1）：perCoreElements / ubFactorElements
 *   算子语义：prob（= 1 - p）
 *
 * 平台参数（faker）：coreNum = 64，ubSize = 262144（dcacheSize = 0，全量可用）
 * totalThreads = 78 × 2048 = 159744
 *
 * UB buffer 表（BuildOpConfig 追加 input/mask，基类追加 output/rand）：
 *   input {mul=sizeof(x), 1, 2}、mask {1, 8, 2}、output {mul=sizeof(y), 1, 2}、rand {4, 1, 1}
 *
 * 期望值推导（与 tiling 代码公式一致）：
 *   vec：偶数 size → 16/sizeofT 起步整除收敛；奇数 size → 1
 *   randNum：vec==2 或（vec==1 且 8 字节输出）→ 2，否则 4
 *   分核：perCore = CeilAlign(CeilDiv(total, 64), 32)，usedCoreNum = min(64, CeilDiv(total, perCore))
 *   分 UB：单粒度块字节 = Σ bufNum × colNum × Align32(CeilDiv(32×mul, div))
 *         ubFactor = FloorDiv(ubSize, 单块字节) × 32
 *   vec 非连续 totalRows：totalCols = CeilDiv(n, T)，totalRounds = CeilDiv(totalCols, randNum)，
 *         tailRoundRows = (totalRounds 尾差 1) ? n%T : T，totalRows = (totalRounds-1)×T + tailRoundRows
 */

#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <vector>
#include "../../../../op_host/arch35/drop_out_v3_tiling_arch35.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {
optiling::RandomOperatorCompileInfo g_compileInfo = {64, 262144};
constexpr int64_t TOTAL_THREADS = 78LL * 2048LL; // 159744
} // namespace

class DropOutV3TilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DropOutV3TilingTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "DropOutV3TilingTest TearDown" << std::endl; }

    static void CheckCommon(const TilingInfo& info, int64_t expectUsedCoreNum, float expectProb)
    {
        EXPECT_EQ(info.tilingKey, 100);
        ASSERT_EQ(info.workspaceSizes.size(), 1);
        EXPECT_EQ(info.workspaceSizes[0], 0);
        EXPECT_EQ(info.blockNum, expectUsedCoreNum);
        ASSERT_GE(info.tilingDataSize, sizeof(DropOutV3SimdTilingData));
        const auto* td = reinterpret_cast<const DropOutV3SimdTilingData*>(info.tilingData.get());
        EXPECT_EQ(td->usedCoreNum, expectUsedCoreNum);
        EXPECT_EQ(td->totalThreads, TOTAL_THREADS);
        EXPECT_FLOAT_EQ(td->prob, expectProb);
    }
};

// 用例 1：fp32 vec 连续，x = {10,13,22,43} = 122980，p = 0.5 → prob = 0.5
// vec = 16/4 = 4（122980 % 4 == 0），randNum = 4
// perCoreElements = CeilAlign(CeilDiv(122980, 64), 32) = 1952，usedCoreNum = CeilDiv(122980, 1952) = 64
// （63 × 1952 = 122976 < 122980，第 64 核处理尾差 4 个元素）
// ubFactorElements = FloorDiv(262144, 704) × 32 = 372 × 32 = 11904
TEST_F(DropOutV3TilingTest, drop_out_v3_tiling_float_cont_vec4)
{
    int64_t noiseValue = 10;
    float pValue = 0.5f;
    int64_t seedValue = 8;
    int64_t offsetValue[2] = {0, 4};
    gert::TilingContextPara::TensorDescription noise({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &noiseValue);
    gert::TilingContextPara::TensorDescription p({{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, true, &pValue);
    gert::TilingContextPara::TensorDescription seed({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue);
    gert::TilingContextPara::TensorDescription offset({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue);
    gert::TilingContextPara tilingContextPara(
        "DropOutV3", {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND}, noise, p, seed, offset},
        {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{15376}, {15376}}, ge::DT_UINT8, ge::FORMAT_ND}},
        &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 64, 0.5f);

    const auto* td = reinterpret_cast<const DropOutV3SimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->outputSize, 122980);
    EXPECT_EQ(td->vec, 4);
    EXPECT_EQ(td->randNum, 4);
    EXPECT_EQ(td->totalRows, 0);
    EXPECT_EQ(td->perCoreRows, 0);
    EXPECT_EQ(td->ubFactorRows, 0);
    EXPECT_EQ(td->perCoreElements, 1952);
    EXPECT_EQ(td->ubFactorElements, 11904);
}

// 用例 2：fp32 vec 非连续（奇数 size 122981），p = 0.25 → prob = 0.75
// vec = 1，randNum = 4；totalCols = 1，totalRounds = 1，尾轮差 1 → totalRows = 122981
// perCoreRows = 1952，usedCoreNum = CeilDiv(122981, 1952) = 64（63 × 1952 = 122976 < 122981）
// ubFactorRows = FloorDiv(262144, 2816) × 32 = 93 × 32 = 2976
TEST_F(DropOutV3TilingTest, drop_out_v3_tiling_float_discont_odd)
{
    int64_t noiseValue = 10;
    float pValue = 0.25f;
    int64_t seedValue = 8;
    int64_t offsetValue[2] = {0, 4};
    gert::TilingContextPara::TensorDescription noise({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &noiseValue);
    gert::TilingContextPara::TensorDescription p({{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, true, &pValue);
    gert::TilingContextPara::TensorDescription seed({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue);
    gert::TilingContextPara::TensorDescription offset({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue);
    gert::TilingContextPara tilingContextPara(
        "DropOutV3", {{{{122981}, {122981}}, ge::DT_FLOAT, ge::FORMAT_ND}, noise, p, seed, offset},
        {{{{122981}, {122981}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{15376}, {15376}}, ge::DT_UINT8, ge::FORMAT_ND}},
        &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 64, 0.75f);

    const auto* td = reinterpret_cast<const DropOutV3SimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->outputSize, 122981);
    EXPECT_EQ(td->vec, 1);
    EXPECT_EQ(td->randNum, 4);
    EXPECT_EQ(td->totalRows, 122981);
    EXPECT_EQ(td->perCoreRows, 1952);
    EXPECT_EQ(td->ubFactorRows, 2976);
    EXPECT_EQ(td->perCoreElements, 0);
    EXPECT_EQ(td->ubFactorElements, 0);
}

// 用例 3：fp16 vec 连续（8 整除），x = {2,8,1024} = 16384，p = 0.5 → prob = 0.5
// vec = 16/2 = 8，randNum = 4
// perCoreElements = CeilAlign(CeilDiv(16384, 64), 32) = 256，usedCoreNum = 64
// ubFactorElements = FloorDiv(262144, 448) × 32 = 585 × 32 = 18720
TEST_F(DropOutV3TilingTest, drop_out_v3_tiling_fp16_cont_vec8)
{
    int64_t noiseValue = 10;
    float pValue = 0.5f;
    int64_t seedValue = 8;
    int64_t offsetValue[2] = {0, 4};
    gert::TilingContextPara::TensorDescription noise({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &noiseValue);
    gert::TilingContextPara::TensorDescription p({{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, true, &pValue);
    gert::TilingContextPara::TensorDescription seed({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue);
    gert::TilingContextPara::TensorDescription offset({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue);
    gert::TilingContextPara tilingContextPara(
        "DropOutV3", {{{{2, 8, 1024}, {2, 8, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND}, noise, p, seed, offset},
        {{{{2, 8, 1024}, {2, 8, 1024}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{2048}, {2048}}, ge::DT_UINT8, ge::FORMAT_ND}},
        &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 64, 0.5f);

    const auto* td = reinterpret_cast<const DropOutV3SimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->outputSize, 16384);
    EXPECT_EQ(td->vec, 8);
    EXPECT_EQ(td->randNum, 4);
    EXPECT_EQ(td->totalRows, 0);
    EXPECT_EQ(td->perCoreRows, 0);
    EXPECT_EQ(td->ubFactorRows, 0);
    EXPECT_EQ(td->perCoreElements, 256);
    EXPECT_EQ(td->ubFactorElements, 18720);
}

// 用例 4：空 x（xSize=0）→ tiling 成功、kernel 顺流空转（无任何 GM 写出）。
// 分片字段按顺流公式落值：perCoreElements=32（分核 max 保底 1 核），
// ubFactorElements = FloorDiv(262144, 704)×32 = 372×32 = 11904
// （x 双 buffer 256 + mask 位图双 buffer 64 + output 双 buffer 256 + rand 128）
TEST_F(DropOutV3TilingTest, drop_out_v3_tiling_empty_x_flow_through)
{
    int64_t noiseValue = 10;
    float pValue = 0.5f;
    int64_t seedValue = 8;
    int64_t offsetValue[2] = {0, 4};
    gert::TilingContextPara::TensorDescription noise({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &noiseValue);
    gert::TilingContextPara::TensorDescription p({{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, true, &pValue);
    gert::TilingContextPara::TensorDescription seed({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue);
    gert::TilingContextPara::TensorDescription offset({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue);
    gert::TilingContextPara tilingContextPara(
        "DropOutV3", {{{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND}, noise, p, seed, offset},
        {{{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{0}, {0}}, ge::DT_UINT8, ge::FORMAT_ND}}, &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 1, 0.5f);

    const auto* td = reinterpret_cast<const DropOutV3SimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(td->outputSize, 0);
    EXPECT_EQ(td->vec, 4);
    EXPECT_EQ(td->randNum, 4);
    EXPECT_EQ(td->perCoreElements, 32);
    EXPECT_EQ(td->ubFactorElements, 11904);
    EXPECT_EQ(td->totalRows, 0);
    EXPECT_EQ(td->perCoreRows, 0);
    EXPECT_EQ(td->ubFactorRows, 0);
}

// p 为 NaN (DT_FLOAT) → prob = 1 - NaN = NaN 绕过范围比较, 需 isfinite 拦截 → GRAPH_FAILED
TEST_F(DropOutV3TilingTest, drop_out_v3_tiling_ascendc_float_p_nan)
{
    int64_t noise_value = 10;
    float p_value = std::numeric_limits<float>::quiet_NaN();
    int64_t seed_value = 8;
    int64_t offset_value[2] = {0, 4};
    gert::TilingContextPara::TensorDescription noise({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &noise_value);
    gert::TilingContextPara::TensorDescription p({{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, true, &p_value);
    gert::TilingContextPara::TensorDescription seed({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed_value);
    gert::TilingContextPara::TensorDescription offset({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset_value);
    gert::TilingContextPara tilingContextPara(
        "DropOutV3", {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND}, noise, p, seed, offset},
        {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{15376}, {15376}}, ge::DT_UINT8, ge::FORMAT_ND}},
        &g_compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// p 为 NaN (DT_DOUBLE, op_api 标量入口实际下发的 dtype) → GRAPH_FAILED
TEST_F(DropOutV3TilingTest, drop_out_v3_tiling_ascendc_double_p_nan)
{
    int64_t noise_value = 10;
    double p_value = std::numeric_limits<double>::quiet_NaN();
    int64_t seed_value = 8;
    int64_t offset_value[2] = {0, 4};
    gert::TilingContextPara::TensorDescription noise({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &noise_value);
    gert::TilingContextPara::TensorDescription p({{1}, {1}}, ge::DT_DOUBLE, ge::FORMAT_ND, true, &p_value);
    gert::TilingContextPara::TensorDescription seed({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed_value);
    gert::TilingContextPara::TensorDescription offset({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset_value);
    gert::TilingContextPara tilingContextPara(
        "DropOutV3", {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND}, noise, p, seed, offset},
        {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{15376}, {15376}}, ge::DT_UINT8, ge::FORMAT_ND}},
        &g_compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
