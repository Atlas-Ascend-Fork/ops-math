/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_sim_thread_exponential_tiling.cpp
 * \brief
 */

#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include "err_mgr.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/sim_thread_exponential_simd_tiling_arch35.h"

// expectTilingData 为 SimThreadExponentialSimdTilingData 按 int64 逐词内存序列化（共 15 词）：
// [0] usedCoreNum [1] outputSize [2] totalThreads [3] vec [4] randNum [5] coreAlignSize
// [6] totalRows [7] perCoreRows [8] ubFactorRows [9] perCoreElements [10] ubFactorElements
// [11] splitBlockCount（块表不下发，kernel 按 count 重算）
// [12] seed [13] offset [14] lambd（float 位模式占低 32 位）
// totalThreads 与 SIMT/golden 流公式一致：grid = min(624, ceil(numel/256))，TT = grid*256
namespace {
// 外层聚合日志均为 OP_LOGE_WITHOUT_REPORT（仅 PLOG），负向路径只应有 1 条根因层首错
void ExpectFormalFirstError(const char* code, const std::map<std::string, std::string>& expectArgs)
{
    auto reports = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    ASSERT_NE(reports[0].error_id.get(), nullptr);
    EXPECT_STREQ(reports[0].error_id.get(), code);
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < reports[0].args_key.size(); ++i) {
        args.emplace(reports[0].args_key[i].get(), reports[0].args_value[i].get());
    }
    EXPECT_EQ(args, expectArgs);
}

void ClearErrorManagerQueue()
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
}
} // namespace

class SimThreadExponentialTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SimThreadExponentialTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SimThreadExponentialTiling TearDown" << std::endl; }
};

TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_fp32)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "SimThreadExponential", {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("count", Ops::Math::AnyValue::CreateFrom<int64_t>(300000)),
         gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0)),
         gert::TilingContextPara::OpAttr("seed", Ops::Math::AnyValue::CreateFrom<int64_t>(5)),
         gert::TilingContextPara::OpAttr("offset", Ops::Math::AnyValue::CreateFrom<int64_t>(4))},
        &compileInfo);

    uint64_t expectTilingKey = 3;
    // numel=300000: TT=159744, totalCols=2, totalRows=159744, perCoreRows=2496, ubFactorRows=2720(fp32)
    string expectTilingData = "64 300000 159744 1 4 32 159744 2496 5440 0 0 0 5 4 1065353216 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_fp16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "SimThreadExponential", {{{{300000}, {300000}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("count", Ops::Math::AnyValue::CreateFrom<int64_t>(300000)),
         gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0)),
         gert::TilingContextPara::OpAttr("seed", Ops::Math::AnyValue::CreateFrom<int64_t>(5)),
         gert::TilingContextPara::OpAttr("offset", Ops::Math::AnyValue::CreateFrom<int64_t>(4))},
        &compileInfo);

    uint64_t expectTilingKey = 1;
    // dtype 无关调度同 fp32；ubFactorRows=4096（输出 2 字节/元素）
    string expectTilingData = "64 300000 159744 1 4 32 159744 2496 8192 0 0 0 5 4 1065353216 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_bf16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "SimThreadExponential", {{{{300000}, {300000}}, ge::DT_BF16, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_BF16, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("count", Ops::Math::AnyValue::CreateFrom<int64_t>(300000)),
         gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0)),
         gert::TilingContextPara::OpAttr("seed", Ops::Math::AnyValue::CreateFrom<int64_t>(5)),
         gert::TilingContextPara::OpAttr("offset", Ops::Math::AnyValue::CreateFrom<int64_t>(4))},
        &compileInfo);

    uint64_t expectTilingKey = 2;
    string expectTilingData = "64 300000 159744 1 4 32 159744 2496 8192 0 0 0 5 4 1065353216 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// offset 取 INT64_MAX 向下对齐到 4 的倍数的合法上界，tiling 累加 counterOffset 不得触发有符号溢出 abort
TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_offset_near_int64_max)
{
    constexpr int64_t totalCoreNum = 64;
    constexpr int64_t ubSize = 131072;
    constexpr int64_t offsetAlignment = 4;
    constexpr int64_t maxAlignedOffset = (std::numeric_limits<int64_t>::max() / offsetAlignment) * offsetAlignment;
    constexpr int64_t testElementCount = 4;
    constexpr int64_t testSeed = 5;
    constexpr float testLambda = 1.0f;
    constexpr uint64_t tilingKeyFp32 = 3;

    optiling::RandomOperatorCompileInfo compileInfo = {totalCoreNum, ubSize};
    gert::TilingContextPara tilingContextPara(
        "SimThreadExponential", {{{{testElementCount}, {testElementCount}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{testElementCount}, {testElementCount}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("count", Ops::Math::AnyValue::CreateFrom<int64_t>(testElementCount)),
         gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(testLambda)),
         gert::TilingContextPara::OpAttr("seed", Ops::Math::AnyValue::CreateFrom<int64_t>(testSeed)),
         gert::TilingContextPara::OpAttr("offset", Ops::Math::AnyValue::CreateFrom<int64_t>(maxAlignedOffset))},
        &compileInfo);

    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, tilingKeyFp32, expectWorkspaces);
}

// 多 split block 时 offset 接近 INT64_MAX 会超出累加上界，应返回 EZ0026 而非截断回绕下发 kernel
TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_offset_overflow_split_blocks)
{
    constexpr int64_t totalCoreNum = 64;
    constexpr int64_t ubSize = 131072;
    constexpr int64_t offsetAlignment = 4;
    constexpr int64_t maxAlignedOffset = (std::numeric_limits<int64_t>::max() / offsetAlignment) * offsetAlignment;
    constexpr int64_t largeElementCount = static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
    constexpr int64_t testSeed = 5;
    constexpr float testLambda = 1.0f;

    optiling::RandomOperatorCompileInfo compileInfo = {totalCoreNum, ubSize};
    gert::TilingContextPara tilingContextPara(
        "SimThreadExponential", {{{{largeElementCount}, {largeElementCount}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{largeElementCount}, {largeElementCount}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("count", Ops::Math::AnyValue::CreateFrom<int64_t>(largeElementCount)),
         gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(testLambda)),
         gert::TilingContextPara::OpAttr("seed", Ops::Math::AnyValue::CreateFrom<int64_t>(testSeed)),
         gert::TilingContextPara::OpAttr("offset", Ops::Math::AnyValue::CreateFrom<int64_t>(maxAlignedOffset))},
        &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    auto reports = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    ASSERT_NE(reports[0].error_id.get(), nullptr);
    EXPECT_STREQ(reports[0].error_id.get(), "EZ0026");
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < reports[0].args_key.size(); ++i) {
        args.emplace(reports[0].args_key[i].get(), reports[0].args_value[i].get());
    }
    EXPECT_EQ(args["param_name"], "offset");
    EXPECT_EQ(args["op_name"], "SimThreadExponential");
    EXPECT_NE(args["reason"].find("INT64_MAX"), std::string::npos);
}

TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_error_code_missing_attr)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara("SimThreadExponential",
                                              {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {}, &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectFormalFirstError("EZ0004", {{"param_name", "count"}, {"op_name", "SimThreadExponential"}});
}

TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_output_rank_exceeds_max)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "SimThreadExponential",
        {{{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("count", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::TilingContextPara::OpAttr("lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0)),
         gert::TilingContextPara::OpAttr("seed", Ops::Math::AnyValue::CreateFrom<int64_t>(5)),
         gert::TilingContextPara::OpAttr("offset", Ops::Math::AnyValue::CreateFrom<int64_t>(4))},
        &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectFormalFirstError("EZ0012", {{"param_name", "output_0"},
                                      {"op_name", "SimThreadExponential"},
                                      {"incorrect_dim", "9"},
                                      {"reason", "dim num not in allowed set"}});
}
