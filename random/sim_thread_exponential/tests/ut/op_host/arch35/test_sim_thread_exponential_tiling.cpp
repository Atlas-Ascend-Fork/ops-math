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
 * \file test_sim_thread_exponential_tiling.cpp
 * \brief
 */

#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include <vector>
#include <map>
#include "err_mgr.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/sim_thread_exponential_tiling_arch35.h"

namespace {
// random_common 主流程外层聚合日志均为 OP_LOGE_WITHOUT_REPORT（仅 PLOG），负向路径只应有 1 条根因层首错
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

// expectTilingData 为 RandomUnifiedSimtTilingDataStruct 按 int64 逐词内存序列化（共 348 词）：
// [0..9] 公共头部，[10] splitBlockCount，[11..335] splitBlocks[64]，
// [336] probDims(int32+padding) [337..344] probSizes[8] [345..352] probStrides[8]（仅 stateless_bernoulli
// 填充，本算子全 0）
#define PROB_ADDR_TAIL "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "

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
    string expectTilingData = "64 300000 5 4 0 0 1065353216 0 0 0 1 300000 0 624 159744 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 " PROB_ADDR_TAIL;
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
    string expectTilingData = "64 300000 5 4 0 0 1065353216 0 0 0 1 300000 0 624 159744 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 " PROB_ADDR_TAIL;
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
    string expectTilingData = "64 300000 5 4 0 0 1065353216 0 0 0 1 300000 0 624 159744 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
                              "0 0 0 0 0 0 0 0 0 0 0 " PROB_ADDR_TAIL;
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

// 不提供任何属性：基类 attrs 为空、getOutputSize 的 countAttr 为空、attrCheckRules 的 lambd 为空三条路径
// 均以 OP_CHECK_NULL_WITH_CONTEXT / OP_LOGE 正式上报 EZ9999（属性按索引访问，faker 按添加顺序分配索引，
// 故不能通过跳过中间属性单独构造），首错唯一
TEST_F(SimThreadExponentialTiling, sim_thread_exponential_tiling_error_code_missing_attr)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara("SimThreadExponential",
                                              {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {}, &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectFormalFirstError("EZ9999", {});
}

// 输出 rank=9 > MAX_TENSOR_DIMS(8)：CheckTensor 的 dimNumSet 应正式上报 EZ0012，而不是静默进入越界路径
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
                                      {"reason", "dim num not in allowed set [0, 1, 2, 3, 4, 5, 6, 7, 8]"}});
}
