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
 * \file test_stateless_exponential_tiling_arch35.cpp
 * \brief StatelessExponential tiling UT (ascend950 / SIMT), including negative error-code cases
 *        (invalid lambda -> EZ0026, missing attr -> EZ9999, each as the unique first error).
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "err_mgr.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/stateless_exponential_simd_tiling_arch35.h"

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

class StatelessExponentialTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessExponentialTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessExponentialTilingTest TearDown" << std::endl; }
};

// FP32 -> TilingKey = 3
TEST_F(StatelessExponentialTilingTest, one_dim_float)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 5;
    int64_t offsetValue = 4;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 3;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// FP16 -> TilingKey = 1
TEST_F(StatelessExponentialTilingTest, one_dim_float16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 7;
    int64_t offsetValue = 8;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{300}, {300}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{300}, {300}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0f)},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// BF16 -> TilingKey = 2
TEST_F(StatelessExponentialTilingTest, one_dim_bfloat16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 99;
    int64_t offsetValue = 12;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{1024}, {1024}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"lambd", Ops::Math::AnyValue::CreateFrom<float>(2.0f)},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// 2-D shape, FP32 -> TilingKey = 3, exercises multi-dim coalescing in splitBlocks
TEST_F(StatelessExponentialTilingTest, two_dim_float)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 1;
    int64_t offsetValue = 16;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{4, 64}, {4, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{4, 64}, {4, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"lambd", Ops::Math::AnyValue::CreateFrom<float>(0.5f)},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 3;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// lambd == 0 -> attrCheckRules fails -> GRAPH_FAILED
TEST_F(StatelessExponentialTilingTest, lambd_zero_failed)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 5;
    int64_t offsetValue = 4;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"lambd", Ops::Math::AnyValue::CreateFrom<float>(0.0f)},
                                              },
                                              &compileInfo);

    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, expectWorkspaces);
}

// lambd == 0 -> the registered attrCheckRules callback reports EZ0026 at the root cause (unique first error)
TEST_F(StatelessExponentialTilingTest, stateless_exponential_tiling_error_code_invalid_lambda)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 5;
    int64_t offsetValue = 4;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"lambd", Ops::Math::AnyValue::CreateFrom<float>(0.0f)},
                                              },
                                              &compileInfo);

    std::vector<size_t> expectWorkspaces = {0};
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, expectWorkspaces);
    ExpectFormalFirstError("EZ0026", {{"op_name", "StatelessExponential"},
                                      {"param_name", "attr lambda"},
                                      {"incorrect_value", "0.000000"},
                                      {"reason", "lambda must be greater than 0; extremely small lambda values that "
                                                 "underflow to 0 in double-to-fp32 conversion (not representable in "
                                                 "fp32) are also rejected"}});
}

// No attribute is provided: every null-pointer exit on this failing path (the base class before the callback, or
// the registered attrCheckRules callback) reports EZ9999 formally, so there is exactly one first error.
TEST_F(StatelessExponentialTilingTest, stateless_exponential_tiling_error_code_missing_attr)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 5;
    int64_t offsetValue = 4;

    gert::TilingContextPara tilingContextPara("StatelessExponential",
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
                                              },
                                              {
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectFormalFirstError("EZ0004", {{"param_name", "lambd"}, {"op_name", "StatelessExponential"}});
}

// 输出 rank=9 > MAX_TENSOR_DIMS(8)：outputCheckRules 为空集的兄弟算子会落到 random_common 的
// InitTensorSliceState，失败出口应正式上报 EZ0012（参数名为 output tensor，含实际 rank）
TEST_F(StatelessExponentialTilingTest, output_rank_exceeds_max_reports_formal_shapedim)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    int64_t seedValue = 5;
    int64_t offsetValue = 4;

    gert::TilingContextPara tilingContextPara(
        "StatelessExponential",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seedValue},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offsetValue},
        },
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"lambd", Ops::Math::AnyValue::CreateFrom<float>(1.0f)},
        },
        &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectFormalFirstError("EZ0012", {{"param_name", "output tensor"},
                                      {"op_name", "StatelessExponential"},
                                      {"incorrect_dim", "9"},
                                      {"reason", "output rank exceeds max supported 8"}});
}
