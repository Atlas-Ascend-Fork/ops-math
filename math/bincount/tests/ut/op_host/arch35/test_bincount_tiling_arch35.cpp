/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "math/bincount/op_host/arch35/bincount_tiling.h"
#include "base/err_msg.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

// 安装包 error_code.json 未登记 EZ1008，Math Host UT 入口亦未加载注册配置。
// 参照 reciprocal_grad / adjacent_difference 夹具做法，仅在本用例内注册同一 ErrMessage/Arglist，
// 使断言读取 ErrorManager 的正式记录，而不是只凭返回码证明调用。
constexpr const char kEz1008ErrorMessage[] = R"json({"error_info_list":[
    {"errClass":"Nnopbase Errors","errTitle":"Execution_Error",
     "ErrCode":"EZ1008",
     "ErrMessage":"Failed to execute operator %s. Reason: %s.",
     "Arglist":"opName, reason",
     "suggestion":{"Possible Cause":"N/A","Solution":"1.If the tiling function does not exist, check whether the tiling function is registered successfully. 2.If the tiling function fails to be executed, check the implementation logic of the tiling function."}}
]})json";

class BincountTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BincountTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BincountTilingTest TearDown" << std::endl; }
};

TEST_F(BincountTilingTest, bincount_tiling_test_case1)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65792;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case2)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{10}, {10}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65536;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case3)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{10}, {10}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT64, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 66050;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case4)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case5)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{60000}, {60000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{60000}, {60000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65536;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case6)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{60000}, {60000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{60000}, {60000}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65792;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test: size not resolvable as a compile-time constant reports a single EZ0037 with the parameter name
TEST_F(BincountTilingTest, bincount_tiling_size_not_const_reports_ez0037)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Bincount",
                                              {
                                                  {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {
                                                      {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    // 本层对根因（size 编译期不可解析为常量）正式上报恰好一条 EZ0037；
    // 框架 GetConstInt/GetValueToInteger 内部可能附带 EZ9999 内部记录，不计入断言。
    const auto reports = errors.GetRawErrorMessages();
    size_t ez0037Count = 0;
    for (const auto& report : reports) {
        if (report.error_id == "EZ0037") {
            ++ez0037Count;
            EXPECT_EQ(report.args_map.at("param_name"), "size");
        }
    }
    EXPECT_EQ(ez0037Count, 1U);
}

// Test: empty array input reports a single EZ1008 with opName and the user-actionable reason
TEST_F(BincountTilingTest, bincount_tiling_empty_array_reports_ez1008)
{
    ASSERT_EQ(error_message::RegisterFormatErrorMessage(kEz1008ErrorMessage, sizeof(kEz1008ErrorMessage) - 1), 0);
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, "EZ1008");
    EXPECT_EQ(reports[0].args_map.at("opName"), "Bincount");
    EXPECT_EQ(reports[0].args_map.at("reason"),
              "The array shape size is 0, must be greater than 0 to split the input across 64 cores");
}
