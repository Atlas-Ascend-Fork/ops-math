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
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../../../op_host/arch35/greater_tiling_arch35.h"

using namespace std;
using namespace ge;

class GreaterTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "GreaterTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "GreaterTilingTest TearDown" << std::endl; }
};

TEST_F(GreaterTilingTest, greater_test_tiling_float)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_float16)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_int64)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_int32)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_int8)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_uint8)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_uint64)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_UINT64, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_UINT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;

    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(GreaterTilingTest, greater_test_tiling_valid_dtype)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;

    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 8;
    string expectTilingData = "8 4294967808 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

// FP8 走视图 DAG + 框架 tiling：userDef=1，schMode 由 BroadcastBaseTiling 决定
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_e4m3fn)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    auto bundle = BuildTilingContext(tilingContextPara);
    EXPECT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_SUCCESS);
    EXPECT_NE(bundle.context->GetTilingKey(), 0U);
    EXPECT_GT(bundle.context->GetBlockDim(), 0U);
}

// FP8 e5m2 与 e4m3fn 走同一路径
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_e5m2)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    auto bundle = BuildTilingContext(tilingContextPara);
    EXPECT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_SUCCESS);
    EXPECT_NE(bundle.context->GetTilingKey(), 0U);
    EXPECT_GT(bundle.context->GetBlockDim(), 0U);
}

// FP8 x2 为张量时合法：视图 DAG 经 CopyInBrc 广播 + Compare 按元素比较
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_x2_tensor)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    auto bundle = BuildTilingContext(tilingContextPara);
    EXPECT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_SUCCESS);
    EXPECT_NE(bundle.context->GetTilingKey(), 0U);
}

// FP8 输出元素个数与 x1 不一致时拒绝
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_output_size_mismatch)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// FP8 核数为 0 时拒绝，避免主机侧除零
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_core_num_zero)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo, 0, 262144);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// FP8 UB 大小为 0 时拒绝，避免设备侧除零
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_ub_size_zero)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo, 64, 0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// FP8 UB 大小不足一次迭代时拒绝
TEST_F(GreaterTilingTest, greater_test_tiling_fp8_ub_size_too_small)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("Greater",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo, 64, 1024);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
