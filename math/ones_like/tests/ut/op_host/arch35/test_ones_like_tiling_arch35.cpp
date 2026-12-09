/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../../../op_host/arch35/ones_like_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class OnesLikeTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "OnesLikeTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "OnesLikeTilingTest TearDown" << std::endl; }
};

TEST_F(OnesLikeTilingTest, test_tiling_fp32_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 7;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_fp16_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 3;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_bf16_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 5;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_int8_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 11;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_uint8_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 15;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_uint16_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_UINT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_UINT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 19;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_int32_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(OnesLikeTilingTest, test_tiling_int64_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 17;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

static constexpr uint64_t ONES_LIKE_UT_EMPTY_TILING_KEY = 514;

static optiling::ElewiseCompileInfo g_onesLikeCompileInfo = {64, 262144};

static gert::TilingContextPara MakeOnesLikeTilingPara(const gert::StorageShape& shape)
{
    return gert::TilingContextPara("OnesLike",
                                   {
                                       {shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                   },
                                   {
                                       {shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                   },
                                   &g_onesLikeCompileInfo);
}

TEST_F(OnesLikeTilingTest, test_tiling_empty_1d)
{
    gert::StorageShape shape = {{0}, {0}};
    ExecuteTestCase(MakeOnesLikeTilingPara(shape), ge::GRAPH_SUCCESS, ONES_LIKE_UT_EMPTY_TILING_KEY,
                    std::vector<size_t>{});
}

TEST_F(OnesLikeTilingTest, test_tiling_empty_block_dim)
{
    gert::StorageShape shape = {{0, 128}, {0, 128}};
    TilingInfo info;
    EXPECT_TRUE(ExecuteTiling(MakeOnesLikeTilingPara(shape), info));
    EXPECT_EQ(info.tilingKey, static_cast<int64_t>(ONES_LIKE_UT_EMPTY_TILING_KEY));
    EXPECT_EQ(info.blockNum, 1U);
    EXPECT_TRUE(info.workspaceSizes.empty());
}

TEST_F(OnesLikeTilingTest, test_tiling_forged_empty_output_success)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{0, 3}, {0, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, ONES_LIKE_UT_EMPTY_TILING_KEY, std::vector<size_t>{});
}

TEST_F(OnesLikeTilingTest, test_tiling_empty_insufficient_tiling_data_failed)
{
    gert::StorageShape shape = {{0}, {0}};
    gert::TilingContextPara tilingContextPara("OnesLike",
                                              {
                                                  {shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &g_onesLikeCompileInfo, 64, 262144, 0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
