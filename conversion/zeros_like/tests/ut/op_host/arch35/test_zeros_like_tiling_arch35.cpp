/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../../../math/zero_op/op_host/arch35/zeros_like_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class ZerosLikeConversionTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ZerosLikeConversionTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ZerosLikeConversionTilingTest TearDown" << std::endl; }
};

TEST_F(ZerosLikeConversionTilingTest, test_tiling_fp32_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_fp16_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_bf16_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_int8_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_uint8_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_int32_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_bool_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_int64_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_float8_e5m2_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_float8_e4m3fn_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "ZerosLike",
        {
            {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
        },
        {
            {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_hifloat8_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_HIFLOAT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_float4_e1m2_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT4_E1M2, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT4_E1M2, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_float4_e2m1_001)
{
    optiling::ElewiseCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 32}, {1, 64, 2, 32}}, ge::DT_FLOAT4_E2M1, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 1;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

static constexpr uint64_t ZEROS_LIKE_CONV_UT_EMPTY_TILING_KEY = 2;

static optiling::ElewiseCompileInfo g_zerosLikeConvCompileInfo = {64, 262144};

TEST_F(ZerosLikeConversionTilingTest, test_tiling_empty_1d)
{
    gert::StorageShape shape = {{0}, {0}};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &g_zerosLikeConvCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, ZEROS_LIKE_CONV_UT_EMPTY_TILING_KEY, std::vector<size_t>{});
}

TEST_F(ZerosLikeConversionTilingTest, test_tiling_empty_middle_axis)
{
    gert::StorageShape shape = {{2, 0, 3}, {2, 0, 3}};
    gert::TilingContextPara tilingContextPara("ZerosLike",
                                              {
                                                  {shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {shape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &g_zerosLikeConvCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, ZEROS_LIKE_CONV_UT_EMPTY_TILING_KEY, std::vector<size_t>{});
}
