/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../op_host/arch35/masked_fill_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

class MaskedFillTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

TEST_F(MaskedFillTiling, masked_fill_test_0)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16}, {16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16}, {16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "16 1125904201810432 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MaskedFillTiling, masked_fill_test_1)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "2048 1125908496777728 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MaskedFillTiling, masked_fill_test_2)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 1, 1, 1, 1}, {16, 1, 1, 1, 1}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(MaskedFillTiling, masked_fill_test_3)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "MaskedFill",
        {
            {{{16, 1, 1, 1, 1, 1, 1, 1}, {16, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{16, 1, 1, 1, 1, 1, 1, 1}, {16, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{16, 1, 1, 1, 1, 1, 1, 1}, {16, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "16 1125904201810432 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MaskedFillTiling, masked_fill_test_4)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16}, {16}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16}, {16}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "16 1125904201810432 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MaskedFillTiling, masked_fill_test_5)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16}, {16}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16}, {16}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "16 1125904201810432 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(MaskedFillTiling, masked_fill_test_6)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16}, {16}}, ge::DT_INT16, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16}, {16}}, ge::DT_INT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "16 1125904201810432 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// FP8(E4M3FN)与INT8共用1字节模板分支，同shape、尾轴32B对齐
TEST_F(MaskedFillTiling, masked_fill_test_7_fp8_e4m3fn)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{16}, {16}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{16}, {16}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16}, {16}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "16 1125904201810432 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// FP8(E5M2) mask广播
TEST_F(MaskedFillTiling, masked_fill_test_8_fp8_e5m2_broadcast)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "MaskedFill",
        {
            {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
            {{{16, 1, 1, 1, 1}, {16, 1, 1, 1, 1}}, ge::DT_BOOL, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
        },
        {
            {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// FP8(E4M3FN) 尾轴13不对齐，mask沿尾轴广播
TEST_F(MaskedFillTiling, masked_fill_test_9_fp8_e4m3fn_tail_unaligned_broadcast)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{3, 5, 13}, {3, 5, 13}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                                  {{{13}, {13}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{3, 5, 13}, {3, 5, 13}}, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// FP8(E5M2) 尾轴1001不对齐，同shape
TEST_F(MaskedFillTiling, masked_fill_test_10_fp8_e5m2_tail_unaligned)
{
    optiling::MaskedFillCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("MaskedFill",
                                              {
                                                  {{{7, 1001}, {7, 1001}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                                  {{{7, 1001}, {7, 1001}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{7, 1001}, {7, 1001}}, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "7007 1125929971614208 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
