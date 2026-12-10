/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_as_strided_tiling.cpp
 * \brief
 */
#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "../../../../op_host/arch35/as_strided_tiling_arch35.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

// 在用例内显式指定平台，避免修改公共UT executor或依赖用例编译宏。
static void ExpectBlockNumForPlatform(const gert::TilingContextPara& tilingContextPara, const std::string& npuArch,
                                      const std::string& socVersion, size_t expectedBlockNum)
{
    auto bundle = BuildTilingContext(tilingContextPara);
    std::map<std::string, std::string> socVersions = {{"NpuArch", npuArch}, {"Short_SoC_version", socVersion}};
    bundle.platformInfo->SetPlatformRes("version", socVersions);
    ASSERT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetBlockDim(), expectedBlockNum);
}

// 每个用例同时覆盖950旧策略及960DT/960PR并行度感知策略。
static void ExpectParallelAwareBlockNum(const gert::TilingContextPara& tilingContextPara, size_t defaultBlockNum,
                                        size_t parallelBlockNum)
{
    ExpectBlockNumForPlatform(tilingContextPara, "3510", "Ascend950", defaultBlockNum);
    ExpectBlockNumForPlatform(tilingContextPara, "9201", "Ascend960DT", parallelBlockNum);
    ExpectBlockNumForPlatform(tilingContextPara, "9202", "Ascend960PR", parallelBlockNum);
}

class AsStridedTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

TEST_F(AsStridedTiling, as_strided_tiling_test_case1)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3, 2};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4, 4, 3, 3}, {4, 4, 3, 3}}, ge::DT_INT8, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{3}, {3}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case2)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3, 2};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4, 4, 3, 3}, {4, 4, 3, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{3}, {3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case3)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3, 2};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4, 4, 3, 3}, {4, 4, 3, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{3}, {3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case4)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3, 2, 6, 6};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4, 4, 3, 3}, {4, 4, 3, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{3}, {3}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{3}, {3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case5)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3, 2, 6, 6};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{146, 43, 142, 344}, {146, 43, 142, 344}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
         {{{7}, {7}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
        {
            {
                {{{146, 43, 142, 344}, {146, 43, 142, 344}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case6)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3, 2, 6, 6};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{146, 43, 142, 344}, {146, 43, 142, 344}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, inputSizeValues.data()}},
        {
            {
                {{{146, 43, 142, 344}, {146, 43, 142, 344}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case7)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{1000, 1000, 512}, {1000, 1000, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{124, 2, 80}, {124, 2, 80}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case8)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {3};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{1000, 1000, 512}, {1000, 1000, 512}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{124, 2, 80}, {124, 2, 80}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(AsStridedTiling, as_strided_tiling_test_case9)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {1};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{3, 3, 3, 3}, {3, 3, 3, 3}}, ge::DT_INT32, ge::FORMAT_ND},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
                                               {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()}},
                                              {
                                                  {
                                                      {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// storage元素数超过uint32上限(4294967295)时, 校验不应回绕误报越界, 应正常走MoveAlign模板(fp16: 100+2)
TEST_F(AsStridedTiling, as_strided_tiling_test_storage_size_over_uint32)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {5, 2, 8, 512, 32};
    std::vector<int64_t> strideValues = {540672, 131072, 16384, 32, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4295639040}, {4295639040}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{1310720}, {1310720}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 102;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// storage元素数等于2^32边界, 校验不回绕
TEST_F(AsStridedTiling, as_strided_tiling_test_storage_size_equal_2p32)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {5, 2, 8, 512, 32};
    std::vector<int64_t> strideValues = {540672, 131072, 16384, 32, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4294967296}, {4294967296}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{1310720}, {1310720}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 102;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// storage元素数等于2^32-1边界, 校验不回绕
TEST_F(AsStridedTiling, as_strided_tiling_test_storage_size_equal_2p32_minus_1)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {5, 2, 8, 512, 32};
    std::vector<int64_t> strideValues = {540672, 131072, 16384, 32, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4294967295}, {4294967295}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{1310720}, {1310720}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 102;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// 视图跨度恰好等于storage元素数, 应判定越界失败
TEST_F(AsStridedTiling, as_strided_tiling_test_out_of_range_failed)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {5, 2, 8, 512, 32};
    std::vector<int64_t> strideValues = {540672, 131072, 16384, 32, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{2424831}, {2424831}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{5}, {5}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{1310720}, {1310720}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// stride超过int32上限(2147483647)且字节步长超过MTE 32位限制, 不应走MoveAlign(防截断), 小输出走SIMT
TEST_F(AsStridedTiling, as_strided_tiling_test_stride_over_int32_movealign_fallback)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {2, 64};
    std::vector<int64_t> strideValues = {3000000000, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{3000000064}, {3000000064}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{128}, {128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 400;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// 单轴size超过uint32上限且stride为0(广播), 输出numel超过2^32, tiling全链路int64不回绕,
// gather因UB因子不满足退出后正常回落NDDMA主模板(fp16: 2)
TEST_F(AsStridedTiling, as_strided_tiling_test_broadcast_size_over_uint32_nddma)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {4294967296, 2};
    std::vector<int64_t> strideValues = {0, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{8589934592}, {8589934592}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// 输出numel超过2^32且storage较大, 走NDDMA主模板(axisOutTotalFactor/curAxisFactor需int64)
TEST_F(AsStridedTiling, as_strided_tiling_test_output_numel_over_uint32_nddma)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {4294967296, 2};
    std::vector<int64_t> strideValues = {1, 0};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4294967296}, {4294967296}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{8589934592}, {8589934592}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// size/stride逐维累加回绕绕过越界校验(旧实现8*(2^62-1)+9回绕为1 < 2), 应拒绝;
// 各维stride*size=2*(2^62-1)不超int64, 避免触发MergeAxisRule3乘法有符号溢出(-ftrapv)
TEST_F(AsStridedTiling, as_strided_tiling_test_span_accum_wraparound_rejected)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {2, 2, 2, 2, 2, 2, 2, 2};
    std::vector<int64_t> strideValues = {4611686018427387903LL, 4611686018427387903LL, 4611686018427387903LL,
                                         4611686018427387903LL, 4611686018427387903LL, 4611686018427387903LL,
                                         4611686018427387903LL, 4611686018427387903LL};
    std::vector<int64_t> offsetValues = {9};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{8}, {8}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{256}, {256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 4维累加和4*(2^62-1)=2^64-4未回绕, storage_offset求和回绕(旧实现(5+2^64-4)回绕为1 < 2), 应拒绝
TEST_F(AsStridedTiling, as_strided_tiling_test_offset_sum_wraparound_rejected)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {2, 2, 2, 2};
    std::vector<int64_t> strideValues = {4611686018427387903LL, 4611686018427387903LL, 4611686018427387903LL,
                                         4611686018427387903LL};
    std::vector<int64_t> offsetValues = {5};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{16}, {16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// input元素数连乘溢出(12884901888*2147483648 = 3*2^63超出uint64, 旧实现回绕为2^63成为错误基数), 应拒绝;
// stride取2^62-1使stride*size=2^63-2不超int64, 避免触发MergeAxisRule3乘法有符号溢出(-ftrapv)
TEST_F(AsStridedTiling, as_strided_tiling_test_input_numel_mul_overflow_rejected)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {2};
    std::vector<int64_t> strideValues = {4611686018427387903LL};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{12884901888LL, 2147483648LL}, {12884901888LL, 2147483648LL}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{2}, {2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// ====== 并行度感知tiling用例(方案一): KV滑窗视图, stride=(—,64128,128,1), FP16 ======
// 大shape(1,28,501,64): 合并后(14028,64), 960平台factor 1504→207, blockNum 10→68; 950平台保持10
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_501_w28)
{
    optiling::AsStridedCompileInfo compileInfo = {385024, 68};
    std::vector<int64_t> sizeValues = {1, 28, 501, 64};
    std::vector<int64_t> strideValues = {1795520, 64128, 128, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{1795520}, {1795520}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{1, 28, 501, 64}, {1, 28, 501, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 10U, 68U);
}

// 大shape(1,28,476,64): 不合并(28,476,64), 960平台兜底factor 3→1, blockNum 10→28; 950平台保持10
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_476_w28)
{
    optiling::AsStridedCompileInfo compileInfo = {385024, 68};
    std::vector<int64_t> sizeValues = {1, 28, 476, 64};
    std::vector<int64_t> strideValues = {1792320, 64128, 128, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{1792320}, {1792320}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{1, 28, 476, 64}, {1, 28, 476, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 10U, 28U);
}

// prefix>1场景(5,4,501,64): 合并后(10020,64), 960平台blockNum 7→68; 950平台保持7
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_prefix_gt1)
{
    optiling::AsStridedCompileInfo compileInfo = {385024, 68};
    std::vector<int64_t> sizeValues = {5, 4, 501, 64};
    std::vector<int64_t> strideValues = {256512, 64128, 128, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{1282656}, {1282656}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{5, 4, 501, 64}, {5, 4, 501, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 7U, 68U);
}

// 尾块场景(1,135,501,64): 合并后(67635,64), 960平台整切45块被拒→factor=995/outer=68/tail=320; 950平台整切45块保留
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_tail)
{
    optiling::AsStridedCompileInfo compileInfo = {385024, 68};
    std::vector<int64_t> sizeValues = {1, 135, 501, 64};
    std::vector<int64_t> strideValues = {8657280, 64128, 128, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{8657280}, {8657280}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{1, 135, 501, 64}, {1, 135, 501, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 45U, 68U);
}

// 大张量不变量: 广播(4294967296,2)/(1,0), wantFactor≫ubMaxFactor, blockNum与旧算法一致(68)
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_large_invariant)
{
    optiling::AsStridedCompileInfo compileInfo = {385024, 68};
    std::vector<int64_t> sizeValues = {4294967296, 2};
    std::vector<int64_t> strideValues = {1, 0};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{4294967296}, {4294967296}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{4294967296, 2}, {4294967296, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 68U, 68U);
}

// 950参数(476): 960平台整切14块被拒, blockNum 14→28; 950平台(门控关闭)保持14
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_950_476)
{
    optiling::AsStridedCompileInfo compileInfo = {253952, 72};
    std::vector<int64_t> sizeValues = {1, 28, 476, 64};
    std::vector<int64_t> strideValues = {1792320, 64128, 128, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{1792320}, {1792320}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{1, 28, 476, 64}, {1, 28, 476, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 14U, 28U);
}

// 950参数(501): 合并后(14028,64), 960平台factor 992→195, blockNum 15→72; 950平台保持15
TEST_F(AsStridedTiling, as_strided_tiling_parallel_aware_950_501_unchanged)
{
    optiling::AsStridedCompileInfo compileInfo = {253952, 72};
    std::vector<int64_t> sizeValues = {1, 28, 501, 64};
    std::vector<int64_t> strideValues = {1795520, 64128, 128, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara(
        "AsStrided",
        {{{{1795520}, {1795520}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
         {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
        {
            {
                {{{1, 28, 501, 64}, {1, 28, 501, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    ExpectParallelAwareBlockNum(tilingContextPara, 15U, 72U);
}

// ====== issue-012 构造用例: dualcut ComputeRemainUB 末维 int64 达 int32 表示范围外 ======
// 末维(int8)取 2^31/2^32(旧实现 finalDimAlign int32 截断为 -2^31/0), stride=1 命中
// CheckDualCut Case#1(最小 stride 轴 == 单切分轴, 1B <= 128B), 断言 tiling 全链路输出合法:
// dualcut 不产生负 dim/垃圾切分数据, 命中失败时优雅回落单切分 NDDMA 主模板(int8 key=1)
static void ExpectHugeLastDimTilingSane(const gert::TilingContextPara& tilingContextPara, uint32_t numCore)
{
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info)) << "tiling must succeed for huge last dim";
    EXPECT_EQ(info.tilingKey, 1U); // int8 NDDMA 主模板
    // 极端 1D shape 单切分 blockNum 为 UB tile 循环数(可远超核数), 仅约束非零
    EXPECT_GE(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 16777216U);
    ASSERT_GE(info.tilingDataSize, sizeof(AsStridedTilingData));
    const AsStridedTilingData* td = reinterpret_cast<const AsStridedTilingData*>(info.tilingData.get());
    EXPECT_GE(td->blockNum, 1U);
    EXPECT_LE(td->blockNum, numCore * 65536U); // 远超 tile 循环上限即视为异常
    EXPECT_GE(td->ubFactor, 1U);
    EXPECT_GE(td->innerAxisFactor, 1U);
    for (int32_t v : td->innerAxis) {
        EXPECT_GE(v, 0);
    }
    for (int64_t v : td->gmShape) {
        EXPECT_GE(v, 0);
    }
    for (int64_t v : td->gmInStride) {
        EXPECT_GE(v, 0);
    }
    for (int64_t v : td->gmOutStride) {
        EXPECT_GE(v, 0);
    }
    for (int64_t v : td->outStrideArr) {
        EXPECT_GE(v, 0);
    }
    for (uint32_t v : td->nddmaLoop) {
        EXPECT_LE(v, 262144U);
    }
}

TEST_F(AsStridedTiling, as_strided_tiling_dualcut_lastdim_2p31)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {2147483648}; // 2^31, int32 截断后为 -2147483648
    std::vector<int64_t> strideValues = {1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{2147483648}, {2147483648}}, ge::DT_INT8, ge::FORMAT_ND},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{2147483648}, {2147483648}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    ExpectHugeLastDimTilingSane(tilingContextPara, 64);
}

TEST_F(AsStridedTiling, as_strided_tiling_dualcut_lastdim_2p32)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {4294967296}; // 2^32, int32 截断后为 0
    std::vector<int64_t> strideValues = {1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4294967296}, {4294967296}}, ge::DT_INT8, ge::FORMAT_ND},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{4294967296}, {4294967296}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    ExpectHugeLastDimTilingSane(tilingContextPara, 64);
}

// 2D: 末维 2^31 + 外维 2, 外维 stride=2^31(字节步长仍在 MTE 32 位限内), 同样命中 dualcut
TEST_F(AsStridedTiling, as_strided_tiling_dualcut_lastdim_2p31_with_outer)
{
    optiling::AsStridedCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> sizeValues = {2, 2147483648};
    std::vector<int64_t> strideValues = {2147483648, 1};
    std::vector<int64_t> offsetValues = {0};
    gert::TilingContextPara tilingContextPara("AsStrided",
                                              {{{{4294967296}, {4294967296}}, ge::DT_INT8, ge::FORMAT_ND},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, sizeValues.data()},
                                               {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, strideValues.data()},
                                               {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValues.data()}},
                                              {
                                                  {
                                                      {{{2, 2147483648}, {2, 2147483648}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    ExpectHugeLastDimTilingSane(tilingContextPara, 64);
}
