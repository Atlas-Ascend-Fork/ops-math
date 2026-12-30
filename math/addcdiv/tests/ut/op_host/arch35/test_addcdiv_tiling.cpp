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
 * \file test_addcdiv_tiling.cpp
 * \brief
 */
#include "../../../../op_host/arch35/addcdiv_tiling_arch35.h"
#include <initializer_list>
#include <limits>
#include "atvoss/broadcast/broadcast_tiling_base.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
class AddcdivTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddcdivTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddcdivTiling TearDown" << std::endl; }
};

TEST_F(AddcdivTiling, addcdiv_test_0)
{
    optiling::AddcdivCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("Addcdiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 8;
    string expectTilingData = "11 549755814016 16 1 1 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AddcdivTiling, addcdiv_test_1)
{
    optiling::AddcdivCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("Addcdiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 8;
    string expectTilingData = "11 549755814048 13 1 1 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AddcdivTiling, addcdiv_test_2)
{
    optiling::AddcdivCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("Addcdiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 8;
    string expectTilingData = "11 549755814016 16 1 1 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AddcdivTiling, addcdiv_test_3)
{
    optiling::AddcdivCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("Addcdiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(AddcdivTiling, addcdiv_test_failed_0)
{
    optiling::AddcdivCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("Addcdiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 100000001000100;
    string expectTilingData = "1 512 1 64 1 3 0 1 16384 1 1 1 0 0 0 0 0 1 4 1 0 0 0 0 0 64 4 8 0 0 0 0 0 64 4 8 0 0 0 "
                              "0 0 0 "
                              "0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 32 8 1 0 0 0 0 0 32 8 1 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(AddcdivTiling, addcdiv_test_failed_1)
{
    optiling::AddcdivCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("Addcdiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 100000001000100;
    string expectTilingData = "1 512 1 64 1 3 0 1 16384 1 1 1 0 0 0 0 0 1 4 1 0 0 0 0 0 64 4 8 0 0 0 0 0 64 4 8 0 0 0 "
                              "0 0 0 "
                              "0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 32 8 1 0 0 0 0 0 32 8 1 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST(AddcdivLargeShapeTiling, preserves_element_count_across_index_boundaries)
{
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 245760;
    constexpr uint64_t expectedTilingKey = 8;
    constexpr int64_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t side = 1LL << 16;
    constexpr int64_t uint32Range = side * side;
    constexpr int64_t split = 2;
    constexpr int64_t factor = 641; // 2^32 + 1 = 641 * 6700417
    const std::initializer_list<int64_t> shapes[] = {
        {int32Max - 1},
        {int32Max},
        {int32Max + 1},
        {split, (int32Max - 1) / split},
        {(int32Max + 1) / side, side},
        {uint32Range - 1},
        {uint32Range},
        {uint32Range + 1},
        {side - 1, side + 1},
        {side, side},
        {factor, (uint32Range + 1) / factor},
    };

    optiling::AddcdivCompileInfo compileInfo{coreNum, ubSize};
    const gert::StorageShape scalar({1}, {1});
    const gert::TilingContextPara::TensorDescription value(scalar, ge::DT_FLOAT, ge::FORMAT_ND);
    for (const auto& dims : shapes) {
        const gert::StorageShape shape(dims, dims);
        const int64_t elements = shape.GetOriginShape().GetShapeSize();
        SCOPED_TRACE(testing::Message() << "elements=" << elements << " rank=" << dims.size());
        const gert::TilingContextPara::TensorDescription input(shape, ge::DT_FLOAT, ge::FORMAT_ND);
        gert::TilingContextPara params("Addcdiv", {input, input, input, value}, {input}, &compileInfo,
                                       compileInfo.coreNum, compileInfo.ubSize);
        auto bundle = BuildTilingContext(params);
        ASSERT_NE(bundle.context, nullptr);
        ASSERT_EQ(RunTiling(bundle, params), ge::GRAPH_SUCCESS);
        ASSERT_EQ(bundle.context->GetTilingKey(), expectedTilingKey);
        const auto* raw = bundle.context->GetRawTilingData();
        ASSERT_NE(raw, nullptr);
        ASSERT_EQ(raw->GetDataSize(), sizeof(Ops::Base::BroadcastOneDimTilingData));
        const auto* data = bundle.context->GetTilingData<Ops::Base::BroadcastOneDimTilingData>();
        ASSERT_NE(data, nullptr);
        ASSERT_GT(data->ubFormer, 0);
        ASSERT_GT(data->blockFormer, 0);
        const int64_t tiles = (elements - 1) / data->ubFormer + 1;
        EXPECT_EQ(data->ubTail, (elements - 1) % data->ubFormer + 1);
        EXPECT_EQ(data->blockTail, (tiles - 1) % data->blockFormer + 1);
        EXPECT_EQ(data->blockNum, (tiles - 1) / data->blockFormer + 1);
        EXPECT_EQ(bundle.context->GetSimdNumBlocks(), static_cast<uint32_t>(data->blockNum));
    }
}
