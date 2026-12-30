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
 * \file test_real_div_tiling.cpp
 * \brief
 */

#include "atvoss/broadcast/broadcast_tiling.h"
#include "math/real_div/op_host/arch35/real_div_tiling_arch35.h"
#include <initializer_list>
#include <limits>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class RealDivTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RealDivTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RealDivTiling TearDown" << std::endl; }
};

TEST_F(RealDivTiling, real_div_test_bf16)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::TilingContextPara tilingContextPara("RealDiv",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(RealDivTiling, real_div_test_float16)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::TilingContextPara tilingContextPara(
        "RealDiv",
        {
            {{{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 9;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(RealDivTiling, real_div_test_int32)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::TilingContextPara tilingContextPara("RealDiv",
                                              {
                                                  {{{7, 56, 2, 3, 11}, {7, 56, 2, 3, 11}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{7, 56, 2, 3, 11}, {7, 56, 2, 3, 11}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{7, 56, 2, 3, 11}, {7, 56, 2, 3, 11}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(RealDivTiling, real_div_test_float32)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::TilingContextPara tilingContextPara("RealDiv",
                                              {
                                                  {{{1, 1, 789, 1}, {3, 5, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 789, 1}, {3, 5, 1, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{3, 5, 789, 5}, {3, 5, 789, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(RealDivTiling, real_div_test_bool)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::TilingContextPara tilingContextPara("RealDiv",
                                              {
                                                  {{{7, 56, 2, 3, 11}, {7, 56, 2, 3, 11}}, ge::DT_BOOL, ge::FORMAT_ND},
                                                  {{{7, 56, 2, 3, 11}, {7, 56, 2, 3, 11}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{7, 56, 2, 3, 11}, {7, 56, 2, 3, 11}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(RealDivTiling, coalesced_length_above_uint32_max)
{
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 245760;
    constexpr uint64_t expectedTilingKey = 9;
    constexpr int64_t rows = 65536;
    constexpr int64_t cols = rows + 1;
    Ops::Base::BroadcastCompileInfo compileInfo{};
    compileInfo.coreNum = coreNum;
    compileInfo.ubSize = ubSize;
    const gert::StorageShape shape({rows, cols}, {rows, cols});
    gert::TilingContextPara params("RealDiv",
                                   {{shape, ge::DT_FLOAT, ge::FORMAT_ND}, {shape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{shape, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    auto bundle = BuildTilingContext(params);
    ASSERT_EQ(RunTiling(bundle, params), ge::GRAPH_SUCCESS);
    ASSERT_EQ(bundle.context->GetTilingKey(), expectedTilingKey);
    const auto* data = bundle.context->GetTilingData<Ops::Base::BroadcastOneDimTilingDataAdvance>();
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->dimLen, rows * cols);
}

TEST_F(RealDivTiling, preserves_large_shape_length)
{
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 245760;
    constexpr uint64_t expectedTilingKey = 9;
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
    Ops::Base::BroadcastCompileInfo compileInfo{true, coreNum, ubSize};
    for (const auto& dims : shapes) {
        const gert::StorageShape shape(dims, dims);
        const int64_t elements = shape.GetOriginShape().GetShapeSize();
        SCOPED_TRACE(testing::Message() << "elements=" << elements << " rank=" << dims.size());
        const gert::TilingContextPara::TensorDescription input(shape, ge::DT_FLOAT, ge::FORMAT_ND);
        gert::TilingContextPara params("RealDiv", {input, input}, {input}, &compileInfo, coreNum, ubSize);
        auto bundle = BuildTilingContext(params);
        ASSERT_NE(bundle.context, nullptr);
        ASSERT_EQ(RunTiling(bundle, params), ge::GRAPH_SUCCESS);
        ASSERT_EQ(bundle.context->GetTilingKey(), expectedTilingKey);
        const auto* raw = bundle.context->GetRawTilingData();
        ASSERT_NE(raw, nullptr);
        ASSERT_EQ(raw->GetDataSize(), sizeof(Ops::Base::BroadcastOneDimTilingDataAdvance));
        const auto* data = bundle.context->GetTilingData<Ops::Base::BroadcastOneDimTilingDataAdvance>();
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(data->dimLen, elements);
    }
}
