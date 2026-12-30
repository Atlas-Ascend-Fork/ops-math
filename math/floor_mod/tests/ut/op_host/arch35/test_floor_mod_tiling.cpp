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
 * \file test_floor_mod_tiling.cpp
 * \brief
 */

#include "math/floor_mod/op_host/arch35/floor_mod_tiling_arch35.h"
#include <initializer_list>
#include <limits>
#include "atvoss/broadcast/broadcast_tiling_base.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

class FloorModTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FloorModTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FloorModTiling TearDown" << std::endl; }
};

TEST_F(FloorModTiling, floor_mod_test_0)
{
    optiling::FloorModCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("FloorMod",
                                              {
                                                  {{{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 9;
    string expectTilingData = "2048 281492156580096 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(FloorModTiling, floor_mod_test_float16)
{
    optiling::FloorModCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("FloorMod",
                                              {
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

TEST_F(FloorModTiling, floor_mod_test_int64)
{
    optiling::FloorModCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("FloorMod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

TEST_F(FloorModTiling, preserves_large_shape_length)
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
    optiling::FloorModCompileInfo compileInfo{coreNum, ubSize};
    for (const auto& dims : shapes) {
        const gert::StorageShape shape(dims, dims);
        const int64_t elements = shape.GetOriginShape().GetShapeSize();
        for (auto dtype : {ge::DT_FLOAT, ge::DT_INT32}) {
            SCOPED_TRACE(testing::Message()
                         << "dtype=" << dtype << " elements=" << elements << " rank=" << dims.size());
            const gert::TilingContextPara::TensorDescription input(shape, dtype, ge::FORMAT_ND);
            gert::TilingContextPara params("FloorMod", {input, input}, {input}, &compileInfo, coreNum, ubSize);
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
}
