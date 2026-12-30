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
 * \file test_mod_tiling_arch35.cpp
 * \brief
 */

#include "../../../../op_host/arch35/mod_tiling_arch35.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include <initializer_list>
#include <limits>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace Ops::Base;

class ModTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ModTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ModTilingTest TearDown" << std::endl; }
};

// Test: mod tiling with float32
TEST_F(ModTilingTest, test_tiling_float32)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "8192 137438953600 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test: mod tiling with float16
TEST_F(ModTilingTest, test_tiling_float16)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4096 34359738624 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test: mod tiling with int32
TEST_F(ModTilingTest, test_tiling_int32)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "8192 137438953600 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test: mod tiling with broadcast
TEST_F(ModTilingTest, test_tiling_broadcast)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

// Test: mod tiling with small shape
TEST_F(ModTilingTest, test_tiling_small_shape)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

// Test: mod tiling with large shape
TEST_F(ModTilingTest, test_tiling_large_shape)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara(
        "Mod",
        {
            {{{16, 128, 16, 128}, {16, 128, 16, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16, 128, 16, 128}, {16, 128, 16, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16, 128, 16, 128}, {16, 128, 16, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

// Test: mod tiling with 1D shape
TEST_F(ModTilingTest, test_tiling_1d)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1000}, {1000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1000}, {1000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1000}, {1000}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

// Test: mod tiling with NHWC format
TEST_F(ModTilingTest, test_tiling_nhwc)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 16, 16, 3}, {1, 16, 16, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                                  {{{1, 16, 16, 3}, {1, 16, 16, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              {
                                                  {{{1, 16, 16, 3}, {1, 16, 16, 3}}, ge::DT_FLOAT, ge::FORMAT_NHWC},
                                              },
                                              &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

// Test: mod tiling with int8
TEST_F(ModTilingTest, test_tiling_int8)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "8192 34359738880 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test: mod tiling with uint8
TEST_F(ModTilingTest, test_tiling_uint8)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "8192 34359738880 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// Test: mod tiling with int64
TEST_F(ModTilingTest, test_tiling_int64)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "8192 137438953600 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(ModTilingTest, test_tiling_bf16)
{
    BroadcastCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Mod",
                                              {
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 32, 4, 32}, {1, 32, 4, 32}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    TilingInfo tilingInfo;
    bool success = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(success);
}

static constexpr uint64_t MOD_UT_TILING_KEY = 9;

TEST_F(ModTilingTest, scalar_inputs)
{
    BroadcastCompileInfo compileInfo{};
    const gert::StorageShape scalar({}, {});
    gert::TilingContextPara params("Mod",
                                   {{scalar, ge::DT_FLOAT, ge::FORMAT_ND}, {scalar, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{scalar, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, MOD_UT_TILING_KEY, std::vector<size_t>{0});
}

TEST_F(ModTilingTest, more_than_one_million_elements)
{
    BroadcastCompileInfo compileInfo{};
    constexpr int64_t repeatedDim = 128;
    constexpr int64_t lastDim = 640;
    const gert::StorageShape shape({1, 1, repeatedDim, repeatedDim, lastDim},
                                   {1, 1, repeatedDim, repeatedDim, lastDim});
    gert::TilingContextPara params("Mod", {{shape, ge::DT_INT32, ge::FORMAT_ND}, {shape, ge::DT_INT32, ge::FORMAT_ND}},
                                   {{shape, ge::DT_INT32, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, MOD_UT_TILING_KEY, std::vector<size_t>{0});
}

TEST_F(ModTilingTest, preserves_large_shape_length)
{
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 245760;
    constexpr int64_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t side = 1LL << 16;
    constexpr int64_t uint32Range = side * side;
    constexpr int64_t split = 2;
    constexpr int64_t factor = 641; // 2^32 + 1 = 641 * 6700417
    constexpr int64_t fourGiBElements = uint32Range / sizeof(int32_t);
    const std::initializer_list<int64_t> shapes[] = {
        {fourGiBElements - 1},
        {fourGiBElements},
        {fourGiBElements + 1},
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
    for (auto dtype : {ge::DT_FLOAT, ge::DT_INT32}) {
        const uint64_t elementBytes = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(int32_t);
        uint64_t fullTileBytes = 0;
        for (const auto& dims : shapes) {
            const gert::StorageShape shape(dims, dims);
            const int64_t elements = shape.GetOriginShape().GetShapeSize();
            SCOPED_TRACE(testing::Message()
                         << "dtype=" << dtype << " elements=" << elements << " rank=" << dims.size());
            const gert::TilingContextPara::TensorDescription input(shape, dtype, ge::FORMAT_ND);
            gert::TilingContextPara params("Mod", {input, input}, {input}, &compileInfo, coreNum, ubSize);
            auto bundle = BuildTilingContext(params);
            ASSERT_NE(bundle.context, nullptr);
            ASSERT_EQ(RunTiling(bundle, params), ge::GRAPH_SUCCESS);
            ASSERT_EQ(bundle.context->GetTilingKey(), MOD_UT_TILING_KEY);
            const auto* raw = bundle.context->GetRawTilingData();
            ASSERT_NE(raw, nullptr);
            ASSERT_EQ(raw->GetDataSize(), sizeof(Ops::Base::BroadcastOneDimTilingDataAdvance));
            const auto* data = bundle.context->GetTilingData<Ops::Base::BroadcastOneDimTilingDataAdvance>();
            ASSERT_NE(data, nullptr);
            EXPECT_EQ(data->dimLen, elements);
            ASSERT_GT(data->tileNum, 0);
            const uint64_t tileBytes = static_cast<uint64_t>(data->tileNum) * elementBytes;
            EXPECT_LE(tileBytes, ubSize);
            EXPECT_EQ(tileBytes % Ops::Base::CACHE_LINE_512, 0U);
            // All shapes saturate the UB. Use the tile size just below 4 GiB as the reference for this dtype.
            if (fullTileBytes == 0) {
                fullTileBytes = tileBytes;
            } else {
                EXPECT_EQ(tileBytes, fullTileBytes);
            }
            const uint64_t totalBytes = static_cast<uint64_t>(elements) * elementBytes;
            const uint64_t tiles = (totalBytes - 1) / fullTileBytes + 1;
            const uint64_t tilesPerCore = (tiles - 1) / coreNum + 1;
            const uint64_t expectedBlocks = (tiles - 1) / tilesPerCore + 1;
            EXPECT_EQ(static_cast<uint64_t>(data->blockNum), expectedBlocks);
            EXPECT_EQ(bundle.context->GetSimdNumBlocks(), expectedBlocks);
        }
    }
}
