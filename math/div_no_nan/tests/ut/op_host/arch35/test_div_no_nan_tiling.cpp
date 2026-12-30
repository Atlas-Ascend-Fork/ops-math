/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "../../../../op_host/arch35/div_no_nan_tiling_arch35.h"
#include <initializer_list>
#include <limits>
#include "atvoss/broadcast/broadcast_tiling_base.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class DivNoNanTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DivNoNanTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DivNoNanTilingTest TearDown" << std::endl; }
};

TEST_F(DivNoNanTilingTest, preserves_large_shape_length)
{
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 245760;
    constexpr uint64_t expectedTilingKey = 9;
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
    optiling::DivNoNanCompileInfo compileInfo{coreNum, ubSize};
    for (auto dtype : {ge::DT_FLOAT, ge::DT_INT32}) {
        const uint64_t elementBytes = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(int32_t);
        uint64_t fullTileBytes = 0;
        for (const auto& dims : shapes) {
            const gert::StorageShape shape(dims, dims);
            const int64_t elements = shape.GetOriginShape().GetShapeSize();
            SCOPED_TRACE(testing::Message()
                         << "dtype=" << dtype << " elements=" << elements << " rank=" << dims.size());
            const gert::TilingContextPara::TensorDescription input(shape, dtype, ge::FORMAT_ND);
            gert::TilingContextPara params("DivNoNan", {input, input}, {input}, &compileInfo, coreNum, ubSize);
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

TEST_F(DivNoNanTilingTest, test_tiling_int32)
{
    optiling::DivNoNanCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara("DivNoNan",
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(DivNoNanTilingTest, test_tiling_fp16)
{
    optiling::DivNoNanCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara("DivNoNan",
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(DivNoNanTilingTest, test_tiling_bf16)
{
    optiling::DivNoNanCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara("DivNoNan",
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(DivNoNanTilingTest, test_tiling_fp32)
{
    optiling::DivNoNanCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara("DivNoNan",
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(DivNoNanTilingTest, test_tiling_uint8)
{
    optiling::DivNoNanCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara("DivNoNan",
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(DivNoNanTilingTest, test_tiling_int8)
{
    optiling::DivNoNanCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 262144;

    gert::TilingContextPara tilingContextPara("DivNoNan",
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT8, ge::FORMAT_ND},
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2}, {2, 2}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);

    uint64_t expectTilingKey = 9;
    string expectTilingData = "4 4294967808 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(DivNoNanTilingTest, test_tiling_rejects_mismatched_dtypes)
{
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 262144;
    optiling::DivNoNanCompileInfo compileInfo{coreNum, ubSize};
    constexpr int64_t sideLength = 2;
    const gert::StorageShape shape({sideLength, sideLength}, {sideLength, sideLength});
    gert::TilingContextPara mixedInput("DivNoNan",
                                       {{shape, ge::DT_FLOAT16, ge::FORMAT_ND}, {shape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                       {{shape, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(mixedInput, ge::GRAPH_FAILED);

    gert::TilingContextPara mixedOutput("DivNoNan",
                                        {{shape, ge::DT_FLOAT, ge::FORMAT_ND}, {shape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                        {{shape, ge::DT_FLOAT16, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(mixedOutput, ge::GRAPH_FAILED);
}
