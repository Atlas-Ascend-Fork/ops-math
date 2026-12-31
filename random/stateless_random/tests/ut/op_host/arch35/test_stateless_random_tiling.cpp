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
 * \file test_stateless_random_tiling.cpp
 * \brief Tiling unit test for StatelessRandom operator
 */

#include <iostream>
#include <gtest/gtest.h>
#include <vector>
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/stateless_random_tiling_arch35.h"

namespace {
constexpr int64_t RAND_NUM_U64_PAIR = 2;
} // namespace

class StatelessRandomTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessRandomTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessRandomTiling TearDown" << std::endl; }
};

TEST_F(StatelessRandomTiling, stateless_random_test_0)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {256};
    vector<int64_t> seedValue = {42};
    vector<int64_t> offsetValue = {0};
    vector<int64_t> fromValue = {0};
    vector<int64_t> toValue = {100};

    gert::TilingContextPara tilingContextPara(
        "StatelessRandom",
        {
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, fromValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, toValue.data()},
        },
        {{{{256}, {256}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_INT32))}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, STATELESS_RANDOM_TILING_KEY);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
    ASSERT_GE(info.tilingDataSize, sizeof(StatelessRandomSimdTilingData));
    const auto* data = reinterpret_cast<const StatelessRandomSimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->randNum, 4);
    EXPECT_EQ(data->from, 0);
    EXPECT_EQ(data->range, 100U);
}

TEST_F(StatelessRandomTiling, double_word_range_with_partial_row)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    int64_t size = 513;
    int64_t seed = 42;
    int64_t offset = 8;
    int64_t from = -1;
    int64_t to = (1LL << 28) - 1;
    gert::TilingContextPara params(
        "StatelessRandom",
        {
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &size},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &from},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &to},
        },
        {{{{size}, {size}}, ge::DT_INT32, ge::FORMAT_ND}},
        {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_INT32))}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(params, info));
    EXPECT_EQ(info.tilingKey, STATELESS_RANDOM_TILING_KEY);
    ASSERT_GE(info.tilingDataSize, sizeof(StatelessRandomSimdTilingData));
    const auto* data = reinterpret_cast<const StatelessRandomSimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->randNum, 2);
    EXPECT_EQ(data->from, from);
    EXPECT_EQ(data->range, 1ULL << 28);
    EXPECT_EQ(data->splitBlockCount, 0);
    EXPECT_EQ(data->totalThreads, 159744);
    EXPECT_EQ(data->totalRows, size);
    EXPECT_EQ(data->perCoreRows, 32);
    EXPECT_EQ(data->usedCoreNum, 17);
}

TEST_F(StatelessRandomTiling, shared_schedule_boundaries)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    constexpr int64_t threads = 159744;
    constexpr int64_t threshold = 1LL << 28;
    constexpr int64_t blockLimit = 1LL << 28; // INT64 输出的 32 位字节寻址边界
    struct Case {
        int64_t size;
        int64_t range;
        int64_t rows;
        int64_t blocks;
        int64_t cores;
    };
    // 159744 和 159745 行按基类默认对齐 32 切分，均需 64 核；split 启动全核。
    for (auto test : {Case{0, threshold, 0, 0, 1}, Case{2 * threads + 1, threshold - 1, threads, 0, 64},
                      Case{2 * threads + 1, threshold, threads + 1, 0, 64},
                      Case{blockLimit + 1, threshold + 1, 0, 2, 64}, Case{128 * blockLimit, threshold, 0, 128, 64}}) {
        SCOPED_TRACE(test.size);
        int64_t from = 0;
        gert::TilingContextPara params(
            "StatelessRandom",
            {
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &test.size},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &from},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &test.range},
            },
            {{{{test.size}, {test.size}}, ge::DT_INT64, ge::FORMAT_ND}},
            {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_INT64))}}, &compileInfo);
        params.coreNum_ = compileInfo.totalCoreNum;
        params.ubSize_ = compileInfo.ubSize;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(params, info));
        ASSERT_GE(info.tilingDataSize, sizeof(StatelessRandomSimdTilingData));
        const auto* data = reinterpret_cast<const StatelessRandomSimdTilingData*>(info.tilingData.get());
        EXPECT_EQ(info.tilingKey, STATELESS_RANDOM_TILING_KEY);
        EXPECT_EQ(data->randNum, test.range < threshold ? 4 : 2);
        EXPECT_EQ(data->totalThreads, threads);
        EXPECT_EQ(data->totalRows, test.rows);
        EXPECT_EQ(data->splitBlockCount, test.blocks);
        EXPECT_EQ(data->usedCoreNum, test.cores);
        EXPECT_EQ(info.blockNum, data->usedCoreNum);
        EXPECT_GT(data->ubFactorRows, 0);
        constexpr int64_t doubleBuffer = 2;
        const int64_t randBufNum = (data->randNum == RAND_NUM_U64_PAIR) ? doubleBuffer : 1;
        const int64_t rowBytes = data->randNum * (doubleBuffer * sizeof(int64_t) + sizeof(uint32_t) * randBufNum);
        EXPECT_LE(rowBytes * data->ubFactorRows + SplitTableBytes(test.blocks), 253952);
    }
}

TEST_F(StatelessRandomTiling, bf16_shared_ub_with_wide_start)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    int64_t from = 1LL << 32;
    int64_t to = from + 257;
    for (int64_t size : {159745LL, (1LL << 30) + 1}) {
        SCOPED_TRACE(size);
        gert::TilingContextPara params(
            "StatelessRandom",
            {
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &size},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &from},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &to},
            },
            {{{{size}, {size}}, ge::DT_BF16, ge::FORMAT_ND}},
            {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_BF16))}}, &compileInfo);
        params.coreNum_ = compileInfo.totalCoreNum;
        params.ubSize_ = compileInfo.ubSize;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(params, info));
        ASSERT_GE(info.tilingDataSize, sizeof(StatelessRandomSimdTilingData));
        const auto* data = reinterpret_cast<const StatelessRandomSimdTilingData*>(info.tilingData.get());
        EXPECT_EQ(info.tilingKey, STATELESS_RANDOM_TILING_KEY);
        EXPECT_EQ(data->randNum, 4);
        EXPECT_EQ(data->from, from);
        EXPECT_EQ(data->range, 257U);
        const int64_t blocks = size > (1LL << 30) ? 2 : 0;
        EXPECT_EQ(data->splitBlockCount, blocks);
        constexpr int64_t doubleBuffer = 2;
        const int64_t randBufNum = (data->randNum == RAND_NUM_U64_PAIR) ? doubleBuffer : 1;
        const int64_t rowBytes = data->randNum * (doubleBuffer * sizeof(uint16_t) + sizeof(uint32_t) * randBufNum);
        const int64_t rows = (compileInfo.ubSize - SplitTableBytes(blocks)) / rowBytes;
        EXPECT_EQ(data->ubFactorRows, rows / 32 * 32);
    }
}

TEST_F(StatelessRandomTiling, reject_empty_or_reversed_range)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    int64_t size = 1;
    int64_t from = -1;
    for (int64_t to : {-1, -2}) {
        gert::TilingContextPara params(
            "StatelessRandom",
            {
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &size},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &from},
                {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &to},
            },
            {{{{size}, {size}}, ge::DT_INT64, ge::FORMAT_ND}},
            {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_INT64))}}, &compileInfo);
        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(params, info));
    }
}

TEST_F(StatelessRandomTiling, stateless_random_test_1)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {16, 16};
    vector<int64_t> seedValue = {123};
    vector<int64_t> offsetValue = {8};
    vector<int64_t> fromValue = {10};
    vector<int64_t> toValue = {50};

    gert::TilingContextPara tilingContextPara(
        "StatelessRandom",
        {
            {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, fromValue.data()},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, toValue.data()},
        },
        {{{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT))}}, &compileInfo);

    uint64_t expectTilingKey = STATELESS_RANDOM_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}
