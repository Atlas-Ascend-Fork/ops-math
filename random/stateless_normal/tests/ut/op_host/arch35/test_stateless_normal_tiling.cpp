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
 * \file test_stateless_normal_tiling.cpp
 * \brief StatelessNormal V4 tiling UT
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/stateless_normal_tiling_arch35.h"

namespace {
constexpr int64_t RAND_NUM_U32_QUAD = 4;
} // namespace

class StatelessNormalTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessNormalTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessNormalTilingTest TearDown" << std::endl; }
};

// Test 1: Both tensor mean/stdev (L2 已广播), output FLOAT32
TEST_F(StatelessNormalTilingTest, test_both_scalar_float32)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {32, 512};
    int64_t seedValue = 12345;
    int64_t offsetValue = 0;
    // L2 层已将 scalar mean/stdev 广播到 output shape，tiling 侧看到的是 full tensor
    constexpr int64_t outputSize = 32 * 512;
    std::vector<float> meanData(outputSize, 0.0f);
    std::vector<float> stdevData(outputSize, 1.0f);
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        2,
                                                    },
                                                    {
                                                        2,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        outputSize,
                                                    },
                                                    {
                                                        outputSize,
                                                    }},
                                                   ge::DT_FLOAT,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        outputSize,
                                                    },
                                                    {
                                                        outputSize,
                                                    }},
                                                   ge::DT_FLOAT,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{32, 512}, {32, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    tilingContextPara.coreNum_ = compileInfo.totalCoreNum;
    tilingContextPara.ubSize_ = compileInfo.ubSize;
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, STATELESS_NORMAL_SIMD_TILING_KEY);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
    ASSERT_GE(info.tilingDataSize, sizeof(StatelessNormalSimdTilingData));
    const auto* data = reinterpret_cast<const StatelessNormalSimdTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->randNum, 4);
    EXPECT_EQ(data->usedCoreNum, info.blockNum);
    EXPECT_EQ(data->splitBlockCount, 0);
    EXPECT_EQ(data->outputSize, outputSize);
    EXPECT_EQ(data->totalThreads, 159744);
    EXPECT_EQ(data->totalRows, outputSize);
    EXPECT_EQ(data->perCoreRows, 416);
    EXPECT_EQ(data->usedCoreNum, 40);
}

TEST_F(StatelessNormalTilingTest, shared_schedule_boundaries)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    constexpr int64_t threads = 159744;
    constexpr int64_t fp32BlockLimit = 1LL << 29;
    struct Case {
        int64_t numel;
        int64_t rows;
        int64_t blocks;
    };
    for (const Case& test :
         {Case{0, 0, 0}, Case{4 * threads + 1, threads + 1, 0}, Case{fp32BlockLimit, 840 * threads + 131072, 0},
          Case{fp32BlockLimit + 1, 0, 2}, Case{128 * fp32BlockLimit, 0, 128}}) {
        SCOPED_TRACE(test.numel);
        int64_t size = test.numel;
        gert::TilingContextPara params("StatelessNormal",
                                       {
                                           {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &size},
                                           {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                                           {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                                           {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, false, nullptr},
                                           {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, false, nullptr},
                                       },
                                       {{{{size}, {size}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                       {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo);
        params.coreNum_ = compileInfo.totalCoreNum;
        params.ubSize_ = compileInfo.ubSize;
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(params, info));
        ASSERT_GE(info.tilingDataSize, sizeof(StatelessNormalSimdTilingData));
        const auto* data = reinterpret_cast<const StatelessNormalSimdTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->totalThreads, threads);
        EXPECT_EQ(data->totalRows, test.rows);
        EXPECT_EQ(data->splitBlockCount, test.blocks);
        EXPECT_EQ(data->usedCoreNum, size == 0 ? 1 : 40);
        EXPECT_GT(data->ubFactorRows, 0);
        // 只有 4 个 FP32 输出（双缓冲）与 4 个随机字，扣除分块表后按整向量分片。
        constexpr int64_t doubleBuffer = 2;
        constexpr int64_t bytesPerRow = RAND_NUM_U32_QUAD * (doubleBuffer * sizeof(float) + sizeof(uint32_t));
        constexpr int64_t alignment = 32; // RandomSimdTilingConfig::ubAlignSize 默认值
        const int64_t available = compileInfo.ubSize - SplitTableBytes(test.blocks);
        EXPECT_EQ(data->ubFactorRows, available / (bytesPerRow * alignment) * alignment);
    }
}

// Test 2: Both tensor mean/stdev, output BF16
TEST_F(StatelessNormalTilingTest, test_both_tensor_bf16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {1024};
    int64_t seedValue = 42;
    int64_t offsetValue = 100;
    std::vector<uint16_t> meanData(1024, 0x3F80);  // bf16 ~1.0
    std::vector<uint16_t> stdevData(1024, 0x4000); // bf16 ~2.0
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        1024,
                                                    },
                                                    {
                                                        1024,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        1024,
                                                    },
                                                    {
                                                        1024,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        1024,
                                                    },
                                                    {
                                                        1024,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    // tilingKey = 300 (SIMD)
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 3: Both tensor mean/stdev (L2 已广播), output FP16
TEST_F(StatelessNormalTilingTest, test_mean_scalar_stdev_tensor_fp16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {256, 256};
    int64_t seedValue = 99;
    int64_t offsetValue = 40;
    constexpr int64_t outputSize = 256 * 256;
    // L2 已将 mean scalar 广播到 output shape
    std::vector<uint16_t> meanData(outputSize, 0x3800);  // fp16 ~0.5
    std::vector<uint16_t> stdevData(outputSize, 0x3E00); // fp16 ~1.5
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        2,
                                                    },
                                                    {
                                                        2,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        outputSize,
                                                    },
                                                    {
                                                        outputSize,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        outputSize,
                                                    },
                                                    {
                                                        outputSize,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{256, 256}, {256, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 4: Both tensor mean/stdev (L2 已广播), output FLOAT32
TEST_F(StatelessNormalTilingTest, test_mean_tensor_stdev_scalar_float32)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {4096};
    int64_t seedValue = 7;
    int64_t offsetValue = 0;
    std::vector<float> meanData(4096, -1.0f);
    std::vector<float> stdevData(4096, 0.5f);
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        4096,
                                                    },
                                                    {
                                                        4096,
                                                    }},
                                                   ge::DT_FLOAT,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        4096,
                                                    },
                                                    {
                                                        4096,
                                                    }},
                                                   ge::DT_FLOAT,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        4096,
                                                    },
                                                    {
                                                        4096,
                                                    }},
                                                   ge::DT_FLOAT,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 5: Both tensor mean/stdev (L2 已广播), output BF16
TEST_F(StatelessNormalTilingTest, test_both_scalar_bf16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {2048};
    int64_t seedValue = 55;
    int64_t offsetValue = 0;
    std::vector<uint16_t> meanData(2048, 0x0000);  // bf16 0.0
    std::vector<uint16_t> stdevData(2048, 0x3F80); // bf16 1.0
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        2048,
                                                    },
                                                    {
                                                        2048,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        2048,
                                                    },
                                                    {
                                                        2048,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        2048,
                                                    },
                                                    {
                                                        2048,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 6: Both tensor mean/stdev (L2 已广播), output FP16
TEST_F(StatelessNormalTilingTest, test_both_scalar_fp16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {512};
    int64_t seedValue = 66;
    int64_t offsetValue = 0;
    std::vector<uint16_t> meanData(512, 0x0000);  // fp16 0.0
    std::vector<uint16_t> stdevData(512, 0x3C00); // fp16 1.0
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        512,
                                                    },
                                                    {
                                                        512,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        512,
                                                    },
                                                    {
                                                        512,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        512,
                                                    },
                                                    {
                                                        512,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 7: Both tensor mean/stdev (L2 已广播), output FP16
TEST_F(StatelessNormalTilingTest, test_mean_tensor_stdev_scalar_fp16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {2048};
    int64_t seedValue = 77;
    int64_t offsetValue = 0;
    std::vector<uint16_t> meanData(2048, 0x4200);  // fp16 ~3.0
    std::vector<uint16_t> stdevData(2048, 0x3C00); // fp16 ~1.0
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        2048,
                                                    },
                                                    {
                                                        2048,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        2048,
                                                    },
                                                    {
                                                        2048,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        2048,
                                                    },
                                                    {
                                                        2048,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 8: Both tensor mean/stdev (L2 已广播), output BF16
TEST_F(StatelessNormalTilingTest, test_mean_tensor_stdev_scalar_bf16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {4096};
    int64_t seedValue = 88;
    int64_t offsetValue = 0;
    std::vector<uint16_t> meanData(4096, 0xBF80);  // bf16 ~-1.0
    std::vector<uint16_t> stdevData(4096, 0x3F00); // bf16 ~0.5
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        4096,
                                                    },
                                                    {
                                                        4096,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        4096,
                                                    },
                                                    {
                                                        4096,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        4096,
                                                    },
                                                    {
                                                        4096,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 9: Both tensor mean/stdev (L2 已广播), output BF16
TEST_F(StatelessNormalTilingTest, test_mean_scalar_stdev_tensor_bf16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {512};
    int64_t seedValue = 111;
    int64_t offsetValue = 0;
    std::vector<uint16_t> meanData(512, 0x4040);  // bf16 ~3.0
    std::vector<uint16_t> stdevData(512, 0x3F80); // bf16 ~1.0
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        512,
                                                    },
                                                    {
                                                        512,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        512,
                                                    },
                                                    {
                                                        512,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{
                                                        512,
                                                    },
                                                    {
                                                        512,
                                                    }},
                                                   ge::DT_BF16,
                                                   ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test 10: Both tensor mean/stdev, output FP16, 多维 shape
TEST_F(StatelessNormalTilingTest, test_both_tensor_fp16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    vector<int64_t> shapeValue = {128, 64};
    int64_t seedValue = 222;
    int64_t offsetValue = 0;
    constexpr int64_t outputSize = 128 * 64;
    std::vector<uint16_t> meanData(outputSize, 0x4000);  // fp16 ~2.0
    std::vector<uint16_t> stdevData(outputSize, 0x3C00); // fp16 ~1.0
    gert::TilingContextPara tilingContextPara("StatelessNormal",
                                              {
                                                  {{{
                                                        2,
                                                    },
                                                    {
                                                        2,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   shapeValue.data()},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &seedValue},
                                                  {{{
                                                        1,
                                                    },
                                                    {
                                                        1,
                                                    }},
                                                   ge::DT_INT64,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   &offsetValue},
                                                  {{{
                                                        outputSize,
                                                    },
                                                    {
                                                        outputSize,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   meanData.data()},
                                                  {{{
                                                        outputSize,
                                                    },
                                                    {
                                                        outputSize,
                                                    }},
                                                   ge::DT_FLOAT16,
                                                   ge::FORMAT_ND,
                                                   true,
                                                   stdevData.data()},
                                              },
                                              {
                                                  {{{128, 64}, {128, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = STATELESS_NORMAL_SIMD_TILING_KEY;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}
