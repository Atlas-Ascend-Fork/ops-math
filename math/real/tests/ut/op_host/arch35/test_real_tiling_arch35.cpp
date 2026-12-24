/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "any_value.h"

using namespace std;

namespace {
constexpr int64_t REAL_TEST_SHAPE_4X8_ROW = 4;
constexpr int64_t REAL_TEST_SHAPE_4X8_COL = 8;
constexpr int64_t REAL_TEST_SHAPE_2X4_ROW = 2;
constexpr int64_t REAL_TEST_SHAPE_2X4_COL = 4;
constexpr int64_t REAL_TEST_INVALID_TOUT = 5;
constexpr uint64_t REAL_TEST_CORE_NUM = 64;
constexpr uint64_t REAL_SMALL_UB_SIZE = 1024;
constexpr int64_t REAL_TEST_EMPTY_SHAPE_COL = 4;
} // namespace

class RealTilingArch35Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RealTilingArch35Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "RealTilingArch35Test TearDown" << std::endl; }
};

static gert::TilingContextPara::OpAttr MakeToutAttr(int64_t tout)
{
    return gert::TilingContextPara::OpAttr("Tout", Ops::Math::AnyValue::CreateFrom<int64_t>(tout));
}

TEST_F(RealTilingArch35Test, real_tiling_float_basic)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {MakeToutAttr(0)}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(RealTilingArch35Test, real_tiling_float16)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND}},
        {MakeToutAttr(1)}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(RealTilingArch35Test, real_tiling_complex64)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}, {REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}},
          ge::DT_COMPLEX64,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}, {REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {MakeToutAttr(0)}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(RealTilingArch35Test, real_tiling_complex32)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}, {REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}},
          ge::DT_COMPLEX32,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}, {REAL_TEST_SHAPE_2X4_ROW, REAL_TEST_SHAPE_2X4_COL}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND}},
        {MakeToutAttr(1)}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(RealTilingArch35Test, real_tiling_unknown_dim_rejected)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para("Real", {{{{-1}, {-1}}, ge::DT_COMPLEX64, ge::FORMAT_ND}},
                                 {{{{-1}, {-1}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {MakeToutAttr(0)}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(RealTilingArch35Test, real_tiling_empty_tensor)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real", {{{{0, REAL_TEST_EMPTY_SHAPE_COL}, {0, REAL_TEST_EMPTY_SHAPE_COL}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{0, REAL_TEST_EMPTY_SHAPE_COL}, {0, REAL_TEST_EMPTY_SHAPE_COL}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {MakeToutAttr(0)}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(RealTilingArch35Test, real_tiling_no_tout_attr)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
    ASSERT_FALSE(tilingInfo.workspaceSizes.empty());
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 0);
}

TEST_F(RealTilingArch35Test, real_tiling_invalid_input_dtype)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_DOUBLE,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_DOUBLE,
          ge::FORMAT_ND}},
        {MakeToutAttr(0)}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(RealTilingArch35Test, real_tiling_shape_mismatch)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_COL, REAL_TEST_SHAPE_4X8_ROW}, {REAL_TEST_SHAPE_4X8_COL, REAL_TEST_SHAPE_4X8_ROW}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {MakeToutAttr(0)}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(RealTilingArch35Test, real_tiling_output_dtype_mismatch)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND}},
        {MakeToutAttr(1)}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(RealTilingArch35Test, real_tiling_invalid_tout)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {MakeToutAttr(REAL_TEST_INVALID_TOUT)}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(RealTilingArch35Test, real_tiling_ub_too_small)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para(
        "Real",
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}, {REAL_TEST_SHAPE_4X8_ROW, REAL_TEST_SHAPE_4X8_COL}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {MakeToutAttr(0)}, &compileInfo, REAL_TEST_CORE_NUM, REAL_SMALL_UB_SIZE);
    ExecuteTestCase(para, ge::GRAPH_FAILED, 0, std::vector<size_t>{0});
}

TEST_F(RealTilingArch35Test, real_tiling_scalar_input)
{
    uint8_t compileInfo = 0;
    gert::TilingContextPara para("Real", {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {MakeToutAttr(0)}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_GT(tilingInfo.blockNum, 0U);
}
