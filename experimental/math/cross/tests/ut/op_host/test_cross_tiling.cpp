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
#include <gtest/gtest.h>
#include "cross_tiling.h"
#include "../../../op_kernel/cross_tiling_data.h"
#include "../../../op_kernel/cross_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class CrossTiling : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "CrossTiling SetUp" << endl; }

    static void TearDownTestCase() { cout << "CrossTiling TearDown " << endl; }
};

TEST_F(CrossTiling, ascend9101_test_tiling_fp16_001)
{
    optiling::CrossCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "Cross",
        {
            {{{21, 3, 2, 64}, {21, 3, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{21, 3, 2, 64}, {21, 3, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{21, 3, 2, 64}, {21, 3, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(1))}, &compileInfo);
    uint64_t expectTilingKey = 3;
    string expectTilingData = "0 0 0 0 128 0 0 0 128 21 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CrossTiling, ascend9101_test_tiling_fp32_001)
{
    optiling::CrossCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "Cross",
        {
            {{{21, 3, 2, 64}, {21, 3, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{21, 3, 2, 64}, {21, 3, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{21, 3, 2, 64}, {21, 3, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(1))}, &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 128 0 0 0 128 21 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CrossTiling, empty_input_succeeds_without_divzero)
{
    optiling::CrossCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara tilingContextPara(
        "Cross",
        {
            {{{0, 3}, {0, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{0, 3}, {0, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{0, 3}, {0, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(1))}, &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(CrossTiling, rejects_out_of_range_dim)
{
    optiling::CrossCompileInfo compileInfo = {64, 262144, true};
    gert::TilingContextPara badHigh(
        "Cross",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(2))}, &compileInfo);
    gert::TilingContextPara badLow(
        "Cross",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1))}, &compileInfo);
    TilingInfo tilingInfo;
    gert::TilingContextPara mismatchY(
        "Cross",
        {
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 3}, {1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(1))}, &compileInfo);
    gert::TilingContextPara badAxisLen(
        "Cross",
        {
            {{{6, 1}, {6, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{6, 1}, {6, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{{{6, 1}, {6, 1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(1))}, &compileInfo);
    EXPECT_FALSE(ExecuteTiling(badHigh, tilingInfo));
    EXPECT_FALSE(ExecuteTiling(badLow, tilingInfo));
    EXPECT_FALSE(ExecuteTiling(mismatchY, tilingInfo));
    EXPECT_FALSE(ExecuteTiling(badAxisLen, tilingInfo));
}
