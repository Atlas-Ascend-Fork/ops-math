/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <numeric>
#include "tiling_case_executor.h"
#include "../../../op_kernel/concat_v2_tiling_data.h"

namespace {
using Shape = std::initializer_list<int64_t>;

void CheckShape(Shape x, Shape y, Shape output, int64_t axis, ge::graphStatus expected)
{
    struct CompileInfo {
    } compileInfo;
    gert::TilingContextPara params("ConcatV2",
                                   {{{x, x}, ge::DT_FLOAT16, ge::FORMAT_ND}, {{y, y}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                   {{{output, output}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                   {{"d", Ops::Math::AnyValue::CreateFrom<int64_t>(int64_t{axis})}}, &compileInfo);
    auto bundle = BuildTilingContext(params);
    ASSERT_NE(bundle.context, nullptr);
    ASSERT_EQ(RunTiling(bundle, params), expected);
    if (expected != ge::GRAPH_SUCCESS) {
        return;
    }
    const auto* data = bundle.context->GetTilingData<ConcatV2TilingData>();
    ASSERT_NE(data, nullptr);
    auto rowsFrom = [](Shape shape, int64_t first) {
        return std::accumulate(shape.begin() + first, shape.end() - 1, int64_t{1}, std::multiplies<int64_t>());
    };
    const auto expectedRows = rowsFrom(output, 0);
    const auto width = *(output.end() - 1);
    EXPECT_EQ(data->totalLengthz, expectedRows * width);
    if (expectedRows * width == 0) {
        EXPECT_EQ(bundle.context->GetBlockDim(), 1U);
        return;
    }
    EXPECT_EQ(data->z2, width);
    const bool lastAxis = axis == static_cast<int64_t>(x.size()) - 1;
    const auto groupX = rowsFrom(x, axis);
    const auto groupY = rowsFrom(y, axis);
    if (!lastAxis) {
        EXPECT_EQ(data->partnumX, groupX);
        EXPECT_EQ(data->partnum, groupX + groupY);
    }
    uint32_t row = 0;
    int32_t nextX = 0;
    int32_t nextY = 0;
    ASSERT_EQ(bundle.context->GetBlockDim(), 8U);
    for (uint32_t i = 0; i < bundle.context->GetBlockDim(); ++i) {
        EXPECT_EQ(data->startX[i], nextX);
        EXPECT_EQ(data->startY[i], nextY);
        const auto length = i < data->sbig_core_num ? data->sbig_tile_length : data->ssmall_tile_length;
        ASSERT_LE(length, expectedRows - row);
        for (uint32_t j = 0; j < length; ++j, ++row) {
            if (lastAxis) {
                ++nextX;
                ++nextY;
            } else if (row % (groupX + groupY) < groupX) {
                ++nextX;
            } else {
                ++nextY;
            }
        }
        EXPECT_EQ(data->startX[i] + data->rowsX[i], nextX);
        EXPECT_EQ(data->startY[i] + data->rowsY[i], nextY);
        EXPECT_EQ(data->endX[i], nextX);
        EXPECT_EQ(data->endY[i], nextY);
    }
    EXPECT_EQ(row, expectedRows);
}

void CheckTiling(int64_t groups, int64_t rows, int64_t width, ge::graphStatus expected)
{
    const Shape input{groups, rows, width};
    CheckShape(input, input, {groups, rows * 2, width}, 1, expected);
}

TEST(ConcatV2Tiling, ChecksAxisAndShapes)
{
    CheckShape({2, 3}, {2, 4}, {2, 7}, -1, ge::GRAPH_FAILED);
    CheckShape({2, 3}, {2, 4}, {2, 7}, 2, ge::GRAPH_FAILED);
    CheckShape({2, 3}, {2, 4}, {2, 7}, (1LL << 32) + 1, ge::GRAPH_FAILED);
    CheckShape({2, 3}, {3, 4}, {2, 7}, 1, ge::GRAPH_FAILED);
    CheckShape({2, 3}, {2}, {2, 5}, 1, ge::GRAPH_FAILED);
    CheckShape({2, -1}, {2, 4}, {2, 3}, 1, ge::GRAPH_FAILED);
}

TEST(ConcatV2Tiling, MapsRowsForBothAxes)
{
    CheckShape({11, 2}, {11, 3}, {11, 5}, 1, ge::GRAPH_SUCCESS);
    CheckShape({3, 2, 4}, {3, 5, 4}, {3, 7, 4}, 1, ge::GRAPH_SUCCESS);
}

TEST(ConcatV2Tiling, HandlesEmptyInputs)
{
    CheckShape({2, 0, 4}, {2, 3, 4}, {2, 3, 4}, 1, ge::GRAPH_SUCCESS);
    CheckShape({2, 3, 4}, {2, 0, 4}, {2, 3, 4}, 1, ge::GRAPH_SUCCESS);
    CheckShape({2, 0}, {2, 3}, {2, 3}, 1, ge::GRAPH_SUCCESS);
    CheckShape({0}, {0}, {0}, 0, ge::GRAPH_SUCCESS);
    CheckShape({0, 2, 4}, {0, 3, 4}, {0, 5, 4}, 1, ge::GRAPH_SUCCESS);
}

TEST(ConcatV2Tiling, RejectsRowCountOverflow)
{
    CheckTiling(65536, 32768, 1, ge::GRAPH_FAILED);
    CheckTiling(32768, 32768, 1, ge::GRAPH_FAILED);
}

TEST(ConcatV2Tiling, ChecksElementCountBeforeNarrowing)
{
    CheckTiling(1024, 2048, 1024, ge::GRAPH_FAILED);
    CheckTiling(1024, 2048, 1023, ge::GRAPH_SUCCESS);
    CheckTiling(3, 5, 4, ge::GRAPH_SUCCESS);
}
} // namespace
