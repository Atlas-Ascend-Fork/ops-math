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
#include <iostream>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "conversion/slice_with_axes/op_kernel/arch35/slice_with_axes_tiling_data.h"

class SliceWithAxesTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SliceWithAxesTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SliceWithAxesTiling TearDown" << std::endl; }
};

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_basic)
{
    SliceWithAxesCompileInfo compileInfo;
    int32_t offsets[] = {2};
    int32_t sizes[] = {5};
    gert::StorageShape inShape = {{10}, {10}};
    gert::StorageShape outShape = {{5}, {5}};
    gert::StorageShape offsetShape = {{1}, {1}};
    gert::StorageShape sizeShape = {{1}, {1}};
    gert::TilingContextPara tilingContextPara("SliceWithAxes",
                                              {
                                                  {inShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {offsetShape, ge::DT_INT32, ge::FORMAT_ND, true, offsets},
                                                  {sizeShape, ge::DT_INT32, ge::FORMAT_ND, true, sizes},
                                              },
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0})},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GT(tilingInfo.blockNum, 0);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_multi_axes)
{
    SliceWithAxesCompileInfo compileInfo;
    int32_t offsets[] = {1, 5};
    int32_t sizes[] = {5, 10};
    gert::StorageShape inShape = {{10, 20, 30}, {10, 20, 30}};
    gert::StorageShape outShape = {{5, 20, 10}, {5, 20, 10}};
    gert::StorageShape offsetShape = {{2}, {2}};
    gert::StorageShape sizeShape = {{2}, {2}};
    gert::TilingContextPara tilingContextPara(
        "SliceWithAxes",
        {
            {inShape, ge::DT_INT32, ge::FORMAT_ND},
            {offsetShape, ge::DT_INT32, ge::FORMAT_ND, true, offsets},
            {sizeShape, ge::DT_INT32, ge::FORMAT_ND, true, sizes},
        },
        {{outShape, ge::DT_INT32, ge::FORMAT_ND}},
        {
            {"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0, 2})},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GT(tilingInfo.blockNum, 0);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_identity_contiguous_dimensions)
{
    SliceWithAxesCompileInfo compileInfo;
    int32_t offsets[] = {0, 0};
    int32_t sizes[] = {-1, -1};
    gert::StorageShape inShape = {{3, 3, 3, 924075, 3}, {3, 3, 3, 924075, 3}};
    gert::StorageShape outShape = {{3, 3, 3, 924075, 3}, {3, 3, 3, 924075, 3}};
    gert::StorageShape indexShape = {{2}, {2}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_INT8, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT32, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT32, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_INT8, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({3, 4})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_EQ(info.tilingKey, 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(SliceWithAxesTilingData));
    const auto* tiling = reinterpret_cast<const SliceWithAxesTilingData*>(info.tilingData.get());
    ASSERT_EQ(tiling->rank, 1);
    ASSERT_EQ(tiling->inShape[0], 74850075LL);
    ASSERT_EQ(tiling->outShape[0], 74850075LL);
    ASSERT_EQ(tiling->fullOffsets[0], 0LL);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_leading_slice_contiguous_dimensions)
{
    SliceWithAxesCompileInfo compileInfo;
    int64_t offsets[] = {4};
    int64_t sizes[] = {1};
    gert::StorageShape inShape = {{12, 2, 2, 2746252}, {12, 2, 2, 2746252}};
    gert::StorageShape outShape = {{1, 2, 2, 2746252}, {1, 2, 2, 2746252}};
    gert::StorageShape indexShape = {{1}, {1}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_UINT16, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_UINT16, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_EQ(info.tilingKey, 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(SliceWithAxesTilingData));
    const auto* tiling = reinterpret_cast<const SliceWithAxesTilingData*>(info.tilingData.get());
    ASSERT_EQ(tiling->rank, 1);
    ASSERT_EQ(tiling->inShape[0], 131820096LL);
    ASSERT_EQ(tiling->outShape[0], 10985008LL);
    ASSERT_EQ(tiling->fullOffsets[0], 43940032LL);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_partial_middle_dimension)
{
    SliceWithAxesCompileInfo compileInfo;
    int32_t offsets[] = {1, 1};
    int32_t sizes[] = {-1, -1};
    gert::StorageShape inShape = {{4, 277875, 2, 2, 2, 2, 2}, {4, 277875, 2, 2, 2, 2, 2}};
    gert::StorageShape outShape = {{3, 277875, 1, 2, 2, 2, 2}, {3, 277875, 1, 2, 2, 2, 2}};
    gert::StorageShape indexShape = {{2}, {2}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT32, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT32, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0, 2})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_partial_last_dimension)
{
    SliceWithAxesCompileInfo compileInfo;
    int32_t offsets[] = {2};
    int32_t sizes[] = {1};
    gert::StorageShape inShape = {{9, 9, 8, 6, 2, 5, 6, 4}, {9, 9, 8, 6, 2, 5, 6, 4}};
    gert::StorageShape outShape = {{9, 9, 8, 6, 2, 5, 6, 1}, {9, 9, 8, 6, 2, 5, 6, 1}};
    gert::StorageShape indexShape = {{1}, {1}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_INT16, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT32, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT32, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_INT16, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({7})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_EQ(info.tilingKey, 8U);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_contiguous_count_above_uint32)
{
    SliceWithAxesCompileInfo compileInfo;
    int64_t offsets[] = {0, 0};
    int64_t sizes[] = {-1, -1};
    gert::StorageShape inShape = {{65536, 65536}, {65536, 65536}};
    gert::StorageShape outShape = {{65536, 65536}, {65536, 65536}};
    gert::StorageShape indexShape = {{2}, {2}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_UINT8, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_UINT8, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_EQ(info.tilingKey, 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(SliceWithAxesTilingData));
    const auto* tiling = reinterpret_cast<const SliceWithAxesTilingData*>(info.tilingData.get());
    ASSERT_EQ(tiling->rank, 1);
    ASSERT_EQ(tiling->inShape[0], 4294967296LL);
    ASSERT_EQ(tiling->outShape[0], 4294967296LL);
    ASSERT_EQ(tiling->fullOffsets[0], 0LL);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_large_input_keeps_wide_index_mte)
{
    SliceWithAxesCompileInfo compileInfo;
    int64_t offsets[] = {1};
    int64_t sizes[] = {1};
    gert::StorageShape inShape = {{65536, 65536}, {65536, 65536}};
    gert::StorageShape outShape = {{65536, 1}, {65536, 1}};
    gert::StorageShape indexShape = {{1}, {1}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_UINT8, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_UINT8, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_NE(info.tilingKey, 8U);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_small_strided_slice_keeps_mte)
{
    SliceWithAxesCompileInfo compileInfo;
    int64_t offsets[] = {2};
    int64_t sizes[] = {1};
    gert::StorageShape inShape = {{8, 8}, {8, 8}};
    gert::StorageShape outShape = {{8, 1}, {8, 1}};
    gert::StorageShape indexShape = {{1}, {1}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_UINT8, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_UINT8, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_NE(info.tilingKey, 8U);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_large_folded_stride_keeps_original_layout)
{
    SliceWithAxesCompileInfo compileInfo;
    int64_t offsets[] = {0};
    int64_t sizes[] = {1};
    gert::StorageShape inShape = {{2, 1000000000, 2}, {2, 1000000000, 2}};
    gert::StorageShape outShape = {{2, 1, 2}, {2, 1, 2}};
    gert::StorageShape indexShape = {{1}, {1}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_UINT64, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_UINT64, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({1})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_NE(info.tilingKey, 8U);
    ASSERT_GE(info.tilingDataSize, sizeof(SliceWithAxesTilingData));
    const auto* tiling = reinterpret_cast<const SliceWithAxesTilingData*>(info.tilingData.get());
    ASSERT_EQ(tiling->rank, 3);
    ASSERT_EQ(tiling->inShape[1], 1000000000LL);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_small_one_dimensional_gather_keeps_mte)
{
    SliceWithAxesCompileInfo compileInfo;
    int64_t offsets[] = {1, 1, 1};
    int64_t sizes[] = {1, 20001, 1};
    gert::StorageShape inShape = {{3, 20003, 3}, {3, 20003, 3}};
    gert::StorageShape outShape = {{1, 20001, 1}, {1, 20001, 1}};
    gert::StorageShape indexShape = {{3}, {3}};
    gert::TilingContextPara context("SliceWithAxes",
                                    {{inShape, ge::DT_INT32, ge::FORMAT_ND},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                     {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                    {{outShape, ge::DT_INT32, ge::FORMAT_ND}},
                                    {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0, 1, 2})}},
                                    &compileInfo);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(context, info));
    ASSERT_GT(info.blockNum, 0);
    ASSERT_NE(info.tilingKey, 8U);
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_folded_small_output_is_fully_covered)
{
    for (auto dtype : {ge::DT_FLOAT, ge::DT_INT32, ge::DT_UINT32, ge::DT_INT64, ge::DT_UINT64}) {
        for (int64_t width : {1, 2, 3, 4, 5, 7, 8, 9, 16}) {
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " width=" << width);
            SliceWithAxesCompileInfo compileInfo;
            int64_t offsets[] = {1};
            int64_t sizes[] = {1};
            gert::StorageShape inShape = {{4, width}, {4, width}};
            gert::StorageShape outShape = {{1, width}, {1, width}};
            gert::StorageShape indexShape = {{1}, {1}};
            gert::TilingContextPara context("SliceWithAxes",
                                            {{inShape, dtype, ge::FORMAT_ND},
                                             {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                             {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                            {{outShape, dtype, ge::FORMAT_ND}},
                                            {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0})}},
                                            &compileInfo);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            ASSERT_EQ(info.tilingKey, 0U);
            ASSERT_GE(info.tilingDataSize, sizeof(SliceWithAxesTilingData));
            const auto* tiling = reinterpret_cast<const SliceWithAxesTilingData*>(info.tilingData.get());
            ASSERT_EQ(tiling->rank, 1);
            ASSERT_EQ(tiling->inShape[0], 4 * width);
            ASSERT_EQ(tiling->outShape[0], width);
            ASSERT_EQ(tiling->fullOffsets[0], width);
            ASSERT_GT(tiling->ubFactor, 0U);
            ASSERT_GT(tiling->totalCount, 0U);
            ASSERT_GE(tiling->totalCount * tiling->ubFactor, static_cast<uint64_t>(width));
            ASSERT_LT((tiling->totalCount - 1) * tiling->ubFactor, static_cast<uint64_t>(width));
        }
    }
}

TEST_F(SliceWithAxesTilingTest, slice_with_axes_tiling_small_one_dimensional_output_is_fully_covered)
{
    for (auto dtype : {ge::DT_INT64, ge::DT_UINT64}) {
        for (int64_t width : {1, 2, 3, 4, 5}) {
            SCOPED_TRACE(::testing::Message() << "dtype=" << dtype << " width=" << width);
            SliceWithAxesCompileInfo compileInfo;
            int64_t offsets[] = {width};
            int64_t sizes[] = {width};
            gert::StorageShape inShape = {{4 * width}, {4 * width}};
            gert::StorageShape outShape = {{width}, {width}};
            gert::StorageShape indexShape = {{1}, {1}};
            gert::TilingContextPara context("SliceWithAxes",
                                            {{inShape, dtype, ge::FORMAT_ND},
                                             {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, offsets},
                                             {indexShape, ge::DT_INT64, ge::FORMAT_ND, true, sizes}},
                                            {{outShape, dtype, ge::FORMAT_ND}},
                                            {{"axes", Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>({0})}},
                                            &compileInfo);
            TilingInfo info;
            ASSERT_TRUE(ExecuteTiling(context, info));
            ASSERT_EQ(info.tilingKey, 0U);
            const auto* tiling = reinterpret_cast<const SliceWithAxesTilingData*>(info.tilingData.get());
            ASSERT_EQ(tiling->rank, 1);
            ASSERT_EQ(tiling->fullOffsets[0], width);
            ASSERT_GT(tiling->ubFactor, 0U);
            ASSERT_GT(tiling->totalCount, 0U);
            ASSERT_GE(tiling->totalCount * tiling->ubFactor, static_cast<uint64_t>(width));
            ASSERT_LT((tiling->totalCount - 1) * tiling->ubFactor, static_cast<uint64_t>(width));
        }
    }
}
