/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class DepthToSpaceTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DepthToSpaceTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DepthToSpaceTest TearDown" << std::endl; }
};

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_nhwc)
{
    gert::StorageShape xShape = {{1, 2, 2, 4}, {1, 2, 2, 4}};
    gert::StorageShape yShape;
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{yShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 4, 4, 1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_nchw)
{
    gert::StorageShape xShape = {{1, 4, 2, 2}, {1, 4, 2, 2}};
    gert::StorageShape yShape;
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NCHW}}, {{{yShape}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NCHW"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 1, 4, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_dynamic_dim)
{
    gert::StorageShape xShape = {{1, -1, -1, 4}, {1, -1, -1, 4}};
    gert::StorageShape yShape;
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{yShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{1, -1, -1, 1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_unknown_rank)
{
    gert::StorageShape xShape = {{ge::UNKNOWN_DIM_NUM}, {ge::UNKNOWN_DIM_NUM}};
    gert::StorageShape yShape;
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{yShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    std::vector<std::vector<int64_t>> expectOutputShape = {{ge::UNKNOWN_DIM_NUM}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_block_size)
{
    gert::StorageShape xShape = {{1, 2, 2, 4}, {1, 2, 2, 4}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_mode)
{
    gert::StorageShape xShape = {{1, 2, 2, 4}, {1, 2, 2, 4}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("XXX")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_data_format)
{
    gert::StorageShape xShape = {{1, 2, 2, 4}, {1, 2, 2, 4}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NGHW"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_depth_not_divisible)
{
    gert::StorageShape xShape = {{1, 2, 2, 2}, {1, 2, 2, 2}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_rank)
{
    gert::StorageShape xShape = {{1, 2, 2}, {1, 2, 2}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// RED-3: block_size = 2^32, block_size * block_size overflows int64
TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_block_size_overflow_2p32)
{
    gert::StorageShape xShape = {{1, 4, 1, 1}, {1, 4, 1, 1}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_INT8, ge::FORMAT_NCHW}}, {{{}, ge::DT_INT8, ge::FORMAT_NCHW}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(4294967296LL)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NCHW"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// RED-3: block_size = 2^31, block_size * block_size = 2^62 does not overflow,
// but depth=4 is not divisible by 2^62
TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_block_size_2p31_depth_not_divisible)
{
    gert::StorageShape xShape = {{1, 4, 1, 1}, {1, 4, 1, 1}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_INT8, ge::FORMAT_NCHW}}, {{{}, ge::DT_INT8, ge::FORMAT_NCHW}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2147483648LL)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NCHW"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// RED-3: block_size = floor(sqrt(INT64_MAX)) + 1 = 3037000500, block_size * block_size overflows int64
TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_block_size_overflow_sqrt_int64_max_plus_1)
{
    gert::StorageShape xShape = {{1, 4, 1, 1}, {1, 4, 1, 1}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_INT8, ge::FORMAT_NCHW}}, {{{}, ge::DT_INT8, ge::FORMAT_NCHW}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(3037000500LL)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NCHW"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// RED-3: block_size = floor(sqrt(INT64_MAX)) = 3037000499, block_size * block_size does not overflow,
// but depth=4 is not divisible by the huge block_area
TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_block_size_sqrt_int64_max_depth_not_divisible)
{
    gert::StorageShape xShape = {{1, 4, 1, 1}, {1, 4, 1, 1}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_INT8, ge::FORMAT_NCHW}}, {{{}, ge::DT_INT8, ge::FORMAT_NCHW}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(3037000499LL)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NCHW"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// RED-3: NCHW H dim * block_size overflow. C=4 divisible by block_size^2=4,
// but H = INT64_MAX/2 + 1 overflows when multiplied by block_size=2
TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_nchw_h_dim_overflow)
{
    const int64_t hugeDim = 4611686018427387904LL;
    gert::StorageShape xShape = {{1, 4, hugeDim, 1}, {1, 4, hugeDim, 1}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NCHW}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NCHW}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NCHW"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}

// RED-3: NHWC H dim * block_size overflow. C=4 divisible by block_size^2=4,
// but H = INT64_MAX/2 + 1 overflows when multiplied by block_size=2
TEST_F(DepthToSpaceTest, depth_to_space_infer_shape_failed_nhwc_h_dim_overflow)
{
    const int64_t hugeDim = 4611686018427387904LL;
    gert::StorageShape xShape = {{1, hugeDim, 1, 4}, {1, hugeDim, 1, 4}};
    gert::InfershapeContextPara infershapeContextPara(
        "DepthToSpace", {{{xShape}, ge::DT_FLOAT, ge::FORMAT_NHWC}}, {{{}, ge::DT_FLOAT, ge::FORMAT_NHWC}},
        {gert::InfershapeContextPara::OpAttr("block_size", Ops::Math::AnyValue::CreateFrom<int64_t>(2)),
         gert::InfershapeContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>("DCR")),
         gert::InfershapeContextPara::OpAttr("data_format", Ops::Math::AnyValue::CreateFrom<std::string>("NHWC"))});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}
