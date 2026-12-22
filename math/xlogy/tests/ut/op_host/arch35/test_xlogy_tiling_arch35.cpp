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
 * \file test_xlogy_tiling_arch35.cpp
 * \brief Xlogy tiling ut：覆盖输入dtype一致性校验与高维广播，以及正常shape的tiling执行
 */

#include "../../../../op_host/arch35/xlogy_tiling_arch35.h"
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"

namespace {
namespace errmsg_test {
inline void ClearErrorMessages() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

inline void ExpectFirstError(const std::string& expectedCode, const std::map<std::string, std::string>& expectedArgs)
{
    auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_FALSE(errors.empty());
    EXPECT_EQ(errors.front().error_id, expectedCode);
    for (const auto& expected : expectedArgs) {
        const auto actual = errors.front().args_map.find(expected.first);
        ASSERT_NE(actual, errors.front().args_map.end());
        EXPECT_EQ(actual->second, expected.second);
    }
}
} // namespace errmsg_test
} // namespace

using namespace std;

class XlogyTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "XlogyTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "XlogyTilingTest TearDown" << std::endl; }
};

// 正常用例：fp16 同dtype、4维，tiling执行成功
TEST_F(XlogyTilingTest, test_tiling_fp16_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlogy",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);
    TilingInfo tilingInfo;
    auto ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
}

// 正常用例：fp32 广播shape（x1为{4,2}，x2为{2}），tiling执行成功
TEST_F(XlogyTilingTest, test_tiling_fp32_broadcast_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlogy",
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 2}, {4, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);
    TilingInfo tilingInfo;
    auto ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
}

// 正常用例：bf16 8维，tiling执行成功
TEST_F(XlogyTilingTest, test_tiling_bf16_rank8_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{2, 3, 4, 5, 6, 7, 8, 2}, {2, 3, 4, 5, 6, 7, 8, 2}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6, 7, 8, 1}, {2, 3, 4, 5, 6, 7, 8, 1}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            {{{2, 3, 4, 5, 6, 7, 8, 2}, {2, 3, 4, 5, 6, 7, 8, 2}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    auto ret = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_TRUE(ret);
}

TEST_F(XlogyTilingTest, test_tiling_rank8_adjacent_merge_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{2, 3, 2, 3, 2, 3, 2, 3}, {2, 3, 2, 3, 2, 3, 2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3, 2, 3, 2, 3, 2, 3}, {2, 3, 2, 3, 2, 3, 2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(XlogyTilingData<4>));
    const auto* data = reinterpret_cast<const XlogyTilingData<4>*>(tilingInfo.tilingData.get());
    EXPECT_EQ(data->rank, 2);
    const std::vector<int64_t> expectedShape = {1, 1, 216, 6};
    const std::vector<int64_t> expectedOtherShape = {1, 1, 1, 6};
    for (size_t d = 0; d < expectedShape.size(); ++d) {
        EXPECT_EQ(data->max_bro_shape[d], expectedShape[d]);
        EXPECT_EQ(data->input_shapes[0][d], expectedShape[d]);
        EXPECT_EQ(data->input_shapes[1][d], expectedOtherShape[d]);
        EXPECT_EQ(data->output_shapes[0][d], expectedShape[d]);
    }
    EXPECT_EQ(data->input_strides[1][2], 0);
    EXPECT_EQ(data->input_strides[1][3], 1);
}

TEST_F(XlogyTilingTest, test_tiling_rank8_broadcast_change_not_merged)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{2, 1, 2, 1, 2, 1, 2, 1}, {2, 1, 2, 1, 2, 1, 2, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 2, 1, 2, 1, 2, 1, 2}, {1, 2, 1, 2, 1, 2, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(XlogyTilingData<8>));
    const auto* data = reinterpret_cast<const XlogyTilingData<8>*>(tilingInfo.tilingData.get());
    EXPECT_EQ(data->rank, 8);
    for (size_t d = 0; d < 8; ++d) {
        EXPECT_EQ(data->max_bro_shape[d], 2);
        EXPECT_EQ(data->input_shapes[0][d], d % 2 == 0 ? 2 : 1);
        EXPECT_EQ(data->input_shapes[1][d], d % 2 == 0 ? 1 : 2);
        EXPECT_EQ(data->output_shapes[0][d], 2);
    }
}

TEST_F(XlogyTilingTest, test_tiling_rank10_broadcast_change_not_merged)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{2, 1, 2, 1, 2, 1, 2, 1, 2, 1}, {2, 1, 2, 1, 2, 1, 2, 1, 2, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 2, 1, 2, 1, 2, 1, 2, 1, 2}, {1, 2, 1, 2, 1, 2, 1, 2, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(XlogyTilingData<gert::Shape::kMaxDimNum>));
    const auto* data = reinterpret_cast<const XlogyTilingData<gert::Shape::kMaxDimNum>*>(tilingInfo.tilingData.get());
    EXPECT_EQ(data->rank, 10);
}

// 输入dtype不一致：x1为FP16、x2为FP32，tiling失败
TEST_F(XlogyTilingTest, test_tiling_dtype_mismatch_failed)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlogy",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 输入dtype不一致：x1为BF16、x2为FP16，tiling失败
TEST_F(XlogyTilingTest, test_tiling_dtype_mismatch_bf16_failed)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlogy",
                                              {
                                                  {{{8, 4}, {8, 4}}, ge::DT_BF16, ge::FORMAT_ND},
                                                  {{{8, 4}, {8, 4}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 4}, {8, 4}}, ge::DT_BF16, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(XlogyTilingTest, test_tiling_rank9_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{2, 3, 4, 5, 6, 7, 8, 2, 2}, {2, 3, 4, 5, 6, 7, 8, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 3, 4, 5, 6, 7, 8, 2, 2}, {2, 3, 4, 5, 6, 7, 8, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3, 4, 5, 6, 7, 8, 2, 2}, {2, 3, 4, 5, 6, 7, 8, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(XlogyTilingTest, test_tiling_rank9_broadcast_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{2, 3, 4, 5, 6, 7, 8, 2, 2}, {2, 3, 4, 5, 6, 7, 8, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 3, 4, 5, 6, 7, 8, 2, 2}, {2, 3, 4, 5, 6, 7, 8, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(XlogyTilingTest, test_tiling_rank9_singleton_success)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlogy",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// 不支持dtype：x1/x2为INT32，tiling失败
TEST_F(XlogyTilingTest, test_tiling_unsupported_dtype_failed)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlogy",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// Negative cases: assert the first structured error id reported by error_manager.

TEST_F(XlogyTilingTest, errmsg_x1_dtype_unsupported_ez0020)
{
    optiling::XlogyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlogy",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {}, &compileInfo);
    errmsg_test::ClearErrorMessages();
    TilingInfo tilingInfo;
    ASSERT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    errmsg_test::ExpectFirstError("EZ0020", {{"param_name", "x1"},
                                             {"op_name", "Xlogy"},
                                             {"incorrect_dtype", "DT_INT32"},
                                             {"reason", "x1 only supports DT_FLOAT, DT_FLOAT16 and DT_BF16"}});
}
