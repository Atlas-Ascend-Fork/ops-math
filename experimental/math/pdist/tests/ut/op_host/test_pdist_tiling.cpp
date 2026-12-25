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
#include <cmath>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "any_value.h"
#include "../../../op_kernel/pdist_tiling_data.h"

using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "Pdist";

struct PdistCompileInfo {};

class PdistTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "PdistTilingTest SetUp." << endl; }
    static void TearDownTestCase() { cout << "PdistTilingTest TearDown." << endl; }
};

static bool RunTilingTest(std::initializer_list<int64_t> xDims, ge::DataType dtype,
                          std::initializer_list<int64_t> yDims, float pValue)
{
    PdistCompileInfo compileInfo{};
    gert::StorageShape xShape = {xDims, xDims};
    gert::StorageShape yShape = {yDims, yDims};

    std::vector<gert::TilingContextPara::TensorDescription> inputs({{xShape, dtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputs({{yShape, dtype, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back({"p", Ops::Math::AnyValue::CreateFrom<float>(pValue)});

    gert::TilingContextPara para(OP_NAME, inputs, outputs, attrs, &compileInfo, 24, 196608, 4096);
    TilingInfo tilingInfo;
    return ExecuteTiling(para, tilingInfo);
}

TEST_F(PdistTilingTest, fp32_p2_basic) { EXPECT_TRUE(RunTilingTest({4, 8}, ge::DT_FLOAT, {6}, 2.0f)); }

TEST_F(PdistTilingTest, fp32_p0_hamming) { EXPECT_TRUE(RunTilingTest({5, 16}, ge::DT_FLOAT, {10}, 0.0f)); }

TEST_F(PdistTilingTest, fp32_pinf_chebyshev)
{
    EXPECT_TRUE(RunTilingTest({3, 32}, ge::DT_FLOAT, {3}, std::numeric_limits<float>::infinity()));
}

TEST_F(PdistTilingTest, fp16_p1_manhattan) { EXPECT_TRUE(RunTilingTest({6, 4}, ge::DT_FLOAT16, {15}, 1.0f)); }

TEST_F(PdistTilingTest, fp32_large_N) { EXPECT_TRUE(RunTilingTest({100, 32}, ge::DT_FLOAT, {4950}, 2.0f)); }

TEST_F(PdistTilingTest, fp32_N2_minimum) { EXPECT_TRUE(RunTilingTest({2, 1}, ge::DT_FLOAT, {1}, 2.0f)); }

TEST_F(PdistTilingTest, fp16_p2_basic) { EXPECT_TRUE(RunTilingTest({4, 8}, ge::DT_FLOAT16, {6}, 2.0f)); }

TEST_F(PdistTilingTest, fp32_p05_fractional) { EXPECT_TRUE(RunTilingTest({5, 16}, ge::DT_FLOAT, {10}, 0.5f)); }

TEST_F(PdistTilingTest, rejects_non_2d_and_invalid_p_and_dtype)
{
    EXPECT_FALSE(RunTilingTest({16}, ge::DT_FLOAT, {0}, 2.0f));
    EXPECT_FALSE(RunTilingTest({4, 8}, ge::DT_FLOAT, {6}, -1.0f));
    EXPECT_FALSE(RunTilingTest({4, 8}, ge::DT_FLOAT, {6}, std::numeric_limits<float>::quiet_NaN()));
    EXPECT_FALSE(RunTilingTest({4, 8}, ge::DT_INT32, {6}, 2.0f));
}

TEST_F(PdistTilingTest, ub_loop_aligned_to_64_for_mask_ops)
{
    PdistCompileInfo compileInfo{};
    gert::StorageShape xShape = {{8000, 128}, {8000, 128}};
    gert::StorageShape yShape = {{31996000}, {31996000}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs({{xShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::TensorDescription> outputs({{yShape, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<gert::TilingContextPara::OpAttr> attrs;
    attrs.push_back({"p", Ops::Math::AnyValue::CreateFrom<float>(3.0f)});
    gert::TilingContextPara para(OP_NAME, inputs, outputs, attrs, &compileInfo, 24, 196608, 4096);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    ASSERT_NE(tilingInfo.tilingData, nullptr);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(PdistTilingData));
    const auto* tilingData = reinterpret_cast<const PdistTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->ubTensorEachLoop % 64U, 0U);
    EXPECT_GE(tilingData->reduceBufSize, 32U);
    EXPECT_EQ(tilingData->reduceBufSize % 32U, 0U);
    EXPECT_EQ(tilingData->computeNum, 31996000ULL);
}
