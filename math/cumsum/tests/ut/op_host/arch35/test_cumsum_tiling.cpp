/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/cumsum_tiling.h"

using namespace std;
using namespace ge;

class CumsumTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

TEST_F(CumsumTiling, Cumsum_test_tiling_001)
{
    optiling::CumsumCompileInfo compileInfo = {64, 253952, 0, 0, 1, 1, 0, 8, 0, 262144};
    int32_t axis = 0;

    gert::TilingContextPara tilingContextPara(
        "Cumsum",
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
        },
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1001;
    string expectTilingData =
        "1 2 1 4294967297 1090715534753793 35184372088832 0 0 0 0 4294967297 1 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 1 0 2 1 0 "
        "1 "
        "0 0 1 1 0 0 1 2 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
        "0 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
        "0 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CumsumTiling, Cumsum_test_tiling_uint8_workspace)
{
    optiling::CumsumCompileInfo compileInfo = {64, 253952, 0, 0, 1, 1, 0, 32, 256, 256};
    int32_t axis = 0;

    gert::TilingContextPara tilingContextPara(
        "Cumsum",
        {
            {{{2}, {2}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
        },
        {
            {{{2}, {2}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 11001, std::vector<size_t>{0});
}

TEST_F(CumsumTiling, Cumsum_test_tiling_integer_empty_tensor)
{
    optiling::CumsumCompileInfo compileInfo = {56, 253952, 0, 0, 1, 1, 0, 32, 256, 256};
    const std::vector<int32_t> axes = {0, 3, 5};
    const std::vector<ge::DataType> dtypes = {ge::DT_INT32, ge::DT_INT64, ge::DT_UINT8};

    for (ge::DataType dtype : dtypes) {
        for (int32_t axis : axes) {
            SCOPED_TRACE("dtype=" + std::to_string(static_cast<int32_t>(dtype)) + ", axis=" + std::to_string(axis));
            gert::TilingContextPara tilingContextPara(
                "Cumsum",
                {
                    {{{1, 2, 3, 0, 4, 5}, {1, 2, 3, 0, 4, 5}}, dtype, ge::FORMAT_ND},
                    {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
                },
                {
                    {{{1, 2, 3, 0, 4, 5}, {1, 2, 3, 0, 4, 5}}, dtype, ge::FORMAT_ND},
                },
                {
                    gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
                    gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
                },
                &compileInfo);

            TilingInfo tilingInfo;
            ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
            EXPECT_EQ(tilingInfo.tilingKey, 11003);
            EXPECT_EQ(tilingInfo.blockNum, 1);
            ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
            EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
        }
    }
}

namespace {
gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dimensions)
{
    gert::StorageShape shape;
    auto& originShape = shape.MutableOriginShape();
    auto& storageShape = shape.MutableStorageShape();
    originShape.SetDimNum(dimensions.size());
    storageShape.SetDimNum(dimensions.size());
    for (size_t i = 0; i < dimensions.size(); ++i) {
        originShape.SetDim(i, dimensions[i]);
        storageShape.SetDim(i, dimensions[i]);
    }
    return shape;
}

TilingInfo RunCumsumTiling(const std::vector<int64_t>& shape, ge::DataType dtype, int32_t axis, bool exclusive = false,
                           bool reverse = false, uint64_t sysWorkspaceSize = 0, bool expectSuccess = true)
{
    optiling::CumsumCompileInfo compileInfo = {64, 253952, 0, 0, 1, 1, 0, 32, 256, 256, sysWorkspaceSize};
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {
        {MakeStorageShape(shape), dtype, ge::FORMAT_ND},
        {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
    };
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        {MakeStorageShape(shape), dtype, ge::FORMAT_ND},
    };
    gert::TilingContextPara tilingContextPara(
        "Cumsum", inputs, outputs,
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(exclusive)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(reverse)),
        },
        &compileInfo);

    TilingInfo tilingInfo;
    EXPECT_EQ(ExecuteTiling(tilingContextPara, tilingInfo), expectSuccess);
    return tilingInfo;
}
} // namespace

TEST_F(CumsumTiling, Cumsum_fp16_long_r_uses_promoted_workspace)
{
    constexpr uint64_t sysWorkspaceSize = 16777216; // 16MB，镜像 GetLibApiWorkSpaceSize 真实量级
    for (int64_t r : {4095, 8192, 16384, 65535}) {
        SCOPED_TRACE("r=" + std::to_string(r));
        TilingInfo tilingInfo = RunCumsumTiling({r}, ge::DT_FLOAT16, 0, false, false, sysWorkspaceSize);
        EXPECT_TRUE(tilingInfo.tilingKey == 1101 || tilingInfo.tilingKey == 1102);
        EXPECT_GT(tilingInfo.blockNum, 1U);
        ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
        // sysWorkspace + userWorkspace 合并生效：总量须严格大于系统份额，且 256 对齐
        EXPECT_GT(tilingInfo.workspaceSizes[0], sysWorkspaceSize);
        EXPECT_EQ(tilingInfo.workspaceSizes[0] % 256U, 0U);
    }
}

TEST_F(CumsumTiling, Cumsum_fp16_core_ss_oneway_n_borrow_uses_promoted_workspace)
{
    TilingInfo tilingInfo = RunCumsumTiling({4095, 128}, ge::DT_FLOAT16, 0, true, true);
    EXPECT_EQ(tilingInfo.tilingKey, 1101U);
    EXPECT_GT(tilingInfo.blockNum, 1U);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_GT(tilingInfo.workspaceSizes[0], 0U);
}

TEST_F(CumsumTiling, Cumsum_fp16_promoted_workspace_size_overflow_rejected)
{
    constexpr uint64_t sysWorkspaceSize = std::numeric_limits<uint64_t>::max();
    // sysWorkspace + userWorkspace 溢出校验：DoTiling 须整体失败拒绝（tilingInfo 失败哨兵不作断言）
    RunCumsumTiling({8192}, ge::DT_FLOAT16, 0, false, false, sysWorkspaceSize, false);
}

TEST_F(CumsumTiling, Cumsum_fp32_core_ss_preserves_zero_workspace)
{
    // 逐档锚定实际路由（4095 单核 1002；8192/16384/65535 多核 1101/1102），
    // 防止路由漂移后"零 workspace"断言退化为空转；fp32 在任何 key 下都不申请 promoted workspace
    const std::vector<std::pair<int64_t, uint64_t>> rAndKeys = {
        {4095, 1002}, {8192, 1101}, {16384, 1101}, {65535, 1102}};
    for (const auto& rAndKey : rAndKeys) {
        SCOPED_TRACE("r=" + std::to_string(rAndKey.first));
        TilingInfo tilingInfo = RunCumsumTiling({rAndKey.first}, ge::DT_FLOAT, 0);
        EXPECT_EQ(tilingInfo.tilingKey, rAndKey.second);
        ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
        EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
    }
}
