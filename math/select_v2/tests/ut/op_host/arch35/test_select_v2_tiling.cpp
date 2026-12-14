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
 * \file test_select_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/select_v2_tiling.h"
#include "atvoss/broadcast/broadcast_tiling_base.h"

using namespace std;
using namespace ge;

class SelectV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SelectV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SelectV2Tiling TearDown" << std::endl; }
};

TEST_F(SelectV2Tiling, select_v2_test_0)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape conditionShape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::StorageShape x1Shape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::StorageShape x2Shape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::StorageShape yShape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_BF16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_BF16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("SelectV2", {condition, x1, x2}, {{yShape, ge::DT_BF16, ge::FORMAT_ND}},
                                              &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

TEST_F(SelectV2Tiling, select_test_1)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape conditionShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x1Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x2Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape yShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("SelectV2", {condition, x1, x2}, {{yShape, ge::DT_UINT8, ge::FORMAT_ND}},
                                              &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

TEST_F(SelectV2Tiling, select_test_2)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape conditionShape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::StorageShape x1Shape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::StorageShape x2Shape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::StorageShape yShape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("SelectV2", {condition, x1, x2},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}}, &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

// FP8 e4m3fn shares the uint8 dag: tiling key must equal the uint8 case
TEST_F(SelectV2Tiling, select_v2_test_fp8_e4m3fn)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape conditionShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x1Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x2Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape yShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("SelectV2", {condition, x1, x2},
                                              {{yShape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}}, &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

// FP8 e5m2 shares the uint8 dag: tiling key must equal the uint8 case
TEST_F(SelectV2Tiling, select_v2_test_fp8_e5m2)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape conditionShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x1Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x2Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape yShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("SelectV2", {condition, x1, x2},
                                              {{yShape, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND}}, &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

// Cross fp8 form (e4m3fn x e5m2) rejected by the dtype consistency check before dag selection
TEST_F(SelectV2Tiling, select_v2_test_fp8_cross_form_rejected)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 245760;
    gert::StorageShape conditionShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x1Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x2Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape yShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_FLOAT8_E5M2, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("SelectV2", {condition, x1, x2},
                                              {{yShape, ge::DT_FLOAT8_E4M3FN, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
