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
#include <string>
#include <gtest/gtest.h>
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/tanh_grad_tiling_arch35.h"

using namespace std;
using namespace ge;
using namespace optiling;

class TanhGradTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TanhGradTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TanhGradTilingTest TearDown" << std::endl; }
};

// ===== BroadcastTiling 失败 -> 内部码 EZ9999（错误码分段口径）=====
// TilingContextPara 直接注入 ubSize=0 -> tanh_grad GetPlatformInfo 查得 ubSize=0
// -> opbase DoBrodcastTiling "ubSize can not be 0" 失败 -> BroadcastTiling FAILED
// -> tanh_grad DoOpTiling 的失败分支。历史：#6104 曾把该点由 OP_LOGE（EZ9999）改为 EZ1008；
// 12-10 错误码评估认定内部 tiling 计算失败不应占用用户错误码段，本次改回 OP_LOGE（EZ9999）。
// 注：连续布局 shape 会被 DimensionCollapse 全并为一维，shapeLen 路径不可经 UT 触发。
TEST_F(TanhGradTilingTest, tanh_grad_tiling_broadcast_failed_reports_inner_error)
{
    auto& manager = ErrorManager::GetInstance();
    ASSERT_EQ(manager.Init(), 0);
    (void)manager.GetRawErrorMessages();
    gert::StorageShape shape = {{32, 32}, {32, 32}};

    TanhGradCompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "TanhGrad", {{shape, ge::DT_FLOAT16, ge::FORMAT_ND}, {shape, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {
            {shape, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {}, &compileInfo, 64, 0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    const auto errors = manager.GetRawErrorMessages();
    std::string text;
    for (const auto& err : errors) {
        std::cout << "[inner-error ut] error_id=" << err.error_id << " message=" << err.error_message << std::endl;
        text += std::string(err.error_id) + " " + err.error_message + "\n";
    }
    EXPECT_NE(text.find("EZ9999"), std::string::npos) << text;
    EXPECT_EQ(text.find("EZ1008"), std::string::npos) << text;
    EXPECT_NE(text.find("BroadcastTiling failed"), std::string::npos) << text;
}

TEST_F(TanhGradTilingTest, tanh_grad_tiling_test_001)
{
    gert::StorageShape shape = {{32, 32}, {32, 32}};

    TanhGradCompileInfo compileInfo = {64, 253952};

    gert::TilingContextPara tilingContextPara(
        "TanhGrad", {{shape, ge::DT_FLOAT16, ge::FORMAT_ND}, {shape, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {
            {shape, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        &compileInfo);
    uint64_t expectTilingKey = 100000001000100;
    string expectTilingData = "1 21760 1 1024 1 1 0 1 21760 1024 0 0 0 0 0 0 0 1024 0 0 0 0 0 0 0 1024 0 0 0 0 0 0 0 1 "
                              "0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}
