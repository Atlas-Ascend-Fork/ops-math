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
 * \file test_ball_query_tiling_error_code_arch35.cpp
 * \brief BallQuery arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言真实注册 tiling 回调失败时 ErrorManager raw 唯一首错：
 *   - xyz 非 (B, 3, N) 布局      -> EZ0009，param_name=xyz
 *   - xyz/center_xyz 批数不匹配  -> EZ0010，param_names=xyz, center_xyz
 * 本轮整改（外层 GetPlatformInfo/ValidateInputs/GetWorkspaceSize 去重透传）后，
 * tiling 回调错误路径无泛化内部码(E9系)重复上报。
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {

struct BallQueryCompileInfo {};

void ClearErrorManagerQueue()
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

void ExpectSingleRawError(const std::string& expectCode, const std::map<std::string, std::string>& expectArgs)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), expectCode);
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    for (const auto& kv : expectArgs) {
        EXPECT_EQ(actual.at(kv.first), kv.second);
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

std::vector<gert::TilingContextPara::OpAttr> MakeBallQueryAttrs(float minRadius, float maxRadius, int64_t sampleNum)
{
    return {
        gert::TilingContextPara::OpAttr("min_radius", Ops::Math::AnyValue::CreateFrom<float>(minRadius)),
        gert::TilingContextPara::OpAttr("max_radius", Ops::Math::AnyValue::CreateFrom<float>(maxRadius)),
        gert::TilingContextPara::OpAttr("sample_num", Ops::Math::AnyValue::CreateFrom<int64_t>(sampleNum)),
    };
}

} // namespace

class BallQueryTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BallQueryTilingErrorCodeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "BallQueryTilingErrorCodeTest TearDown" << std::endl; }
};

// xyz (B,N,3) 第二维应为 3：传入 (5,15,3) -> EZ0009（param_name=xyz；唯一首错）
TEST_F(BallQueryTilingErrorCodeTest, ball_query_tiling_error_code_xyz_invalid_layout)
{
    BallQueryCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "BallQuery",
        {
            {{{5, 15, 3}, {5, 15, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}, // xyz：dim1=15 != 3
            {{{20, 5, 3}, {20, 5, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}, // center_xyz (M,B,3)
        },
        {
            {{{20, 5, 4}, {20, 5, 4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        MakeBallQueryAttrs(0.1f, 0.2f, 4), &compileInfo, 64, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0009", {{"param_name", "xyz"}});
}

// xyz B=5 与 center_xyz B=6 批数不匹配 -> EZ0010（param_names=xyz, center_xyz；唯一首错）
TEST_F(BallQueryTilingErrorCodeTest, ball_query_tiling_error_code_batch_mismatch)
{
    BallQueryCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara(
        "BallQuery",
        {
            {{{5, 3, 100}, {5, 3, 100}}, ge::DT_FLOAT, ge::FORMAT_ND}, // xyz (B,3,N)
            {{{20, 6, 3}, {20, 6, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},   // center_xyz B=6 != 5
        },
        {
            {{{20, 6, 4}, {20, 6, 4}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        MakeBallQueryAttrs(0.1f, 0.2f, 4), &compileInfo, 64, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0010", {{"param_names", "xyz, center_xyz"}});
}
