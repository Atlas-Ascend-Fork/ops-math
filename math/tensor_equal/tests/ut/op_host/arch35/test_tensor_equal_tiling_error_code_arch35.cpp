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
 * \file test_tensor_equal_tiling_error_code_arch35.cpp
 * \brief TensorEqual arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言 ErrorManager raw 唯一首错与精确字段：
 *   - Tiling 回调：compileInfo.ubSizePlatForm=0 -> GetPlatformInfo（#7477 既有）上报 EZ1008，
 *     opName=TensorEqual，reason 含 actual=0/expected>0
 *   - TilingParse 回调（TilingPrepare4TensorEqual，平台 ubSize -> EZ0026）的整改点：TilingParse 回调的注册符号
 *     在 tiling UT 编译目标（math_op_tiling_ut_cases_obj）的 include 路径内不可达（缺少
 *     base/registry/op_impl_space_registry_v2.h），本文件不覆盖，以构建验证 + 处置台账 check 复扫核验
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "err_mgr.h"
#include "../../../../op_host/arch35/tensor_equal_tiling_arch35.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

namespace {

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

} // namespace

class TensorEqualTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TensorEqualTilingErrorCodeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "TensorEqualTilingErrorCodeTest TearDown" << std::endl; }
};

// compileInfo.ubSizePlatForm=0：GetPlatformInfo（与 TilingPrepare4TensorEqual 同根因，本轮对齐
// EZ1008 上报）拒绝 -> EZ1008（opName=TensorEqual，reason 含 actual=0 与 expected>0；唯一首错）
TEST_F(TensorEqualTilingErrorCodeTest, tensor_equal_tiling_error_code_invalid_ub_size)
{
    optiling::TensorEqualCompileInfo compileInfo = {64, 0};
    gert::TilingContextPara tilingContextPara("TensorEqual",
                                              {
                                                  {{{12, 12}, {12, 12}}, ge::DT_INT64, ge::FORMAT_ND},
                                                  {{{12, 12}, {12, 12}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1}, {1}}, ge::DT_BOOL, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), "EZ1008");
    std::map<std::string, std::string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    EXPECT_EQ(actual.at("opName"), "TensorEqual");
    EXPECT_NE(actual.at("reason").find("actual=0"), std::string::npos);
    EXPECT_NE(actual.at("reason").find("expected>0"), std::string::npos);
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}
