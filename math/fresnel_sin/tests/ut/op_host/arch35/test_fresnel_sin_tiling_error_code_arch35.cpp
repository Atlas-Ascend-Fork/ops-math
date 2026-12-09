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
 * \file test_fresnel_sin_tiling_error_code_arch35.cpp
 * \brief FresnelSin arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言真实注册 tiling 回调失败时 ErrorManager raw 唯一首错：
 *   - x rank > 8（MAX_DIM_NUM）    -> EZ0012，param_name=x，incorrect_dim=9
 *   - 平台 coreNum=0（本轮整改：GetPlatformInfo 平台值改正式宏）-> EZ0026，param_name=coreNum，incorrect_value=0
 *     平台值经 TilingContextPara 的 coreNum 参数由 case_executor 写入 PlatFormInfos（SoCInfo.ai_core_cnt）。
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

struct FresnelSinCompileInfo {};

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

class FresnelSinTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FresnelSinTilingErrorCodeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "FresnelSinTilingErrorCodeTest TearDown" << std::endl; }
};

// x rank=9 超过 MAX_DIM_NUM=8 -> EZ0012（param_name=x，incorrect_dim=9；唯一首错）
TEST_F(FresnelSinTilingErrorCodeTest, fresnel_sin_tiling_error_code_rank_over_max)
{
    FresnelSinCompileInfo compileInfo;
    gert::StorageShape xShape = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::StorageShape yShape = {{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}};
    gert::TilingContextPara tilingContextPara("FresnelSin",
                                              {
                                                  {xShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {yShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo, 16, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0012", {{"param_name", "x"}, {"incorrect_dim", "9"}});
}

// 平台 coreNum=0 -> GetPlatformInfo 根因层正式上报 EZ0026（param_name=coreNum，incorrect_value=0；唯一首错）
TEST_F(FresnelSinTilingErrorCodeTest, fresnel_sin_tiling_error_code_invalid_core_num)
{
    FresnelSinCompileInfo compileInfo;
    gert::StorageShape xShape = {{8}, {8}};
    gert::StorageShape yShape = {{8}, {8}};
    // 第 6 个参数 coreNum=0
    gert::TilingContextPara tilingContextPara("FresnelSin",
                                              {
                                                  {xShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {yShape, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo, 0, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0026", {{"param_name", "coreNum"},
                                    {"incorrect_value", "0"},
                                    {"reason", "coreNum from platform info must be greater than 0"}});
}
