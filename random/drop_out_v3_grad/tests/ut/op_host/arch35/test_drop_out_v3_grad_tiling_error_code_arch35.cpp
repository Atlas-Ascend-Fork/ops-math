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
 * \file test_drop_out_v3_grad_tiling_error_code_arch35.cpp
 * \brief DropOutV3Grad arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言 ErrorManager raw 唯一首错与精确字段：
 *   - Tiling 回调：grad_y dtype 非法 -> EZ0020（param_name=input tensor grad_y）
 *   - 本轮整改的 TilingParse 回调（TilingPrepareForDropOutV3Grad，平台 coreNum/ubSize -> EZ0026）未在本文件覆盖；
 *     TilingParse 回调可经 gert::DefaultOpImplSpaceRegistryV2 取 tiling_parse 真实触发，
 *     同类写法见 test_stateless_bernoulli_tiling_error_code_arch35.cpp。
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "graph/utils/type_utils.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

namespace {

// ErrorManager 是进程级队列；GetRawErrorMessages 取走并清空，用例开始前先排空
void ClearErrorManagerQueue()
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
}

void ExpectSingleRawError(const std::string& expectCode, const std::map<std::string, std::string>& expectArgs)
{
    const auto items = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(items.size(), 1U) << "one fault must produce exactly one ErrorManager first error";
    EXPECT_EQ(items[0].error_id, expectCode);
    EXPECT_EQ(items[0].args_map.size(), expectArgs.size());
    for (const auto& kv : expectArgs) {
        ASSERT_EQ(items[0].args_map.count(kv.first), 1U) << "missing key " << kv.first;
        EXPECT_EQ(items[0].args_map.at(kv.first), kv.second) << "mismatched key " << kv.first;
    }
}

} // namespace

#include "../../../../op_host/arch35/drop_out_v3_grad_tiling.h"

class DropOutV3GradTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DropOutV3GradTilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DropOutV3GradTilingErrorCodeTest TearDown" << std::endl; }
};

// grad_y dtype = DT_INT32（支持集 float32/float16/bfloat16 之外）-> EZ0020 唯一首错
TEST_F(DropOutV3GradTilingErrorCodeTest, drop_out_v3_grad_tiling_error_code_invalid_grad_y_dtype)
{
    ClearErrorManagerQueue();
    optiling::DropOutV3GradCompileInfo compileInfo = {64, 0, 262144};
    gert::TilingContextPara::TensorDescription grad_y({{256}, {256}}, ge::DT_INT32, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription mask({{32}, {32}}, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription scale({{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription grad_x({{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND);
    gert::TilingContextPara para("DropOutV3Grad", {grad_y, mask, scale}, {grad_x}, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
    ExpectSingleRawError("EZ0020", {{"op_name", "DropOutV3Grad"},
                                    {"param_name", "input tensor grad_y"},
                                    {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_INT32)},
                                    {"reason", "grad_y dtype only supports float32, float16, bfloat16"}});
}
