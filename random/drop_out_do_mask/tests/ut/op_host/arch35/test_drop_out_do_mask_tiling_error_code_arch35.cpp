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
 * \file test_drop_out_do_mask_tiling_error_code_arch35.cpp
 * \brief DropOutDoMask arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言 ErrorManager raw 唯一首错与精确字段：
 *   - Tiling 回调：x dtype 非法 -> EZ0020（param_name=input tensor x）
 *   - 本轮整改的 TilingParse 回调（TilingPrepareForDropOutDoMask，平台 coreNum/ubSize -> EZ0026）未在本文件覆盖；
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

#include "../../../../op_host/arch35/drop_out_do_mask_tiling.h"

class DropOutDoMaskTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DropOutDoMaskTilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DropOutDoMaskTilingErrorCodeTest TearDown" << std::endl; }
};

// x dtype = DT_INT32（支持集 float32/float16/bfloat16 之外）-> EZ0020 唯一首错
TEST_F(DropOutDoMaskTilingErrorCodeTest, drop_out_do_mask_tiling_error_code_invalid_x_dtype)
{
    ClearErrorManagerQueue();
    optiling::DropOutDoMaskCompileInfo compileInfo = {64, 0, 262144};
    gert::TilingContextPara::TensorDescription x({{4, 16}, {4, 16}}, ge::DT_INT32, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription mask({{64}, {64}}, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription keepProb({{1}, {1}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription y({{4, 16}, {4, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara para("DropOutDoMask", {x, mask, keepProb}, {y}, &compileInfo);
    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
    ExpectSingleRawError("EZ0020", {{"op_name", "DropOutDoMask"},
                                    {"param_name", "input tensor x"},
                                    {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_INT32)},
                                    {"reason", "x dtype only supports float32, float16, bfloat16"}});
}
