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
 * \file test_random_standard_normal_v2_tiling_error_code_arch35.cpp
 * \brief RandomStandardNormalV2 arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言 ErrorManager raw 唯一首错与精确字段：
 *   - Tiling 回调：shape 输入 dimNum=2（规则要求 1 维）-> 共享 CheckTensor 上报 EZ0012（param_name=input_0）
 *   - TilingParse 回调（TilingPrepare4RandomStandardNormalV2Tiling，平台 totalCoreNum -> EZ0027）的整改点：
 *     TilingParse 回调的注册符号在 tiling UT 编译目标（math_op_tiling_ut_cases_obj）的 include 路径内不可达
 *     （缺少 base/registry/op_impl_space_registry_v2.h），本文件不覆盖，以构建验证 + 处置台账 check 复扫核验
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

namespace {

// random_common 主流程外层聚合日志已按去重口径改为 OP_LOGE_WITHOUT_REPORT（仅 PLOG 不进
// ErrorManager），负向路径为唯一首错（1 条正式码）。
void ExpectFormalFirstError(const std::string& expectCode, const std::map<std::string, std::string>& expectArgs)
{
    const auto items = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(items.size(), 1U) << "expected unique formal first error after outer dedup";
    EXPECT_EQ(items[0].error_id, expectCode);
    EXPECT_EQ(items[0].args_map.size(), expectArgs.size());
    for (const auto& kv : expectArgs) {
        ASSERT_EQ(items[0].args_map.count(kv.first), 1U) << "missing key " << kv.first;
        EXPECT_EQ(items[0].args_map.at(kv.first), kv.second) << "mismatched key " << kv.first;
    }
}

void ClearErrorManagerQueue()
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
}

} // namespace
#include "../../../../op_host/arch35/random_standard_normal_v2_tiling_arch35.h"

class RandomStandardNormalV2TilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RandomStandardNormalV2TilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RandomStandardNormalV2TilingErrorCodeTest TearDown" << std::endl; }
};

// shape 输入 dimNum=2（inputCheckRules 规则要求 1 维）-> 共享 CheckTensor 正式上报 EZ0012 唯一首错
TEST_F(RandomStandardNormalV2TilingErrorCodeTest, random_standard_normal_v2_tiling_error_code_invalid_shape_dim_num)
{
    ClearErrorManagerQueue();
    optiling::RandomStandardNormalV2CompileInfo compileInfo = {64, 196608};
    gert::StorageShape shapeShape = {{32, 512}, {32, 512}};
    gert::StorageShape offsetShape = {{1}, {1}};
    gert::StorageShape outShape = {{32, 512}, {32, 512}};
    auto seed = Ops::Math::AnyValue::CreateFrom<int64_t>(10);
    auto seed2 = Ops::Math::AnyValue::CreateFrom<int64_t>(5);
    auto dtype = Ops::Math::AnyValue::CreateFrom<int64_t>(0);

    vector<int32_t> shapeValue = {32, 512};
    vector<int64_t> offsetValue = {0};

    gert::TilingContextPara tilingContextPara(
        "RandomStandardNormalV2",
        {{shapeShape, ge::DT_INT32, ge::FORMAT_ND, true, shapeValue.data()},
         {offsetShape, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()}},
        {{outShape, ge::DT_FLOAT, ge::FORMAT_ND}, {offsetShape, ge::DT_INT64, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dtype", dtype), gert::TilingContextPara::OpAttr("seed", seed),
         gert::TilingContextPara::OpAttr("seed2", seed2)},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError("EZ0012", {{"op_name", "RandomStandardNormalV2"},
                                      {"param_name", "input_0"},
                                      {"incorrect_dim", "2"},
                                      {"reason", "dim num not in allowed set [1]"}});
}
