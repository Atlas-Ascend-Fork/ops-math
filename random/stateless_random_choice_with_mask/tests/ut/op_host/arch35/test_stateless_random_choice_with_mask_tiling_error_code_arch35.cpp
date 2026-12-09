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
 * \file test_stateless_random_choice_with_mask_tiling_error_code_arch35.cpp
 * \brief StatelessRandomChoiceWithMask arch35 tiling 错误码负向 UT：平台 coreNum/ubSize 非法时 EZ0027 正式首报
 */

#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

namespace {

// dummy compile info（TilingParse 不参与 tiling 执行，仅为 faker 提供非空占位）
static void* DummyCompileInfo()
{
    static int unused = 0;
    return &unused;
}

} // namespace

static void ExpectSingleRawError(const std::string& expectCode, const std::map<std::string, std::string>& expectArgs)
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

static void ClearErrorManagerQueue()
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
}

#include "../../../../op_host/arch35/stateless_random_choice_with_mask_simt_tiling.h"

class StatelessRandomChoiceWithMaskTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessRandomChoiceWithMaskTilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase()
    {
        std::cout << "StatelessRandomChoiceWithMaskTilingErrorCodeTest TearDown" << std::endl;
    }
};

// 平台 coreNum = 0（TilingContextPara coreNum 注入 PlatformInfo）-> GetPlatformInfo 根因层
// 正式上报 EZ0027（param_names=coreNum, ubSize; incorrect_values=0, xx）
TEST_F(StatelessRandomChoiceWithMaskTilingErrorCodeTest,
       stateless_random_choice_with_mask_tiling_error_code_invalid_platform)
{
    ClearErrorManagerQueue();
    optiling::StatelessRandomChoiceWithMaskCompileInfo compileInfo = {64, 196608};
    gert::StorageShape xShape = {{1}, {1}};
    gert::StorageShape countShape = {{1}, {1}};
    gert::StorageShape seedShape = {{1}, {1}};
    gert::StorageShape offsetShape = {{1}, {1}};
    gert::StorageShape yShape = {{1, 1}, {1, 1}};
    gert::StorageShape maskShape = {{1}, {1}};

    vector<int32_t> countValue = {20};
    vector<int64_t> seedValue = {12};
    vector<int64_t> offsetValue = {22};

    gert::TilingContextPara tilingContextPara(
        "StatelessRandomChoiceWithMask",
        {{xShape, ge::DT_BOOL, ge::FORMAT_ND},
         {countShape, ge::DT_INT32, ge::FORMAT_ND, true, countValue.data()},
         {seedShape, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
         {offsetShape, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()}},
        {{yShape, ge::DT_INT32, ge::FORMAT_ND}, {maskShape, ge::DT_BOOL, ge::FORMAT_ND}}, &compileInfo, 0U, 262144U);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    const auto items = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(items.size(), 1U);
    EXPECT_EQ(items[0].error_id, "EZ0027");
    ASSERT_EQ(items[0].args_map.count("param_names"), 1U);
    EXPECT_EQ(items[0].args_map.at("param_names"), "coreNum, ubSize");
    ASSERT_EQ(items[0].args_map.count("incorrect_values"), 1U);
    // coreNum=0，ubSize 为平台查询值减去 DCACHE_SIZE 后的结果，只断言以 "0, " 开头
    EXPECT_EQ(items[0].args_map.at("incorrect_values").compare(0, 3, "0, "), 0);
    ASSERT_EQ(items[0].args_map.count("reason"), 1U);
    EXPECT_EQ(items[0].args_map.at("reason"), "coreNum and ubSize (bytes) must be greater than 0");
}
