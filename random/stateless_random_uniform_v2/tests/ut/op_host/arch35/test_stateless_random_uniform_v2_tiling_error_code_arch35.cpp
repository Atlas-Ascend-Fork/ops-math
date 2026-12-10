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
 * \file test_stateless_random_uniform_v2_tiling_error_code_arch35.cpp
 * \brief StatelessRandomUniformV2 arch35 tiling 错误码负向 UT：平台 coreNum/ubSize 非法时 EZ0026 正式首报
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

#include "../../../../op_host/arch35/stateless_random_uniform_v2_tiling_arch35.h"

class StatelessRandomUniformV2TilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessRandomUniformV2TilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessRandomUniformV2TilingErrorCodeTest TearDown" << std::endl; }
};

// 平台 aivNum = 0 -> GetPlatformInfo 根因层正式上报 EZ0026（param_name=coreNum, incorrect_value=0）
TEST_F(StatelessRandomUniformV2TilingErrorCodeTest, stateless_random_uniform_v2_tiling_error_code_invalid_core_num)
{
    ClearErrorManagerQueue();
    optiling::StatelessRandomUniformV2CompileInfo compileInfo = {0, 196608};
    vector<uint64_t> keyValue = {2};
    vector<uint64_t> counterValue = {8, 9};
    vector<int32_t> algValue = {1};

    gert::TilingContextPara tilingContextPara(
        "StatelessRandomUniformV2",
        {
            {{{32, 512}, {32, 512}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND, true, keyValue.data()},
            {{{2}, {2}}, ge::DT_UINT64, ge::FORMAT_ND, true, counterValue.data()},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, algValue.data()},
        },
        {
            {{{32, 512}, {32, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectSingleRawError("EZ0026", {{"op_name", "StatelessRandomUniformV2"},
                                    {"param_name", "coreNum"},
                                    {"incorrect_value", "0"},
                                    {"reason", "coreNum must be greater than 0"}});
}

// 平台 ubSize = 0 -> GetPlatformInfo 根因层正式上报 EZ0026（param_name=ubSize, incorrect_value=0）
TEST_F(StatelessRandomUniformV2TilingErrorCodeTest, stateless_random_uniform_v2_tiling_error_code_invalid_ub_size)
{
    ClearErrorManagerQueue();
    optiling::StatelessRandomUniformV2CompileInfo compileInfo = {40, 0};
    vector<uint64_t> keyValue = {2};
    vector<uint64_t> counterValue = {8, 9};
    vector<int32_t> algValue = {1};

    gert::TilingContextPara tilingContextPara(
        "StatelessRandomUniformV2",
        {
            {{{32, 512}, {32, 512}}, ge::DT_INT64, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND, true, keyValue.data()},
            {{{2}, {2}}, ge::DT_UINT64, ge::FORMAT_ND, true, counterValue.data()},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, algValue.data()},
        },
        {
            {{{32, 512}, {32, 512}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectSingleRawError("EZ0026", {{"op_name", "StatelessRandomUniformV2"},
                                    {"param_name", "ubSize"},
                                    {"incorrect_value", "0"},
                                    {"reason", "ubSize (bytes) must be greater than 0"}});
}
