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
 * \file test_stateless_truncated_normal_v2_tiling_error_code_arch35.cpp
 * \brief StatelessTruncatedNormalV2 arch35 tiling 错误码负向 UT：
 *        - counter 输入 shapeSize 非法时共享 CheckTensor 正式上报 EZ0015
 *        - attr dtype 与输出 y 的 dtype 不一致时 attrCheckRules 回调正式上报 EZ0020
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

// dummy compile info（TilingParse 不参与 tiling 执行，仅为 faker 提供非空占位）
static void* DummyCompileInfo()
{
    static int unused = 0;
    return &unused;
}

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

#include "../../../../op_host/arch35/stateless_truncated_normal_v2_tiling_arch35.h"

class StatelessTruncatedNormalV2TilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessTruncatedNormalV2TilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase()
    {
        std::cout << "StatelessTruncatedNormalV2TilingErrorCodeTest TearDown" << std::endl;
    }
};

// counter 输入 shapeSize=1（规则要求 2）-> 共享 CheckTensor 根因层正式上报 EZ0015（param_name=input_2）
TEST_F(StatelessTruncatedNormalV2TilingErrorCodeTest,
       stateless_truncated_normal_v2_tiling_error_code_invalid_counter_size)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    std::vector<int32_t> shapeValue = {32, 64};
    uint64_t keyValue = 42;
    uint64_t counterValue[1] = {0};
    int32_t algValue = 1;
    gert::TilingContextPara tilingContextPara("StatelessTruncatedNormalV2",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND, true, &keyValue},
                                                  {{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND, true, counterValue},
                                                  {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &algValue},
                                              },
                                              {
                                                  {{{32, 64}, {32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError("EZ0015", {{"op_name", "StatelessTruncatedNormalV2"},
                                      {"param_name", "input_2"},
                                      {"incorrect_size", "1"},
                                      {"reason", "shape size must be 2"}});
}

// attr dtype（DT_FLOAT16）与输出 y 的 dtype（DT_FLOAT）不一致 -> attrCheckRules 回调在根因处正式上报 EZ0020
// （基类外层 "Attr %d check failed" 仅写 PLOG，首错唯一）
TEST_F(StatelessTruncatedNormalV2TilingErrorCodeTest,
       stateless_truncated_normal_v2_tiling_error_code_attr_dtype_mismatch)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {40, 196608};
    std::vector<int32_t> shapeValue = {32, 64};
    uint64_t keyValue = 42;
    uint64_t counterValue[2] = {0, 0};
    int32_t algValue = 1;
    gert::TilingContextPara tilingContextPara(
        "StatelessTruncatedNormalV2",
        {
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, shapeValue.data()},
            {{{1}, {1}}, ge::DT_UINT64, ge::FORMAT_ND, true, &keyValue},
            {{{2}, {2}}, ge::DT_UINT64, ge::FORMAT_ND, true, counterValue},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &algValue},
        },
        {
            {{{32, 64}, {32, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT16))},
        },
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    const std::string expectReason = "attr dtype must be the same as the dtype of output y, which is " +
                                     ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT);
    ExpectFormalFirstError("EZ0020", {{"op_name", "StatelessTruncatedNormalV2"},
                                      {"param_name", "attr dtype"},
                                      {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT16)},
                                      {"reason", expectReason}});
}
