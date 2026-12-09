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
 * \file test_truncated_normal_v2_tiling_error_code_arch35.cpp
 * \brief TruncatedNormalV2 arch35 tiling 错误码负向 UT：
 *        - shape 输入 dimNum 非法时共享 CheckTensor 正式上报 EZ0012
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

#include "../../../../op_host/arch35/truncated_normal_v2_tiling_arch35.h"

class TruncatedNormalV2TilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TruncatedNormalV2TilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "TruncatedNormalV2TilingErrorCodeTest TearDown" << std::endl; }
};

// shape 输入 dimNum=2（规则要求 1 维）-> 共享 CheckTensor 根因层正式上报 EZ0012（param_name=input_0）
TEST_F(TruncatedNormalV2TilingErrorCodeTest, truncated_normal_v2_tiling_error_code_invalid_shape_dim_num)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    gert::StorageShape shape_shape = {{32, 512}, {32, 512}};
    gert::StorageShape offset_shape = {{1}, {1}};
    gert::StorageShape out_shape = {{32, 512}, {32, 512}};
    auto seed = Ops::Math::AnyValue::CreateFrom<int64_t>(10);
    auto seed2 = Ops::Math::AnyValue::CreateFrom<int64_t>(5);
    auto dtype = Ops::Math::AnyValue::CreateFrom<int64_t>(0);

    vector<int32_t> shape_value = {32, 512};
    vector<int64_t> offset_value = {0};

    gert::TilingContextPara tilingContextPara(
        "TruncatedNormalV2",
        {{shape_shape, ge::DT_INT32, ge::FORMAT_ND, true, shape_value.data()},
         {offset_shape, ge::DT_INT64, ge::FORMAT_ND, true, offset_value.data()}},
        {{out_shape, ge::DT_FLOAT, ge::FORMAT_ND}, {offset_shape, ge::DT_INT64, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("seed", seed), gert::TilingContextPara::OpAttr("seed2", seed2),
         gert::TilingContextPara::OpAttr("dtype", dtype)},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError("EZ0012", {{"op_name", "TruncatedNormalV2"},
                                      {"param_name", "input_0"},
                                      {"incorrect_dim", "2"},
                                      {"reason", "dim num not in allowed set [1]"}});
}

// attr dtype（DT_FLOAT16）与输出 y 的 dtype（DT_FLOAT）不一致 -> attrCheckRules 回调在根因处正式上报 EZ0020
// （基类外层 "Attr %d check failed" 仅写 PLOG，首错唯一）
TEST_F(TruncatedNormalV2TilingErrorCodeTest, truncated_normal_v2_tiling_error_code_attr_dtype_mismatch)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 196608};
    gert::StorageShape shape_shape = {{32}, {32}};
    gert::StorageShape offset_shape = {{1}, {1}};
    gert::StorageShape out_shape = {{32}, {32}};
    auto seed = Ops::Math::AnyValue::CreateFrom<int64_t>(10);
    auto seed2 = Ops::Math::AnyValue::CreateFrom<int64_t>(5);
    auto dtype = Ops::Math::AnyValue::CreateFrom<int64_t>(static_cast<int64_t>(ge::DT_FLOAT16));

    vector<int32_t> shape_value = {32};
    vector<int64_t> offset_value = {0};

    gert::TilingContextPara tilingContextPara(
        "TruncatedNormalV2",
        {{shape_shape, ge::DT_INT32, ge::FORMAT_ND, true, shape_value.data()},
         {offset_shape, ge::DT_INT64, ge::FORMAT_ND, true, offset_value.data()}},
        {{out_shape, ge::DT_FLOAT, ge::FORMAT_ND}, {offset_shape, ge::DT_INT64, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("seed", seed), gert::TilingContextPara::OpAttr("seed2", seed2),
         gert::TilingContextPara::OpAttr("dtype", dtype)},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    const std::string expectReason = "attr dtype must be the same as the dtype of output y, which is " +
                                     ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT);
    ExpectFormalFirstError("EZ0020", {{"op_name", "TruncatedNormalV2"},
                                      {"param_name", "attr dtype"},
                                      {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT16)},
                                      {"reason", expectReason}});
}
