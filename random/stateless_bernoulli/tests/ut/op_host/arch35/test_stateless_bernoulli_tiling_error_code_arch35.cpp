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
 * \file test_stateless_bernoulli_tiling_error_code_arch35.cpp
 * \brief StatelessBernoulli arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言 ErrorManager raw 唯一首错与精确字段：
 *   - prob rank 超过 output rank                -> EZ0026（param_name=prob，根因层 ComputeProbBroadcastTable）
 *   - 平台 ubSize 小于 DcacheSize（基类 GetPlatformInfo）-> EZ0026（param_name=ubSize）
 *   - 共享 RandomTilingParseArch35（TilingParse 回调）平台 totalCoreNum=0 -> EZ0027 的整改点：TilingParse 回调的
 *     注册符号在 tiling UT 编译目标（math_op_tiling_ut_cases_obj）的 include 路径内不可达（缺少
 *     base/registry/op_impl_space_registry_v2.h），本文件不覆盖，以构建验证 + 处置台账 check 复扫核验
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

#include "../../../../op_host/arch35/stateless_bernoulli_tiling_arch35.h"

class StatelessBernoulliTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessBernoulliTilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessBernoulliTilingErrorCodeTest TearDown" << std::endl; }
};

// prob rank(2) > output rank(1) -> ComputeProbBroadcastTable 根因层正式上报 EZ0026
// （incorrect_value 携带 prob rank 与 output rank 两侧实际值，整改同时补全参数比较信息）
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_prob_rank_exceeds_output)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError("EZ0026", {{"op_name", "StatelessBernoulli"},
                                      {"param_name", "prob"},
                                      {"incorrect_value", "prob rank 2, output rank 1"},
                                      {"reason", "prob rank must not exceed output rank for broadcast"}});
}

// 平台 ubSize(0) 小于 DcacheSize -> 共享基类 RandomTilingArch35::GetPlatformInfo 正式上报 EZ0026（param_name=ubSize）。
// 平台值经 TilingContextPara 的 coreNum/ubSize 参数由 case_executor 写入 PlatFormInfos（AICoreSpec.ub_size）。
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_ub_size_less_than_dcache)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    // coreNum=64, ubSize=0（第 6、7 个参数）
    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo,
                                              64, 0);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    // ubSize_ = 0 - DCACHE_SIZE(128 * 1024，源码内 static 常量)，reason 中携带 DcacheSize 的字节数
    constexpr int64_t kDcacheSize = 128 * 1024;
    ExpectFormalFirstError("EZ0026",
                           {{"op_name", "StatelessBernoulli"},
                            {"param_name", "ubSize"},
                            {"incorrect_value", std::to_string(-kDcacheSize)},
                            {"reason", "ubSize after subtracting DcacheSize must be greater than 0, DcacheSize=" +
                                           std::to_string(kDcacheSize) + " bytes"}});
}
