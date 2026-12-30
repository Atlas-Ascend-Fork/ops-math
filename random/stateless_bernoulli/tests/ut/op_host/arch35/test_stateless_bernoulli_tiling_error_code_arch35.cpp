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
 *   - 平台 ubSize 扣减 dcacheSize 后 ≤ 0（基类 GetPlatformInfo）-> EZ0026（param_name=ubSize）
 *   - 平台 totalCoreNum=0（基类 GetPlatformInfo）-> EZ0026（param_name=totalCoreNum）
 *   - split 块表预留耗尽 ubSize（基类 CalcVecDisContinuousTiling）-> EZ0026（param_name=ubSize）
 *   - 空 shape 列表 + shape 逻辑/存储元素数不一致 -> 构造期仅置 -1 哨兵（BuildOpConfig 无错误
 *     返回通道不首报），基类 FillBaseTilingData 负数兜底拒绝（仅 PLOG 不进 ErrorManager）：
 *     负向输入被拦截且不产生正式错误码（GE rank0 占位/内部一致性异常，非用户输入错误）
 *   - 空 shape 列表 + 输出 y 不满足 rank0/单元素 -> 同上，经 -1 哨兵由基类负数兜底拒绝（仅 PLOG）
 *   - shape 输入 dtype 非法                      -> EZ0020（param_name=input_0，DoTiling 第 1 步
 *     CheckTensorList 按 inputCheckRules 首报；构造期 dtype 预检避免值提取工具的重复首报）
 *   - 共享 RandomTilingParseArch35（TilingParse 回调）平台 totalCoreNum=0 -> EZ0027 的整改点：TilingParse 回调的
 *     注册符号在 tiling UT 编译目标（math_op_tiling_ut_cases_obj）的 include 路径内不可达（缺少
 *     base/registry/op_impl_space_registry_v2.h），本文件不覆盖，以构建验证 + 处置台账 check 复扫核验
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

// rank-0 哨兵路径：构造期置 -1 哨兵不上报，基类 FillBaseTilingData 负数兜底拒绝仅打 PLOG
// （不进 ErrorManager）。断言负向拦截不产生任何正式错误码、也无残留（唯一首错口径下 0 条）。
void ExpectNoFormalError()
{
    const auto items = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(items.size(), 0U) << "rank-0 sentinel path is rejected by base backstop with PLOG only";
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

// 平台 ubSize(0) 扣减 dcacheSize 后 ≤ 0 -> 公共基类 RandomSimdTilingBase::GetPlatformInfo 正式上报
// EZ0026（param_name=ubSize）。 平台值经 TilingContextPara 的 coreNum/ubSize 参数由 case_executor 写入
// PlatFormInfos（AICoreSpec.ub_size）； dcacheSize 为算子配置项（SIMD kernel 无 Dcache 占用，本算子不设置，扣减 0）。
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_ub_size_invalid_after_dcache)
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
    // ubSize_ = 0 − dcacheSize(0，算子未配置)，扣减后 ≤ 0 触发基类校验
    ExpectFormalFirstError(
        "EZ0026", {{"op_name", "StatelessBernoulli"},
                   {"param_name", "ubSize"},
                   {"incorrect_value", "0"},
                   {"reason", "ubSize after subtracting dcacheSize must be greater than 0, dcacheSize=0 bytes"}});
}

// 平台 totalCoreNum=0（GetCoreNumAiv 为 0）-> 公共基类 RandomSimdTilingBase::GetPlatformInfo 正式上报
// EZ0026（param_name=totalCoreNum）。
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_total_core_num_invalid)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    // coreNum=0, ubSize=262144（第 6、7 个参数）
    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo, 0,
                                              262144);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError("EZ0026", {{"op_name", "StatelessBernoulli"},
                                      {"param_name", "totalCoreNum"},
                                      {"incorrect_value", "0"},
                                      {"reason", "totalCoreNum from platform information must be greater than 0"}});
}

// 标量语义（probMode=1，enableSplitBlocks）+ 超大输出（2^31 元素，超 32bit 寻址触发 split 分块）
// + 平台小 ubSize -> split 块表预留后 ubSize ≤ 0，公共基类 CalcVecDisContinuousTiling 正式上报
// EZ0026（param_name=ubSize）。
// 数值推导：CountSplitBlocks(2^31, 1) = 2 块（二分 2^30 + 2^30），表 2×40B 对齐 32 为 96B；
// ubSize = 64 − 96 = −32。
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_split_table_reserve_exhausts_ub)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {2147483648};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    // coreNum=64, ubSize=64（第 6、7 个参数）
    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{2147483648}, {2147483648}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &compileInfo, 64, 64);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError(
        "EZ0026", {{"op_name", "StatelessBernoulli"},
                   {"param_name", "ubSize"},
                   {"incorrect_value", "-32"},
                   {"reason", "ubSize after split table reserved must be greater than 0, tableBytes=96 bytes"}});
}

// 空 shape 列表（origin rank 0）+ shape 逻辑/存储元素数不一致（storage {2} 与 logical 元素数不符）->
// 构造期仅置 -1 哨兵（BuildOpConfig 无错误返回通道不首报），DoTiling 第 3 步基类
// FillBaseTilingData 负数兜底拒绝（仅 PLOG）：tiling 失败拦截该负向输入，不产生正式错误码。
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_shape_logical_storage_mismatch)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {1, 1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectNoFormalError();
}

// 空 shape 列表（origin rank 0，storage {1} 占位合法）+ 输出 y 不满足 rank0/单元素（rank 1，2 元素）->
// 构造期解析失败置 -1 哨兵（BuildOpConfig 无错误返回通道不首报），DoTiling 第 3 步基类
// FillBaseTilingData 负数兜底拒绝（仅 PLOG）：tiling 失败拦截该负向输入，不产生正式错误码。
TEST_F(StatelessBernoulliTilingErrorCodeTest, stateless_bernoulli_tiling_error_code_output_not_rank_zero)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{2}, {2}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectNoFormalError();
}

// shape 输入 dtype 非法（DT_FLOAT，非空维度列表）-> DoTiling 第 1 步 CheckTensorList 按
// inputCheckRules 正式首报 EZ0020（param_name=input_0）；构造期 dtype 预检使 BuildOpConfig 不
// 进入值提取，值提取工具（ExtractTensorValue）不再对同一根因产生第二条首错（唯一首错回归）。
TEST_F(StatelessBernoulliTilingErrorCodeTest,
       stateless_bernoulli_tiling_error_code_shape_dtype_invalid_unique_first_error)
{
    ClearErrorManagerQueue();
    optiling::RandomOperatorCompileInfo compileInfo = {64, 253952};
    vector<int64_t> shapeValue = {2};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{2}, {2}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectFormalFirstError("EZ0020", {{"op_name", "StatelessBernoulli"},
                                      {"param_name", "input_0"},
                                      {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_FLOAT)},
                                      {"reason", "dtype not in allowed set"}});
}
