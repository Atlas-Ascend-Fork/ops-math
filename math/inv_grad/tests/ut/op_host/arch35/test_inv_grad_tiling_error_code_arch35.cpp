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
 * \file test_inv_grad_tiling_error_code_arch35.cpp
 * \brief InvGrad arch35 tiling 错误码负向 UT（错误码整改 redo）
 *
 * 断言真实注册 tiling 回调失败时 ErrorManager raw 唯一首错：
 *   - x/grad rank > 8          -> EZ0012，param_name=x/grad，incorrect_dim=9
 *   - x totalElements 为负(-2) -> EZ0015，param_name=x，incorrect_size=-2
 *   - x dtype 未注册(DT_UINT8) -> EZ0019，param_name=x，incorrect_dtype 由 DataTypeToSerialString 构造
 *
 * 对应整改点：inv_grad_tiling_arch35.cpp 的 rank guard / negative totalElements
 * guard 由泛化 OP_LOGE 换为 OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON /
 * OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON；未注册 dtype 由 GetShapeInfo 的
 * OP_LOGE_FOR_INVALID_DTYPE 正式首报，下游 GetDtypeTypeSize default 分支
 * (OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON) 为不可达防御层。
 */

#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "graph/utils/type_utils.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;

namespace {

// dummy compile info（TilingParse 不参与 tiling 执行，仅为 faker 提供非空占位）
static void* DummyCompileInfo()
{
    static int unused = 0;
    return &unused;
}

// ErrorManager 是进程级队列；GetRawErrorMessages 取走并清空，用例开始前先排空
void ClearErrorManagerQueue()
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
}

// 断言一次 tiling 失败只产生目标正式码一条 ErrorManager 记录（首错唯一）
void ExpectSingleRawError(const std::string& expectCode, const std::map<std::string, std::string>& expectArgs = {})
{
    const auto items = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_EQ(items.size(), 1U) << "one fault must produce exactly one ErrorManager first error";
    EXPECT_EQ(items[0].error_id, expectCode) << items[0].error_message;
    for (const auto& kv : expectArgs) {
        ASSERT_EQ(items[0].args_map.count(kv.first), 1U) << "missing key " << kv.first;
        EXPECT_EQ(items[0].args_map.at(kv.first), kv.second) << "mismatched key " << kv.first;
    }
}

} // namespace

class InvGradTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "InvGradTilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "InvGradTilingErrorCodeTest TearDown" << std::endl; }
};

// x rank = 9 > 8 -> EZ0012（param_name=x, incorrect_dim=9）
TEST_F(InvGradTilingErrorCodeTest, inv_grad_tiling_error_code_x_rank_exceeds_limit)
{
    ClearErrorManagerQueue();
    gert::TilingContextPara tilingContextPara(
        "InvGrad",
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 1, 1, 1, 1, 1, 2, 32}, {1, 1, 1, 1, 1, 1, 1, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 1, 1, 1, 1, 1, 2, 32}, {1, 1, 1, 1, 1, 1, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        DummyCompileInfo());
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {0});
    ExpectSingleRawError("EZ0012",
                         {{"param_name", "x"}, {"incorrect_dim", "9"}, {"reason", "The rank must not exceed 8."}});
}

// grad rank = 9 > 8（x 为合法 8 维，grad 侧 rank guard 先于 shape 比较触发）-> EZ0012（param_name=grad）
TEST_F(InvGradTilingErrorCodeTest, inv_grad_tiling_error_code_grad_rank_exceeds_limit)
{
    ClearErrorManagerQueue();
    gert::TilingContextPara tilingContextPara(
        "InvGrad",
        {
            {{{1, 1, 1, 1, 1, 1, 2, 32}, {1, 1, 1, 1, 1, 1, 2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        DummyCompileInfo());
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {0});
    ExpectSingleRawError("EZ0012",
                         {{"param_name", "grad"}, {"incorrect_dim", "9"}, {"reason", "The rank must not exceed 8."}});
}

// x 含负维 {-2}，totalElements=-2 -> EZ0015（param_name=x, incorrect_size=-2）
TEST_F(InvGradTilingErrorCodeTest, inv_grad_tiling_error_code_negative_total_elements)
{
    ClearErrorManagerQueue();
    gert::TilingContextPara tilingContextPara("InvGrad",
                                              {
                                                  {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              DummyCompileInfo());
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {0});
    ExpectSingleRawError("EZ0015", {{"param_name", "x"},
                                    {"incorrect_size", "-2"},
                                    {"reason", "shape size is invalid: negative dim or shape size overflow"}});
}

// x dtype 未注册（DT_UINT8）-> EZ0019（param_name=x，incorrect_dtype 由 DataTypeToSerialString 构造；唯一首错）
TEST_F(InvGradTilingErrorCodeTest, inv_grad_tiling_error_code_unexpected_dtype)
{
    ClearErrorManagerQueue();
    gert::TilingContextPara tilingContextPara("InvGrad",
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_UINT8, ge::FORMAT_ND},
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{1, 64, 2, 64}, {1, 64, 2, 64}}, ge::DT_UINT8, ge::FORMAT_ND},
                                              },
                                              DummyCompileInfo());
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {0});
    ExpectSingleRawError(
        "EZ0019", {{"param_name", "x"}, {"incorrect_dtype", ge::TypeUtils::DataTypeToSerialString(ge::DT_UINT8)}});
}
