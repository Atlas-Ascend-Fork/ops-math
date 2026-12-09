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
 * \file test_masked_fill_range_tiling_error_code_arch35.cpp
 * \brief MaskedFillRange arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言真实注册 tiling 回调失败时 ErrorManager raw 唯一首错：
 *   - x rank > 3（MAX_DIMS）      -> EZ0012，param_name=x，incorrect_dim=4
 *   - axis 越界（>= dimNum）      -> EZ0026，param_name=axis，incorrect_value=5
 *   - value 非 1D[num]            -> EZ0009，param_name=value
 * 本轮整改（泛化 9 处）后外层无泛化内部码(E9系)重复上报。
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

namespace {

struct MaskedFillRangeCompileInfo {};

void ClearErrorManagerQueue()
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

// 断言唯一首错：精确错误码 + param_name + incorrect_* 字段；返回后错误队列清空
void ExpectSingleRawError(const string& expectCode, const map<string, string>& expectArgs)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(string(errors.front().error_id.get()), expectCode);
    map<string, string> actual;
    for (size_t i = 0; i < errors.front().args_key.size(); ++i) {
        ASSERT_NE(errors.front().args_key[i], nullptr);
        ASSERT_NE(errors.front().args_value[i], nullptr);
        EXPECT_TRUE(actual.emplace(errors.front().args_key[i].get(), errors.front().args_value[i].get()).second);
    }
    for (const auto& kv : expectArgs) {
        EXPECT_EQ(actual.at(kv.first), kv.second);
    }
    EXPECT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

vector<gert::TilingContextPara::OpAttr> MakeAxisAttr(int64_t axis)
{
    return {gert::TilingContextPara::OpAttr("axis", Ops::Math::AnyValue::CreateFrom<int64_t>(axis))};
}

} // namespace

class MaskedFillRangeTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "MaskedFillRangeTilingErrorCodeTest SetUp" << endl; }
    static void TearDownTestCase() { cout << "MaskedFillRangeTilingErrorCodeTest TearDown" << endl; }
};

// x rank=4 超过 MAX_DIMS=3 -> EZ0012（param_name=x，incorrect_dim=4）
TEST_F(MaskedFillRangeTilingErrorCodeTest, masked_fill_rank_over_max_dims)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{2, 2, 2, 2}, {2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{2, 2, 2, 2}, {2, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(1), &compileInfo, 16, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0012", {{"param_name", "x"}, {"incorrect_dim", "4"}});
}

// x rank=2 时 axis=5 越界（>= dimNum）-> EZ0026（param_name=axis，incorrect_value=5）
TEST_F(MaskedFillRangeTilingErrorCodeTest, masked_fill_axis_out_of_range)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(5), &compileInfo, 16, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0026", {{"param_name", "axis"}, {"incorrect_value", "5"}});
}

// value 形状 [3] 与 num=start.size(0)=2 不匹配 -> EZ0009（param_name=value）
TEST_F(MaskedFillRangeTilingErrorCodeTest, masked_fill_value_shape_mismatch)
{
    MaskedFillRangeCompileInfo compileInfo;
    gert::TilingContextPara tilingContextPara("MaskedFillRange",
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 4}, {2, 4}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{3}, {3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              MakeAxisAttr(1), &compileInfo, 16, 262144, 4096);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0009", {{"param_name", "value"}});
}
