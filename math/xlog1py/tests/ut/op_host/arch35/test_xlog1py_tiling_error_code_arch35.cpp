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
 * \file test_xlog1py_tiling_error_code_arch35.cpp
 * \brief Xlog1py arch35 tiling 错误码负向 UT（错误码整改）
 *
 * 断言真实注册 tiling 回调失败时 ErrorManager raw 唯一首错：
 *   - 输入 rank=9 超过 8（kMaxTilingRank）-> EZ0012，param_name=x，incorrect_dim=9
 *   - x/y dtype 不一致                 -> EZ0021，param_names=x and y
 * 本轮整改对本算子的改动：错误码参数名由 input index 改为原型名 x / y（本文件断言同步）、
 * op_api ADD_TO_LAUNCHER_LIST_AICORE 失败保留上报、日志单位修复；op_api 路径不在 tiling UT 覆盖范围。
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "err_mgr.h"
#include "graph/utils/type_utils.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/xlog1py_tiling_arch35.h"

namespace {

gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dimensions)
{
    gert::StorageShape storageShape;
    auto& originShape = storageShape.MutableOriginShape();
    auto& runtimeShape = storageShape.MutableStorageShape();
    originShape.SetDimNum(dimensions.size());
    runtimeShape.SetDimNum(dimensions.size());
    for (size_t i = 0; i < dimensions.size(); ++i) {
        originShape.SetDim(i, dimensions[i]);
        runtimeShape.SetDim(i, dimensions[i]);
    }
    return storageShape;
}

void ClearErrorManagerQueue()
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
    ASSERT_TRUE(error_message::GetErrMgrRawErrorMessages().empty());
}

void ExpectSingleRawError(const std::string& expectCode, const std::map<std::string, std::string>& expectArgs)
{
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors.front().error_id, nullptr);
    EXPECT_EQ(std::string(errors.front().error_id.get()), expectCode);
    std::map<std::string, std::string> actual;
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

} // namespace

class Xlog1pyTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Xlog1pyTilingErrorCodeTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "Xlog1pyTilingErrorCodeTest TearDown" << std::endl; }
};

// 输入 rank=9 > 8（kMaxTilingRank）：GetShapeInfo 逐输入 rank 检查
// -> EZ0012（param_name=x，incorrect_dim=9；唯一首错）
TEST_F(Xlog1pyTilingErrorCodeTest, xlog1py_tiling_error_code_rank_over_max)
{
    optiling::Xlog1pyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara(
        "Xlog1py",
        {
            {MakeStorageShape({1, 1, 1, 1, 1, 1, 1, 1, 4}), ge::DT_FLOAT, ge::FORMAT_ND},
            {MakeStorageShape({1, 1, 1, 1, 1, 1, 1, 1, 4}), ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {MakeStorageShape({1, 1, 1, 1, 1, 1, 1, 1, 4}), ge::DT_FLOAT, ge::FORMAT_ND},
        },
        &compileInfo);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0012", {{"param_name", "x"}, {"incorrect_dim", "9"}});
}

// x=FLOAT, y=FLOAT16 dtype 不一致 -> EZ0021（param_names=x and y；唯一首错）
TEST_F(Xlog1pyTilingErrorCodeTest, xlog1py_tiling_error_code_dtype_mismatch)
{
    optiling::Xlog1pyCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Xlog1py",
                                              {
                                                  {MakeStorageShape({2, 4}), ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {MakeStorageShape({2, 4}), ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {MakeStorageShape({2, 4}), ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectSingleRawError("EZ0021", {{"param_names", "x and y"}});
}
