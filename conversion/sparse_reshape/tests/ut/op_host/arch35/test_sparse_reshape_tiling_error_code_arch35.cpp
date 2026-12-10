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
 * \file test_sparse_reshape_tiling_error_code_arch35.cpp
 * \brief SparseReshape arch35 tiling 错误码负向 UT（错误码整改 redo）
 *
 * 断言真实注册 tiling 回调失败时 ErrorManager raw 唯一首错：
 *   - indices rank / new_shape 长度超限 -> EZ0013，param_names=indices, new_shape，incorrect_dims=9, 2
 *
 * 对应整改点：sparse_reshape_tiling_arch35.cpp 的 rank 越限由泛化
 * OP_LOGE 换为 OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON。
 */

#include <iostream>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"

using namespace std;
using namespace ge;

namespace {

// TilingParse 注册需要非空 compileInfo 占位（内容与 tiling 执行无关）
struct SparseReshapeErrCodeCompileInfo {};

static SparseReshapeErrCodeCompileInfo errCodeCompileInfo;

// ErrorManager 是进程级队列；GetRawErrorMessages 取走并清空，用例开始前先排空
void ClearErrorManagerQueue()
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
}

// 断言一次 tiling 失败只产生目标正式码一条 ErrorManager 记录（首错唯一），并逐项核对关键字段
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

class SparseReshapeTilingErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SparseReshapeTilingErrorCodeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SparseReshapeTilingErrorCodeTest TearDown" << std::endl; }
};

// indices shape={4,9}：inputRank=9 > MAX_RANK=8 -> EZ0013（param_names=indices, new_shape, incorrect_dims=9, 2）
TEST_F(SparseReshapeTilingErrorCodeTest, sparse_reshape_tiling_error_code_rank_exceeds_limit)
{
    ClearErrorManagerQueue();
    int64_t shapeData[] = {2, 3};
    int64_t newShapeData[] = {3, 2};
    gert::TilingContextPara tilingContextPara(
        "SparseReshape",
        {
            gert::TilingContextPara::TensorDescription({{4, 9}, {4, 9}}, ge::DT_INT64, ge::FORMAT_ND),
            gert::TilingContextPara::TensorDescription({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, (void*)shapeData),
            gert::TilingContextPara::TensorDescription({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true,
                                                       (void*)newShapeData),
        },
        {
            gert::TilingContextPara::TensorDescription({{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND),
            gert::TilingContextPara::TensorDescription({{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND),
        },
        &errCodeCompileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {0});
    ExpectSingleRawError("EZ0013", {{"param_names", "indices, new_shape"},
                                    {"incorrect_dims", "9, 2"},
                                    {"reason", "rank of indices dimension 1 and new_shape length must not exceed 8"}});
}
