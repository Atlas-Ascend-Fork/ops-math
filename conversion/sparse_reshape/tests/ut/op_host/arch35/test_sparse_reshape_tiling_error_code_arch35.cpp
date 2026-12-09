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
 *   - new_shape 含两个 -1 维        -> EZ0012，param_name=new_shape，incorrect_dim=-1
 *   - new_shape 维值非正（且非 -1）  -> EZ0012，param_name=new_shape，incorrect_dim=-3
 *   - shape 与 new_shape 总数不一致  -> EZ0016，param_names=shape and new_shape，incorrect_sizes=input total=6, outpu
 * total=4
 *   - indices rank / new_shape 长度超限 -> EZ0013，param_names=indices, new_shape，incorrect_dims=9, 2
 *
 * 对应整改点：sparse_reshape_tiling_arch35.cpp 的 -1 维约束 / 维值检查由泛化
 * OP_LOGE 换为 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON；总数不匹配换为
 * OP_LOGE_FOR_INVALID_SHAPESIZES_WITH_REASON；rank 越限换为
 * OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON；外层包装调用去重为
 * OP_LOGE_WITHOUT_REPORT 仅日志透传。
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

// new_shape = {-1, -1}：两个 -1 维 -> EZ0012（param_name=new_shape, incorrect_dim=-1；对齐上游 17d810f5 整改口径）
TEST_F(SparseReshapeTilingErrorCodeTest, sparse_reshape_tiling_error_code_two_minus_one_dims)
{
    ClearErrorManagerQueue();
    int64_t shapeData[] = {2, 3};
    int64_t newShapeData[] = {-1, -1};
    gert::TilingContextPara tilingContextPara(
        "SparseReshape",
        {
            gert::TilingContextPara::TensorDescription({{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND),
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
    ExpectSingleRawError("EZ0012", {{"param_name", "new_shape"},
                                    {"incorrect_dim", "-1"},
                                    {"reason", "at most one -1 dimension is allowed in new_shape"}});
}

// new_shape = {2, -3}：维值非正且非 -1 -> EZ0012（param_name=new_shape, incorrect_dim=-3）
TEST_F(SparseReshapeTilingErrorCodeTest, sparse_reshape_tiling_error_code_non_positive_dim)
{
    ClearErrorManagerQueue();
    int64_t shapeData[] = {2, 3};
    int64_t newShapeData[] = {2, -3};
    gert::TilingContextPara tilingContextPara(
        "SparseReshape",
        {
            gert::TilingContextPara::TensorDescription({{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND),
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
    ExpectSingleRawError("EZ0012",
                         {{"param_name", "new_shape"},
                          {"incorrect_dim", "-3"},
                          {"reason", "new_shape dimension must be non-negative, only -1 is allowed for inference"}});
}

// shape={2,3}(6 元素) 与 new_shape={2,2}(4 元素) 总数不一致 -> EZ0016（param_names=shape and new_shape）
TEST_F(SparseReshapeTilingErrorCodeTest, sparse_reshape_tiling_error_code_total_elements_mismatch)
{
    ClearErrorManagerQueue();
    int64_t shapeData[] = {2, 3};
    int64_t newShapeData[] = {2, 2};
    gert::TilingContextPara tilingContextPara(
        "SparseReshape",
        {
            gert::TilingContextPara::TensorDescription({{4, 2}, {4, 2}}, ge::DT_INT64, ge::FORMAT_ND),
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
    ExpectSingleRawError(
        "EZ0016", {{"param_names", "shape and new_shape"},
                   {"incorrect_sizes", "input total=6, output total=4"},
                   {"reason", "input shape and resolved new_shape must have the same total number of elements"}});
}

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
