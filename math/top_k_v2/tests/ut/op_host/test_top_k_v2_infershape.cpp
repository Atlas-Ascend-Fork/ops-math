/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_top_k_v2_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"
#include <vector>

using namespace std;

namespace {

gert::InfershapeContextPara MakeTopKV2Case(int32_t k, int64_t dim = -1,
                                           const gert::StorageShape& inputShape = {{2, 32}, {2, 32}},
                                           bool hasKData = true)
{
    static int32_t kValue;
    kValue = k;
    return gert::InfershapeContextPara(
        "TopKV2",
        {
            {inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, hasKData ? &kValue : nullptr},
        },
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 32}, {2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {"sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(dim)},
            {"largest", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)},
        });
}

} // namespace

class TopKV2InferShape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendTopKV2Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AscendTopKV2Test TearDown" << std::endl; }
};

TEST_F(TopKV2InferShape, top_k_v2_infershape_test1)
{
    vector<int32_t> k = {8};

    gert::InfershapeContextPara infershapeContextPara(
        "TopKV2",
        {
            {{{10, 32}, {10, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{10, 8}, {10, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{10, 8}, {10, 8}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {"sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
            {"ellipsis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
            {"largest", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)},
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{10, 8}, {10, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(TopKV2InferShape, validation_k_equal_axis_is_accepted)
{
    auto infershapeContextPara = MakeTopKV2Case(32);
    std::cout << "validation_case k=32 expected=GRAPH_SUCCESS" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{2, 32}, {2, 32}});
}

TEST_F(TopKV2InferShape, validation_k_greater_than_axis_is_rejected)
{
    auto infershapeContextPara = MakeTopKV2Case(33);
    std::cout << "validation_case k=33 expected=GRAPH_FAILED" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(TopKV2InferShape, validation_negative_k_is_rejected)
{
    auto infershapeContextPara = MakeTopKV2Case(-1);
    std::cout << "validation_case k=-1 expected=GRAPH_FAILED" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(TopKV2InferShape, validation_k_tensor_null_degrades_to_unknown)
{
    gert::InfershapeContextPara infershapeContextPara(
        "TopKV2",
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 32}, {2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {"sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
            {"largest", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)},
        },
        {}, {}, {1});
    std::cout << "validation_case k tensor null expected=GRAPH_SUCCESS with unknown dim" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{2, -1}, {2, -1}});
}

TEST_F(TopKV2InferShape, validation_k_data_null_degrades_to_unknown)
{
    gert::InfershapeContextPara infershapeContextPara(
        "TopKV2",
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, nullptr},
        },
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 32}, {2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {"sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
            {"largest", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)},
        });
    std::cout << "validation_case k data null expected=GRAPH_SUCCESS with unknown dim" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{2, -1}, {2, -1}});
}

TEST_F(TopKV2InferShape, validation_k_data_null_with_dim0_degrades_to_unknown)
{
    gert::InfershapeContextPara infershapeContextPara(
        "TopKV2",
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT64, ge::FORMAT_ND, true, nullptr},
        },
        {
            {{{2, 32}, {2, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 32}, {2, 32}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {"sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"dim", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
            {"largest", Ops::Math::AnyValue::CreateFrom<bool>(true)},
            {"indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)},
        });
    std::cout << "validation_case k data null dim=0 expected=GRAPH_SUCCESS with unknown dim" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{-1, 32}, {-1, 32}});
}

TEST_F(TopKV2InferShape, validation_dim_below_negative_rank_is_rejected)
{
    auto infershapeContextPara = MakeTopKV2Case(1, -3);
    std::cout << "validation_case dim=-3 expected=GRAPH_FAILED" << std::endl;
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(TopKV2InferShape, unknown_rank_with_positive_axis_is_preserved)
{
    auto context = MakeTopKV2Case(8, 1, {{-2}, {-2}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-2}, {-2}});
}

TEST_F(TopKV2InferShape, unknown_rank_with_last_axis_is_preserved)
{
    auto context = MakeTopKV2Case(8, -1, {{-2}, {-2}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-2}, {-2}});
}

TEST_F(TopKV2InferShape, unknown_rank_without_k_data_is_preserved)
{
    auto context = MakeTopKV2Case(8, -1, {{-2}, {-2}}, false);
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-2}, {-2}});
}

TEST_F(TopKV2InferShape, unknown_rank_with_negative_k_is_rejected)
{
    auto context = MakeTopKV2Case(-1, -1, {{-2}, {-2}});
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(TopKV2InferShape, unknown_rank_with_invalid_k_dtype_is_rejected)
{
    auto context = MakeTopKV2Case(0, -1, {{-2}, {-2}}, false);
    context.inputTensorDesc_[1].dtype_ = ge::DT_FLOAT;
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST_F(TopKV2InferShape, constant_k_replaces_unknown_axis_dimension)
{
    auto context = MakeTopKV2Case(8, -1, {{2, -1}, {2, -1}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{2, 8}, {2, 8}});
}

TEST_F(TopKV2InferShape, constant_k_preserves_unknown_non_axis_dimension)
{
    auto context = MakeTopKV2Case(8, -1, {{-1, -1}, {-1, -1}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 8}, {-1, 8}});
}
