/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include "infershape_case_executor.h"

namespace {
using Attrs = std::vector<gert::InfershapeContextPara::OpAttr>;

void CheckConcat(std::initializer_list<int64_t> x1, std::initializer_list<int64_t> x2, const Attrs& attrs,
                 ge::graphStatus status, const std::vector<std::vector<int64_t>>& expected = {})
{
    gert::InfershapeContextPara params(
        "ConcatV2", {{{x1, x1}, ge::DT_FLOAT, ge::FORMAT_ND}, {{x2, x2}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, attrs);
    ExecuteTestCase(params, status, expected);
}

TEST(ConcatV2InferShape, ConcatenatesAlongSelectedAxis)
{
    const Attrs axisOne = {{"d", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}};
    CheckConcat({2, 3}, {2, 4}, axisOne, ge::GRAPH_SUCCESS, {{2, 7}});
    CheckConcat({2, 3, 4, 5}, {2, 4, 4, 5}, axisOne, ge::GRAPH_SUCCESS, {{2, 7, 4, 5}});
    CheckConcat({2, 3}, {4, 3}, {}, ge::GRAPH_SUCCESS, {{6, 3}});
}

TEST(ConcatV2InferShape, PropagatesDynamicDimensions)
{
    CheckConcat({-1, -1}, {3, 4}, {}, ge::GRAPH_SUCCESS, {{-1, 4}});
    CheckConcat({-2}, {3, 4}, {}, ge::GRAPH_SUCCESS, {{-1, 4}});
    CheckConcat({-2}, {-2}, {}, ge::GRAPH_SUCCESS, {{-2}});
}

TEST(ConcatV2InferShape, RejectsIncompatibleInputs)
{
    CheckConcat({2, 3}, {2, 4}, {}, ge::GRAPH_FAILED);
    CheckConcat({2}, {2, 4}, {}, ge::GRAPH_FAILED);
    CheckConcat({2}, {2}, {{"d", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, ge::GRAPH_FAILED);
}
} // namespace
