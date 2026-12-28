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
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace {
void CheckHistogramShape(const gert::StorageShape& input, ge::graphStatus expected)
{
    gert::InfershapeContextPara context(
        "Histogram", {{input, ge::DT_FLOAT, ge::FORMAT_ND}}, {{{}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::InfershapeContextPara::OpAttr("bins", Ops::Math::AnyValue::CreateFrom<int64_t>(3))});
    ExecuteTestCase(context, expected, {{3}});
}

TEST(HistogramInferShape, Scalar) { CheckHistogramShape({{}, {}}, ge::GRAPH_SUCCESS); }

TEST(HistogramInferShape, UnknownRank) { CheckHistogramShape({{-2}, {-2}}, ge::GRAPH_SUCCESS); }

TEST(HistogramInferShape, MaximumRank)
{
    CheckHistogramShape({{1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1}}, ge::GRAPH_SUCCESS);
}

TEST(HistogramInferShape, RankExceedsLimit)
{
    CheckHistogramShape({{1, 1, 1, 1, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::GRAPH_FAILED);
}
} // namespace
