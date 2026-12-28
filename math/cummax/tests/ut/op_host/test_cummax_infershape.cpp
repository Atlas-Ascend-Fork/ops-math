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

TEST(CummaxInferShape, Matrix)
{
    gert::InfershapeContextPara context(
        "Cummax", {{{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{3, 2}, {3, 2}});
}

TEST(CummaxInferShape, Scalar)
{
    gert::InfershapeContextPara context(
        "Cummax", {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{}, {}});
}

TEST(CummaxInferShape, Dynamic)
{
    gert::InfershapeContextPara context(
        "Cummax", {{{{-1, 2}, {-1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-1, 2}, {-1, 2}});
}

TEST(CummaxInferShape, UnknownRank)
{
    gert::InfershapeContextPara context(
        "Cummax", {{{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{-2}, {-2}});
}

TEST(CummaxInferShape, MissingInput)
{
    gert::InfershapeContextPara context(
        "Cummax", {{{{3, 2}, {3, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND}});
    context.nullInputIndices_ = {0};
    ExecuteTestCase(context, ge::GRAPH_FAILED, {});
}
