/* Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_expandv_infershape.cpp
 * \brief Expandv infershape UT.
 */

#include <gtest/gtest.h>
#include <vector>

#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

class ExpandvInfershape : public testing::Test {};

TEST_F(ExpandvInfershape, infer_shape_normal_broadcast)
{
    std::vector<int64_t> targetShape = {4, 5, 3};
    gert::InfershapeContextPara infershapeContextPara(
        "Expandv",
        {
            {{{4, 1, 3}, {4, 1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr("shape",
                                                Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(targetShape)),
        });
    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5, 3}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ExpandvInfershape, rejects_target_rank_above_tiling_capacity)
{
    // tiling data / kernel hold at most 10 dims; a longer shape attr must be rejected
    // instead of being accepted here and overflowing the fixed-size arrays in tiling.
    // The first eight dims are 1 so the only reason to reject is the rank limit itself.
    std::vector<int64_t> targetShape = {1, 1, 1, 1, 1, 1, 1, 1, 4, 1, 3};
    gert::InfershapeContextPara infershapeContextPara(
        "Expandv",
        {
            {{{4, 1, 3}, {4, 1, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr("shape",
                                                Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(targetShape)),
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(ExpandvInfershape, rejects_input_rank_above_tiling_capacity)
{
    std::vector<int64_t> shape11 = {1, 1, 1, 1, 1, 1, 1, 1, 4, 1, 3};
    gert::StorageShape inputShape({1, 1, 1, 1, 1, 1, 1, 1, 4, 1, 3}, {1, 1, 1, 1, 1, 1, 1, 1, 4, 1, 3});
    gert::InfershapeContextPara infershapeContextPara(
        "Expandv",
        {
            {inputShape, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::InfershapeContextPara::OpAttr("shape",
                                                Ops::Math::AnyValue::CreateFrom<std::vector<int64_t>>(shape11)),
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}
