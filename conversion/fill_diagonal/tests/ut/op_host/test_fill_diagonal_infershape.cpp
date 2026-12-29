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
 * \file test_fill_diagonal_infershape.cpp
 * \brief
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class FillDiagonalInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "fill_diagonal Proto Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "fill_diagonal Proto Test TearDown" << std::endl; }
};

TEST_F(FillDiagonalInfershape, fill_diagonal_infershape_diff_test)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FillDiagonal",
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{3, 4}, {3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("fill_value", Ops::Math::AnyValue::CreateFrom<float>(1.5))});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {3, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(FillDiagonalInfershape, DynamicShape)
{
    gert::InfershapeContextPara infershapeContextPara(
        "FillDiagonal",
        {
            {{{-1, 4}, {-1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{-1, 4}, {-1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::InfershapeContextPara::OpAttr("fill_value", Ops::Math::AnyValue::CreateFrom<float>(1.5))});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {-1, 4},
    };
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
