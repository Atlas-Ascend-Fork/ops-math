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
 * \file test_dropout_infershape.cpp
 * \brief Dropout InferShape unit test: the y shape equals the x shape, covering a known shape,
 *        a shape with unknown dims, and a scalar input. InferDataType cases are in
 *        tests/ut/op_graph/test_dropout_graph_infer_pass.cpp.
 */
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class DropoutInferShapeTest : public testing::Test {};

// x {4,5}: the output y shape equals x
TEST_F(DropoutInferShapeTest, dropout_infershape_test_case_1)
{
    gert::InfershapeContextPara infershapeContextPara("Dropout", {{{{4, 5}, {4, 5}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                                      {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 5}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// x {4,-1}: any unknown dim makes the whole output rank unknown, y is {-1,-1}
TEST_F(DropoutInferShapeTest, dropout_infershape_test_case_2)
{
    gert::InfershapeContextPara infershapeContextPara("Dropout", {{{{4, -1}, {4, -1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                                      {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// scalar x {}: the output y remains scalar
TEST_F(DropoutInferShapeTest, dropout_infershape_test_case_3)
{
    gert::InfershapeContextPara infershapeContextPara("Dropout", {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                                      {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});

    std::vector<std::vector<int64_t>> expectOutputShape = {{}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}
