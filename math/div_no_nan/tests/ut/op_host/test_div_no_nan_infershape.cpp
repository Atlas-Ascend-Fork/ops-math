/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class DivNoNanInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DivNoNanInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DivNoNanInfershape TearDown" << std::endl; }
};

// Test: DivNoNan infershape with same shape
TEST_F(DivNoNanInfershape, sortwithindex_infershape_same_shape)
{
    gert::InfershapeContextPara infershapeContextPara("DivNoNan",
                                                      {
                                                          {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                          {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      },
                                                      {
                                                          {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
                                                      });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(DivNoNanInfershape, broadcast_singleton_dimension)
{
    constexpr int64_t rows = 2;
    constexpr int64_t cols = 3;
    const gert::StorageShape x1({rows, cols}, {rows, cols});
    const gert::StorageShape x2({1, cols}, {1, cols});
    gert::InfershapeContextPara params("DivNoNan",
                                       {{x1, ge::DT_INT32, ge::FORMAT_ND}, {x2, ge::DT_INT32, ge::FORMAT_ND}},
                                       {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}});
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, {{rows, cols}});
}

TEST_F(DivNoNanInfershape, reject_incompatible_broadcast_dimensions)
{
    constexpr int64_t rows = 2;
    constexpr int64_t cols = 3;
    const gert::StorageShape x1({rows, cols}, {rows, cols});
    constexpr int64_t otherCols = cols + 1;
    const gert::StorageShape x2({rows, otherCols}, {rows, otherCols});
    gert::InfershapeContextPara params("DivNoNan",
                                       {{x1, ge::DT_INT32, ge::FORMAT_ND}, {x2, ge::DT_INT32, ge::FORMAT_ND}},
                                       {{{{}, {}}, ge::DT_INT32, ge::FORMAT_ND}});
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}
