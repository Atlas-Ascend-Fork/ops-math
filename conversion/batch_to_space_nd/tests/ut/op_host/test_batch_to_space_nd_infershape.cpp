/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <gtest/gtest.h>
#include <iostream>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

class BatchToSpaceNDInfershapeTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BatchToSpaceNDInfershapeTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BatchToSpaceNDInfershapeTest TearDown" << std::endl; }
};

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_basic_4d)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, 2, 1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_rank)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// Non-const block_shape (dynamic input): shape inference cannot be performed, expect unknown rank output
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_dynamic_block_shape_unknown_rank)
{
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_shape_4d)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{-1, -1, -1, -1}, {-1, -1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1, -1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_shape_spatial_remain)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, -1, -1, -1}, {4, -1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, -1, -1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_shape_with_crops)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {1, 1, 1, 1};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{8, -1, 6, 6}, {8, -1, 6, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, -1, 10, 6}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_batch_dim)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{-1, 1, 4, 4}, {-1, 1, 4, 4}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, 2, 8, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_spatial_dim)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, -1, -1}, {4, 1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, -1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_rank_5d)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{-1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{-1, -1, -1, -1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_shape_partial)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{16, 3, -1, 10}, {16, 3, -1, 10}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{4, 6, -1, 10}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_unknown_shape_with_asymmetric_crops)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {2, 1, 0, 3};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{8, -1, -1, -1}, {8, -1, -1, -1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, -1, -1, -1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_4d_with_crop)
{
    std::vector<int32_t> blockShapeValues = {4, 4};
    std::vector<int32_t> cropsValues = {1, 1, 2, 1};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{16, 1, 8, 8}, {16, 1, 8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, 29, 8}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_5d)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{8, 1, 2, 2, 2}, {8, 1, 2, 2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 2, 4, 2, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_large_batch)
{
    std::vector<int32_t> blockShapeValues = {4, 4};
    std::vector<int32_t> cropsValues = {1, 2, 2, 3};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{32, 3, 10, 10}, {32, 3, 10, 10}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 9, 35, 10}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_block_shape_1)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 4, 4}, {4, 1, 4, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, 8, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_asymmetric_crops)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {1, 0, 0, 1};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{8, 1, 6, 6}, {8, 1, 6, 6}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 1, 11, 6}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_different_dtypes)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_INT8, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, 4, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_height)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {1, 1, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 4}, {4, 1, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 0, 2, 4}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_width)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 3, 5};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 4, 1}, {4, 1, 4, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 2, 0, 1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_both_spatial)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {1, 1, 1, 1};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 0, 0, 1}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_all_spatial)
{
    std::vector<int32_t> blockShapeValues = {2, 2, 1};
    std::vector<int32_t> cropsValues = {1, 1, 2, 0, 0, 1};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{3, 2}, {3, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 0, 0, 0}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_negative_block_shape)
{
    std::vector<int32_t> blockShapeValues = {-1, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_negative_block_shape_with_unknown_rank)
{
    std::vector<int32_t> blockShapeValues = {-1, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_zero_block_shape_should_fail)
{
    std::vector<int32_t> blockShapeValues = {0, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_with_large_crops)
{
    std::vector<int32_t> blockShapeValues = {4, 4};
    std::vector<int32_t> cropsValues = {2, 1, 3, 3};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{16, 1, 2, 2}, {16, 1, 2, 2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 1, 2, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_5d)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {1, 1, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{8, 1, 1, 2, 2}, {8, 1, 1, 2, 2}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_INT32, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 0, 2, 2, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_output_dim_zero_asymmetric_crops)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {2, 0, 0, 2};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    std::vector<std::vector<int64_t>> expectOutputShape = {{1, 0, 2, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_block_shape_zero_first_dim)
{
    std::vector<int32_t> blockShapeValues = {0, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_block_shape_zero_both_dims)
{
    std::vector<int32_t> blockShapeValues = {0, 0};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// Block_shape with float dtype (unsupported for integer const data); expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_init_fail_block_shape_dtype)
{
    std::vector<float> blockShapeValues = {2.0f, 2.0f};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_crops_add_overflow)
{
    const int64_t maxValue = std::numeric_limits<int64_t>::max();
    std::vector<int64_t> blockShapeValues = {1, 1};
    std::vector<int64_t> cropsValues = {maxValue, 1, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{1, 1, 1, 1}, {1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_x_mul_block_overflow)
{
    std::vector<int64_t> blockShapeValues = {static_cast<int64_t>(1) << 40, 1};
    std::vector<int64_t> cropsValues = {0, 0, 0, 0};
    const int64_t spatial = static_cast<int64_t>(1) << 24;

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{1, spatial, 1, 1}, {1, spatial, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT64, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// block_shape / crops 为 int64（算子定义支持的另一种 dtype，上方既有用例均为 int32），以及调用点对读取失败的处理。
// 读取函数各 dtype 分支由 common/tests/ut/op_host/test_infershape_const_util_infershape.cpp 直接覆盖。
// 统一构造：x {12,2,2,2}，block_shape {2,3} 且为 const（N_out = 12 / 2 / 3 = 2），
// crops {1,1,1,1} 且为 const（H_out = 2*2 - (1+1) = 2，W_out = 2*3 - (1+1) = 4）
static gert::InfershapeContextPara BuildConstCase(ge::DataType blockDtype, void* blockValues, ge::DataType cropsDtype,
                                                  void* cropsValues)
{
    return gert::InfershapeContextPara("BatchToSpaceND",
                                       {
                                           {{{12, 2, 2, 2}, {12, 2, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                           {{{2}, {2}}, blockDtype, ge::FORMAT_ND, true, blockValues},
                                           {{{2, 2}, {2, 2}}, cropsDtype, ge::FORMAT_ND, true, cropsValues},
                                       },
                                       {
                                           {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                       });
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_block_shape_int64)
{
    std::vector<int64_t> blockShapeValues = {2, 3};
    std::vector<int32_t> cropsValues = {1, 1, 1, 1};
    auto infershapeContextPara = BuildConstCase(ge::DT_INT64, blockShapeValues.data(), ge::DT_INT32,
                                                cropsValues.data());

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 2, 4, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_crops_int64)
{
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<int64_t> cropsValues = {1, 1, 1, 1};
    auto infershapeContextPara = BuildConstCase(ge::DT_INT32, blockShapeValues.data(), ge::DT_INT64,
                                                cropsValues.data());

    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 2, 4, 2}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

// crops 为 const 但读取失败时，本算子直接推理失败（与回退为未知维度的算子不同）。
// 当前 UT 框架无法构造"有 device 地址但无 host 数据"的输入，这里以不支持的 dtype 触发同一条读取失败路径
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_init_fail_crops_dtype)
{
    std::vector<int32_t> blockShapeValues = {2, 3};
    std::vector<float> cropsValues = {1.0f, 1.0f, 1.0f, 1.0f};
    auto infershapeContextPara = BuildConstCase(ge::DT_INT32, blockShapeValues.data(), ge::DT_FLOAT,
                                                cropsValues.data());

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// block_shape length (2) is not less than x rank (2); expect GRAPH_FAILED before indexing spatial dims
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_block_shape_len_ge_x_rank)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// x rank 1 is below the minimum rank 2; expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_x_rank_lt_two)
{
    std::vector<int32_t> blockShapeValues = {2};
    std::vector<int32_t> cropsValues = {0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{1, 2}, {1, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// crops shape [M, 2] does not match block_shape length; expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_crops_shape_mismatch)
{
    std::vector<int32_t> blockShapeValues = {2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2}, {4, 1, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// x rank 9 exceeds the maximum rank 8; expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_x_rank_gt_eight)
{
    std::vector<int32_t> blockShapeValues = {2};
    std::vector<int32_t> cropsValues = {0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{2, 1, 1, 1, 1, 1, 1, 1, 1}, {2, 1, 1, 1, 1, 1, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{1, 2}, {1, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// block_shape must be a 1D tensor; expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_block_shape_not_1d)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, 0, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 1, 1}, {4, 1, 1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 2}, {1, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// Negative crops values are not allowed; expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_negative_crops)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {0, -1, 0, 0};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}

// Crops exceeding the expanded spatial dimension produce a negative output dim; expect GRAPH_FAILED
TEST_F(BatchToSpaceNDInfershapeTest, batch_to_space_nd_rejects_negative_output_dim)
{
    std::vector<int32_t> blockShapeValues = {2, 2};
    std::vector<int32_t> cropsValues = {1, 1, 3, 3};

    gert::InfershapeContextPara infershapeContextPara(
        "BatchToSpaceND",
        {
            {{{4, 1, 2, 2}, {4, 1, 2, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2}, {2}}, ge::DT_INT32, ge::FORMAT_ND, true, blockShapeValues.data()},
            {{{2, 2}, {2, 2}}, ge::DT_INT32, ge::FORMAT_ND, true, cropsValues.data()},
        },
        {
            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
        });

    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED);
}
