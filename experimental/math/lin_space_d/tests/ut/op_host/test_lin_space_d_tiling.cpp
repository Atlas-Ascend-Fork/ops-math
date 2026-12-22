/**
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jiamin <@zhou-jiamin-666>
 * - Su Tonghua <@sutonghua>
 */

#include <iostream>
#include <gtest/gtest.h>
#include "lin_space_d_tiling.h"
#include "../../../op_kernel/lin_space_d_tiling_data.h"
#include "../../../op_kernel/lin_space_d_tiling_key.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace optiling;

class LinSpaceDTiling : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "LinSpaceDTiling SetUp" << endl; }
    static void TearDownTestCase() { cout << "LinSpaceDTiling TearDown" << endl; }
};

static bool RunLinSpaceDTiling(int64_t num, ge::DataType dtype, TilingInfo& info)
{
    optiling::LinSpaceDCompileInfo compileInfo;
    gert::TilingContextPara para("LinSpaceD",
                                 {{{{1}, {1}}, dtype, ge::FORMAT_ND},
                                  {{{1}, {1}}, dtype, ge::FORMAT_ND},
                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &num}},
                                 {{{{num}, {num}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    return ExecuteTiling(para, info);
}

TEST_F(LinSpaceDTiling, test_tiling_float32)
{
    // Only the scalar input and tiling metadata are allocated, even for outputs larger than 16 GiB.
    for (int64_t num : {0LL, 1LL, 8LL, 9LL, 128LL, 1048577LL, 4294967295LL, 4294967296LL, 4294967297LL}) {
        SCOPED_TRACE(num);
        TilingInfo info;
        ASSERT_TRUE(RunLinSpaceDTiling(num, ge::DT_FLOAT, info));
        ASSERT_EQ(info.tilingDataSize, sizeof(LinSpaceDTilingData));
        ASSERT_GT(info.blockNum, 0U);
        const auto* data = reinterpret_cast<const LinSpaceDTilingData*>(info.tilingData.get());
        EXPECT_EQ(data->totalLength, num);
        EXPECT_LT(data->extraTiles, static_cast<int64_t>(info.blockNum));
        const int64_t tiles = data->tilesPerCore * static_cast<int64_t>(info.blockNum) + data->extraTiles;
        EXPECT_EQ(tiles, (num + 7) / 8);
        EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(ge::DT_FLOAT, ge::DT_FLOAT));
    }
}

TEST_F(LinSpaceDTiling, test_tiling_bf16)
{
    TilingInfo info;
    ASSERT_TRUE(RunLinSpaceDTiling(64, ge::DT_BF16, info));
    EXPECT_EQ(info.tilingKey, GET_TPL_TILING_KEY(ge::DT_BF16, ge::DT_BF16));
}

TEST_F(LinSpaceDTiling, test_tiling_invalid_dtype)
{
    TilingInfo info;
    EXPECT_FALSE(RunLinSpaceDTiling(10, ge::DT_DOUBLE, info));
}

TEST_F(LinSpaceDTiling, test_tiling_negative_num)
{
    TilingInfo info;
    EXPECT_FALSE(RunLinSpaceDTiling(-1, ge::DT_FLOAT, info));
}
