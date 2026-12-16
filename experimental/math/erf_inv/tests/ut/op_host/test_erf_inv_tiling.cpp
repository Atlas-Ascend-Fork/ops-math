/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "../../../op_kernel/erf_inv_tiling_data.h"

namespace {
void CheckErfInvTiling(const gert::StorageShape& shape, size_t blocks, const ErfInvTilingData& expected)
{
    const gert::TilingContextPara::TensorDescription tensor(shape, ge::DT_FLOAT, ge::FORMAT_ND);
    struct ErfInvCompileInfo {
    } compileInfo;
    const gert::TilingContextPara para("ErfInv", {tensor}, {tensor}, &compileInfo, 4, 196608);
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.blockNum, blocks);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
    ErfInvTilingData data{};
    ASSERT_EQ(info.tilingDataSize, sizeof(data));
    std::memcpy(&data, info.tilingData.get(), sizeof(data));
    EXPECT_EQ(data.baseElems, expected.baseElems);
    EXPECT_EQ(data.pivot, expected.pivot);
    EXPECT_EQ(data.tileSize, expected.tileSize);
    EXPECT_EQ(data.innerLoops, expected.innerLoops);
}

TEST(ErfInvTiling, EmptyVector) { CheckErfInvTiling({{0}, {0}}, 1, {0, 0, 4096, 0}); }

TEST(ErfInvTiling, ZeroMiddleDimension) { CheckErfInvTiling({{2, 0, 3}, {2, 0, 3}}, 1, {0, 0, 4096, 0}); }

TEST(ErfInvTiling, UnevenCoreDistribution) { CheckErfInvTiling({{11}, {11}}, 4, {2, 3, 4096, 1}); }
} // namespace
