/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "../../../op_kernel/logical_or.cpp"

namespace {
template <uint32_t mode, typename Reference>
void CheckLogicalOr(const LogicalOrTilingData& data, uint32_t blocks, Reference expected)
{
    const auto size = data.totalLength + 32;
    auto* x1 = static_cast<uint8_t*>(AscendC::GmAlloc(size));
    auto* x2 = static_cast<uint8_t*>(AscendC::GmAlloc(size));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(size));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LogicalOrTilingData)));
    *reinterpret_cast<LogicalOrTilingData*>(tiling) = data;
    for (uint64_t i = 0; i < size; ++i) {
        x1[i] = i % 4 == 0;
        x2[i] = i % 3 == 1;
    }
    std::fill_n(y, size, 0xff);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(mode);
    ICPU_RUN_KF(logical_or<mode>, blocks, x1, x2, y, workspace, tiling);

    for (uint64_t i = 0; i < data.totalLength; ++i) {
        EXPECT_EQ(y[i], expected(x1, x2, i)) << i;
    }
    EXPECT_EQ(y[data.totalLength], 0xff);
    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST(LogicalOrKernel, broadcast_rows_and_columns)
{
    CheckLogicalOr<1>({6, 32, 32, 2, {3, 2}, {0, 1}, {1, 0}}, 1,
                      [](auto x1, auto x2, auto i) { return x1[i / 3] || x2[i % 3]; });
}

TEST(LogicalOrKernel, broadcast_across_tiles_and_cores)
{
    // Input shapes [1, 37] and [7, 1]. Both tile and core boundaries fall inside rows.
    CheckLogicalOr<1>({259, 96, 32, 2, {37, 7}, {1, 0}, {0, 1}}, 3,
                      [](auto x1, auto x2, auto i) { return x1[i % 37] || x2[i / 37]; });
}

TEST(LogicalOrKernel, contiguous_with_tail)
{
    CheckLogicalOr<0>({259, 96, 32, 0, {}, {}, {}}, 3, [](auto x1, auto x2, auto i) { return x1[i] || x2[i]; });
}
} // namespace
