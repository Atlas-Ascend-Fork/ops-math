/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Authors (accounts): Zhou Jiamin <@zhou-jiamin-666>, Su Tonghua <@sutonghua>
 */

#include <algorithm>
#include <gtest/gtest.h>
#include "tikicpulib.h"
#include "../../../op_kernel/lin_space_d.cpp"

namespace {
template <typename T, uint32_t type>
void CheckLinSpace(T start, T end, int64_t num, uint32_t blocks)
{
    auto* x = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* y = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* n = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* output = static_cast<float*>(AscendC::GmAlloc((num + LIN_SPACE_D_TILE_ELEMENTS) * sizeof(float)));
    auto* workspace = static_cast<uint8_t*>(AscendC::GmAlloc(32));
    auto* tiling = static_cast<uint8_t*>(AscendC::GmAlloc(sizeof(LinSpaceDTilingData)));
    *reinterpret_cast<T*>(x) = start;
    *reinterpret_cast<T*>(y) = end;
    *reinterpret_cast<int64_t*>(n) = num;
    std::fill_n(output, num + LIN_SPACE_D_TILE_ELEMENTS, -1.0f);
    const int64_t tiles = (num + LIN_SPACE_D_TILE_ELEMENTS - 1) / LIN_SPACE_D_TILE_ELEMENTS;
    *reinterpret_cast<LinSpaceDTilingData*>(tiling) = {num, tiles / blocks, tiles % blocks};
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    auto kernel = lin_space_d<type, type>;
    ICPU_RUN_KF(kernel, blocks, x, y, n, reinterpret_cast<uint8_t*>(output), workspace, tiling);

    const float step = num == 1 ? 0.0f : static_cast<float>(end - start) / (num - 1);
    for (int64_t i = 0; i < num; ++i) {
        EXPECT_FLOAT_EQ(output[i], start + step * i) << i;
    }
    EXPECT_EQ(output[num], -1.0f);
    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(n);
    AscendC::GmFree(output);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

TEST(LinSpaceDTest, test_case_float32)
{
    CheckLinSpace<float, LIN_SPACE_D_TPL_FP32>(0, 10, 5, 1);
    CheckLinSpace<float, LIN_SPACE_D_TPL_FP32>(2, 10, 1, 1);
}

TEST(LinSpaceDTest, test_case_int32) { CheckLinSpace<int32_t, LIN_SPACE_D_TPL_INT32>(2, 10, 4, 1); }

TEST(LinSpaceDTest, multiple_tiles_per_core_with_tail)
{
    CheckLinSpace<float, LIN_SPACE_D_TPL_FP32>(0, 32768, 32769, 4);
}
} // namespace
