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
 * \file test_tril.cpp
 * \brief kernel UT for Tril operator
 */

#include "gtest/gtest.h"
#include "tikicpulib.h"

#include <cstring>
#include <vector>

#include "../../../op_kernel/tril_apt.cpp"

class TrilTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

// ============================================================================
// Test Case 1: OUTPUT_ZERO mode (tiling key 4) - int32
// All elements below diagonal are zeroed; uses simple SplitAll path
// ============================================================================
TEST_F(TrilTest, test_output_zero_int32)
{
    constexpr int64_t ELEM_NUM = 128;

    size_t byteSize = ELEM_NUM * sizeof(int32_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);

    constexpr size_t workspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TriangulatorTilingData));

    TriangulatorTilingData* tilingData = reinterpret_cast<TriangulatorTilingData*>(tiling);
    tilingData->bufferSize = ELEM_NUM * sizeof(int32_t);
    tilingData->usedCoreNum = 1;
    tilingData->normalCoreProcessNum = ELEM_NUM;
    tilingData->tailCoreProcessNum = ELEM_NUM;

    uint32_t numBlocks = 1;
    ICPU_SET_TILING_KEY(4);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(tril, numBlocks, x, y, workspace, tiling);

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// ============================================================================
// OUTPUT_NORMAL (row-and-col) mode (tiling key 24) - int32
// 覆盖 SplitRowAndCol 的 CopyIn/DoCopyVector/CopyOut 主路径(issue-016 修改点:
// GM 侧 src/dstStride 以 int64 传递), 验证行列非整块切分下的搬运与输出正确性
// ============================================================================
TEST_F(TrilTest, test_output_normal_row_and_col_int32)
{
    constexpr int64_t ROW = 20;
    constexpr int64_t COL = 30;
    constexpr int64_t ROW_INNER = 8;
    constexpr int64_t COL_INNER = 8; // 8*4B=32B, 与 host tiling 的列内 32B 对齐约束一致
    constexpr int64_t DIAG = 0;
    constexpr int64_t ELEM_NUM = ROW * COL;
    // rowOuter=3, colOuter=4, baseBlockNum=12, 单核处理全部块
    constexpr int64_t BASE_BLOCK_NUM = 3 * 4;

    size_t byteSize = ELEM_NUM * sizeof(int32_t);

    uint8_t* x = (uint8_t*)AscendC::GmAlloc(byteSize);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(byteSize);
    std::vector<int32_t> golden(ELEM_NUM, 0);

    int32_t* xHost = reinterpret_cast<int32_t*>(x);
    for (int64_t r = 0; r < ROW; r++) {
        for (int64_t c = 0; c < COL; c++) {
            xHost[r * COL + c] = static_cast<int32_t>(r * COL + c + 1);
            golden[r * COL + c] = (c <= r + DIAG) ? xHost[r * COL + c] : 0;
        }
    }
    std::memset(y, 0xAA, byteSize);

    constexpr size_t workspaceSize = 16 * 1024 * 1024;
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(workspaceSize);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(TriangulatorNormalTilingData));

    TriangulatorNormalTilingData* tilingData = reinterpret_cast<TriangulatorNormalTilingData*>(tiling);
    tilingData->bufferSize = ROW_INNER * COL_INNER * sizeof(int32_t);
    tilingData->row = ROW;
    tilingData->col = COL;
    tilingData->diagOffset = DIAG;
    tilingData->usedCoreNum = 1;
    tilingData->normalCoreProcessNum = BASE_BLOCK_NUM;
    tilingData->tailCoreProcessNum = 0;
    tilingData->rowInner = ROW_INNER;
    tilingData->colInner = COL_INNER;

    uint32_t numBlocks = 1;
    ICPU_SET_TILING_KEY(24);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(tril, numBlocks, x, y, workspace, tiling);

    const int32_t* yHost = reinterpret_cast<const int32_t*>(y);
    for (int64_t i = 0; i < ELEM_NUM; i++) {
        EXPECT_EQ(yHost[i], golden[i]) << "mismatch at index " << i;
    }

    AscendC::GmFree(x);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
