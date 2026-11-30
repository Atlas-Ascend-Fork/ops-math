/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstddef>
#include <cstdint>
#include "tikicpulib.h"

// The build already compiles the FP16 entry. Instantiate the same entry for BF16.
#undef DTYPE_X
#define DTYPE_X bfloat16_t
#define sort_with_index sort_with_index_bf16_ut
#include "../../../op_kernel/sort_with_index.cpp"
#undef sort_with_index

extern "C" __global__ __aicore__ void sort_with_index(GM_ADDR x, GM_ADDR index, GM_ADDR y, GM_ADDR sortedIndex,
                                                      GM_ADDR workspace, GM_ADDR tiling);

void LaunchSortWithIndex(bool bf16, uint64_t key, size_t blocks, uint8_t* x, uint8_t* index, uint8_t* y,
                         uint8_t* sortedIndex, uint8_t* workspace, uint8_t* tiling)
{
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_SET_TILING_KEY(key);
    if (bf16) {
        ICPU_RUN_KF(sort_with_index_bf16_ut, blocks, x, index, y, sortedIndex, workspace, tiling);
    } else {
        ICPU_RUN_KF(sort_with_index, blocks, x, index, y, sortedIndex, workspace, tiling);
    }
}
