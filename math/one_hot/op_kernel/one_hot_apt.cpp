/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file one_hot_apt.cpp
 * \brief
 */

#define TILING_KEY_WITHOUT_UB 1000
#define TILING_KEY_WITH_UB 1001
#define TILING_KEY_WRITE_ONCE 1003
#define TILING_KEY_DOUBLE_BUFFER 1004
#define TILING_KEY_DIRECT 1002

#include "kernel_operator.h"
#include "arch35/one_hot.h"
#include "arch35/one_hot_mix.h"
#include "arch35/one_hot_write_once.h"
#include "arch35/one_hot_direct.h"
using namespace AscendC;

extern "C" __global__ __aicore__ void one_hot(GM_ADDR x, GM_ADDR depth, GM_ADDR on_value, GM_ADDR off_value, GM_ADDR y,
                                              GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    // AIV-only task type for the specialized keys: these paths never touch the cube-side
    // pipeline, so avoid the mix-task scheduling overhead (matters for short kernels where
    // launch/scheduling is a large part of the measured time).
    KERNEL_TASK_TYPE(1002, KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(TILING_KEY_DIRECT)) {
        GET_TILING_DATA_PTR_WITH_STRUCT(OneHotTilingData, tilingData, tiling);
        OneHot::OneHotDirect<DTYPE_X, DTYPE_DEPTH, DTYPE_Y> op;
        op.Init(x, on_value, off_value, y, tilingData);
        op.Process();
        return;
    }
    KERNEL_TASK_TYPE(1003, KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(TILING_KEY_WRITE_ONCE)) {
        GET_TILING_DATA_PTR_WITH_STRUCT(OneHotTilingData, tilingData, tiling);
        TPipe pipe;
        OneHot::OneHotWriteOnce<DTYPE_X, DTYPE_DEPTH, DTYPE_Y> op;
        op.Init(x, depth, on_value, off_value, y, workspace, &pipe, tilingData);
        op.Process();
        return;
    }
    KERNEL_TASK_TYPE(1004, KERNEL_TYPE_AIV_ONLY);
    if (TILING_KEY_IS(TILING_KEY_DOUBLE_BUFFER)) {
        GET_TILING_DATA_PTR_WITH_STRUCT(OneHotTilingData, tilingData, tiling);
        TPipe pipe;
        OneHot::OneHotWriteOnceDbuf<DTYPE_X, DTYPE_DEPTH, DTYPE_Y> op;
        op.Init(x, depth, on_value, off_value, y, workspace, &pipe, tilingData);
        op.Process();
        return;
    }
    TPipe pipe;
    GET_TILING_DATA(tilingData, tiling);
    if (TILING_KEY_IS(TILING_KEY_WITHOUT_UB)) {
        OneHot::OneHot<DTYPE_X, DTYPE_DEPTH, DTYPE_Y> op;
        op.Init(x, depth, on_value, off_value, y, workspace, &tilingData);
        op.Process();
    } else if (TILING_KEY_IS(TILING_KEY_WITH_UB)) {
        OneHot::OneHotMix<DTYPE_X, DTYPE_DEPTH, DTYPE_Y> op;
        op.Init(x, depth, on_value, off_value, y, workspace, &pipe, &tilingData);
        op.Process();
    }
}
