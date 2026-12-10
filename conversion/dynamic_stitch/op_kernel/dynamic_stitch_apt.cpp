/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_stitch_apt.cpp
 * \brief
 */

#include "arch35/dynamic_stitch_indices_deduplicate.h"
#include "arch35/dynamic_stitch_scatter_simd.h"
#include "arch35/dynamic_stitch_scatter_simt.h"

#define TILING_KEY_SIMT_B8 100001
#define TILING_KEY_SIMT_B16 100002
#define TILING_KEY_SIMT_B32 100004
#define TILING_KEY_SIMT_B64 100008
#define TILING_KEY_SIMD_B8 200001
#define TILING_KEY_SIMD_B16 200002
#define TILING_KEY_SIMD_B32 200004
#define TILING_KEY_SIMD_B64 200008

using namespace DynamicStitch;

__global__ __aicore__ void dynamic_stitch(GM_ADDR indices, GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
    if (g_coreType == AIC) {
        return;
    }
    if (workspace == nullptr) {
        return;
    }
    REGISTER_TILING_DEFAULT(DynamicStitchTilingData);
    GET_TILING_DATA_WITH_STRUCT(DynamicStitchTilingData, tilingData, tiling);
    TPipe pipe;

    SetSysWorkspace(workspace);
    GM_ADDR usrWorkSpace = AscendC::GetUserWorkspace(workspace);
    // 索引去重
    DynamicStitch::DynamicStitchIndicesDeDuplicate<float> deDuplicateOp(&pipe, &tilingData);
    deDuplicateOp.Init(indices, usrWorkSpace);
    deDuplicateOp.Process();
    pipe.Reset();

    // tensor处理, 2个模版，8个tilingKey
    if (TILING_KEY_IS(TILING_KEY_SIMT_B8)) {
        DynamicStitch::DynamicStitchScatterSimt<int8_t> scatterSimtOp(&pipe, &tilingData);
        scatterSimtOp.Init(x, y, usrWorkSpace);
        scatterSimtOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_B16)) {
        DynamicStitch::DynamicStitchScatterSimt<int16_t> scatterSimtOp(&pipe, &tilingData);
        scatterSimtOp.Init(x, y, usrWorkSpace);
        scatterSimtOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_B32)) {
        DynamicStitch::DynamicStitchScatterSimt<int32_t> scatterSimtOp(&pipe, &tilingData);
        scatterSimtOp.Init(x, y, usrWorkSpace);
        scatterSimtOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMT_B64)) {
        DynamicStitch::DynamicStitchScatterSimt<int64_t> scatterSimtOp(&pipe, &tilingData);
        scatterSimtOp.Init(x, y, usrWorkSpace);
        scatterSimtOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_B8)) {
        DynamicStitch::DynamicStitchScatterSimd<int8_t> scatterSimdOp(&pipe, &tilingData);
        scatterSimdOp.Init(indices, x, y, usrWorkSpace);
        scatterSimdOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_B16)) {
        DynamicStitch::DynamicStitchScatterSimd<int16_t> scatterSimdOp(&pipe, &tilingData);
        scatterSimdOp.Init(indices, x, y, usrWorkSpace);
        scatterSimdOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_B32)) {
        DynamicStitch::DynamicStitchScatterSimd<int32_t> scatterSimdOp(&pipe, &tilingData);
        scatterSimdOp.Init(indices, x, y, usrWorkSpace);
        scatterSimdOp.Process();
        pipe.Reset();
    } else if (TILING_KEY_IS(TILING_KEY_SIMD_B64)) {
        DynamicStitch::DynamicStitchScatterSimd<int64_t> scatterSimdOp(&pipe, &tilingData);
        scatterSimdOp.Init(indices, x, y, usrWorkSpace);
        scatterSimdOp.Process();
        pipe.Reset();
    }
}
