/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#include "arch35/slice_with_axes.h"
#include "arch35/slice_with_axes_tiling_data.h"
#include "arch35/slice_with_axes_tiling_key.h"

#ifdef __CCE_AICORE_SUPPORT_SIMT__
#include "arch35/slice_with_axes_simt.h"
#endif

using namespace NsSliceWithAxes;

template <uint8_t UbAxis>
__global__ __aicore__ void slice_with_axes(GM_ADDR x, GM_ADDR offsets, GM_ADDR size, GM_ADDR y, GM_ADDR workspace,
                                           GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(SliceWithAxesTilingData);
    GET_TILING_DATA_WITH_STRUCT(SliceWithAxesTilingData, tilingData, tiling);
    if constexpr (UbAxis == SIMT_TILING_KEY) {
#ifdef __CCE_AICORE_SUPPORT_SIMT__
        ProcessSimtSlice<DTYPE_X>(x, y, &tilingData);
#else
        static_assert(UbAxis != SIMT_TILING_KEY, "SliceWithAxes SIMT tiling requires compiler SIMT support");
#endif
    } else {
        KernelSliceWithAxes<DTYPE_X, UbAxis> op;
        op.Init(x, y, &tilingData);
        op.Process();
    }
}
