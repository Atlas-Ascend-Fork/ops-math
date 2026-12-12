/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file pack_v2.cpp
 * \brief
 */
#include "pack_v2.h"
#include "pack_v2l.h"
#include "pack_v2_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void pack_v2(GM_ADDR x, GM_ADDR y, GM_ADDR z, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PackV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(PackV2TilingData, tilingData, tiling);
    if (schMode == PACK_NORMAL) {
        NsPackV2::PackV2<DTYPE_X> op;  // 算子kernel实例获取
        op.Init(x, y, z, &tilingData); // 算子kernel实例初始化
        op.Process();                  // 算子kernel实例执行
    } else if (schMode == PACK_LAST) {
        NsPackV2L::PackV2L<DTYPE_X> op; // 算子kernel实例获取
        op.Init(x, y, z, &tilingData);
        op.Process();
    }
}
