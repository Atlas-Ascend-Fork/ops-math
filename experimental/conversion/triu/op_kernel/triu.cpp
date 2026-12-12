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
 * - Liu Jun <@kbryantttt>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file triu.cpp
 * \brief
 */

#include "triu.h"
enum class AddExampleTilingKey : uint32_t {
    TILING_KEY_NaivePath = 1,
    TILING_KEY_SheerDup = 2,
    TILING_KEY_SheerZero = 3,
    TILING_KEY_FastPath = 4,
};
template <uint32_t schMode>
__global__ __aicore__ void triu(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(TriuTilingData);
    GET_TILING_DATA_WITH_STRUCT(TriuTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(AddExampleTilingKey::TILING_KEY_NaivePath)) {
        NsTriu::Triu<DTYPE_X> op;      // 算子kernel实例获取
        op.Init(x, y, &tilingData, 1); // 算子kernel实例初始化
        op.Process();                  // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(AddExampleTilingKey::TILING_KEY_SheerDup)) {
        NsTriu::Triu<DTYPE_X> op;      // 算子kernel实例获取
        op.Init(x, y, &tilingData, 2); // 算子kernel实例初始化
        op.Process();                  // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(AddExampleTilingKey::TILING_KEY_SheerZero)) {
        NsTriu::Triu<DTYPE_X> op;      // 算子kernel实例获取
        op.Init(x, y, &tilingData, 3); // 算子kernel实例初始化
        op.Process();                  // 算子kernel实例执行
    }
    if constexpr (schMode == static_cast<uint32_t>(AddExampleTilingKey::TILING_KEY_FastPath)) {
        NsTriu::Triu<DTYPE_X> op;      // 算子kernel实例获取
        op.Init(x, y, &tilingData, 4); // 算子kernel实例初始化
        op.Process();                  // 算子kernel实例执行
    }
}
