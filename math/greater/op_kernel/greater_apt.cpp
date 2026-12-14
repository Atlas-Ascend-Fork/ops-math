/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "arch35/greater_dag.h"
#include "arch35/greater_struct.h"
#include "atvoss/broadcast/broadcast_sch.h"

using namespace AscendC;
using namespace Ops::Base;

template <uint64_t schMode, uint64_t userDef>
__global__ __aicore__ void greater(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    if constexpr (userDef == 1 &&
                  (std::is_same<DTYPE_X1, fp8_e4m3fn_t>::value || std::is_same<DTYPE_X1, fp8_e5m2_t>::value)) {
        // FP8 输入：uint8 位搬运 + 视图解码 DAG，走框架调度（schMode 由 BroadcastBaseTiling 决定）
        using OpDag = GreaterOp::GreaterFp8ViewCompute<DTYPE_X1>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    } else if constexpr (std::is_same<DTYPE_X1, fp8_e4m3fn_t>::value || std::is_same<DTYPE_X1, fp8_e5m2_t>::value) {
        // FP8 × userDef=0 实例运行不可达（host tiling 对 FP8 恒选 userDef=1）；
        // 引用一次 tiling 结构体供 opc 反推本实例的 tiling 结构体大小，须与 userDef=1 实例同型
        using OpDag = GreaterOp::GreaterFp8ViewCompute<DTYPE_X1>::OpDag;
        REGISTER_NONE_TILING;
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
        GET_TILING_DATA_WITH_STRUCT(Ops::Base::BroadcastBaseTilingData<OpDag>, unusedTilingData, tiling);
        ASCENDC_ASSERT(false, "FP8 greater must select userDef=1 on host tiling.");
        return;
    } else if constexpr (userDef == 1) {
        // 非 FP8 × userDef=1 实例运行不可达（host tiling 对存量 dtype 恒选 userDef=0）；
        // 引用一次与本 dtype 常规 DAG 同型的 tiling 结构体，供 opc 反推本实例的 tiling 结构体大小
        if constexpr (std::is_same<DTYPE_X1, bool>::value) {
            using OpDag = GreaterOp::GreaterCompute<int8_t>::OpDag;
            REGISTER_NONE_TILING;
            KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
            GET_TILING_DATA_WITH_STRUCT(Ops::Base::BroadcastBaseTilingData<OpDag>, unusedTilingData, tiling);
        } else {
            using OpDag = GreaterOp::GreaterCompute<DTYPE_X1>::OpDag;
            REGISTER_NONE_TILING;
            KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
            GET_TILING_DATA_WITH_STRUCT(Ops::Base::BroadcastBaseTilingData<OpDag>, unusedTilingData, tiling);
        }
        ASCENDC_ASSERT(false, "Non-FP8 greater must select userDef=0 on host tiling.");
        return;
    } else if constexpr (std::is_same<DTYPE_X1, bool>::value) {
        using OpDag = GreaterOp::GreaterCompute<int8_t>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    } else {
        using OpDag = GreaterOp::GreaterCompute<DTYPE_X1>::OpDag;
        BroadcastSch<schMode, OpDag> sch(tiling);
        sch.Process(x1, x2, y);
    }
}
