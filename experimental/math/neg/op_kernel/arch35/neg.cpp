/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "atvoss/elewise/elewise_sch_16b.h"
#include "neg_dag.h"
#include "neg_struct.h"
#include "neg_fast.h"

using namespace AscendC;
using namespace Ops::Base;
using namespace NsNeg;

template <uint64_t scheMode, uint64_t dtypeMode, uint64_t layout>
__global__ __aicore__ void neg(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_NONE_TILING;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    if constexpr (scheMode == NEG_FAST_SCHEDULE && layout != NEG_TILED &&
                  (dtypeMode == NEG_MODE_BF16 || dtypeMode == NEG_MODE_FP32)) {
        if constexpr (layout >= NEG_FIXED) {
            if constexpr (dtypeMode == NEG_MODE_BF16) {
                RunFastFixedArch35<uint16_t, layout>(x, y);
            } else {
                RunFastFixedArch35<uint32_t, layout>(x, y);
            }
        } else {
            GET_TILING_DATA_WITH_STRUCT(NegFastTilingData, data, tiling);
            if constexpr (dtypeMode == NEG_MODE_BF16) {
                RunFastArch35<uint16_t, layout>(x, y, data);
            } else {
                RunFastArch35<uint32_t, layout>(x, y, data);
            }
        }
        return;
    }
#endif
    GET_TILING_DATA_PTR_WITH_STRUCT(EleBaseTilingData16B, tilingData, tiling);
    if constexpr (IsSameType<DTYPE_X, bfloat16_t>::value) {
        ElementwiseSch16B<scheMode, NsNeg::NegNeedCast<bfloat16_t>::OpDag> sch(tilingData);
        sch.Init(x, y);
        sch.Process();
    } else {
        ElementwiseSch16B<scheMode, NsNeg::NegNoCast<DTYPE_X>::OpDag> sch(tilingData);
        sch.Init(x, y);
        sch.Process();
    }
}
