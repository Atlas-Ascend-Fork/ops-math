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
 * \file select_v2_apt.cpp
 * \brief Select_v2 kernel
 */

#include "kernel_operator.h"
#include "arch35/select_v2_dag.h"
#include "arch35/select_v2_struct.h"
#include "atvoss/broadcast/broadcast_sch.h"

using namespace AscendC;

template <uint64_t schMode>
__global__ __aicore__ void select_v2(GM_ADDR condition, GM_ADDR then, GM_ADDR else_, GM_ADDR result, GM_ADDR workspace,
                                     GM_ADDR tiling)
{
    // FP8 payload is selected by raw byte; reuse the uint8 dag for the identical 1-byte layout
    using SelectOp = std::conditional_t<std::is_same_v<DTYPE_THEN, fp8_e4m3fn_t> ||
                                            std::is_same_v<DTYPE_THEN, fp8_e5m2_t>,
                                        SelectV2Op::SelectV2<uint8_t>, SelectV2Op::SelectV2<DTYPE_THEN>>;
    using OpDag = typename SelectOp::OpDag;
    Ops::Base::BroadcastSch<schMode, OpDag> sch(tiling);
    sch.Process(condition, then, else_, result);
}
