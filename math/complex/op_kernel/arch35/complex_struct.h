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
 * \file complex_struct.h
 * \brief complex broadcast template struct
 */
#ifndef COMPLEX_STRUCT_H_
#define COMPLEX_STRUCT_H_

#include "atvoss/broadcast/broadcast_base_struct.h"

using namespace Ops::Base;

// 静态Tensor sch模式值
#define COMPLEX_TPL_SCH_MODE_ONE_DIM_ADVANCE 202
// 空输出走自定义调度分支，不进入 BroadcastSch
#define COMPLEX_TPL_SCH_MODE_EMPTY 999

struct ComplexEmptyTilingData {
    int64_t numel;
};

ASCENDC_TPL_ARGS_DECL(Complex, BRC_TEMP_SCH_MODE_KEY_DECL(schMode));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(BRC_TEMP_SCH_MODE_KEY_SEL(schMode)),
                ASCENDC_TPL_ARGS_SEL(BRC_TEMP_SCH_CUSTOM_MODE_KEY_SEL(schMode)));
#endif // COMPLEX_STRUCT_H_
