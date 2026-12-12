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
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file expandv_tiling_key.h
 * \brief expandv tiling key declare
 */

#ifndef __EXPANDV_TILING_KEY_H__
#define __EXPANDV_TILING_KEY_H__

#include "ascendc/host_api/tiling/template_argument.h"

/* Mode场景定义 */
#define ELEMENTWISE_TPL_SCH_MODE_0 0
#define ELEMENTWISE_TPL_SCH_MODE_1 1
#define ELEMENTWISE_TPL_SCH_MODE_2 2
#define ELEMENTWISE_TPL_SCH_MODE_3 3
#define ELEMENTWISE_TPL_SCH_MODE_4 4
#define ELEMENTWISE_TPL_SCH_MODE_5 5
#define ELEMENTWISE_TPL_SCH_MODE_6 6
#define ELEMENTWISE_TPL_SCH_MODE_7 7
#define ELEMENTWISE_TPL_SCH_MODE_8 8
#define ELEMENTWISE_TPL_SCH_MODE_9 9

/* 继续定义其他Mode场景... */

/* 模板参数 */
ASCENDC_TPL_ARGS_DECL(
    Expandv, ASCENDC_TPL_UINT_DECL(
                 schMode, 4, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0, ELEMENTWISE_TPL_SCH_MODE_1,
                 ELEMENTWISE_TPL_SCH_MODE_2, ELEMENTWISE_TPL_SCH_MODE_3, ELEMENTWISE_TPL_SCH_MODE_4,
                 ELEMENTWISE_TPL_SCH_MODE_5, ELEMENTWISE_TPL_SCH_MODE_6, ELEMENTWISE_TPL_SCH_MODE_7,
                 ELEMENTWISE_TPL_SCH_MODE_8, ELEMENTWISE_TPL_SCH_MODE_9));

/* 模板参数组合 */
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(
    schMode, ASCENDC_TPL_UI_LIST, ELEMENTWISE_TPL_SCH_MODE_0, ELEMENTWISE_TPL_SCH_MODE_1, ELEMENTWISE_TPL_SCH_MODE_2,
    ELEMENTWISE_TPL_SCH_MODE_3, ELEMENTWISE_TPL_SCH_MODE_4, ELEMENTWISE_TPL_SCH_MODE_5, ELEMENTWISE_TPL_SCH_MODE_6,
    ELEMENTWISE_TPL_SCH_MODE_7, ELEMENTWISE_TPL_SCH_MODE_8, ELEMENTWISE_TPL_SCH_MODE_9)));

#endif