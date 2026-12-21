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
 * \file xlogy_struct.h
 * \brief Xlogy TilingKey — 模板参数：RANK 按实际 rank 映射到 4、8 或框架最大维数
 */
#ifndef XLOGY_STRUCT_H_
#define XLOGY_STRUCT_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define XLOGY_RANK_4 4
#define XLOGY_RANK_8 8
#define XLOGY_RANK_MAX 25

ASCENDC_TPL_ARGS_DECL(Xlogy,
                      ASCENDC_TPL_UINT_DECL(RANK, 8, ASCENDC_TPL_UI_LIST, XLOGY_RANK_4, XLOGY_RANK_8, XLOGY_RANK_MAX));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, XLOGY_RANK_4)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, XLOGY_RANK_8)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(RANK, ASCENDC_TPL_UI_LIST, XLOGY_RANK_MAX)));

#endif // XLOGY_STRUCT_H_
