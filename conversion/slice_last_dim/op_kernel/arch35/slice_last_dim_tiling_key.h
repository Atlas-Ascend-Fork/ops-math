/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef _SLICE_LAST_DIM_TILING_KEY_H_
#define _SLICE_LAST_DIM_TILING_KEY_H_

#include "ascendc/host_api/tiling/template_argument.h"

#define SLICE_LAST_DIM_COPY_MODE_CONTINUOUS 0
#define SLICE_LAST_DIM_COPY_MODE_STRIDED 1
#define SLICE_LAST_DIM_COPY_MODE_MEMCPY 2
#define SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW 3
// Rows per Gather sub-chunk in CopyMode=READ_FULL_ROW. Shared by tiling (UB budget
// reservation) and kernel (vector Gather workspace allocation).
#define SLICE_LAST_DIM_GATHER_SUB_ROWS 1024
// b8 Gather uses a 16-bit byte-offset window relative to the sub-chunk base.
#define SLICE_LAST_DIM_GATHER_B8_WINDOW_BYTES 65536
// Level-2 Gather loads the offset table in fixed 128-entry vectors per repeat.
#define SLICE_LAST_DIM_GATHER_OFFSET_ALIGN_ROWS 128
static_assert((SLICE_LAST_DIM_GATHER_SUB_ROWS % SLICE_LAST_DIM_GATHER_OFFSET_ALIGN_ROWS) == 0,
              "Gather sub-chunk rows must stay a multiple of the offset-table vector width");
#define SLICE_LAST_DIM_UB_AXIS_0 0
#define SLICE_LAST_DIM_UB_AXIS_1 1

ASCENDC_TPL_ARGS_DECL(SliceLastDim,
                      ASCENDC_TPL_UINT_DECL(copyMode, 8, ASCENDC_TPL_UI_LIST, SLICE_LAST_DIM_COPY_MODE_CONTINUOUS,
                                            SLICE_LAST_DIM_COPY_MODE_STRIDED, SLICE_LAST_DIM_COPY_MODE_MEMCPY,
                                            SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW),
                      ASCENDC_TPL_UINT_DECL(ubAxis, 8, ASCENDC_TPL_UI_RANGE, 1, 0, 1), );

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(copyMode, ASCENDC_TPL_UI_LIST, SLICE_LAST_DIM_COPY_MODE_CONTINUOUS,
                                              SLICE_LAST_DIM_COPY_MODE_STRIDED, SLICE_LAST_DIM_COPY_MODE_MEMCPY,
                                              SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW),
                         ASCENDC_TPL_UINT_SEL(ubAxis, ASCENDC_TPL_UI_RANGE, 1, 0, 1), ), );

#endif
