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
 * \file reduce_any_tiling_key.h
 * \brief reduce_any tiling key
 */

#ifndef _REDUCE_ANY_TILING_KEY_H_
#define _REDUCE_ANY_TILING_KEY_H_

#include "reduce_any_constants.h"
#include "atvoss/reduce/reduce_tiling_key_decl.h"
#include "atvoss/reduce/reduce_tiling_key_decl_non_contiguous.h"

#define REDUCE_ANY_FAST_ROWS 90
#define REDUCE_ANY_FAST_INNER 91
#define REDUCE_ANY_FAST_SMALL 92
#define REDUCE_ANY_FAST_PACKED 93
#define REDUCE_ANY_FAST_WORD 94
#define REDUCE_ANY_FAST_ALIGNED 95
#define REDUCE_ANY_FAST_FULL 96

// Keep aligned output transfers while limiting each core to 32 KiB
// for medium widths and a single UB tile for the widest rows.
#define REDUCE_ANY_FAST_TILE(width)        \
    ((width) <= NsReduceAny::ALIGN_BYTES ? \
         NsReduceAny::SHORT_TILE_ROWS :    \
         ((width) <= NsReduceAny::MEDIUM_ROW_BYTES ? NsReduceAny::MEDIUM_TILE_ROWS : NsReduceAny::WIDE_TILE_ROWS))

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ != 3510)
#include "atvoss/reduce/reduce_tiling_key_sel_non_contiguous.h"
#else
// LoopARCount encodes the live byte count for WORD and log2(row bytes)
// for complete power-of-two tiles. Neither path needs a GM tiling read.
#define REDUCE_ANY_FAST_KEY(pattern, first, last)                                                                   \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY), ASCENDC_TPL_BOOL_SEL(IsContiguous, C1), \
                         ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0),                                                  \
                         ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, pattern),                             \
                         ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_RANGE, 1, first, last),                   \
                         ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0))

#define REDUCE_ANY_WORD_KEY_MIN 1
#define REDUCE_ANY_WORD_KEY_MAX 4
#define REDUCE_ANY_ALIGNED_KEY_MIN 4
#define REDUCE_ANY_ALIGNED_KEY_MAX 11
#define REDUCE_ANY_FULL_KEY_MIN 5
#define REDUCE_ANY_FULL_KEY_MAX 16

ASCENDC_TPL_SEL(REDUCE_ANY_FAST_KEY(REDUCE_ANY_FAST_WORD, REDUCE_ANY_WORD_KEY_MIN, REDUCE_ANY_WORD_KEY_MAX),
                REDUCE_ANY_FAST_KEY(REDUCE_ANY_FAST_ALIGNED, REDUCE_ANY_ALIGNED_KEY_MIN, REDUCE_ANY_ALIGNED_KEY_MAX),
                REDUCE_ANY_FAST_KEY(REDUCE_ANY_FAST_FULL, REDUCE_ANY_FULL_KEY_MIN, REDUCE_ANY_FULL_KEY_MAX),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                                     ASCENDC_TPL_BOOL_SEL(IsContiguous, C1), ASCENDC_TPL_BOOL_SEL(BatchInvariant, C0),
                                     ASCENDC_TPL_UINT_SEL(PatternID, ASCENDC_TPL_UI_LIST, REDUCE_ANY_FAST_ROWS,
                                                          REDUCE_ANY_FAST_INNER, REDUCE_ANY_FAST_SMALL,
                                                          REDUCE_ANY_FAST_PACKED),
                                     ASCENDC_TPL_UINT_SEL(LoopARCount, ASCENDC_TPL_UI_LIST, C0),
                                     ASCENDC_TPL_UINT_SEL(LoopInnerARCount, ASCENDC_TPL_UI_LIST, C0)),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_EMPTY_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_A_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_AR_NORMAL_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_AR_GROUP_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARA_NORMAL_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARA_GROUP_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARAR_NORMAL_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARAR_GROUP_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARAR_NORMAL_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARAR_GROUP_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARARA_NORMAL_NON_CONTIGUOUS()),
                ASCENDC_TPL_ARGS_SEL(REDUCE_TPL_KEY_SEL_ARARARARA_GROUP_NON_CONTIGUOUS()));
#endif

struct ReduceAnyTilingData {
    uint32_t outer;
    uint32_t reduced;
    uint32_t inner;
    uint32_t tile;
};

ASCENDC_TPL_ARGS_DECL(ReduceAny, REDUCE_TPL_KEY_DECL_NON_CONTIGUOUS());

#endif
