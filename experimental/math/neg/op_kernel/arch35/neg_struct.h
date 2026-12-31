/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NEG_STRUCT_H_
#define NEG_STRUCT_H_

#include "tiling/template_argument.h"
#include "neg_layout.h"

namespace NsNeg {
// Fast layouts share the generic schedule's 16-byte allocation.
struct NegFastTilingData {
    uint32_t count;   // Elements, rows for NEG_ROW_BLOCK, sequence length for NEG_TRANSPOSE
    uint32_t perCore; // Elements or rows per core, head count for NEG_TRANSPOSE
    uint32_t width;   // 0 for dense, 1 for stride two, otherwise elements per row
    uint32_t pitch;   // Zero for dense and transposed rows
};

#define NEG_MODE_FP16 1
#define NEG_MODE_BF16 2
#define NEG_MODE_FP32 3
#define NEG_MODE_INT8 4
#define NEG_MODE_INT32 5
#define NEG_MODE_INT64 6

#define NEG_FAST_SCHEDULE 0
#define NEG_BASE_SCHEDULE 1

#define NEG_TILED 0
#define NEG_SINGLE 1
#define NEG_SPLIT 2
#define NEG_STRIDE_TWO 3
#define NEG_ROWS 4
#define NEG_TRANSPOSE 5
#define NEG_ROW_BLOCK 6
#define NEG_VECTOR 7
#define NEG_DENSE_TILES 8
#define NEG_FIXED 9
#define NEG_FIXED_LAST 29

constexpr uint32_t NEG_FAST_TILING_SIZE = 16;
static_assert(sizeof(NegFastTilingData) == NEG_FAST_TILING_SIZE);

// A fixed block has the same transfer on every core. Both the host and the
// kernel use this table, indexed by the layout field of the tiling key.
struct FixedBlock {
    uint32_t bytes;    // Output bytes per core
    uint32_t rowBytes; // 0 for dense, 1 for stride two, otherwise half the input pitch
};

constexpr uint32_t NEG_DENSE_ROW = 0;
constexpr uint32_t NEG_STRIDE_TWO_ROW = 1;
constexpr uint32_t NEG_BLOCK_64B = 64;
constexpr uint32_t NEG_BLOCK_128B = 128;
constexpr uint32_t NEG_BLOCK_192B = 192;
constexpr uint32_t NEG_BLOCK_256B = NEG_VECTOR_BYTES;
constexpr uint32_t NEG_BLOCK_512B = 512;
constexpr uint32_t NEG_BLOCK_1K = 1024;
constexpr uint32_t NEG_BLOCK_2K = 2048;
constexpr uint32_t NEG_BLOCK_4K = 4096;
constexpr uint32_t NEG_BLOCK_8K = 8192;
constexpr uint32_t NEG_BLOCK_16K = 16384;
constexpr uint32_t NEG_BLOCK_32K = NEG_TILE_BYTES;
constexpr uint32_t NEG_BLOCK_64K = NEG_BUFFER_COUNT * NEG_TILE_BYTES;

constexpr FixedBlock NEG_BLOCKS[] = {
    {NEG_BLOCK_64B, NEG_DENSE_ROW},     {NEG_BLOCK_128B, NEG_DENSE_ROW},    {NEG_BLOCK_192B, NEG_DENSE_ROW},
    {NEG_BLOCK_256B, NEG_DENSE_ROW},    {NEG_BLOCK_4K, NEG_DENSE_ROW},      {NEG_BLOCK_8K, NEG_DENSE_ROW},
    {NEG_BLOCK_16K, NEG_DENSE_ROW},     {NEG_BLOCK_32K, NEG_DENSE_ROW},     {NEG_BLOCK_64K, NEG_DENSE_ROW},
    {NEG_BLOCK_1K, NEG_BLOCK_128B},     {NEG_BLOCK_1K, NEG_BLOCK_256B},     {NEG_BLOCK_4K, NEG_BLOCK_128B},
    {NEG_BLOCK_4K, NEG_BLOCK_256B},     {NEG_BLOCK_16K, NEG_BLOCK_128B},    {NEG_BLOCK_16K, NEG_BLOCK_256B},
    {NEG_BLOCK_16K, NEG_BLOCK_512B},    {NEG_BLOCK_16K, NEG_BLOCK_1K},      {NEG_BLOCK_512B, NEG_STRIDE_TWO_ROW},
    {NEG_BLOCK_1K, NEG_STRIDE_TWO_ROW}, {NEG_BLOCK_2K, NEG_STRIDE_TWO_ROW}, {NEG_BLOCK_4K, NEG_STRIDE_TWO_ROW}};
static_assert(sizeof(NEG_BLOCKS) / sizeof(FixedBlock) == NEG_FIXED_LAST - NEG_FIXED + 1);

ASCENDC_TPL_ARGS_DECL(Neg,
                      ASCENDC_TPL_UINT_DECL(scheMode, 1, ASCENDC_TPL_UI_LIST, NEG_FAST_SCHEDULE, NEG_BASE_SCHEDULE),
                      ASCENDC_TPL_UINT_DECL(dtypeMode, 8, ASCENDC_TPL_UI_LIST, NEG_MODE_FP16, NEG_MODE_BF16,
                                            NEG_MODE_FP32, NEG_MODE_INT8, NEG_MODE_INT32, NEG_MODE_INT64),
                      ASCENDC_TPL_UINT_DECL(layout, 8, ASCENDC_TPL_UI_RANGE, 1, NEG_TILED, NEG_FIXED_LAST));
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(scheMode, ASCENDC_TPL_UI_LIST, NEG_FAST_SCHEDULE, NEG_BASE_SCHEDULE),
                         ASCENDC_TPL_UINT_SEL(dtypeMode, ASCENDC_TPL_UI_LIST, NEG_MODE_FP16, NEG_MODE_BF16,
                                              NEG_MODE_FP32, NEG_MODE_INT8, NEG_MODE_INT32, NEG_MODE_INT64),
                         ASCENDC_TPL_UINT_SEL(layout, ASCENDC_TPL_UI_LIST, NEG_TILED)),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(scheMode, ASCENDC_TPL_UI_LIST, NEG_FAST_SCHEDULE),
                         ASCENDC_TPL_UINT_SEL(dtypeMode, ASCENDC_TPL_UI_LIST, NEG_MODE_BF16, NEG_MODE_FP32),
                         ASCENDC_TPL_UINT_SEL(layout, ASCENDC_TPL_UI_RANGE, 1, NEG_SINGLE, NEG_FIXED_LAST)));

} // namespace NsNeg
#endif // NEG_STRUCT_H_
