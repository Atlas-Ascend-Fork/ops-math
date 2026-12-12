/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file histogram_v2_tiling.h
 * \brief Hand-written tiling header for the ascend910b kernel UT. When this file exists,
 *        cmake/ut.cmake force-includes it instead of the header produced by
 *        gen_tiling_head_file.py (which switches generation mode once it greps
 *        REGISTER_TILING_DEFAULT in the arch35 kernel). Field layout matches the
 *        arch22 HistogramV2TilingData in op_host/arch22/histogram_v2_tiling_arch22.h.
 */

#ifndef HISTOGRAM_V2_TILING_DEFH
#define HISTOGRAM_V2_TILING_DEFH

#include "kernel_tiling/kernel_tiling.h"

#define __CCE_UT_TEST__

#pragma pack(1)

struct HistogramV2TilingData {
    int64_t bins;
    int64_t ubBinsLength;

    int64_t formerNum;
    int64_t formerLength;
    int64_t formerLengthAligned;
    int64_t tailLength;
    int64_t tailLengthAligned;

    int64_t formerTileNum;
    int64_t formerTileDataLength;
    int64_t formerTileLeftDataLength;
    int64_t formerTileLeftDataLengthAligned;

    int64_t tailTileNum;
    int64_t tailTileDataLength;
    int64_t tailTileLeftDataLength;
    int64_t tailTileLeftDataLengthAligned;
};

#pragma pack()

// Keep in step with the arch22 HistogramV2TilingData in op_host/arch22/histogram_v2_tiling_arch22.h
// (15 x int64 = 120B). A field-count drift would otherwise compile and let the UT run
// self-consistently against the stale layout; the size also feeds the OOM size table.
static_assert(sizeof(HistogramV2TilingData) == 120,
              "HistogramV2TilingData layout drifted from op_host/arch22/histogram_v2_tiling_arch22.h");

#ifdef __NPU_TILING__
inline[aicore] void InitTilingData(const __gm__ uint8_t* tiling, HistogramV2TilingData* constData)
{
    const __gm__ uint32_t* src = (const __gm__ uint32_t*)tiling;
    uint32_t* dst = (uint32_t*)constData;
    for (auto i = 0; i < sizeof(HistogramV2TilingData) / 4; i++)
        *(dst + i) = *(src + i);
}
#else
inline void InitTilingData(uint8_t* tiling, HistogramV2TilingData* constData)
{
    memcpy(constData, tiling, sizeof(HistogramV2TilingData));
}
#endif

#define CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer)              \
    __ubuf__ tilingStruct* tilingDataPointer = reinterpret_cast<__ubuf__ tilingStruct*>( \
        (__ubuf__ uint8_t*)(tilingPointer));

#define INIT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer) \
    CONVERT_TILING_DATA(tilingStruct, tilingDataPointer, tilingPointer);

#define GET_TILING_DATA_WITH_STRUCT(tilingStruct, tilingData, tilingArg) \
    tilingStruct tilingData;                                             \
    InitTilingData(tilingArg, &tilingData)

#define GET_TILING_DATA(tilingData, tilingArg) \
    HistogramV2TilingData tilingData;          \
    InitTilingData(tilingArg, &tilingData)

#endif
