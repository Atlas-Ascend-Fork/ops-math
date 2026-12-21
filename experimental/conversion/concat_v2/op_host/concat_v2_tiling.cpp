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
 * - Tu Yuanhang <@TuYHAAAAAA>
 * - Su Tonghua <@sutonghua>
 */

/*!
 * \file concat_v2_tiling.cpp
 * \brief
 */
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/concat_v2_tiling_data.h"
#include "../op_kernel/concat_v2_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 2;
const int32_t BLOCK_DIM = 8;
const int32_t DOUBLE = 2;

const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;

static inline uint64_t AlignUp(uint64_t x, uint64_t a)
{
    if (a == 0) {
        return x;
    }
    return (x + a - 1) / a * a;
}
struct ConcatV2CompileInfo {};

// 获取平台信息如ubSize, coreNum
static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    // 获取ubsize coreNum
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

static bool GetMatrixSize(const gert::Shape& shape, uint64_t& rows, uint64_t& cols)
{
    const size_t rank = shape.GetDimNum();
    if (rank == 0) {
        return false;
    }
    rows = 1;
    for (size_t i = 0; i + 1 < rank; ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0 || (rows != 0 && static_cast<uint64_t>(dim) > INT32_MAX / rows)) {
            return false;
        }
        rows *= dim;
    }
    const int64_t width = shape.GetDim(rank - 1);
    if (width < 0 || width > UINT32_MAX) {
        return false;
    }
    cols = width;
    return true;
}

// tiling 分发入口
static ge::graphStatus ConcatV2TilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    int64_t coreNum = 0;
    OP_CHECK_IF(GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "GetPlatformInfo error"), return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);

    ConcatV2TilingData* tiling = context->GetTilingData<ConcatV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ConcatV2TilingData), 0, sizeof(ConcatV2TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    auto attrs = context->GetAttrs();
    int64_t d = 0; // 默认值
    if (attrs) {
        const int64_t* attrA = attrs->GetInt(0);
        if (attrA != nullptr) {
            d = *attrA;
        }
    }
    const auto xShape = context->GetInputTensor(0)->GetOriginShape();
    const auto yShape = context->GetInputTensor(1)->GetOriginShape();
    const auto inputDataType = context->GetInputTensor(0)->GetDataType();
    context->SetBlockDim(BLOCK_DIM);
    uint32_t typeSize = sizeof(float);
    switch (inputDataType) {
        case ge::DT_FLOAT16:
            typeSize = sizeof(uint16_t);
            break;
        case ge::DT_FLOAT:
            typeSize = sizeof(float);
            break;
        case ge::DT_INT32:
            typeSize = sizeof(int32_t);
            break;
        case ge::DT_INT16:
            typeSize = sizeof(int16_t);
            break;
        case ge::DT_UINT8:
            typeSize = sizeof(uint8_t);
            break;
        default:
            // 不支持的数据类型
            return ge::GRAPH_FAILED;
    }
    const int32_t dimNum = xShape.GetDimNum();
    OP_CHECK_IF(d < 0 || d >= dimNum || xShape.GetDimNum() != yShape.GetDimNum(),
                OP_LOGE(context, "ConcatV2 requires equal ranks and an axis within rank."), return ge::GRAPH_FAILED);
    for (int32_t i = 0; i < dimNum; ++i) {
        OP_CHECK_IF(i != d && xShape.GetDim(i) != yShape.GetDim(i),
                    OP_LOGE(context, "ConcatV2 dimensions must match outside the concat axis."),
                    return ge::GRAPH_FAILED);
    }
    // Kernel row indices are int32_t, while GM element offsets and lengths are uint32_t.
    uint64_t x1 = 0;
    uint64_t y1 = 0;
    uint64_t x2 = 0;
    uint64_t y2 = 0;
    OP_CHECK_IF(!GetMatrixSize(xShape, x1, x2) || !GetMatrixSize(yShape, y1, y2),
                OP_LOGE(context, "ConcatV2 requires non-negative dimensions, int32 row counts and uint32 widths."),
                return ge::GRAPH_FAILED);
    const bool lastAxis = d == dimNum - 1;
    const uint64_t totalRows = lastAxis ? x1 : x1 + y1;
    const uint64_t totalLengthx = x1 * x2;
    const uint64_t totalLengthy = y1 * y2;
    const uint64_t totalLengthz = totalLengthx + totalLengthy;
    OP_CHECK_IF(totalRows > INT32_MAX || totalLengthz > UINT32_MAX,
                OP_LOGE(context, "ConcatV2 output row count exceeds INT32_MAX or element count exceeds UINT32_MAX."),
                return ge::GRAPH_FAILED);

    if (totalLengthz == 0) {
        // The zero-initialized tiling tells the kernel to skip all memory accesses.
        context->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }
    const uint32_t z2 = lastAxis ? x2 + y2 : x2;

    // 核间划分//1
    uint32_t big_core_num = x1 % BLOCK_DIM;
    uint32_t small_core_num = BLOCK_DIM - big_core_num;
    uint32_t small_tile_length = x1 / BLOCK_DIM;   // 小核分到的行数
    uint32_t big_tile_length = x1 / BLOCK_DIM + 1; // 大核分到的行数
    // 0
    uint32_t sbig_core_num = totalRows % BLOCK_DIM;
    uint32_t ssmall_core_num = BLOCK_DIM - sbig_core_num;
    uint32_t ssmall_tile_length = totalRows / BLOCK_DIM;   // 小核分到的行数
    uint32_t sbig_tile_length = totalRows / BLOCK_DIM + 1; // 大核分到的行数

    // 核内划分//1维度的张量
    int64_t core_tile_x1 = 1; // 对行维度进行划分
    auto FitsUB = [&](int64_t x, int64_t y, int64_t tile_x1) -> bool {
        uint64_t xBytes = AlignUp((uint64_t)tile_x1 * x * typeSize, BLOCK_SIZE);
        uint64_t yBytes = AlignUp((uint64_t)y * tile_x1 * typeSize, BLOCK_SIZE);
        // 总 UB = 双缓冲 * (x + z + y + temp)
        uint64_t total = BUFFER_NUM * (xBytes + yBytes) * 2;
        // 预留 5% 余量
        return total <= (ubSize * 95 / 100);
    };

    // 调整核内分块参数以适应UB
    while (FitsUB(x2, y2, core_tile_x1) && core_tile_x1 < big_tile_length) { // 判断是否倍增了
        core_tile_x1 *= DOUBLE;                                              // 倍增
    }
    if (core_tile_x1 != 1) {    // 判断是否倍增了
        core_tile_x1 /= DOUBLE; // 回溯到倍增前的结果
    }
    if (!FitsUB(x2, y2, core_tile_x1)) {
        return ge::GRAPH_FAILED;
    } //
    int64_t core_tile_s1 = 1; // 对行维度进行划分

    while (FitsUB(x2, y2, core_tile_s1) && core_tile_s1 < sbig_tile_length) { // 调整核内分块参数以适应UB
        core_tile_s1 *= DOUBLE;                                               // 倍增
    }
    if (core_tile_s1 != 1) {    // 判断是否倍增了
        core_tile_s1 /= DOUBLE; // 回溯到倍增前的结果
    }
    if (!FitsUB(x2, y2, core_tile_s1)) {
        return ge::GRAPH_FAILED;
    } //

    uint32_t small_tile_times = small_tile_length / core_tile_x1;
    uint32_t big_tile_times = big_tile_length / core_tile_x1;

    uint32_t small_tail_num = small_tile_length % core_tile_x1;
    uint32_t big_tail_num = big_tile_length % core_tile_x1;
    // 0
    uint32_t ssmall_tile_times = ssmall_tile_length / core_tile_s1;
    uint32_t sbig_tile_times = sbig_tile_length / core_tile_s1;

    uint32_t ssmall_tail_num = ssmall_tile_length % core_tile_s1;
    uint32_t sbig_tail_num = sbig_tile_length % core_tile_s1;

    // 1
    if (small_tail_num != 0) {
        small_tile_times++;
    } else {
        small_tail_num = core_tile_x1;
    }
    if (big_tail_num != 0) {
        big_tile_times++;
    } else {
        big_tail_num = core_tile_x1;
    }
    // 0
    if (ssmall_tail_num != 0) {
        ssmall_tile_times++;
    } else {
        ssmall_tail_num = core_tile_s1;
    }
    if (sbig_tail_num != 0) {
        sbig_tile_times++;
    } else {
        sbig_tail_num = core_tile_s1;
    }

    uint32_t partnumX = 1;
    uint32_t partnum = 1;
    if (!lastAxis) {
        for (int32_t i = d; i < dimNum - 1; ++i) {
            const uint32_t dimX = xShape.GetDim(i);
            partnum *= (i == d) ? dimX + yShape.GetDim(i) : dimX;
            partnumX *= dimX;
        }
    }
    // Each complete period contains partnumX rows from X followed by rows from Y.
    auto prefixX = [partnum, partnumX](uint32_t rows) {
        return rows / partnum * partnumX + std::min(rows % partnum, partnumX);
    };
    uint32_t start = 0;
    for (uint32_t i = 0; i < BLOCK_DIM; ++i) {
        const uint32_t end = start + (i < sbig_core_num ? sbig_tile_length : ssmall_tile_length);
        tiling->startX[i] = lastAxis ? start : prefixX(start);
        tiling->endX[i] = lastAxis ? end : prefixX(end);
        tiling->startY[i] = lastAxis ? start : start - tiling->startX[i];
        tiling->endY[i] = lastAxis ? end : end - tiling->endX[i];
        tiling->rowsX[i] = tiling->endX[i] - tiling->startX[i];
        tiling->rowsY[i] = tiling->endY[i] - tiling->startY[i];
        start = end;
    }
    // 0维度划分
    tiling->small_tile_times = static_cast<uint32_t>(small_tile_times);
    tiling->big_tile_times = static_cast<uint32_t>(big_tile_times);
    tiling->small_tail_num = static_cast<uint32_t>(small_tail_num);
    tiling->big_tail_num = static_cast<uint32_t>(big_tail_num);

    tiling->totalLengthx = static_cast<uint32_t>(totalLengthx);
    tiling->totalLengthy = static_cast<uint32_t>(totalLengthy);
    tiling->totalLengthz = static_cast<uint32_t>(totalLengthz);
    tiling->x1 = static_cast<uint32_t>(x1);
    tiling->x2 = static_cast<uint32_t>(x2);
    tiling->y1 = static_cast<uint32_t>(y1);
    tiling->y2 = static_cast<uint32_t>(y2);
    tiling->z2 = static_cast<uint32_t>(z2);
    tiling->big_core_num = static_cast<uint32_t>(big_core_num);
    tiling->small_core_num = static_cast<uint32_t>(small_core_num);

    tiling->small_tile_length = static_cast<uint32_t>(small_tile_length);
    tiling->big_tile_length = static_cast<uint32_t>(big_tile_length);
    tiling->core_tile_x1 = static_cast<uint32_t>(core_tile_x1);
    tiling->ssmall_tile_times = static_cast<uint32_t>(ssmall_tile_times);
    tiling->sbig_tile_times = static_cast<uint32_t>(sbig_tile_times);
    tiling->ssmall_tail_num = static_cast<uint32_t>(ssmall_tail_num);
    tiling->sbig_tail_num = static_cast<uint32_t>(sbig_tail_num);
    tiling->sbig_core_num = static_cast<uint32_t>(sbig_core_num);
    tiling->ssmall_core_num = static_cast<uint32_t>(ssmall_core_num);

    tiling->ssmall_tile_length = static_cast<uint32_t>(ssmall_tile_length);
    tiling->sbig_tile_length = static_cast<uint32_t>(sbig_tile_length);

    tiling->core_tile_s1 = static_cast<uint32_t>(core_tile_s1);

    tiling->partnum = static_cast<uint32_t>(partnum);
    tiling->partnumX = static_cast<uint32_t>(partnumX);
    tiling->d = static_cast<int32_t>(d);
    tiling->dimNum = static_cast<int32_t>(dimNum);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConcatV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

// tiling注册入口.
IMPL_OP_OPTILING(ConcatV2).Tiling(ConcatV2TilingFunc).TilingParse<ConcatV2CompileInfo>(TilingParseForConcatV2);
} // namespace optiling
