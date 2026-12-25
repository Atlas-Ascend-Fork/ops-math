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
 * \file bitwise_not_tiling.cpp
 * \brief
 */

#include <limits>
#include "log/log.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include <graph/utils/type_utils.h>
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/bitwise_not_tiling_data.h"
#include "../op_kernel/bitwise_not_tiling_key.h"

namespace optiling {

const uint32_t BLOCK_SIZE = 32;
const uint32_t BUFFER_NUM = 2;

struct BitwiseNotCompileInfo {};

// 多核切分计算结果：与 BitwiseNotTilingData 字段一一对应，外加 coreNum / tilingKey 由调用方设置到 context。
struct BitwiseNotSplitParams {
    uint32_t smallCoreDataNum;
    uint32_t bigCoreDataNum;
    uint32_t ubPartDataNum;
    uint32_t smallCoreTailDataNum;
    uint32_t bigCoreTailDataNum;
    uint32_t smallCoreLoopNum;
    uint32_t bigCoreLoopNum;
    uint32_t tailBlockNum;
    uint32_t lastCoreId;
    uint32_t lastCoreTailDataNum;
    uint32_t coreNum;
    uint32_t tilingKey;
};

// UB 单份可用数据量：in + out + BOOL 路径 half-tmp 统一保守预算 ubPartNum=3，按 BLOCK_SIZE 对齐。
// 返回 false 表示除数非法（dataTypeLength/BLOCK_SIZE 为 0）或结果为 0（ubPartBlockNum/ubPartDataNum 为 0，
// 二者后续会作除数）。调用方据此返回 GRAPH_FAILED，从而保证后续除法的除数非 0。
static bool ComputeUbPartDataNum(uint64_t ubLength, uint32_t dataTypeLength, uint32_t& ubPartBlockNum,
                                 uint32_t& ubPartDataNum)
{
    ubPartBlockNum = 0;
    ubPartDataNum = 0;
    if (dataTypeLength == 0 || BLOCK_SIZE == 0) {
        return false;
    }
    uint32_t ubPartNum = 3;
    uint32_t ubPartLength = ubLength / ubPartNum / BUFFER_NUM;
    ubPartBlockNum = ubPartLength / BLOCK_SIZE;
    if (ubPartBlockNum == 0) {
        return false;
    }
    ubPartDataNum = (ubPartBlockNum * BLOCK_SIZE) / dataTypeLength;
    return ubPartDataNum != 0;
}

static bool FillCoreLoopAndTail(uint64_t coreBlocks, uint32_t dataTypeLength, uint32_t ubPartBlockNum,
                                uint32_t ubPartDataNum, uint32_t& coreDataNum, uint32_t& loopNum, uint32_t& tailDataNum)
{
    uint64_t coreData = coreBlocks * BLOCK_SIZE / dataTypeLength;
    if (coreData > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    coreDataNum = static_cast<uint32_t>(coreData);
    loopNum = coreDataNum / ubPartDataNum;
    loopNum = (coreBlocks % ubPartBlockNum) == 0 ? loopNum : loopNum + 1;
    tailDataNum = coreDataNum - ubPartDataNum * (loopNum - 1);
    tailDataNum = tailDataNum == 0 ? ubPartDataNum : tailDataNum;
    return true;
}

// 多核切分 + 分块循环 + 尾块对齐：根据输入元素数、dtype 宽度、平台核数与 UB 单份能力计算各核切分参数。
// 返回 false 表示除数非法（dataTypeLength/BLOCK_SIZE/ubPartDataNum/ubPartBlockNum/coreNum 为 0），调用方据此失败返回。
static bool ComputeBitwiseNotSplit(uint32_t inputDataNum, uint32_t dataTypeLength, uint32_t platformCoreNum,
                                   uint32_t ubPartBlockNum, uint32_t ubPartDataNum, BitwiseNotSplitParams& p)
{
    // 防御除零：本函数内 dataTypeLength / BLOCK_SIZE / ubPartDataNum / ubPartBlockNum / coreNum 均作除数。
    if (dataTypeLength == 0 || BLOCK_SIZE == 0 || ubPartDataNum == 0 || ubPartBlockNum == 0) {
        return false;
    }

    uint64_t inputLength = static_cast<uint64_t>(inputDataNum) * static_cast<uint64_t>(dataTypeLength);
    uint64_t inputLengthAlign32 = (((inputLength + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE);
    uint64_t totalBlocks = inputLengthAlign32 / BLOCK_SIZE;

    uint32_t coreNum = platformCoreNum;
    if (ubPartDataNum >= inputDataNum) {
        coreNum = 1;
    } else {
        coreNum = (static_cast<uint64_t>(coreNum) < totalBlocks) ? coreNum : static_cast<uint32_t>(totalBlocks);
    }
    if (coreNum == 0) {
        return false;
    }

    uint64_t everyCoreInputBlockNum = totalBlocks / coreNum;
    p.tailBlockNum = static_cast<uint32_t>(totalBlocks % coreNum);
    if (!FillCoreLoopAndTail(everyCoreInputBlockNum, dataTypeLength, ubPartBlockNum, ubPartDataNum, p.smallCoreDataNum,
                             p.smallCoreLoopNum, p.smallCoreTailDataNum)) {
        return false;
    }

    p.bigCoreDataNum = 0;
    p.bigCoreLoopNum = 0;
    p.bigCoreTailDataNum = 0;
    if (0 != p.tailBlockNum) {
        if (!FillCoreLoopAndTail(everyCoreInputBlockNum + 1, dataTypeLength, ubPartBlockNum, ubPartDataNum,
                                 p.bigCoreDataNum, p.bigCoreLoopNum, p.bigCoreTailDataNum)) {
            return false;
        }
        p.tilingKey = 1;
    } else {
        p.tilingKey = 0;
    }

    uint64_t alignedTotalDataNum = inputLengthAlign32 / dataTypeLength;
    uint32_t pad = static_cast<uint32_t>(alignedTotalDataNum - inputDataNum);
    p.lastCoreId = coreNum - 1;
    p.lastCoreTailDataNum = p.smallCoreTailDataNum - pad;

    p.ubPartDataNum = ubPartDataNum;
    p.coreNum = coreNum;
    return true;
}

// 把切分结果写入 TilingData（isBool 由调用方按 dtype 传入）。
static void SetBitwiseNotTilingData(BitwiseNotTilingData* tiling, const BitwiseNotSplitParams& p, uint32_t isBool)
{
    tiling->smallCoreDataNum = p.smallCoreDataNum;
    tiling->bigCoreDataNum = p.bigCoreDataNum;
    tiling->ubPartDataNum = p.ubPartDataNum;
    tiling->smallCoreTailDataNum = p.smallCoreTailDataNum;
    tiling->bigCoreTailDataNum = p.bigCoreTailDataNum;
    tiling->smallCoreLoopNum = p.smallCoreLoopNum;
    tiling->bigCoreLoopNum = p.bigCoreLoopNum;
    tiling->tailBlockNum = p.tailBlockNum;
    tiling->isBool = isBool;
    tiling->lastCoreId = p.lastCoreId;
    tiling->lastCoreTailDataNum = p.lastCoreTailDataNum;
}

static ge::graphStatus BitwiseNotTilingFunc(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("BitwiseNot", "context is nullptr"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->GetPlatformInfo() == nullptr || context->GetInputDesc(0) == nullptr ||
                    context->GetInputShape(0) == nullptr,
                OP_LOGE(context, "platform info or input meta is nullptr"), return ge::GRAPH_FAILED);
    BitwiseNotTilingData* tiling = context->GetTilingData<BitwiseNotTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(BitwiseNotTilingData), 0, sizeof(BitwiseNotTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    uint64_t ubLength = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubLength);
    auto coreNum = ascendcPlatform.GetCoreNum();

    auto inputDtype = context->GetInputDesc(0)->GetDataType();
    const auto& storageShape = context->GetInputShape(0)->GetStorageShape();
    uint64_t checkedInputNum = 1ULL;
    for (size_t dimIdx = 0; dimIdx < storageShape.GetDimNum(); ++dimIdx) {
        const int64_t dimVal = storageShape.GetDim(dimIdx);
        OP_CHECK_IF(dimVal < 0, OP_LOGE(context, "input shape contains negative dimension"), return ge::GRAPH_FAILED);
        if (dimVal == 0) {
            checkedInputNum = 0ULL;
        } else if (checkedInputNum > 0ULL) {
            const uint64_t dimU64 = static_cast<uint64_t>(dimVal);
            OP_CHECK_IF(checkedInputNum > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()) / dimU64,
                        OP_LOGE(context, "input shape size exceeds uint32_t max"), return ge::GRAPH_FAILED);
            checkedInputNum *= dimU64;
        }
    }
    uint32_t inputDataNum = static_cast<uint32_t>(checkedInputNum);
    uint32_t dataTypeLength = 0;
    OP_CHECK_IF(!ge::TypeUtils::GetDataTypeLength(inputDtype, dataTypeLength) || coreNum == 0 || dataTypeLength == 0,
                OP_LOGE(context, "invalid coreNum or dataTypeLength"), return ge::GRAPH_FAILED);

    uint32_t isBool = (inputDtype == ge::DT_BOOL) ? 1u : 0u;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0;

    if (inputDataNum == 0) {
        tiling->isBool = isBool;
        OP_CHECK_IF(context->SetBlockDim(1) != ge::GRAPH_SUCCESS || context->SetTilingKey(0) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "set empty tiling context error"), return ge::GRAPH_FAILED);
        return ge::GRAPH_SUCCESS;
    }

    uint32_t ubPartBlockNum = 0;
    uint32_t ubPartDataNum = 0;
    if (!ComputeUbPartDataNum(ubLength, dataTypeLength, ubPartBlockNum, ubPartDataNum)) {
        OP_LOGE(context, "ubPartDataNum is 0");
        return ge::GRAPH_FAILED;
    }

    BitwiseNotSplitParams params;
    if (!ComputeBitwiseNotSplit(inputDataNum, dataTypeLength, coreNum, ubPartBlockNum, ubPartDataNum, params)) {
        OP_LOGE(context, "invalid divisor in tiling split");
        return ge::GRAPH_FAILED;
    }

    SetBitwiseNotTilingData(tiling, params, isBool);
    OP_CHECK_IF(context->SetTilingKey(params.tilingKey) != ge::GRAPH_SUCCESS ||
                    context->SetBlockDim(params.coreNum) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "set tiling key or block dim error"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBitwiseNot([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BitwiseNot).Tiling(BitwiseNotTilingFunc).TilingParse<BitwiseNotCompileInfo>(TilingParseForBitwiseNot);
} // namespace optiling
