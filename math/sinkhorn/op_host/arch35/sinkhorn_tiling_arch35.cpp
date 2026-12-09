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
 * \file sinkhorn.cc
 * \brief
 */

#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "platform/platform_ascendc.h"
#include "math/sinkhorn/op_host/sinkhorn_tiling.h"
#include <limits>
#include <string>
#include <vector>
#include <log/log.h>
#include <tiling/platform/platform_ascendc.h>
#include <platform/platform_infos_def.h>

namespace {
constexpr static float UB_USAGE = 0.85f;
constexpr static uint32_t ROW_BLOCK_SIZE = 32;
constexpr static uint32_t MAX_TILE_ROW = 127 * 32; // 数据复制时，blockCount最大为4095，向下对齐到 127 * 32
constexpr static uint32_t WORKSPACE_HEADER_SIZE = 64; // 64B对齐
constexpr static uint32_t CACHE_LINE_SIZE = 64;
constexpr static uint32_t NARROW_COL_THRESHOLD = 16;
constexpr static uint32_t NARROW_COL_ROWS_PER_CORE = 512;
constexpr static uint32_t WIDE_MIN_TILE_ROW = 16; // 宽列路径每核至少处理的行数（1 个 16 行组）
constexpr static uint32_t IO_DIM = 2;
constexpr static uint64_t MAX_COST_COL = 4168;
constexpr static uint32_t BATCH_MODE_SCHEDULE = 1; // SetScheduleMode 调度模式：全核 batch 启动，配合 kernel 侧 SyncAll
constexpr static uint32_t WORKSPACE_BLOCK_NUM = 1;           // GetWorkspaceSizes 申请的 workspace 块数
constexpr static uint64_t ARCH35_LOAD_PADDING_ELEMENTS = 64; // VF 整 64 lane 读入的尾部 padding
constexpr static uint64_t WIDE_D1_BUFFER_COUNT = 7;          // 5 个 d1 队列 + lvl1/accCore 两个部分和累加器
constexpr static uint64_t D1_PARTIAL_SLOT_ELEMS = 16; // 每核部分和槽的 64B 对齐粒度（float 元素数）

uint64_t AlignUp(uint64_t value, uint64_t alignment) { return (value + alignment - 1) / alignment * alignment; }

bool CheckedMul(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

bool CheckedAdd(uint64_t lhs, uint64_t rhs, uint64_t& result)
{
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        return false;
    }
    result = lhs + rhs;
    return true;
}

// 宽列路径 UB 预算（与 kernel 侧 InitWideUB 逐字对应）：
//   costIn  (tileRows*colAligned + 64) fp32 | costOut tileRows*colAligned fp32 | d0Tile (tileRows + 64) fp32
//   7 个 (colAligned + 64) fp32：d1In/d1Old/d1Out/d1Out2/d1Out3 队列 + lvl1/accCore 部分和累加器
uint64_t CalculateUbBytes(uint64_t tileRows, uint64_t colAligned)
{
    const uint64_t costBytes = (2 * tileRows * colAligned + ARCH35_LOAD_PADDING_ELEMENTS) * sizeof(float);
    const uint64_t d0TileBytes = AlignUp((tileRows + ARCH35_LOAD_PADDING_ELEMENTS) * sizeof(float), ROW_BLOCK_SIZE);
    const uint64_t d1Bytes = WIDE_D1_BUFFER_COUNT *
                             AlignUp((colAligned + ARCH35_LOAD_PADDING_ELEMENTS) * sizeof(float), ROW_BLOCK_SIZE);
    return costBytes + d0TileBytes + d1Bytes;
}

uint64_t D1PartialSlotElems(uint64_t col)
{
    return (col + D1_PARTIAL_SLOT_ELEMS - 1) / D1_PARTIAL_SLOT_ELEMS * D1_PARTIAL_SLOT_ELEMS;
}
} // namespace

namespace optiling {
static ge::graphStatus ReportSinkhornTilingFailure(const gert::TilingContext* context, const std::string& reason)
{
    const std::string opName = context->GetNodeName() == nullptr ? "Sinkhorn" : context->GetNodeName();
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName.c_str(), reason.c_str()};
    OP_LOGE_WITHOUT_REPORT(opName.c_str(), "%s", reason.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    return ge::GRAPH_FAILED;
}

ge::graphStatus TilingPrepareForSinkhornArch35(gert::TilingParseContext* context);
ge::graphStatus TilingForSinkhornArch35(gert::TilingContext* context);

class SinkhornTilingArch35 {
public:
    explicit SinkhornTilingArch35(gert::TilingContext* context) : tilingContext(context) {};
    ge::graphStatus Init();
    ge::graphStatus RunKernelTiling();
    void TilingDataPrint();

private:
    ge::graphStatus InitWS();
    inline ge::graphStatus InitTiling();

    SinkhornTilingData tiling;

    gert::TilingContext* tilingContext = nullptr;

    // ub对齐后长度
    uint64_t totalLengthAlignedWithBlock;

    // context传递
    uint64_t tilingKey = 1;
    uint64_t numBlocks = 0;

    // tiling data传递
    uint64_t formerNum = 0;    // former 数量
    uint64_t formerRow = 0;    // former cost行数
    uint64_t formerLength = 0; // former cost总长

    uint64_t formerTileNum = 0;        // former Tile数量
    uint64_t formerLastTileRow = 0;    // fomer last Tile行数
    uint64_t formerLastTileLength = 0; // fomer last Tile长度

    uint64_t tailNum = 0;    // tail 数量
    uint64_t tailRow = 0;    // tail cost行数
    uint64_t tailLength = 0; // tail cost总长

    uint64_t tailTileNum = 0;        // tail Tile数量
    uint64_t tailLastTileRow = 0;    // tail last Tile行数
    uint64_t tailLastTileLength = 0; // tail last Tile长度

    uint64_t tileRow = 0;    // Tile行数(非Last)
    uint64_t tileLength = 0; // Tile长度(非Last)

    uint64_t totalRow = 0;        // 总行数
    uint64_t totalCol = 0;        // 总列数
    uint64_t totalColAligned = 0; // 对齐后的总列数

    float tol = 0.0001f; // 误差

    size_t userWorkspaceSize; // workspace大小

    // 求单个元素大小
    uint64_t sizeOfDataType = 1;
};

ge::graphStatus SinkhornTilingArch35::Init()
{
    OP_LOGD(tilingContext, "Tiling initialization starts.");

    auto costShape = tilingContext->GetInputShape(0);
    if (costShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "cost");
        return ge::GRAPH_FAILED;
    }
    auto costStorageShape = costShape->GetStorageShape();
    // 防御校验：aclnn 直连通路下 tiling 侧独立把关，避免非法形状进入分块计算（blockLen uint16 截断等风险）
    if (costStorageShape.GetDimNum() != IO_DIM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(tilingContext->GetNodeName(), "cost",
                                     std::to_string(costStorageShape.GetDimNum()) + "D", "2D");
        return ge::GRAPH_FAILED;
    }
    int64_t rowDim = costStorageShape.GetDim(0);
    int64_t colDim = costStorageShape.GetDim(1);
    if (rowDim < 0 || colDim < 0) {
        const std::string costDims = "(" + std::to_string(rowDim) + ", " + std::to_string(colDim) + ")";
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(tilingContext->GetNodeName(), "cost", costDims.c_str(),
                                                 "cost dims must be non-negative");
        return ge::GRAPH_FAILED;
    }
    totalRow = static_cast<uint64_t>(rowDim);
    totalCol = static_cast<uint64_t>(colDim);
    if (totalCol > MAX_COST_COL) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(tilingContext->GetNodeName(), "cost", "col=" + std::to_string(totalCol),
                                     "<= 4168");
        return ge::GRAPH_FAILED;
    }
    uint64_t totalElements = 0;
    if (!CheckedMul(totalRow, totalCol, totalElements) || totalElements > std::numeric_limits<uint32_t>::max()) {
        const std::string costShapeText = std::to_string(totalRow) + "x" + std::to_string(totalCol);
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(tilingContext->GetNodeName(), "cost", costShapeText.c_str(),
                                                  "cost element count must be <= UINT32_MAX");
        return ge::GRAPH_FAILED;
    }

    auto attrs = tilingContext->GetAttrs();
    if (attrs != nullptr && attrs->GetAttrNum() != 0) {
        const float* tolPtr = attrs->GetAttrPointer<float>(0);
        if (tolPtr != nullptr) {
            tol = *tolPtr;
        }
    }
    auto compileInfo = reinterpret_cast<const SinkhornCompileInfo*>(tilingContext->GetCompileInfo());
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }
    uint64_t aivNum = compileInfo->aivNum; // Vector核数量
    uint64_t ubSize = compileInfo->ubSize; // ubSize大小
    if (aivNum == 0) {
        return ReportSinkhornTilingFailure(
            tilingContext, "AIV core count must be greater than zero, but got " + std::to_string(aivNum));
    }

    auto inputDesc = tilingContext->GetInputDesc(0);
    if (inputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "inputDesc");
        return ge::GRAPH_FAILED;
    }
    uint64_t dataType = inputDesc->GetDataType();
    switch (dataType) {
        case ge::DT_FLOAT:
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
            sizeOfDataType = sizeof(float);
            break;
        default:
            OP_LOGE_FOR_INVALID_DTYPE(tilingContext->GetNodeName(), "cost", std::to_string(dataType).c_str(),
                                      "FLOAT/FLOAT16/BF16");
            return ge::GRAPH_FAILED;
    }
    tilingKey = dataType;
    if (totalRow == 0 || totalCol == 0) {
        // 空 Tensor：无数据可算，单核下发，kernel 侧直接返回
        numBlocks = 1;
        tileRow = 1;
        if (InitWS() != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
        OP_LOGD(tilingContext, "cost is empty (%lu, %lu), skip compute.", static_cast<unsigned long>(totalRow),
                static_cast<unsigned long>(totalCol));
        return ge::GRAPH_SUCCESS;
    }

    // Kernel 内部数据恒为 FP32，因此按 8 个元素对齐到 32B。
    uint32_t rowAlignNum = ROW_BLOCK_SIZE / sizeOfDataType;
    totalColAligned = ((totalCol + rowAlignNum - 1) / rowAlignNum) * rowAlignNum;

    uint64_t usableUbSize = static_cast<uint64_t>(ubSize * UB_USAGE);
    const uint64_t fixedBytes = ARCH35_LOAD_PADDING_ELEMENTS * sizeof(float) +
                                AlignUp(ARCH35_LOAD_PADDING_ELEMENTS * sizeof(float), ROW_BLOCK_SIZE) +
                                WIDE_D1_BUFFER_COUNT *
                                    AlignUp((totalColAligned + ARCH35_LOAD_PADDING_ELEMENTS) * sizeof(float),
                                            ROW_BLOCK_SIZE);
    if (usableUbSize <= fixedBytes) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "UB size %lu bytes is too small for col %lu.",
                               static_cast<unsigned long>(usableUbSize), static_cast<unsigned long>(totalCol));
        return ge::GRAPH_FAILED;
    }

    tileRow = (usableUbSize - fixedBytes) / (2 * totalColAligned * sizeof(float) + sizeof(float));
    while (tileRow > 0 && CalculateUbBytes(tileRow, totalColAligned) > usableUbSize) {
        --tileRow;
    }
    while (CalculateUbBytes(tileRow + 1, totalColAligned) <= usableUbSize) {
        ++tileRow;
    }
    if (tileRow == 0 || CalculateUbBytes(tileRow, totalColAligned) > usableUbSize) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "UB size %lu bytes cannot hold one tile row for col %lu.",
                               static_cast<unsigned long>(usableUbSize), static_cast<unsigned long>(totalCol));
        return ge::GRAPH_FAILED;
    }

    // 保护处理， 数据复制时，blockCount最大为4095，向下对齐到 127 * 32
    if (tileRow > MAX_TILE_ROW) {
        tileRow = MAX_TILE_ROW;
    }
    if (totalCol >= NARROW_COL_THRESHOLD) {
        // 宽列路径逐行走寄存器链，单核开销与行数线性，按核均分行数以用满 AIV 核
        const uint64_t rowsPerCore = (totalRow + aivNum - 1) / aivNum;
        const uint64_t targetTileRow = (rowsPerCore > WIDE_MIN_TILE_ROW) ? rowsPerCore : WIDE_MIN_TILE_ROW;
        if (tileRow > targetTileRow) {
            tileRow = targetTileRow;
        }
    }

    tileLength = tileRow * totalCol;

    // block数量
    uint32_t ubNum = (totalRow + tileRow - 1) / tileRow;

    // 运行核数
    numBlocks = (ubNum > aivNum) ? aivNum : ubNum;
    if (totalCol < NARROW_COL_THRESHOLD) {
        uint64_t narrowBlocks = (totalRow + NARROW_COL_ROWS_PER_CORE - 1) / NARROW_COL_ROWS_PER_CORE;
        numBlocks = (narrowBlocks > aivNum) ? aivNum : narrowBlocks;
    }

    InitTiling();
    if (InitWS() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(tilingContext, "Tiling initialization finished.");
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus SinkhornTilingArch35::InitTiling()
{
    // 切分流程
    formerNum = totalRow % numBlocks;
    if (formerNum == 0) {
        formerNum = numBlocks;
    }
    tailNum = numBlocks - formerNum;

    formerRow = (totalRow + numBlocks - 1) / numBlocks;
    formerLength = formerRow * totalCol;
    formerTileNum = (formerRow + tileRow - 1) / tileRow;
    formerLastTileRow = formerRow % tileRow;
    if (formerLastTileRow == 0) {
        formerLastTileRow = tileRow;
    }
    formerLastTileLength = formerLastTileRow * totalCol;

    if (tailNum > 0) {
        tailRow = (totalRow - formerRow * formerNum) / tailNum; // 一定能整除
        tailLength = tailRow * totalCol;
        tailTileNum = (tailRow + tileRow - 1) / tileRow;
        tailLastTileRow = tailRow % tileRow;
        if (tailLastTileRow == 0) {
            tailLastTileRow = tileRow;
        }
        tailLastTileLength = tailLastTileRow * totalCol;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SinkhornTilingArch35::InitWS()
{
    // 分区（均 64B 对齐）：header | d0 | 各核 d1 部分和 | d1 | exp(cost)
    // 部分和区起点/长度必须 64B 对齐：窄列路径每核用标量写 + DCCI 落地自己的 64B 槽，
    // write-back 的 dirty line 不能覆盖相邻核的槽（与 kernel 侧 InitWS 逐字对应）。
    uint64_t workspaceBytes = WORKSPACE_HEADER_SIZE;
    const uint64_t d0Bytes = AlignUp(totalRow * sizeof(float), CACHE_LINE_SIZE);
    const uint64_t sumElems = numBlocks * D1PartialSlotElems(totalCol);
    const uint64_t sumBytes = AlignUp(sumElems * sizeof(float), CACHE_LINE_SIZE);
    const uint64_t d1Bytes = totalCol * sizeof(float);
    const uint64_t pBytes = totalRow * totalCol * sizeof(float);
    if (!CheckedAdd(workspaceBytes, d0Bytes, workspaceBytes) || !CheckedAdd(workspaceBytes, sumBytes, workspaceBytes) ||
        !CheckedAdd(workspaceBytes, d1Bytes, workspaceBytes) || !CheckedAdd(workspaceBytes, pBytes, workspaceBytes)) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "workspace size calculation overflows for cost shape (%lu, %lu).",
                               static_cast<unsigned long>(totalRow), static_cast<unsigned long>(totalCol));
        return ge::GRAPH_FAILED;
    }
    if (workspaceBytes > std::numeric_limits<uint64_t>::max() - (CACHE_LINE_SIZE - 1)) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "workspace alignment overflows for cost shape (%lu, %lu).",
                               static_cast<unsigned long>(totalRow), static_cast<unsigned long>(totalCol));
        return ge::GRAPH_FAILED;
    }
    workspaceBytes = AlignUp(workspaceBytes, CACHE_LINE_SIZE);
    if (workspaceBytes > std::numeric_limits<size_t>::max()) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "workspace size does not fit size_t for cost shape (%lu, %lu).",
                               static_cast<unsigned long>(totalRow), static_cast<unsigned long>(totalCol));
        return ge::GRAPH_FAILED;
    }
    userWorkspaceSize = static_cast<size_t>(workspaceBytes);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SinkhornTilingArch35::RunKernelTiling()
{
    OP_LOGD(tilingContext, "Tiling calculation starts.");

    // 内核侧使用 SyncAll 全核同步，需设置 BATCH_MODE_SCHEDULE 调度模式，避免多流场景卡死
    if (tilingContext->SetScheduleMode(BATCH_MODE_SCHEDULE) != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "SetScheduleMode failed.");
        return ge::GRAPH_FAILED;
    }

    // context传递
    tilingContext->SetTilingKey(tilingKey);
    tilingContext->SetBlockDim(numBlocks);

    // tiling data传递
    tiling.set_formerNum(formerNum);
    tiling.set_formerRow(formerRow);
    tiling.set_formerLength(formerLength);

    tiling.set_formerTileNum(formerTileNum);
    tiling.set_formerLastTileRow(formerLastTileRow);
    tiling.set_formerLastTileLength(formerLastTileLength);

    tiling.set_tailNum(tailNum);
    tiling.set_tailRow(tailRow);
    tiling.set_tailLength(tailLength);

    tiling.set_tailTileNum(tailTileNum);
    tiling.set_tailLastTileRow(tailLastTileRow);
    tiling.set_tailLastTileLength(tailLastTileLength);

    tiling.set_tileRow(tileRow);
    tiling.set_tileLength(tileLength);

    tiling.set_totalRow(totalRow);
    tiling.set_totalCol(totalCol);
    tiling.set_totalColAligned(totalColAligned);

    tiling.set_tol(tol);

    auto rawTilingData = tilingContext->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "Raw tiling data buffer or its data pointer is null.");
        return ge::GRAPH_FAILED;
    }
    if (rawTilingData->GetCapacity() < tiling.GetDataSize()) {
        return ReportSinkhornTilingFailure(
            tilingContext, "raw tiling data buffer capacity " + std::to_string(rawTilingData->GetCapacity()) +
                               " is smaller than required " + std::to_string(tiling.GetDataSize()) + " bytes");
    }
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = tilingContext->GetWorkspaceSizes(
        WORKSPACE_BLOCK_NUM); // 通过框架获取workspace的指针，GetWorkspaces入参所需workspace的块数。当前限制使用一块。
    if (currentWorkspace == nullptr) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "GetWorkspaceSizes returned nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = reinterpret_cast<const SinkhornCompileInfo*>(tilingContext->GetCompileInfo());
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(tilingContext->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }
    if (compileInfo->sysWorkspaceSize > std::numeric_limits<size_t>::max() - userWorkspaceSize) {
        OP_LOGE_WITHOUT_REPORT(tilingContext, "system and user workspace size addition overflows size_t.");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = userWorkspaceSize + compileInfo->sysWorkspaceSize;

    OP_LOGD(tilingContext, "userWorkspaceSize: %lu bytes.", userWorkspaceSize);
    TilingDataPrint();
    OP_LOGD(tilingContext, "Tiling calculation ends.");
    return ge::GRAPH_SUCCESS;
}

void SinkhornTilingArch35::TilingDataPrint()
{
    OP_LOGD(tilingContext, "            tilingKey: %lu", tilingContext->GetTilingKey());
    OP_LOGD(tilingContext, "             numBlocks: %u", tilingContext->GetBlockDim());

    OP_LOGD(tilingContext, "            formerNum: %lu", tiling.get_formerNum());
    OP_LOGD(tilingContext, "            formerRow: %lu", tiling.get_formerRow());
    OP_LOGD(tilingContext, "         formerLength: %lu", tiling.get_formerLength());

    OP_LOGD(tilingContext, "        formerTileNum: %lu", tiling.get_formerTileNum());
    OP_LOGD(tilingContext, "    formerLastTileRow: %lu", tiling.get_formerLastTileRow());
    OP_LOGD(tilingContext, " formerLastTileLength: %lu", tiling.get_formerLastTileLength());

    OP_LOGD(tilingContext, "              tailNum: %lu", tiling.get_tailNum());
    OP_LOGD(tilingContext, "              tailRow: %lu", tiling.get_tailRow());
    OP_LOGD(tilingContext, "           tailLength: %lu", tiling.get_tailLength());

    OP_LOGD(tilingContext, "          tailTileNum: %lu", tiling.get_tailTileNum());
    OP_LOGD(tilingContext, "      tailLastTileRow: %lu", tiling.get_tailLastTileRow());
    OP_LOGD(tilingContext, "   tailLastTileLength: %lu", tiling.get_tailLastTileLength());

    OP_LOGD(tilingContext, "              tileRow: %lu", tiling.get_tileRow());
    OP_LOGD(tilingContext, "           tileLength: %lu", tiling.get_tileLength());

    OP_LOGD(tilingContext, "             totalRow: %lu", tiling.get_totalRow());
    OP_LOGD(tilingContext, "             totalCol: %lu", tiling.get_totalCol());
    OP_LOGD(tilingContext, "      totalColAligned: %lu", tiling.get_totalColAligned());

    OP_LOGD(tilingContext, "                  tol: %f", tiling.get_tol());

    OP_LOGD(tilingContext, "    userWorkspaceSize: %lu bytes", userWorkspaceSize);
}

ge::graphStatus TilingForSinkhornArch35(gert::TilingContext* context)
{
    SinkhornTilingArch35 tilingObject(context);
    if (tilingObject.Init() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return tilingObject.RunKernelTiling();
}

ge::graphStatus TilingPrepareForSinkhornArch35(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepareForSinkhorn start.");
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "platformInfo");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);

    // 将aivNum、workSpaveSize、ubSize的变量放到compileInfo中
    auto compileInfo = context->GetCompiledInfo<SinkhornCompileInfo>();
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }

    compileInfo->aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "compileInfo->aivNum is %lu.", compileInfo->aivNum);

    compileInfo->sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    OP_LOGD(context, "compileInfo->sysWorkspaceSize is %lu bytes.", compileInfo->sysWorkspaceSize);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_LOGD(context, "compileInfo->ubSize is %lu bytes.", compileInfo->ubSize);

    OP_LOGD(context, "TilingPrepareForSinkhorn end.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Sinkhorn)
    .Tiling(TilingForSinkhornArch35)
    .TilingParse<SinkhornCompileInfo>(TilingPrepareForSinkhornArch35);
} // namespace optiling
