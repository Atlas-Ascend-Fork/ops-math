/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_def_registry.h"
#include "exe_graph/runtime/tiling_context.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_common/log/log.h"
#include "sign_bits_pack_tiling_arch35.h"
#include "sign_bits_pack_tiling_compute.h"

namespace optiling {

static constexpr size_t OUTPUT_DIM_NUM = 2;

static bool GetPlatformAndInputSignBitsPack(gert::TilingContext* context, int64_t& n, int64_t& sizeAttr, int64_t& rank,
                                            ge::DataType& dtype, uint64_t& coreNum)
{
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetPlatformInfo returned null");
        return false;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    const uint32_t aivCores = platform.GetCoreNumAiv();
    if (aivCores == 0) {
        OP_LOGE(context->GetNodeName(), "AIV core number must be greater than 0");
        return false;
    }
    coreNum = static_cast<uint64_t>(aivCores);

    const gert::StorageShape* inShape = context->GetInputShape(0);
    if (inShape == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", "null",
                                              "required input shape metadata must not be null");
        return false;
    }
    const gert::Shape& storageShape = inShape->GetStorageShape();
    rank = static_cast<int64_t>(storageShape.GetDimNum());
    n = storageShape.GetShapeSize();
    OP_CHECK_IF(n < 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "x", std::to_string(n).c_str(),
                                                          "The element count of x is invalid or overflows"),
                return false);

    const gert::CompileTimeTensorDesc* inDesc = context->GetInputDesc(0);
    if (inDesc == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "x", "null",
                                              "required input tensor descriptor must not be null");
        return false;
    }
    dtype = inDesc->GetDataType();

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "size", "missing",
                                              "required attribute size must be provided");
        return false;
    }
    const int64_t* sizePtr = attrs->GetInt(0);
    if (sizePtr == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "size", "missing",
                                              "required attribute size must be an integer");
        return false;
    }
    sizeAttr = *sizePtr;

    return true;
}

static bool CheckOutputSignBitsPack(const gert::TilingContext* context, int64_t n, int64_t sizeAttr)
{
    const gert::CompileTimeTensorDesc* outDesc = context->GetOutputDesc(0);
    if (outDesc == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "y", "null",
                                              "required output tensor descriptor must not be null");
        return false;
    }
    if (outDesc->GetDataType() != ge::DT_UINT8) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "y",
                                              std::to_string(static_cast<int>(outDesc->GetDataType())),
                                              "output dtype must be uint8");
        return false;
    }

    const gert::StorageShape* outShape = context->GetOutputShape(0);
    if (outShape == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "y", "null",
                                              "required output shape metadata must not be null");
        return false;
    }
    const gert::Shape& shape = outShape->GetStorageShape();
    if (shape.GetDimNum() != OUTPUT_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "y", std::to_string(shape.GetDimNum()),
                                                 "output rank must be 2");
        return false;
    }
    const int64_t outDim0 = shape.GetDim(0);
    const int64_t outDim1 = shape.GetDim(1);
    const int64_t packedLen = n / kPackRate + ((n % kPackRate) != 0 ? 1 : 0);
    const int64_t expectedDim1 = packedLen / sizeAttr;
    if (outDim0 != sizeAttr || outDim1 != expectedDim1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "y",
                                              std::to_string(outDim0) + "," + std::to_string(outDim1),
                                              "output shape must be [size, ceil(N/8)/size]");
        return false;
    }
    return true;
}

static void ReportTilingError(const gert::TilingContext* context, SignBitsPackTilingStatus status, int64_t n,
                              int64_t rank, ge::DataType dtype, int64_t sizeAttr)
{
    switch (status) {
        case SignBitsPackTilingStatus::kDtypeNotSupported:
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "x", std::to_string(static_cast<int>(dtype)),
                                                  "dtype not supported");
            break;
        case SignBitsPackTilingStatus::kShapeMismatch:
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x",
                                                     std::to_string(static_cast<long>(rank)),
                                                     "x must be rank 1 with a non-negative concrete dimension");
            break;
        case SignBitsPackTilingStatus::kAttrOutOfRange:
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context->GetNodeName(), "size",
                std::to_string(static_cast<long>(sizeAttr)) + ", n=" + std::to_string(static_cast<long>(n)),
                "size must be >= 1 and ceil(N/8) must be divisible by size");
            break;
        case SignBitsPackTilingStatus::kPlatformInvalid:
            OP_LOGE(context->GetNodeName(), "AIV core number must be greater than 0");
            break;
        default:
            OP_LOGE(context->GetNodeName(), "tiling failed, status=%d", static_cast<int>(status));
            break;
    }
}

static ge::graphStatus TilingFuncSignBitsPack(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("SignBitsPack", "context", "null",
                                              "TilingContext is null; check framework context construction");
        return ge::GRAPH_FAILED;
    }
    OP_LOGI(context->GetNodeName(), "Enter SignBitsPackTilingFunc");

    int64_t n = 0;
    int64_t sizeAttr = 0;
    int64_t rank = 0;
    ge::DataType dtype = ge::DT_UNDEFINED;
    uint64_t coreNum = 1;

    if (!GetPlatformAndInputSignBitsPack(context, n, sizeAttr, rank, dtype, coreNum)) {
        return ge::GRAPH_FAILED;
    }

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetWorkspaceSizes returned null");
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = 0;

    SignBitsPackTilingData* td = context->GetTilingData<SignBitsPackTilingData>();
    if (td == nullptr) {
        OP_LOGE(context->GetNodeName(), "GetTilingData returned null");
        return ge::GRAPH_FAILED;
    }

    SignBitsPackTilingInputs inputs{};
    inputs.n = n;
    inputs.sizeAttr = sizeAttr;
    inputs.rank = rank;
    inputs.dtype = dtype;
    inputs.coreNum = coreNum;

    SignBitsPackTilingStatus status = ComputeTilingSignBitsPack(inputs, *td);
    const bool isEmpty = (status == SignBitsPackTilingStatus::kEmptyShortCircuit);
    if (status != SignBitsPackTilingStatus::kSuccess && !isEmpty) {
        ReportTilingError(context, status, n, rank, dtype, sizeAttr);
        return ge::GRAPH_FAILED;
    }
    if (isEmpty && memset_s(td, sizeof(SignBitsPackTilingData), 0, sizeof(SignBitsPackTilingData)) != EOK) {
        OP_LOGE(context->GetNodeName(), "memset_s failed");
        return ge::GRAPH_FAILED;
    }
    if (!CheckOutputSignBitsPack(context, n, sizeAttr)) {
        return ge::GRAPH_FAILED;
    }

    const uint64_t tilingKey = isEmpty ? 0 : 1;
    const uint32_t blockDim = isEmpty ? 1 : static_cast<uint32_t>(td->realCoreNum);
    if (context->SetTilingKey(tilingKey) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "SetTilingKey(%lu) failed", static_cast<unsigned long>(tilingKey));
        return ge::GRAPH_FAILED;
    }
    if (context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS) {
        OP_LOGE(context->GetNodeName(), "SetBlockDim(%u) failed", static_cast<unsigned>(blockDim));
        return ge::GRAPH_FAILED;
    }

    OP_LOGI(context->GetNodeName(), "n=%ld, size=%ld, dtype=%d, coreNum=%lu, packedLen=%ld, realCoreNum=%u",
            static_cast<long>(n), static_cast<long>(sizeAttr), static_cast<int>(dtype),
            static_cast<unsigned long>(coreNum), static_cast<long>(td->packedLen),
            static_cast<unsigned>(td->realCoreNum));

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepareForSignBitsPack(gert::TilingParseContext* context)
{
    SignBitsPackCompileInfo* ci = context->GetCompiledInfo<SignBitsPackCompileInfo>();
    if (ci == nullptr) {
        OP_LOGE("SignBitsPack", "GetCompiledInfo returned null");
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE("SignBitsPack", "GetPlatformInfo returned null");
        return ge::GRAPH_FAILED;
    }
    platform_ascendc::PlatformAscendC platform(platformInfo);
    ci->coreNum = static_cast<uint64_t>(platform.GetCoreNumAiv());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ci->ubSize = ubSize;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SignBitsPack)
    .Tiling(TilingFuncSignBitsPack)
    .TilingParse<SignBitsPackCompileInfo>(TilingPrepareForSignBitsPack);

} // namespace optiling
