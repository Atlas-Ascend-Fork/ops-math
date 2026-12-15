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
 * \file cdist_grad_tiling_arch35.cpp
 * \brief Tiling for CdistGrad on ascend950 (arch35).
 *
 * Prototype: INPUT(grad, x1, x2, cdist) -> OUTPUT(y), ATTR(p)
 * normMode is encoded into TilingKey as a compile-time parameter (not in tilingData).
 */

#include <cmath>
#include <vector>
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/tiling_api.h"
#include "atvoss/reduce/reduce_tiling.h"
#include "atvoss/reduce/reduce_tiling_data.h"
#include "util/platform_util.h"
#include "math/cdist_grad/op_kernel/cdist_grad_tiling_data.h"
#include "math/cdist_grad/op_kernel/arch35/cdist_grad_dag.h"
#include "math/cdist_grad/op_kernel/arch35/cdist_grad_tiling_key.h"

using namespace Ops::Base;

namespace optiling {

struct CdistGradCompileInfo {
    ReduceOpCompileInfo opInfo;
};

static constexpr int32_t SIZE4 = 4;
static constexpr int32_t SIZE2 = 2;

static ge::graphStatus DoTilingAscendC(gert::TilingContext* context, const CdistGradCompileInfo* compileInfo,
                                       ReduceOpInputParam& opInput, ReduceTilingKey& key,
                                       ReduceOpTilingData* reduceTiling, int32_t normMode)
{
    ge::graphStatus status = ge::GRAPH_FAILED;

    // Only the dtypes that have a matching DAG are supported. Reject the others up front so that an unsupported
    // dtype is reported as a parameter error instead of being masked by the tiling failure further below.
    OP_CHECK_IF((opInput.inputDtype != ge::DT_FLOAT) && (opInput.inputDtype != ge::DT_FLOAT16) &&
                    (opInput.inputDtype != ge::DT_BF16),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context->GetNodeName(), "grad", Ops::Base::ToString(opInput.inputDtype).c_str(),
                    "only float32, float16 and bfloat16 have a matching DAG on the current SoC"),
                return ge::GRAPH_FAILED);

    // The GENERAL / LARGE_P DAGs evaluate base^exp with Power(DOUBLE_FLOAT_TECH), whose no-tmp
    // overload takes its 3 float scratch planes from the TPipe stack area right after the ReduceSch
    // static pool. Tell the reduce tiler to keep that area free (same reservation lp_norm_v2 does
    // after ops-nn!14933); without it the pool can consume the whole UB and Power writes into it.
    if (normMode == CdistGrad::NORM_MODE_LARGE_P || normMode == CdistGrad::NORM_MODE_GENERAL) {
        AscendC::GetPowerTmpBufferFactorSize(true, false, false, sizeof(float), opInput.reservedNode,
                                             opInput.reservedSize);
    }

    if (ge::GetSizeByDataType(opInput.inputDtype) == SIZE4) {
        // float32
        if (normMode == CdistGrad::NORM_MODE_INF) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradInfDag<float, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_LARGE_P) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradLargePDag<float, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_P0) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradP0Dag<float, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_P1) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradP1Dag<float, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_P2) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradP2Dag<float, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else {
            status = Tiling4ReduceOp<CdistGrad::CdistGradDag<float, float>::OpDag>(context, opInput, key,
                                                                                   &compileInfo->opInfo, reduceTiling);
        }
    } else if (ge::GetSizeByDataType(opInput.inputDtype) == SIZE2) {
        // float16 / bfloat16 — both use half for tiling calc, DTYPE_GRAD handles actual type
        if (normMode == CdistGrad::NORM_MODE_INF) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradInfDag<half, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_LARGE_P) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradLargePDag<half, float>::OpDag>(
                context, opInput, key, &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_P0) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradP0Dag<half, float>::OpDag>(context, opInput, key,
                                                                                    &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_P1) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradP1Dag<half, float>::OpDag>(context, opInput, key,
                                                                                    &compileInfo->opInfo, reduceTiling);
        } else if (normMode == CdistGrad::NORM_MODE_P2) {
            status = Tiling4ReduceOp<CdistGrad::CdistGradP2Dag<half, float>::OpDag>(context, opInput, key,
                                                                                    &compileInfo->opInfo, reduceTiling);
        } else {
            status = Tiling4ReduceOp<CdistGrad::CdistGradDag<half, float>::OpDag>(context, opInput, key,
                                                                                  &compileInfo->opInfo, reduceTiling);
        }
    }

    OP_CHECK_IF((status == ge::GRAPH_FAILED),
                OP_LOGE(context->GetNodeName(),
                        "ReduceOp tiling failed; actual=GRAPH_FAILED, dtype=%s, normMode=%s, input rank=%s. "
                        "The reduce tiler rejected the tiling parameters derived from this input; collect the full "
                        "log and contact the technical support channel if it persists.",
                        Ops::Base::ToString(opInput.inputDtype).c_str(), std::to_string(normMode).c_str(),
                        std::to_string(static_cast<int64_t>(opInput.shape.size())).c_str()),
                return ge::GRAPH_FAILED);
    return status;
}

static int32_t ComputeNormMode(float p)
{
    if (std::isinf(p) || p == -1.0f) {
        return CdistGrad::NORM_MODE_INF;
    } else if (p == 0.0f) {
        return CdistGrad::NORM_MODE_P0;
    } else if (p == 1.0f) {
        return CdistGrad::NORM_MODE_P1;
    } else if (p == 2.0f) {
        return CdistGrad::NORM_MODE_P2;
    } else if (p > 2.0f) {
        return CdistGrad::NORM_MODE_LARGE_P;
    } else {
        return CdistGrad::NORM_MODE_GENERAL;
    }
}

static ge::graphStatus Tiling4CdistGrad(gert::TilingContext* context)
{
    auto compileInfo = context->GetCompileInfo<CdistGradCompileInfo>();
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }

    ReduceOpInputParam opInput;
    if (ReduceOpTmpl::GetInputParam(context, opInput, 0) == ge::GRAPH_FAILED) {
        const gert::StorageShape* gradStorageShape = context->GetInputShape(0);
        const gert::CompileTimeTensorDesc* gradDesc = context->GetInputDesc(0);
        std::string dtypeStr = (gradDesc == nullptr) ? "unavailable" : Ops::Base::ToString(gradDesc->GetDataType());
        std::string shapeStr = (gradStorageShape == nullptr) ? "unavailable" :
                                                               Ops::Base::ToString(gradStorageShape->GetOriginShape());
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context->GetNodeName(), "grad",
            ("ReduceOp failed to parse the grad tensor descriptor; actual dtype=" + dtypeStr +
             ", actual shape=" + shapeStr +
             "; expected a supported dtype (float32/float16/bfloat16), a known rank of at least 2 and no unknown "
             "dimension (-1)")
                .c_str());
        return ge::GRAPH_FAILED;
    }

    int64_t dimNum = static_cast<int64_t>(opInput.shape.size());
    OP_CHECK_IF(dimNum < 2,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "grad", std::to_string(dimNum).c_str(),
                                                         "CdistGrad requires at least 2D input"),
                return ge::GRAPH_FAILED);
    opInput.axes = {dimNum - 2};

    // Get attr p
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "attrs");
        return ge::GRAPH_FAILED;
    }
    float p = 2.0f;
    if (attrs->GetAttrNum() > 0) {
        const float* pAttr = attrs->GetAttrPointer<float>(0);
        p = (pAttr == nullptr) ? 2.0f : *pAttr;
    }

    // Compute normMode from p — only used for TilingKey and DAG selection, not stored in tilingData
    int32_t normMode = ComputeNormMode(p);

    auto tilingData = context->GetTilingData<CdistGradTilingData>();
    if (tilingData == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "tilingData");
        return ge::GRAPH_FAILED;
    }

    tilingData->powCdist = p - 1.0f;
    tilingData->powDiff = p - 2.0f;

    OP_LOGI(context->GetNodeName(), "CdistGrad attr p = %f, normMode = %d", p, normMode);

    ReduceTilingKey key;
    OP_CHECK_IF((DoTilingAscendC(context, compileInfo, opInput, key, &(tilingData->reduceTiling), normMode) ==
                 ge::GRAPH_FAILED),
                // DoTilingAscendC() already reported the first error; keep the context of the caller in the log only.
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "tiling aborted; normMode=%s, attr p=%f.",
                                       std::to_string(normMode).c_str(), p),
                return ge::GRAPH_FAILED);

    uint64_t tilingKey;
    GEN_REDUCE_TILING_KEY(tilingKey, key, static_cast<uint32_t>(normMode));
    OP_LOGI(context->GetNodeName(), "patternID:%u, loopARCount:%u, loopInnerARCount:%u, normMode:%d, Tiling Key is:%lu",
            key.patternID, key.loopARCount, key.loopInnerARCount, normMode, tilingKey);
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

template <typename ContextT>
static ge::graphStatus TilingPrepare4ReduceOp(ContextT* context, ReduceOpCompileInfo* compileInfo)
{
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "platformInfo");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->vectorCoreNum = ascendcPlatform.GetCoreNumAiv();
    // Platform resource metadata is framework-owned: report these failures through the internal error code and add
    // the actual value, the expected range and a user-actionable next step.
    OP_CHECK_IF((compileInfo->vectorCoreNum == 0UL),
                OP_LOGE(context->GetNodeName(),
                        "Failed to get vectorCoreNum; actual=%s, expected greater than 0 (AI vector core count). The "
                        "platform metadata of the current SoC reports no usable vector core; check that the device is "
                        "healthy (npu-smi info) and that the installed CANN package matches the device SoC.",
                        std::to_string(compileInfo->vectorCoreNum).c_str()),
                return ge::GRAPH_FAILED);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= CACHE_BUF_SIZE,
                OP_LOGE(context->GetNodeName(),
                        "Failed to get ubSize; actual=%s bytes, expected greater than %s bytes (the reduce tiling "
                        "reserves that much UB for its cache buffer). No usable UB is reported for the current SoC; "
                        "check that the device is healthy (npu-smi info) and that the installed CANN package matches "
                        "the device SoC.",
                        std::to_string(ubSize).c_str(), std::to_string(static_cast<uint64_t>(CACHE_BUF_SIZE)).c_str()),
                return ge::GRAPH_FAILED);
    compileInfo->ubSize = ubSize;

    compileInfo->cacheLineSize = GetCacheLineSize(context);
    OP_CHECK_IF(compileInfo->cacheLineSize == 0UL,
                OP_LOGE(context->GetNodeName(),
                        "Failed to get cacheLineSize; actual=%s bytes, expected greater than 0 bytes. The platform "
                        "metadata of the current SoC reports no usable cache line size; check that the device is "
                        "healthy (npu-smi info) and that the installed CANN package matches the device SoC.",
                        std::to_string(compileInfo->cacheLineSize).c_str()),
                return ge::GRAPH_FAILED);

    compileInfo->ubBlockSize = GetUbBlockSize(context);
    OP_CHECK_IF(
        compileInfo->ubBlockSize == 0UL,
        OP_LOGE(context->GetNodeName(),
                "Failed to get ubBlockSize; actual=%s bytes, expected greater than 0 bytes. The platform metadata of "
                "the current SoC reports no usable UB block size; check that the device is healthy (npu-smi info) "
                "and that the installed CANN package matches the device SoC.",
                std::to_string(compileInfo->ubBlockSize).c_str()),
        return ge::GRAPH_FAILED);

    compileInfo->vRegSize = GetVRegSize(context);
    OP_CHECK_IF(
        compileInfo->vRegSize == 0UL,
        OP_LOGE(context->GetNodeName(),
                "Failed to get vRegSize; actual=%s bytes, expected greater than 0 bytes. The platform metadata of the "
                "current SoC reports no usable vector register size; check that the device is healthy (npu-smi info) "
                "and that the installed CANN package matches the device SoC.",
                std::to_string(compileInfo->vRegSize).c_str()),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

template <typename T>
inline static T* GetCompileInfoPtr(gert::TilingParseContext* context)
{
    return context->GetCompiledInfo<T>();
}

static ge::graphStatus TilingParse4CdistGrad(gert::TilingParseContext* context)
{
    auto compileInfo = GetCompileInfoPtr<CdistGradCompileInfo>(context);
    if (compileInfo == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "compileInfo");
        return ge::GRAPH_FAILED;
    }
    return TilingPrepare4ReduceOp(context, &compileInfo->opInfo);
}

IMPL_OP_OPTILING(CdistGrad).Tiling(Tiling4CdistGrad).TilingParse<CdistGradCompileInfo>(TilingParse4CdistGrad);

} // namespace optiling
