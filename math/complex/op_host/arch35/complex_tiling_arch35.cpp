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
 * \file complex_tiling_arch35.cpp
 * \brief complex broadcast tiling implementation
 */
#include <algorithm>
#include <graph/utils/type_utils.h>
#include "op_host/math_tiling_templates_registry.h"
#include "log/log.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../op_kernel/arch35/complex_dag.h"
#include "../../op_kernel/arch35/complex_struct.h"
#include "complex_tiling_arch35.h"

using namespace Ops::Base;
using namespace AscendC;
using namespace ge;

namespace optiling {

constexpr static uint64_t COMPLEX_COMMON_TILING_PRIORITY = 0;
static_assert(COMPLEX_TPL_SCH_MODE_ONE_DIM_ADVANCE == Ops::Base::SCH_MODE_ONE_DIM_ADVANCE,
              "Complex static Tensor mode must match the broadcast tiling mode.");

ge::graphStatus ComplexTiling::GetShapeAttrsInfo() { return ge::GRAPH_SUCCESS; }

bool ComplexTiling::IsCapable() { return true; }

static bool IsValidBroadcast(const gert::Shape& real, const gert::Shape& imag, const gert::Shape& out)
{
    const size_t realRank = real.GetDimNum();
    const size_t imagRank = imag.GetDimNum();
    const size_t rank = out.GetDimNum();
    if (rank > BROADCAST_MAX_DIMS || rank != std::max(realRank, imagRank)) {
        return false;
    }
    const size_t realOffset = rank - realRank;
    const size_t imagOffset = rank - imagRank;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t realDim = i < realOffset ? 1 : real.GetDim(i - realOffset);
        const int64_t imagDim = i < imagOffset ? 1 : imag.GetDim(i - imagOffset);
        // A singleton broadcasts to the other dimension, including 0.
        if (realDim < 0 || imagDim < 0 || (realDim != imagDim && realDim != 1 && imagDim != 1) ||
            out.GetDim(i) != (realDim == 1 ? imagDim : realDim)) {
            return false;
        }
    }
    return true;
}

ge::graphStatus ComplexTiling::HandleEmptyTensor()
{
    // GetTilingData<T>() validates capacity and sets the serialized size to sizeof(T).
    auto* emptyTiling = context_->GetTilingData<ComplexEmptyTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, emptyTiling);
    auto* workspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspace);
    emptyTiling->numel = 0;
    workspace[0] = 0;
    context_->SetBlockDim(1);
    tilingKey = GET_TPL_TILING_KEY(COMPLEX_TPL_SCH_MODE_EMPTY);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ComplexTiling::DoOpTiling()
{
    auto outputDesc = context_->GetOutputDesc(0);
    if (outputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "output");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType outputDtype = outputDesc->GetDataType();
    if (outputDtype != ge::DT_COMPLEX64 && outputDtype != ge::DT_COMPLEX32) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "output", ge::TypeUtils::DataTypeToSerialString(outputDtype),
                                  "COMPLEX64, COMPLEX32");
        return ge::GRAPH_FAILED;
    }

    const auto* realDesc = context_->GetInputDesc(0);
    const auto* imagDesc = context_->GetInputDesc(1);
    const auto* real = context_->GetInputShape(0);
    const auto* imag = context_->GetInputShape(1);
    const auto* output = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, realDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, imagDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context_, real);
    OP_CHECK_NULL_WITH_CONTEXT(context_, imag);
    OP_CHECK_NULL_WITH_CONTEXT(context_, output);

    const auto inputDtype = outputDtype == ge::DT_COMPLEX64 ? ge::DT_FLOAT : ge::DT_FLOAT16;
    if (realDesc->GetDataType() != inputDtype || imagDesc->GetDataType() != inputDtype) {
        OP_LOGE(context_->GetNodeName(),
                "Input dtypes do not match the Complex output dtype: real dtype %d, imag dtype %d, expected %d.",
                static_cast<int>(realDesc->GetDataType()), static_cast<int>(imagDesc->GetDataType()),
                static_cast<int>(inputDtype));
        return ge::GRAPH_FAILED;
    }

    // Validate the logical broadcast result before dispatching either tiling path.
    const auto& outputShape = output->GetShape();
    if (!IsValidBroadcast(real->GetShape(), imag->GetShape(), outputShape)) {
        OP_LOGE(context_->GetNodeName(),
                "Complex requires input ranks <= %llu and an output shape matching broadcast, real shape %s, "
                "imag shape %s, out shape %s.",
                static_cast<unsigned long long>(BROADCAST_MAX_DIMS), Ops::Base::ToString(real->GetShape()).c_str(),
                Ops::Base::ToString(imag->GetShape()).c_str(), Ops::Base::ToString(outputShape).c_str());
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < outputShape.GetDimNum(); ++i) {
        if (outputShape.GetDim(i) == 0) {
            return HandleEmptyTensor();
        }
    }

    if (outputDtype == ge::DT_COMPLEX64) {
        BroadcastBaseTiling<ComplexOp::ComplexBrcDag<complex64, float>::OpDag> brcBaseTiling(context_);
        const auto ret = brcBaseTiling.DoTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    } else {
        BroadcastBaseTiling<ComplexOp::ComplexBrcDag<complex32, half>::OpDag> brcBaseTiling(context_);
        const auto ret = brcBaseTiling.DoTiling();
        if (ret != ge::GRAPH_SUCCESS) {
            return ret;
        }
        tilingKey = GET_TPL_TILING_KEY(brcBaseTiling.GetSchMode());
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ComplexTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t ComplexTiling::GetTilingKey() const { return tilingKey; }

ge::graphStatus ComplexTiling::GetWorkspaceSize() { return ge::GRAPH_SUCCESS; }

ge::graphStatus ComplexTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus ComplexTiling::GetPlatformInfo() { return ge::GRAPH_SUCCESS; }

ge::graphStatus TilingForComplex(gert::TilingContext* context)
{
    OP_LOGD("ComplexTiling", "Enter TilingForComplex");
    if (context == nullptr) {
        OP_LOGE("ComplexTiling", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }

    auto compileInfo = context->GetCompileInfo<ComplexCompileInfo>();
    if (compileInfo == nullptr) {
        OP_LOGE(context->GetNodeName(), "Get compile info failed.");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(context, "Enter ascendc ComplexTiling");
    return Ops::Math::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForComplex(gert::TilingParseContext* context)
{
    auto compileInfoPtr = context->GetCompiledInfo<ComplexCompileInfo>();
    if (compileInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "Get compiled info failed.");
        return ge::GRAPH_FAILED;
    }
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        OP_LOGE(context->GetNodeName(), "Get platform info failed.");
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(Complex).Tiling(TilingForComplex).TilingParse<ComplexCompileInfo>(TilingPrepareForComplex);

REGISTER_OPS_TILING_TEMPLATE(Complex, ComplexTiling, COMPLEX_COMMON_TILING_PRIORITY);
} // namespace optiling
