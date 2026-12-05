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
 * \file confusion_matrix_graph_infer.cpp
 * \brief Infer data type implementation for ConfusionMatrix operator
 */

#include "register/op_impl_registry.h"
#include "../op_host/confusion_matrix_dtype_util.h"
#include "log/log.h"

#include <string>

using namespace ge;
namespace ops {
static constexpr size_t kAttrIndexDtype = 1U;
static constexpr size_t kInputIndexLabels = 0U;
static constexpr size_t kInputIndexPredictions = 1U;
static constexpr size_t kInputIndexWeights = 2U;
static constexpr size_t kOutputIndexY = 0U;

static ge::graphStatus InferDataTypeForConfusionMatrix(gert::InferDataTypeContext* context)
{
    OP_LOGI(context->GetNodeName(), "***runtime2.0 inferDtype***");
    OP_LOGI(context->GetNodeName(), "Begin to do InferDataTypeForConfusionMatrix");

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* dtypeStr = attrs->GetAttrPointer<char>(kAttrIndexDtype);
    OP_CHECK_NULL_WITH_CONTEXT(context, dtypeStr);

    ge::DataType outputDtype = confusion_matrix::DTypeAttrToDataType(dtypeStr);
    if (outputDtype == ge::DT_UNDEFINED) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "dtype", dtypeStr,
                                              "dtype must be one of: float32, int32, int8, float16, uint8.");
        return ge::GRAPH_FAILED;
    }

    // 公开契约 R1：labels/predictions 输入 dtype 必须在声明的类型集内且相互一致
    // （weights 的 dtype 一致性约束仅作用于非空 weights，InferDataType 无 shape 信息无法判定空否，
    //  由 tiling CheckDtype 在可获取 shape 处校验，避免误拒空 weights 合法组合）
    ge::DataType labelsDtype = context->GetInputDataType(kInputIndexLabels);
    ge::DataType predictionsDtype = context->GetInputDataType(kInputIndexPredictions);
    OP_CHECK_IF(!confusion_matrix::IsSupportedDtype(labelsDtype),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "labels", confusion_matrix::DTypeToName(labelsDtype).c_str(),
                    "labels dtype must be one of: float32, int32, int8, float16, uint8."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!confusion_matrix::IsSupportedDtype(predictionsDtype),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context->GetNodeName(), "predictions", confusion_matrix::DTypeToName(predictionsDtype).c_str(),
                    "predictions dtype must be one of: float32, int32, int8, float16, uint8."),
                return ge::GRAPH_FAILED);
    context->SetOutputDataType(kOutputIndexY, outputDtype);
    OP_LOGI(context->GetNodeName(), "End to do InferDataTypeForConfusionMatrix");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(ConfusionMatrix).InferDataType(InferDataTypeForConfusionMatrix);
} // namespace ops
