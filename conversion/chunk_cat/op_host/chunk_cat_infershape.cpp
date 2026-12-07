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
 * \file chunk_cat_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "op_api/op_util.h"
#include "op_common/op_host/util/shape_util.h"
#include "register/op_impl_registry.h"

#include <string>
#include <vector>

using namespace ge;
namespace ops {

static void ReportInferShapeExecutionError(const char* opName, const char* reason)
{
    const std::string opNameStr(opName == nullptr ? "" : opName);
    const std::string reasonStr(reason == nullptr ? "" : reason);
    const std::string msg = "Failed to execute operator " + opNameStr + ". Reason: " + reasonStr + ".";
    const std::vector<const char*> msgKey = {"opName", "reason"};
    const std::vector<const char*> msgValue = {opNameStr.c_str(), reasonStr.c_str()};
    OP_LOGE_WITHOUT_REPORT(opNameStr.c_str(), "%s", msg.c_str());
    REPORT_PREDEFINED_ERR_MSG("EZ1014", msgKey, msgValue);
}

static ge::graphStatus InferShape4ChunkCat(gert::InferShapeContext* context)
{
    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        ReportInferShapeExecutionError(context->GetNodeName(),
                                       "InferShape4ChunkCat failed because compute node info is null");
        return ge::GRAPH_FAILED;
    }
    auto anchorInstanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    if (anchorInstanceInfo == nullptr) {
        ReportInferShapeExecutionError(context->GetNodeName(),
                                       "InferShape4ChunkCat failed because anchor instance info is null");
        return ge::GRAPH_FAILED;
    }
    uint32_t inputNum = anchorInstanceInfo->GetInstanceNum();
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        ReportInferShapeExecutionError(context->GetNodeName(), "InferShape4ChunkCat failed because attrs is null");
        return ge::GRAPH_FAILED;
    }
    const int64_t dim = *attrs->GetAttrPointer<int64_t>(0);
    const int64_t numChunks = *attrs->GetAttrPointer<int64_t>(1);
    OP_CHECK_IF(dim != 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "dim", std::to_string(dim).c_str(),
                                                      "only dim = 0 is supported"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        numChunks <= 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "num_chunks", std::to_string(numChunks).c_str(),
                                              "num_chunks must be greater than 0"),
        return ge::GRAPH_FAILED);

    auto outShape = context->GetOutputShape(0);
    if (outShape == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "y.shape");
        return ge::GRAPH_FAILED;
    }
    outShape->SetDimNum(dim + 2); // 2是由于输出的维度在dim维后所有维度合维
    outShape->SetDim(dim, numChunks);

    int64_t outputCol = 0;
    for (uint32_t i = 0; i < inputNum; i++) {
        auto inputTensorShape = context->GetDynamicInputShape(0, i);

        int64_t chunkDimSize = inputTensorShape->GetDim(dim);
        int64_t chunkCol = (chunkDimSize + numChunks - 1) / numChunks;

        int64_t dim1Size = chunkCol;
        int64_t inputTensorDimNum = inputTensorShape->GetDimNum();
        for (int64_t j = 0; j < dim; j++) {
            outShape->SetDim(j, inputTensorShape->GetDim(j));
        }
        for (int64_t j = dim + 1; j < inputTensorDimNum; j++) {
            dim1Size *= inputTensorShape->GetDim(j);
        }
        outputCol += dim1Size;
    }
    outShape->SetDim(dim + 1, outputCol);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ChunkCat(gert::InferDataTypeContext* context)
{
    const char* opName = context->GetNodeName();
    auto computeNodeInfo = context->GetComputeNodeInfo();
    if (computeNodeInfo == nullptr) {
        ReportInferShapeExecutionError(opName, "InferDataType4ChunkCat failed because compute node info is null");
        return ge::GRAPH_FAILED;
    }
    auto anchorInstanceInfo = computeNodeInfo->GetInputInstanceInfo(0);
    if (anchorInstanceInfo == nullptr) {
        ReportInferShapeExecutionError(opName, "InferDataType4ChunkCat failed because anchor instance info is null");
        return ge::GRAPH_FAILED;
    }
    if (opName == nullptr) {
        ReportInferShapeExecutionError(opName, "InferDataType4ChunkCat failed because node name is null");
        return ge::GRAPH_FAILED;
    }
    uint32_t inputNum = anchorInstanceInfo->GetInstanceNum();
    if (inputNum == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, "x.size", "0", "x must contain at least one tensor");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType inputDtype = context->GetDynamicInputDataType(0, 0);
    if (inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_BF16 && inputDtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(opName, "x", Ops::Base::ToString(inputDtype).c_str(),
                                              "ChunkCat requires float16, bfloat16 or float32 inputs");
        return ge::GRAPH_FAILED;
    }

    for (uint32_t i = 1; i < inputNum; i++) {
        const ge::DataType currentDtype = context->GetDynamicInputDataType(0, i);
        if (currentDtype != inputDtype) {
            const std::string paramNames = "x[0], x[" + std::to_string(i) + "]";
            const std::string actualDtypes = Ops::Base::ToString(inputDtype) + " and " +
                                             Ops::Base::ToString(currentDtype);
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, paramNames.c_str(), actualDtypes.c_str(),
                                                   "ChunkCat inputs must have the same dtype");
            return ge::GRAPH_FAILED;
        }
    }

    auto outputDesc = context->GetOutputDesc(0);
    if (outputDesc == nullptr) {
        ReportInferShapeExecutionError(opName, "InferDataType4ChunkCat failed because output desc is null");
        return ge::GRAPH_FAILED;
    }
    ge::DataType outputDtype = outputDesc->GetDataType();
    if (outputDtype == ge::DT_UNDEFINED) {
        outputDtype = inputDtype;
    }
    if ((outputDtype != ge::DT_FLOAT16 && outputDtype != ge::DT_BF16 && outputDtype != ge::DT_FLOAT) ||
        (inputDtype == ge::DT_FLOAT && outputDtype != ge::DT_FLOAT)) {
        const std::string actualDtypes = Ops::Base::ToString(inputDtype) + " and " + Ops::Base::ToString(outputDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(opName, "x, y", actualDtypes.c_str(),
                                               "Unsupported ChunkCat input and output dtype combination");
        return ge::GRAPH_FAILED;
    }
    return context->SetOutputDataType(0, outputDtype);
}

IMPL_OP_INFERSHAPE(ChunkCat).InferShape(InferShape4ChunkCat).InferDataType(InferDataType4ChunkCat);
} // namespace ops
