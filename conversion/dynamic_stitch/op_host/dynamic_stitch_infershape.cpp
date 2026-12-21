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
 * \file dynamic_stitch_infershape.cpp
 * \brief infershape func of DynamicStitch
 */
#include <algorithm>
#include <limits>
#include <string>

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static constexpr size_t DYNAMICSTITCH_IDX_ZERO = 0;
static constexpr size_t DYNAMICSTITCH_IDX_IN_INDICES = 0;
static constexpr size_t DYNAMICSTITCH_IDX_IN_X = 1;
static constexpr size_t DYNAMICSTITCH_IDX_OUT_Y = 0;
static constexpr size_t DYNAMICSTITCH_IDX_ATTR_N = 0;
static constexpr int64_t DYNAMICSTITCH_UNKOWNSHAPE = -2;
static constexpr int64_t DYNAMICSTITCH_UNKNOWNDIM = -1;

static bool IsUnknownRankShape(const std::vector<int64_t>& shapeVec)
{
    if (shapeVec.size() == 1 && shapeVec[0] == DYNAMICSTITCH_UNKOWNSHAPE) {
        return true;
    }
    return false;
}

static bool IsUnKnownShape(const std::vector<int64_t>& shapeVec)
{
    auto found = std::find(shapeVec.begin(), shapeVec.end(), DYNAMICSTITCH_UNKNOWNDIM);
    return found != shapeVec.end();
}

static bool IsUnknown(const std::vector<int64_t>& shapeVec)
{
    return (IsUnKnownShape(shapeVec) || IsUnknownRankShape(shapeVec));
}

static graphStatus MergeDim(int64_t dimA, int64_t dimB, int64_t& result)
{
    if (dimA == dimB) {
        result = dimA;
        return GRAPH_SUCCESS;
    }
    if (dimA == DYNAMICSTITCH_UNKNOWNDIM) {
        result = dimB;
        return GRAPH_SUCCESS;
    }
    if (dimB == DYNAMICSTITCH_UNKNOWNDIM) {
        result = dimA;
        return GRAPH_SUCCESS;
    }
    return GRAPH_FAILED;
}

static graphStatus GetNattrValue(gert::InferShapeContext* context, int64_t& numIndices)
{
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* attrN = attrs->GetAttrPointer<int64_t>(DYNAMICSTITCH_IDX_ATTR_N);
    OP_CHECK_NULL_WITH_CONTEXT(context, attrN);
    numIndices = *attrN;
    OP_CHECK_IF(numIndices < 1,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "N", std::to_string(numIndices),
                                                      "The value of attr N must be greater than or equal to 1"),
                return GRAPH_FAILED);
    const auto indicesInfoIndices = context->GetIrInputInstanceInfo(DYNAMICSTITCH_IDX_IN_INDICES);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesInfoIndices);
    const auto instanceNumIndices = indicesInfoIndices->GetInstanceNum();
    const auto indicesInfoX = context->GetIrInputInstanceInfo(DYNAMICSTITCH_IDX_IN_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesInfoX);
    const auto instanceNumX = indicesInfoX->GetInstanceNum();
    bool isInvalid = (static_cast<size_t>(numIndices) != instanceNumIndices ||
                      static_cast<size_t>(numIndices) != instanceNumX || instanceNumIndices != instanceNumX);
    std::string tensorNumMsg = std::to_string(instanceNumIndices) + " and " + std::to_string(instanceNumX);
    OP_CHECK_IF(isInvalid,
                OP_LOGE_FOR_INVALID_TENSORNUMS_WITH_REASON(
                    context->GetNodeName(), "indices and x", tensorNumMsg.c_str(),
                    "The number of tensors in indices and x must be equal to the value of attr N (" +
                        std::to_string(numIndices) + ")"),
                return GRAPH_FAILED);
    return GRAPH_SUCCESS;
}

static bool IsKnownRankShape(const gert::Shape* indicesShape, const gert::Shape* xShape)
{
    const int64_t indicesShapeSize = indicesShape->GetShapeSize();
    const int64_t xShapeSize = xShape->GetShapeSize();
    if (indicesShapeSize == DYNAMICSTITCH_UNKOWNSHAPE || xShapeSize == DYNAMICSTITCH_UNKOWNSHAPE) {
        return false;
    }
    return true;
}

static graphStatus StartWith(gert::InferShapeContext* context, const gert::Shape* indicesShape,
                             const gert::Shape* xShape, std::vector<int64_t>& dims, bool& isZeroIndices,
                             const int64_t i)
{
    isZeroIndices = (indicesShape->GetShapeSize() == 0);
    const size_t indicesDimNum = indicesShape->GetDimNum();
    const size_t xDimNum = xShape->GetDimNum();
    std::string dimNumMsg = std::to_string(indicesDimNum) + " and " + std::to_string(xDimNum);
    OP_CHECK_IF(indicesDimNum > xDimNum,
                OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context->GetNodeName(), "indices and x", dimNumMsg.c_str(),
                                                          "The shape dim of the " + std::to_string(i) +
                                                              "th input indices must be less than or equal to " +
                                                              "that of the corresponding input x"),
                return GRAPH_FAILED);
    dims.reserve(xDimNum);
    dims.resize(indicesDimNum);
    for (size_t j = 0; j < indicesDimNum; ++j) {
        if (MergeDim(xShape->GetDim(j), indicesShape->GetDim(j), dims[j]) != GRAPH_SUCCESS) {
            std::string mergeDimMsg = std::to_string(indicesShape->GetDim(j)) + " and " +
                                      std::to_string(xShape->GetDim(j));
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "indices and x", mergeDimMsg.c_str(),
                "The dim[" + std::to_string(j) + "] of the " + std::to_string(i) +
                    "th input indices must be equal to or compatible with the corresponding dim of input x");
            return GRAPH_FAILED;
        }
        if (dims[j] == 0) {
            isZeroIndices = true;
        }
    }
    dims.resize(xDimNum - indicesDimNum);
    for (size_t j = 0; j < xDimNum - indicesDimNum; j++) {
        dims[j] = xShape->GetDim(j + indicesDimNum);
    }
    return GRAPH_SUCCESS;
}

static graphStatus SameExtraShape(gert::InferShapeContext* context, gert::Shape& commonShape,
                                  const std::vector<int64_t>& dims, const int64_t i)
{
    if (commonShape == gert::Shape({DYNAMICSTITCH_UNKOWNSHAPE})) {
        commonShape.SetDimNum(dims.size());
        for (size_t j = 0; j < dims.size(); j++) {
            commonShape.SetDim(j, dims[j]);
        }
    } else {
        gert::Shape currSuffixShape;
        currSuffixShape.SetDimNum(dims.size());
        for (size_t j = 0; j < dims.size(); j++) {
            currSuffixShape.SetDim(j, dims[j]);
        }
        OP_CHECK_IF(currSuffixShape != commonShape,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context->GetNodeName(), "indices and x",
                        ("suffix shape of the " + std::to_string(i) + "th tensor").c_str(),
                        "The suffix shapes of all input indices and x tensors must be the same"),
                    return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

static graphStatus GetInputConstData(gert::InferShapeContext* context, const gert::Shape* indicesShape,
                                     bool isZeroIndices, int32_t& maxIndex, bool& getAllIndicesData, const int64_t i)
{
    auto indicesTensor = context->GetDynamicInputTensor(DYNAMICSTITCH_IDX_IN_INDICES, i);
    OP_CHECK_IF(indicesTensor == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "indices",
                                                         "The tensor of input indices is unavailable"),
                return GRAPH_FAILED);
    auto indicesDtype = indicesTensor->GetDataType();
    OP_CHECK_IF(indicesDtype != DT_INT32,
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "indices",
                                                      Ops::Base::ToString(indicesDtype).c_str(),
                                                      "The dtype of input indices must be int32"),
                return GRAPH_FAILED);
    // Zero-element indices contribute no index values; no const data is needed and getAllIndicesData stays valid.
    if (isZeroIndices) {
        return GRAPH_SUCCESS;
    }
    const int32_t* indicesTensorData = indicesTensor->GetData<int32_t>();
    const int64_t indicesShapeSize = indicesShape->GetShapeSize();
    if (indicesTensorData != nullptr && indicesShapeSize >= 0) {
        for (int64_t j = 0; j < indicesShapeSize; j++) {
            int32_t currValue = static_cast<int32_t>(*(indicesTensorData + j));
            OP_CHECK_IF(
                currValue < 0,
                OP_LOGE(context->GetNodeName(), "the indices' value must be non-negative, but got %d", currValue),
                return GRAPH_FAILED);
            maxIndex = std::max(maxIndex, currValue);
        }
    } else {
        getAllIndicesData = false;
    }
    return GRAPH_SUCCESS;
}

static void SetOuputShape(gert::Shape* yShape, const bool& getAllIndicesData, const int32_t& maxIndex,
                          const gert::Shape& commonShape)
{
    int64_t outputDim0 = getAllIndicesData ? (static_cast<int64_t>(maxIndex) + 1) : (DYNAMICSTITCH_UNKNOWNDIM);
    size_t outputDimNum = commonShape.GetDimNum() + 1;
    yShape->SetDimNum(outputDimNum);
    yShape->SetDim(DYNAMICSTITCH_IDX_ZERO, outputDim0);
    for (size_t j = 1; j < outputDimNum; j++) {
        yShape->SetDim(j, commonShape.GetDim(j - 1));
    }
}

struct DynamicStitchState {
    gert::Shape commonShape;
    bool getAllIndicesData;
    int32_t maxIndex;
};

static graphStatus InferAllStitchIndices(gert::InferShapeContext* context, const int64_t numIndices,
                                         DynamicStitchState& state, gert::Shape* yShape, bool& earlyReturn)
{
    earlyReturn = false;
    for (int64_t i = 0; i < numIndices; i++) {
        auto indicesShape = context->GetDynamicInputShape(DYNAMICSTITCH_IDX_IN_INDICES, i);
        OP_CHECK_IF(indicesShape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "indices",
                                                             "The shape of input indices is unavailable"),
                    return GRAPH_FAILED);
        auto xShape = context->GetDynamicInputShape(DYNAMICSTITCH_IDX_IN_X, i);
        OP_CHECK_IF(xShape == nullptr,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "x",
                                                             "The shape of input x is unavailable"),
                    return GRAPH_FAILED);
        if (!IsKnownRankShape(indicesShape, xShape)) {
            continue;
        }
        std::vector<int64_t> dims;
        bool isZeroIndices = false;
        OP_CHECK_IF(StartWith(context, indicesShape, xShape, dims, isZeroIndices, i) != GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "StartWith failed."), return GRAPH_FAILED);
        if (IsUnknown(dims)) {
            yShape->SetDimNum(1);
            yShape->SetDim(0, DYNAMICSTITCH_UNKOWNSHAPE);
            earlyReturn = true;
            return GRAPH_SUCCESS;
        }
        OP_CHECK_IF(SameExtraShape(context, state.commonShape, dims, i) != GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "SameExtraShape failed."), return GRAPH_FAILED);
        OP_CHECK_IF(GetInputConstData(context, indicesShape, isZeroIndices, state.maxIndex, state.getAllIndicesData,
                                      i) != GRAPH_SUCCESS,
                    OP_LOGE(context->GetNodeName(), "GetInputConstData failed."), return GRAPH_FAILED);
    }
    return GRAPH_SUCCESS;
}

static graphStatus InferShape4DynamicStitch(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferShape4DynamicStitch enter");
    int64_t numIndices = 0;
    OP_CHECK_IF(GetNattrValue(context, numIndices) != GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "GetNattrValue failed."), return GRAPH_FAILED);
    DynamicStitchState state = {gert::Shape({DYNAMICSTITCH_UNKOWNSHAPE}), true, -1};
    auto yShape = context->GetOutputShape(DYNAMICSTITCH_IDX_OUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    bool earlyReturn = false;
    OP_CHECK_IF(InferAllStitchIndices(context, numIndices, state, yShape, earlyReturn) != GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "InferAllStitchIndices failed."), return GRAPH_FAILED);
    if (earlyReturn) {
        return GRAPH_SUCCESS;
    }
    OP_CHECK_IF(state.maxIndex >= std::numeric_limits<int32_t>::max(),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "indices", std::to_string(state.maxIndex),
                                                      "The maximum value of input indices must be less than " +
                                                          std::to_string(std::numeric_limits<int32_t>::max())),
                return GRAPH_FAILED);
    SetOuputShape(yShape, state.getAllIndicesData, state.maxIndex, state.commonShape);
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4DynamicStitch(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "InferDataType4DynamicStitch enter");
    auto xDtype = context->GetDynamicInputDataType(DYNAMICSTITCH_IDX_IN_X, DYNAMICSTITCH_IDX_ZERO);
    context->SetOutputDataType(DYNAMICSTITCH_IDX_OUT_Y, xDtype);
    OP_LOGD(context->GetNodeName(), "InferDataType4DynamicStitch end");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DynamicStitch)
    .InputsDataDependency({DYNAMICSTITCH_IDX_IN_INDICES})
    .InferShape(InferShape4DynamicStitch)
    .InferDataType(InferDataType4DynamicStitch);
} // namespace ops
