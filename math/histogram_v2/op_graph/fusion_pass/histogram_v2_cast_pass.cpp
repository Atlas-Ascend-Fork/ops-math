/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "histogram_v2_cast_pass.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "es_math_ops.h"
#include "ge/compliant_node_builder.h"
#include "ge/es_graph_builder.h"
#include "ge/ge_utils.h"
#include "log/log.h"
#include "platform/platform_info.h"

namespace ops {
namespace {

using namespace ge;
using namespace fe;
using namespace fusion;

const char* const kPassName = "HistogramV2CastPass";
constexpr int64_t kCaptureNode = 0;

bool IsRegBasePlatform()
{
    PlatformInfo platformInfo;
    OptionalInfo optionalInfo;
    if (PlatformInfoManager::Instance().GetPlatformInfoWithOutSocVersion(platformInfo, optionalInfo) != SUCCESS) {
        return false;
    }
    const std::string& soc = platformInfo.str_info.short_soc_version;
    return soc == "Ascend950" || soc == "Ascend350" || soc == "Ascend960DT" || soc == "Ascend960PR";
}

bool IsFloatDtype(DataType dtype) { return dtype == DT_FLOAT || dtype == DT_FLOAT16 || dtype == DT_BF16; }

bool IsIntDtype(DataType dtype)
{
    return dtype == DT_INT64 || dtype == DT_INT32 || dtype == DT_INT16 || dtype == DT_INT8 || dtype == DT_UINT8;
}

es::EsTensorHolder HolderFromNode(es::EsGraphBuilder& builder, const GNode& node)
{
    return es::EsTensorHolder(builder.GetCGraphBuilder()->GetTensorHolderFromNode(node, 0));
}

bool AddEdgeChecked(Graph* graph, const es::EsTensorHolder& srcHolder, GNode& dstNode, int32_t dstIdx)
{
    auto srcNode = srcHolder.GetProducer();
    if (srcNode == nullptr) {
        return false;
    }
    return es::AddEdgeAndUpdatePeerDesc(*graph, *srcNode, srcHolder.GetProducerOutIndex(), dstNode, dstIdx) == SUCCESS;
}

es::EsTensorHolder BuildCastNode(es::EsGraphBuilder& builder, const es::EsTensorHolder& x, DataType dstType,
                                 const std::vector<int64_t>& inShape)
{
    Graph* graph = builder.GetCGraphBuilder()->GetGraph();
    GNode node = es::CompliantNodeBuilder(graph)
                     .OpType("Cast")
                     .Name("HistogramV2OutputCast")
                     .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                     .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                     .IrDefAttrs({{"dst_type", es::CompliantNodeBuilder::kEsAttrRequired, "Int",
                                   es::CreateFrom(static_cast<int64_t>(dstType))}})
                     .InstanceOutputDataType("y", dstType)
                     .InstanceOutputShape("y", inShape)
                     .InstanceOutputOriginShape("y", inShape)
                     .InstanceOutputFormat("y", FORMAT_ND)
                     .InstanceOutputOriginFormat("y", FORMAT_ND)
                     .Build();
    if (!AddEdgeChecked(graph, x, node, 0)) {
        OP_LOGE(kPassName, "Failed to add edge to HistogramV2 output Cast node.");
    }
    return HolderFromNode(builder, node);
}

Status InferShapeForReplacement(const GraphUniqPtr& replaceGraph, const std::unique_ptr<MatchResult>& matchResult)
{
    std::vector<SubgraphInput> subgraphInputs;
    matchResult->ToSubgraphBoundary()->GetAllInputs(subgraphInputs);
    std::vector<Shape> inputShapes;
    for (const auto& subgraphInput : subgraphInputs) {
        auto matchNode = subgraphInput.GetAllInputs().at(0);
        TensorDesc tensorDesc;
        matchNode.node.GetInputDesc(matchNode.index, tensorDesc);
        inputShapes.emplace_back(tensorDesc.GetShape());
    }
    return GeUtils::InferShape(*replaceGraph, inputShapes);
}

} // namespace

std::vector<PatternUniqPtr> HistogramV2CastPass::Patterns()
{
    auto graphBuilder = es::EsGraphBuilder(kPassName);
    auto x = graphBuilder.CreateInput(0);
    auto min = graphBuilder.CreateInput(1);
    auto max = graphBuilder.CreateInput(2);
    auto output = es::HistogramV2(x, min, max, 100, DT_INT32);
    auto graph = graphBuilder.BuildAndReset({output});
    auto pattern = std::make_unique<Pattern>(std::move(*graph));
    pattern->CaptureTensor({*output.GetProducer(), 0});
    std::vector<PatternUniqPtr> patterns;
    patterns.emplace_back(std::move(pattern));
    return patterns;
}

bool HistogramV2CastPass::MeetRequirements(const std::unique_ptr<MatchResult>& match_result)
{
    if (!IsRegBasePlatform()) {
        return false;
    }
    NodeIo nodeIo;
    if (match_result->GetCapturedTensor(kCaptureNode, nodeIo) != SUCCESS) {
        return false;
    }
    AscendString nodeType;
    nodeIo.node.GetType(nodeType);
    if (std::string(nodeType.GetString()) != "HistogramV2") {
        return false;
    }

    TensorDesc inputDesc;
    TensorDesc outputDesc;
    nodeIo.node.GetInputDesc(0, inputDesc);
    nodeIo.node.GetOutputDesc(0, outputDesc);
    const DataType inputDtype = inputDesc.GetDataType();
    const DataType outputDtype = outputDesc.GetDataType();
    if (!IsFloatDtype(inputDtype) && !IsIntDtype(inputDtype)) {
        return false;
    }
    const DataType internalDtype = IsFloatDtype(inputDtype) ? DT_FLOAT : DT_INT32;
    // External direct HistogramV2 follows the input dtype. Internal fusion
    // nodes already use internalDtype and therefore do not match again.
    return outputDtype == inputDtype && outputDtype != internalDtype;
}

std::unique_ptr<Graph> HistogramV2CastPass::Replacement(const std::unique_ptr<MatchResult>& match_result)
{
    NodeIo nodeIo;
    if (match_result->GetCapturedTensor(kCaptureNode, nodeIo) != SUCCESS) {
        return nullptr;
    }
    TensorDesc inputDescs[3];
    for (int32_t i = 0; i < 3; ++i) {
        if (nodeIo.node.GetInputDesc(i, inputDescs[i]) != SUCCESS) {
            return nullptr;
        }
    }
    TensorDesc outputDesc;
    if (nodeIo.node.GetOutputDesc(0, outputDesc) != SUCCESS) {
        return nullptr;
    }
    int64_t bins = 100;
    nodeIo.node.GetAttr("bins", bins);
    if (bins <= 0) {
        OP_LOGE(kPassName, "The value of bins must be greater than 0.");
        return nullptr;
    }

    const DataType inputDtype = inputDescs[0].GetDataType();
    const DataType internalDtype = IsFloatDtype(inputDtype) ? DT_FLOAT : DT_INT32;
    auto builder = es::EsGraphBuilder(kPassName);
    auto rX = builder.CreateInput(0, "x", inputDescs[0].GetDataType(), inputDescs[0].GetFormat(),
                                  inputDescs[0].GetShape().GetDims());
    auto rMin = builder.CreateInput(1, "min", inputDescs[1].GetDataType(), inputDescs[1].GetFormat(),
                                    inputDescs[1].GetShape().GetDims());
    auto rMax = builder.CreateInput(2, "max", inputDescs[2].GetDataType(), inputDescs[2].GetFormat(),
                                    inputDescs[2].GetShape().GetDims());
    auto histOut = es::HistogramV2(rX, rMin, rMax, bins, internalDtype);
    TensorDesc internalOutputDesc = outputDesc;
    internalOutputDesc.SetDataType(internalDtype);
    internalOutputDesc.SetShape(Shape({bins}));
    histOut.GetProducer()->UpdateOutputDesc(0, internalOutputDesc);
    auto output = BuildCastNode(builder, histOut, outputDesc.GetDataType(), {bins});
    auto replaceGraph = builder.BuildAndReset({output});
    if (InferShapeForReplacement(replaceGraph, match_result) != SUCCESS) {
        OP_LOGE(kPassName, "Infershape for HistogramV2 Cast replacement failed.");
        return nullptr;
    }
    return replaceGraph;
}

REG_FUSION_PASS(HistogramV2CastPass).Stage(CustomPassStage::kAfterInferShape);

} // namespace ops
