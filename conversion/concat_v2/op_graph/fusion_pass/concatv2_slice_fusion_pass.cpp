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
 * \file concatv2_slice_fusion_pass.cpp
 * \brief ConcatV2 + 2-Slice bypass fusion pass
 */

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/graph.h"
#include "graph/tensor.h"
#include "log/log.h"
#include "securec.h"
#include "version/ge-compiler_version.h"

#include "concatv2_slice_fusion_pass.h"

// Weak reference on purpose: the pass .so is linked with -z now, so a strong reference to
// this 9.x runtime entry would fail dlopen on older GE runtimes. Resolves to null there
// and the Run version gate defers to the built-in pass (see fusion-pass-compat D1).
extern "C" {
__attribute__((weak)) int32_t aclsysGetVersionNum(char* pkgName, int32_t* versionNum);
}

// Runtime-optional fusion-result reporting entries (ge/fusion/graph_fuse_inspector_utils.h).
// ReportFuse exists since 9.1.0 and ReportMatch since 9.2.0. Declared weak with matching
// signatures so the dynamic linker binds them on runtimes that have them; on older
// runtimes they resolve to null and the reporting helpers below skip silently. Parity:
// these calls land match_times/effect_times in fusion_result.json, which is where the fe
// pattern engine already published the source pass's statistics.
namespace ge {
namespace fusion {
class GraphFuseInspectorUtils {
public:
    static Status ReportMatch(const std::vector<GNode>& matchedNodes, CustomPassContext& ctx) __attribute__((weak));
    static Status ReportFuse(const std::vector<GNode>& nodesBeforeFuse, const std::vector<GNode>& nodesAfterFuse,
                             CustomPassContext& ctx) __attribute__((weak));
};
} // namespace fusion
} // namespace ge

using namespace ge;
using namespace ge::fusion;

namespace ops {
namespace {

const std::string kPassName = "ASliceConcatV2FusionPass";
const std::string kTypeConcatV2 = "ConcatV2";
const std::string kTypeSlice = "Slice";
// Fused structure: the ConcatV2 output is consumed by exactly two Slice nodes.
constexpr size_t kConcatV2OutputConsumerNum = 2;
// ConcatV2 and Slice each have a single output "y".
constexpr int32_t kOutputIdx = 0;
// The two data inputs of ConcatV2 (dynamic input "x", N == 2 in the fused scene).
constexpr int32_t kConcatInputX0 = 0;
constexpr int32_t kConcatInputX1 = 1;
// IR input names (op_graph/concat_v2_proto.h, op_graph/slice_proto.h).
const char* const kInputNameConcatDim = "concat_dim";
const char* const kInputNameOffsets = "offsets";
const char* const kInputNameSize = "size";

#define GE_COMPILER_VERSION_900 90000000

#if GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900
// Takeover registration (fusion-pass-compat D1): on a >= 9.0.0 runtime the pass registers
// at kCompatibleInherited under the built-in pass name; the FE dispatches it by that name
// (on runtimes where the built-in rule was taken offline, the name is re-registered into
// the FE fusion list by the STUB_REG_PASS entry for "ASliceConcatV2FusionPass" in
// common/src/op_graph/fusion_pass_common.cpp). On an older runtime it falls back to
// kAfterInferShape and Run defers (the built-in pass still handles the fusion there).
CustomPassStage GetASliceConcatV2FusionPassStage()
{
    int32_t version = 0;
    if (aclsysGetVersionNum != nullptr) {
        aclsysGetVersionNum(const_cast<char*>("ge_compiler"), &version);
    }
    if (version >= GE_COMPILER_VERSION_900) {
        return CustomPassStage::kCompatibleInherited;
    }
    return CustomPassStage::kAfterInferShape;
}
#endif

std::string GetNodeNameStr(const GNode& node)
{
    AscendString name;
    if (node.GetName(name) != GRAPH_SUCCESS || name.GetString() == nullptr) {
        return "<unknown>"; // LCOV_EXCL_LINE: live graph nodes always carry a name
    }
    return name.GetString();
}

std::string GetNodeTypeStr(const GNode& node)
{
    AscendString type;
    if (node.GetType(type) != GRAPH_SUCCESS || type.GetString() == nullptr) {
        return ""; // LCOV_EXCL_LINE: live graph nodes always carry a type
    }
    return type.GetString();
}

std::string IntVectorToStr(const std::vector<int64_t>& values)
{
    std::string text = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            text += ", ";
        }
        text += std::to_string(values[i]);
    }
    text += "]";
    return text;
}

// Parity: Concatv2SliceFusionPass::IsVectorZeros.
bool IsVectorZeros(const std::vector<int64_t>& vec)
{
    for (const int64_t value : vec) {
        if (value != 0) {
            return false;
        }
    }
    return true;
}

// Parity: GetConstValue + TbeFusionPassUtil::GetConstIntData. Reads a constant int
// tensor (DT_INT8/INT16/INT32/INT64) as an int64 vector; fails on non-const input
// or unsupported dtype. Mirrors the source pass's 4-dtype template dispatch.
template <typename T>
static bool ReadConstInts(const uint8_t* rawData, const size_t byteSize, std::vector<int64_t>& values)
{
    const size_t elemNum = byteSize / sizeof(T);
    values.clear();
    values.resize(elemNum, 0);
    const T* data = reinterpret_cast<const T*>(rawData);
    for (size_t i = 0; i < elemNum; ++i) {
        values[i] = static_cast<int64_t>(data[i]);
    }
    return true;
}

bool ReadConstIntVector(const GNode& node, const int32_t inputIdx, std::vector<int64_t>& values)
{
    Tensor constTensor;
    if (node.GetInputConstData(inputIdx, constTensor) != SUCCESS) {
        return false;
    }
    const DataType dtype = constTensor.GetTensorDesc().GetDataType();
    const uint8_t* rawData = constTensor.GetData();
    if (rawData == nullptr) {
        return false;
    }
    const size_t byteSize = constTensor.GetSize();
    switch (dtype) {
        case DT_INT8:
            return ReadConstInts<int8_t>(rawData, byteSize, values);
        case DT_INT16:
            return ReadConstInts<int16_t>(rawData, byteSize, values);
        case DT_INT32:
            return ReadConstInts<int32_t>(rawData, byteSize, values);
        case DT_INT64:
            return ReadConstInts<int64_t>(rawData, byteSize, values);
        default:
            OP_LOGD(kPassName.c_str(), "Unsupported const dtype %d, skip node.", static_cast<int32_t>(dtype));
            return false;
    }
}

// Parity: GetConstValue(slice, "offsets"/"size"). Input slots are resolved by IR name so
// the read follows the same name-based semantics as the source pass. The GNode reference
// is non-const because GetInputIndexByName is a non-const query.
bool ReadSliceConsts(GNode& sliceNode, const std::string& sliceName, std::vector<int64_t>& offsets,
                     std::vector<int64_t>& size)
{
    int32_t offsetsIdx = -1;
    int32_t sizeIdx = -1;
    if (sliceNode.GetInputIndexByName(kInputNameOffsets, offsetsIdx) != SUCCESS ||
        sliceNode.GetInputIndexByName(kInputNameSize, sizeIdx) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Slice %s has no offsets/size input, skip node.", sliceName.c_str());
        return false;
    }
    if (!ReadConstIntVector(sliceNode, offsetsIdx, offsets)) {
        OP_LOGD(kPassName.c_str(), "Slice %s get offsets value unsuccessful, skip node.", sliceName.c_str());
        return false;
    }
    if (!ReadConstIntVector(sliceNode, sizeIdx, size)) {
        OP_LOGD(kPassName.c_str(), "Slice %s get size value unsuccessful, skip node.", sliceName.c_str());
        return false;
    }
    OP_LOGD(kPassName.c_str(), "Slice %s offsets: %s, size: %s.", sliceName.c_str(), IntVectorToStr(offsets).c_str(),
            IntVectorToStr(size).c_str());
    return true;
}

// Rewire every consumer of sliceNode's output to the producer of the corresponding
// ConcatV2 data input. Parity: the source unlinked each consumer input and added an edge
// from the ConcatV2 input's peer output anchor.
bool RewireSliceConsumers(const GraphPtr& graph, GNode& sliceNode, GNode& producer, const int32_t producerPort,
                          const std::string& sliceName)
{
    const std::vector<std::pair<GNodePtr, int32_t>> consumers = sliceNode.GetOutDataNodesAndPortIndexs(kOutputIdx);
    for (const auto& consumer : consumers) {
        if (consumer.first == nullptr) {
            OP_LOGE(kPassName.c_str(), "Failed to get consumer of Slice %s output.", sliceName.c_str());
            return false;
        }
        if (graph->RemoveEdge(sliceNode, kOutputIdx, *consumer.first, consumer.second) != GRAPH_SUCCESS) {
            OP_LOGE(kPassName.c_str(), "Failed to remove edge from Slice %s output.", sliceName.c_str());
            return false;
        }
        if (graph->AddDataEdge(producer, producerPort, *consumer.first, consumer.second) != GRAPH_SUCCESS) {
            OP_LOGE(kPassName.c_str(), "Failed to add edge from ConcatV2 input producer to Slice %s consumer.",
                    sliceName.c_str());
            return false;
        }
    }
    return true;
}

// Reports one structural match (ConcatV2 + two distinct Slice consumers) to the fusion
// statistic, mirroring the fe pattern engine's match_times accounting for the source pass:
// counted as soon as the topology holds, regardless of whether the guards below later
// reject the candidate. Skipped silently on runtimes without the reporting entry.
void ReportFusionMatchTopology(const GNode& concatNode, const GNode& sliceA, const GNode& sliceB,
                               CustomPassContext& passCtx)
{
    if (GraphFuseInspectorUtils::ReportMatch == nullptr) {
        return;
    }
    const std::vector<GNode> matchedNodes = {concatNode, sliceA, sliceB};
    if (GraphFuseInspectorUtils::ReportMatch(matchedNodes, passCtx) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to report fusion match statistic of ConcatV2 %s.",
                GetNodeNameStr(concatNode).c_str());
    }
}

// Reports the completed bypass fusion to the fuse inspector: updates its connection
// matrix and records effect_times into fusion_result.json (parity with the source pass
// statistics). Must run after the edge rewiring and before the nodes are removed, because
// ReportFuse requires the nodesBeforeFuse nodes to still belong to the current graph;
// nodesAfterFuse is empty because the bypass deletes nodes without adding replacements.
void ReportFusionEffectBypass(const GNode& concatNode, const GNode& slice0, const GNode& slice1,
                              CustomPassContext& passCtx)
{
    if (GraphFuseInspectorUtils::ReportFuse == nullptr) {
        return;
    }
    const std::vector<GNode> nodesBeforeFuse = {concatNode, slice0, slice1};
    if (GraphFuseInspectorUtils::ReportFuse(nodesBeforeFuse, {}, passCtx) != SUCCESS) {
        OP_LOGW(kPassName.c_str(), "Failed to report fusion effect of ConcatV2 %s to the fuse inspector.",
                GetNodeNameStr(concatNode).c_str());
    }
}

// Parity: the sorted fused node list GetSortedFusedNodes handed to Fusion(). slice0 is
// the head slice (all-zero offsets, corresponds to ConcatV2 input 0), slice1 the tail.
struct SortedSlices {
    GNodePtr slice0;
    GNodePtr slice1;
    std::vector<int64_t> tailOffsets;
};

// Parity: GetSortedFusedNodes. Validates the candidate structure (const concat_dim, two
// distinct Slice consumers, readable offsets/size constants, one head slice) and sorts the
// slices into head/tail order. Returns false when a guard rejects the candidate.
bool GetSortedSlices(GNode& concatNode, CustomPassContext& passCtx, SortedSlices& sorted)
{
    const std::string concatName = GetNodeNameStr(concatNode);

    // Guard: concat_dim must be a constant (its value is not inspected, same as the source).
    int32_t concatDimIdx = -1;
    if (concatNode.GetInputIndexByName(kInputNameConcatDim, concatDimIdx) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "ConcatV2 %s has no concat_dim input, skip node.", concatName.c_str());
        return false;
    }
    Tensor concatDimTensor;
    if (concatNode.GetInputConstData(concatDimIdx, concatDimTensor) != SUCCESS) {
        OP_LOGI(kPassName.c_str(), "The concat_dim of ConcatV2 %s is not a constant, skip node.", concatName.c_str());
        return false;
    }

    // Guard: exactly two output consumers, both Slice, and two distinct nodes (the source
    // pattern declares two separate Slice roles, which excludes one node consuming twice).
    const std::vector<std::pair<GNodePtr, int32_t>> consumers = concatNode.GetOutDataNodesAndPortIndexs(kOutputIdx);
    if (consumers.size() != kConcatV2OutputConsumerNum) {
        OP_LOGD(kPassName.c_str(), "Number of ConcatV2 %s output should be 2, skip node.", concatName.c_str());
        return false;
    }
    const GNodePtr sliceA = consumers[0].first;
    const GNodePtr sliceB = consumers[1].first;
    if (sliceA == nullptr || sliceB == nullptr) {
        OP_LOGW(kPassName.c_str(), "Failed to get Slice node of ConcatV2 %s, skip node.", concatName.c_str());
        return false;
    }
    if (GetNodeTypeStr(*sliceA) != kTypeSlice || GetNodeTypeStr(*sliceB) != kTypeSlice) {
        OP_LOGW(kPassName.c_str(), "Output data node of ConcatV2 %s should be Slice, skip node.", concatName.c_str());
        return false;
    }
    if (sliceA.get() == sliceB.get()) {
        OP_LOGD(kPassName.c_str(), "Output of ConcatV2 %s is consumed twice by one Slice, skip node.",
                concatName.c_str());
        return false;
    }
    const std::string sliceAName = GetNodeNameStr(*sliceA);
    const std::string sliceBName = GetNodeNameStr(*sliceB);

    // Topology matched (ConcatV2 + two distinct Slice consumers): count one match now, the
    // same way the fe pattern engine counted the source pass's match_times before its
    // guards could still reject the candidate.
    ReportFusionMatchTopology(concatNode, *sliceA, *sliceB, passCtx);

    // Guard: offsets/size of both slices must be readable constant int tensors.
    std::vector<int64_t> offsetsA;
    std::vector<int64_t> sizeA;
    std::vector<int64_t> offsetsB;
    std::vector<int64_t> sizeB;
    if (!ReadSliceConsts(*sliceA, sliceAName, offsetsA, sizeA) ||
        !ReadSliceConsts(*sliceB, sliceBName, offsetsB, sizeB)) {
        return false;
    }

    // Guard: one slice takes the head (all-zero offsets, corresponding to ConcatV2 input 0),
    // the other takes the tail. Sort so slice0 = head slice, slice1 = tail slice.
    if (IsVectorZeros(offsetsA)) {
        OP_LOGD(kPassName.c_str(), "Slice %s attr offsets are all 0.", sliceAName.c_str());
        sorted.slice0 = sliceA;
        sorted.slice1 = sliceB;
        sorted.tailOffsets = offsetsB;
    } else {
        if (!IsVectorZeros(offsetsB)) {
            OP_LOGD(kPassName.c_str(), "One of Slice offsets of ConcatV2 %s should be all 0, skip node.",
                    concatName.c_str());
            return false;
        }
        OP_LOGD(kPassName.c_str(), "Slice %s attr offsets are all 0.", sliceBName.c_str());
        sorted.slice0 = sliceB;
        sorted.slice1 = sliceA;
        sorted.tailOffsets = offsetsA;
    }
    return true;
}

// Parity: CheckSliceInfo. The head/tail slice outputs must reproduce the two ConcatV2
// inputs, and the tail offsets plus the tail output dims must reconstruct the ConcatV2
// output dims. Returns false when a guard rejects the candidate.
bool CheckSliceInfo(GNode& concatNode, const SortedSlices& sorted)
{
    const std::string concatName = GetNodeNameStr(concatNode);

    TensorDesc desc;
    std::vector<int64_t> inputDims0;
    if (concatNode.GetInputDesc(kConcatInputX0, desc) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get ConcatV2 %s input(0) desc, skip node.", concatName.c_str());
        return false;
    }
    inputDims0 = desc.GetShape().GetDims();
    std::vector<int64_t> inputDims1;
    if (concatNode.GetInputDesc(kConcatInputX1, desc) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get ConcatV2 %s input(1) desc, skip node.", concatName.c_str());
        return false;
    }
    inputDims1 = desc.GetShape().GetDims();
    std::vector<int64_t> concatOutputDims;
    if (concatNode.GetOutputDesc(kOutputIdx, desc) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get ConcatV2 %s output desc, skip node.", concatName.c_str());
        return false;
    }
    concatOutputDims = desc.GetShape().GetDims();
    OP_LOGD(kPassName.c_str(), "ConcatV2 %s inputDims0: %s, inputDims1: %s, concatOutputDims: %s.", concatName.c_str(),
            IntVectorToStr(inputDims0).c_str(), IntVectorToStr(inputDims1).c_str(),
            IntVectorToStr(concatOutputDims).c_str());

    std::vector<int64_t> sliceOutputDims0;
    if (sorted.slice0->GetOutputDesc(kOutputIdx, desc) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get Slice %s output desc, skip node.",
                GetNodeNameStr(*sorted.slice0).c_str());
        return false;
    }
    sliceOutputDims0 = desc.GetShape().GetDims();
    std::vector<int64_t> sliceOutputDims1;
    if (sorted.slice1->GetOutputDesc(kOutputIdx, desc) != SUCCESS) {
        OP_LOGD(kPassName.c_str(), "Failed to get Slice %s output desc, skip node.",
                GetNodeNameStr(*sorted.slice1).c_str());
        return false;
    }
    sliceOutputDims1 = desc.GetShape().GetDims();
    OP_LOGD(kPassName.c_str(), "sliceOutputDims0: %s, sliceOutputDims1: %s.", IntVectorToStr(sliceOutputDims0).c_str(),
            IntVectorToStr(sliceOutputDims1).c_str());

    if (inputDims0 != sliceOutputDims0) {
        OP_LOGD(kPassName.c_str(), "ConcatV2 input(0) shape and Slice(0) output shape should be same, skip node.");
        return false;
    }
    if (inputDims1 != sliceOutputDims1) {
        OP_LOGD(kPassName.c_str(), "ConcatV2 input(1) shape and Slice(1) output shape should be same, skip node.");
        return false;
    }
    if (sorted.tailOffsets.size() != sliceOutputDims1.size()) {
        OP_LOGD(kPassName.c_str(), "Slice(1) attr offsets and Slice(1) output shape should be same length, skip node.");
        return false;
    }
    std::vector<int64_t> tmpDims;
    tmpDims.reserve(sorted.tailOffsets.size());
    for (size_t i = 0; i < sorted.tailOffsets.size(); ++i) {
        tmpDims.emplace_back(sorted.tailOffsets[i] + sliceOutputDims1[i]);
    }
    if (tmpDims != concatOutputDims) {
        OP_LOGD(kPassName.c_str(), "Slice(1) should be corresponds to ConcatV2 input(1), skip node.");
        return false;
    }
    return true;
}

// Parity: Fusion(). Guard phases GetSortedFusedNodes + CheckSliceInfo, then wire the
// producers of the two ConcatV2 data inputs to the matching slice consumers, report the
// bypass effect and remove the fused nodes. Per-candidate status contract mirrors the
// source Fusion(): GRAPH_NOT_CHANGED when a guard rejects the candidate (this call made
// no change), SUCCESS when the bypass is applied, FAILED on a graph operation error.
Status TryFuseConcatV2AndSlices(const GraphPtr& graph, GNode& concatNode, CustomPassContext& passCtx)
{
    const std::string concatName = GetNodeNameStr(concatNode);

    SortedSlices sorted;
    if (!GetSortedSlices(concatNode, passCtx, sorted)) {
        return GRAPH_NOT_CHANGED;
    }
    if (!CheckSliceInfo(concatNode, sorted)) {
        return GRAPH_NOT_CHANGED;
    }

    // Fusion: wire the producers of the two ConcatV2 data inputs to the consumers of the
    // matching slice outputs. Parity: the source treated a failed edge rewiring as FAILED.
    const auto producer0 = concatNode.GetInDataNodesAndPortIndexs(kConcatInputX0);
    const auto producer1 = concatNode.GetInDataNodesAndPortIndexs(kConcatInputX1);
    if (producer0.first == nullptr || producer1.first == nullptr) {
        OP_LOGW(kPassName.c_str(), "Failed to get producer of ConcatV2 %s input.", concatName.c_str());
        return FAILED;
    }
    if (!RewireSliceConsumers(graph, *sorted.slice0, *producer0.first, producer0.second,
                              GetNodeNameStr(*sorted.slice0)) ||
        !RewireSliceConsumers(graph, *sorted.slice1, *producer1.first, producer1.second,
                              GetNodeNameStr(*sorted.slice1))) {
        return FAILED;
    }

    // Report the bypass effect while the three nodes are still connected (rewiring done,
    // removal pending): keeps the fuse inspector's connection matrix consistent and
    // records effect_times into fusion_result.json like the source pass did.
    ReportFusionEffectBypass(concatNode, *sorted.slice0, *sorted.slice1, passCtx);

    // Remove the three nodes in the source order: ConcatV2, head Slice, tail Slice.
    // The ES Graph::RemoveNode handles remaining edge cleanup automatically (same as the
    // fe framework's RemoveNode in the source pass), so no explicit edge detach is needed.
    const std::string slice0Name = GetNodeNameStr(*sorted.slice0);
    const std::string slice1Name = GetNodeNameStr(*sorted.slice1);
    if (graph->RemoveNode(concatNode) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to remove ConcatV2 node %s.", concatName.c_str());
        return FAILED;
    }
    if (graph->RemoveNode(*sorted.slice0) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to remove Slice(0) node %s.", slice0Name.c_str());
        return FAILED;
    }
    if (graph->RemoveNode(*sorted.slice1) != GRAPH_SUCCESS) {
        OP_LOGE(kPassName.c_str(), "Failed to remove Slice(1) node %s.", slice1Name.c_str());
        return FAILED;
    }

    OP_LOGI(kPassName.c_str(), "ConcatV2 %s + Slice %s/%s bypass fusion SUCCESS.", concatName.c_str(),
            slice0Name.c_str(), slice1Name.c_str());
    return SUCCESS;
}

} // namespace

Status ASliceConcatV2FusionPass::Run(GraphPtr& graph, CustomPassContext& passCtx)
{
    OP_LOGI(kPassName.c_str(), "ASliceConcatV2FusionPass fusion start.");
    if (graph == nullptr) {
        OP_LOGE(kPassName.c_str(), "Input graph is null.");
        return FAILED;
    }
    // Version gate (fusion-pass-compat D1): only take over the built-in pass on a >= 9.0.0
    // runtime; anything older keeps using the built-in ASliceConcatV2FusionPass.
    int32_t geVersion = 0;
    const bool versionQueryOk = (aclsysGetVersionNum != nullptr);
    if (versionQueryOk) {
        if (aclsysGetVersionNum(const_cast<char*>("ge_compiler"), &geVersion) != 0) {
            OP_LOGW(kPassName.c_str(), "aclsysGetVersionNum query failed, defer to the built-in pass.");
            geVersion = 0;
        }
    } else {
        OP_LOGW(kPassName.c_str(),
                "aclsysGetVersionNum is not resolved, GE runtime version unknown, defer to the built-in pass.");
    }
#if GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900
    if (!versionQueryOk || geVersion < GE_COMPILER_VERSION_900) {
        OP_LOGD(kPassName.c_str(), "GE runtime version %d < 9.0.0, defer to the built-in pass.", geVersion);
        return GRAPH_NOT_CHANGED;
    }
#else
    OP_LOGD(kPassName.c_str(),
            "compiled with pre-9.0.0 ge headers, kCompatibleInherited unavailable, defer to the built-in pass.");
    return GRAPH_NOT_CHANGED;
#endif
    int32_t fusedCount = 0;
    for (auto node : graph->GetAllNodes()) {
        if (GetNodeTypeStr(node) != kTypeConcatV2) {
            continue;
        }
        const Status result = TryFuseConcatV2AndSlices(graph, node, passCtx);
        if (result == FAILED) {
            OP_LOGE(kPassName.c_str(), "ASliceConcatV2FusionPass failed on node %s.", GetNodeNameStr(node).c_str());
            return FAILED;
        }
        if (result == SUCCESS) {
            ++fusedCount;
        }
    }
    OP_LOGI(kPassName.c_str(), "ASliceConcatV2FusionPass fusion end, %d node(s) fused.", fusedCount);
    return (fusedCount > 0) ? SUCCESS : GRAPH_NOT_CHANGED;
}

#if GE_COMPILER_VERSION_NUM >= GE_COMPILER_VERSION_900
REG_FUSION_PASS(ASliceConcatV2FusionPass).Stage(GetASliceConcatV2FusionPassStage());
#else
REG_FUSION_PASS(ASliceConcatV2FusionPass).Stage(CustomPassStage::kAfterInferShape);
#endif

} // namespace ops
