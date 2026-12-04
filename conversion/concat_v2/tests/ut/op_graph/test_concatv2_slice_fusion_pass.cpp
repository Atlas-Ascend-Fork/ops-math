/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ge/es_graph_builder.h"
#include "ge/compliant_node_builder.h"
#include "es_math_ops.h"
#include "graph/tensor.h"
#include "register/register_custom_pass.h"

#include "../../../op_graph/fusion_pass/concatv2_slice_fusion_pass.h"

using namespace ge;
using namespace ge::fusion;
using namespace ops;

namespace {
// UT 桩：弱定义（与 topk/hard_max UT 同约定），进程内调用优先命中本桩；按
// ASCEND_GE_VERSION 环境变量注入 GE 运行时版本（默认 9.1.0）。用于覆盖 pass 的
// kCompatibleInherited 版本门禁各分支；SetUp 中恢复默认值避免用例间串扰。
extern "C" {
int32_t aclsysGetVersionNum(char* pkgName, int32_t* versionNum);
}

__attribute__((weak)) int32_t aclsysGetVersionNum(char* pkgName, int32_t* versionNum)
{
    (void)pkgName;
    const char* ver = std::getenv("ASCEND_GE_VERSION");
    if (versionNum != nullptr) {
        *versionNum = (ver == nullptr) ? 90100000 : std::atoi(ver);
    }
    return 0;
}

static void SetGeVersion(const char* version) { (void)setenv("ASCEND_GE_VERSION", version, 1); }

const std::string kTypeConcatV2 = "ConcatV2";
const std::string kTypeSlice = "Slice";
const std::string kTypeAbs = "Abs";
const std::string kTypeNeg = "Neg";
const std::string kTypeConst = "Const";

// Fused scene dims: x0 {2,3} and x1 {2,5} concatenated on axis 1 -> {2,8}; the head slice
// takes {2,3} at offset 0, the tail slice takes {2,5} at offset [0,3].
const std::vector<int64_t> kDimsX0 = {2, 3};
const std::vector<int64_t> kDimsX1 = {2, 5};
const std::vector<int64_t> kDimsConcat = {2, 8};
const std::vector<int64_t> kHeadOffsets = {0, 0};
const std::vector<int64_t> kHeadSize = {2, 3};
const std::vector<int64_t> kTailOffsets = {0, 3};
const std::vector<int64_t> kTailSize = {2, 5};
const std::vector<int64_t> kOffsetDims = {2};

std::string GetNodeNameStr(const GNode& node)
{
    AscendString name;
    if (node.GetName(name) != GRAPH_SUCCESS || name.GetString() == nullptr) {
        return "<unknown>";
    }
    return name.GetString();
}

std::string GetNodeTypeStr(const GNode& node)
{
    AscendString type;
    if (node.GetType(type) != GRAPH_SUCCESS || type.GetString() == nullptr) {
        return "";
    }
    return type.GetString();
}

int32_t CountNodesOfType(const std::shared_ptr<Graph>& graphPtr, const std::string& target)
{
    int32_t count = 0;
    for (auto node : graphPtr->GetAllNodes()) {
        if (GetNodeTypeStr(node) == target) {
            ++count;
        }
    }
    return count;
}

// Input-0 producer name of the single node of `target` type ("" if absent).
std::string GetInputProducerNameByType(const std::shared_ptr<Graph>& graphPtr, const std::string& target)
{
    for (auto node : graphPtr->GetAllNodes()) {
        if (GetNodeTypeStr(node) != target) {
            continue;
        }
        const auto producer = node.GetInDataNodesAndPortIndexs(0);
        return (producer.first == nullptr) ? "<null>" : GetNodeNameStr(*producer.first);
    }
    return "<missing>";
}

void SetTensorOutputDesc(const es::EsTensorHolder& tensor, DataType dtype, const std::vector<int64_t>& dims)
{
    TensorDesc desc;
    tensor.GetProducer()->GetOutputDesc(0, desc);
    desc.SetDataType(dtype);
    desc.SetShape(Shape(dims));
    desc.SetFormat(FORMAT_ND);
    tensor.GetProducer()->UpdateOutputDesc(0, desc);
}

struct GraphOptions {
    bool concatDimConst = true;      // false: concat_dim fed by a graph Data input
    bool extraAbsOnConcat = false;   // adds a third consumer on the ConcatV2 output
    bool absInsteadOfTail = false;   // replaces the tail Slice with an Abs node
    bool reverseWiringOrder = false; // links the tail slice edge before the head slice
    bool int32Offsets = false;       // builds offsets/size consts with int32 dtype
    std::vector<int64_t> headOffsetsValue = kHeadOffsets;
    std::vector<int64_t> tailOffsetsValue = kTailOffsets;
};

// Build one ConcatV2 + 2-Slice structure. The head slice output feeds an Abs node and the
// tail slice output feeds a Neg node, so the two consumers stay distinguishable after the
// fusion rewires their inputs.
std::shared_ptr<Graph> BuildSliceBypassGraph(const std::string& graphName, const GraphOptions& options)
{
    auto graphBuilder = es::EsGraphBuilder(graphName.c_str());
    auto* graph = graphBuilder.GetCGraphBuilder()->GetGraph();

    auto x0 = graphBuilder.CreateInput(0, "x0", DT_FLOAT, FORMAT_ND, kDimsX0);
    SetTensorOutputDesc(x0, DT_FLOAT, kDimsX0);
    auto x1 = graphBuilder.CreateInput(1, "x1", DT_FLOAT, FORMAT_ND, kDimsX1);
    SetTensorOutputDesc(x1, DT_FLOAT, kDimsX1);

    auto concatDimTensor = graphBuilder.CreateScalar(static_cast<int32_t>(1));
    SetTensorOutputDesc(concatDimTensor, DT_INT32, {});
    auto concatDimInput = graphBuilder.CreateInput(2, "concat_dim_input", DT_INT32, FORMAT_ND, {});
    SetTensorOutputDesc(concatDimInput, DT_INT32, {});

    const auto makeConst = [&graphBuilder, &options](const std::vector<int64_t>& value) {
        if (options.int32Offsets) {
            std::vector<int32_t> value32(value.begin(), value.end());
            auto holder = graphBuilder.CreateConst(value32, kOffsetDims);
            SetTensorOutputDesc(holder, DT_INT32, kOffsetDims);
            return holder;
        }
        auto holder = graphBuilder.CreateConst(value, kOffsetDims);
        SetTensorOutputDesc(holder, DT_INT64, kOffsetDims);
        return holder;
    };

    auto offsets0 = makeConst(options.headOffsetsValue);
    auto size0 = makeConst(kHeadSize);
    auto offsets1 = makeConst(options.tailOffsetsValue);
    auto size1 = makeConst(kTailSize);

    auto concatV2 = es::CompliantNodeBuilder(graph)
                        .OpType("ConcatV2")
                        .Name("concat_v2")
                        .IrDefInputs({
                            {"x", es::CompliantNodeBuilder::kEsIrInputDynamic, ""},
                            {"concat_dim", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                        })
                        .InstanceDynamicInputNum("x", 2)
                        .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                        .IrDefAttrs({
                            {"N", es::CompliantNodeBuilder::kEsAttrOptional, "Int", es::CreateFrom(int64_t(2))},
                        })
                        .Build();
    assert(es::AddEdgeAndUpdatePeerDesc(*graph, *x0.GetProducer(), x0.GetProducerOutIndex(), concatV2, 0) ==
           GRAPH_SUCCESS);
    assert(es::AddEdgeAndUpdatePeerDesc(*graph, *x1.GetProducer(), x1.GetProducerOutIndex(), concatV2, 1) ==
           GRAPH_SUCCESS);
    if (options.concatDimConst) {
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, *concatDimTensor.GetProducer(),
                                            concatDimTensor.GetProducerOutIndex(), concatV2, 2) == GRAPH_SUCCESS);
    } else {
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, *concatDimInput.GetProducer(), concatDimInput.GetProducerOutIndex(),
                                            concatV2, 2) == GRAPH_SUCCESS);
    }

    TensorDesc x0Desc;
    x0.GetProducer()->GetOutputDesc(0, x0Desc);
    assert(concatV2.UpdateInputDesc(0, x0Desc) == GRAPH_SUCCESS);
    TensorDesc x1Desc;
    x1.GetProducer()->GetOutputDesc(0, x1Desc);
    assert(concatV2.UpdateInputDesc(1, x1Desc) == GRAPH_SUCCESS);
    TensorDesc axisDesc;
    concatDimTensor.GetProducer()->GetOutputDesc(0, axisDesc);
    assert(concatV2.UpdateInputDesc(2, axisDesc) == GRAPH_SUCCESS);
    TensorDesc concatOutDesc;
    concatOutDesc.SetDataType(DT_FLOAT);
    concatOutDesc.SetShape(Shape(kDimsConcat));
    concatOutDesc.SetFormat(FORMAT_ND);
    assert(concatV2.UpdateOutputDesc(0, concatOutDesc) == GRAPH_SUCCESS);

    const auto buildSlice = [graph](const std::string& name) {
        return es::CompliantNodeBuilder(graph)
            .OpType("Slice")
            .Name(name.c_str())
            .IrDefInputs({
                {"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"offsets", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
                {"size", es::CompliantNodeBuilder::kEsIrInputRequired, ""},
            })
            .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
            .Build();
    };
    const auto wireSlice = [graph](GNode& sliceNode, GNode& concatNode, const es::EsTensorHolder& offsets,
                                   const es::EsTensorHolder& size, const std::vector<int64_t>& outputDims) {
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, concatNode, 0, sliceNode, 0) == GRAPH_SUCCESS);
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, *offsets.GetProducer(), offsets.GetProducerOutIndex(), sliceNode,
                                            1) == GRAPH_SUCCESS);
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, *size.GetProducer(), size.GetProducerOutIndex(), sliceNode, 2) ==
               GRAPH_SUCCESS);
        TensorDesc outDesc;
        outDesc.SetDataType(DT_FLOAT);
        outDesc.SetShape(Shape(outputDims));
        outDesc.SetFormat(FORMAT_ND);
        assert(sliceNode.UpdateOutputDesc(0, outDesc) == GRAPH_SUCCESS);
    };

    auto headSlice = buildSlice("slice_head");
    wireSlice(headSlice, concatV2, offsets0, size0, kDimsX0);

    auto tailSlice = buildSlice("slice_tail");
    if (options.absInsteadOfTail) {
        // Consumer-type guard: the ConcatV2 output feeds one Slice and one Abs; drop the
        // unwired tail Slice so the graph really contains a single Slice node.
        GNode tailCopy = tailSlice;
        assert(graph->RemoveNode(tailCopy) == GRAPH_SUCCESS);
    } else {
        wireSlice(tailSlice, concatV2, offsets1, size1, kDimsX1);
    }

    if (options.reverseWiringOrder && !options.absInsteadOfTail) {
        // Re-link the concat output edges tail-first so the consumer vector exposes the
        // tail slice at index 0: the pass must sort by the zero-offset guard, not by order.
        GNode headCopy = headSlice;
        GNode tailCopy = tailSlice;
        GNode concatCopy = concatV2;
        assert(graph->RemoveEdge(concatCopy, 0, headCopy, 0) == GRAPH_SUCCESS);
        assert(graph->RemoveEdge(concatCopy, 0, tailCopy, 0) == GRAPH_SUCCESS);
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, concatV2, 0, tailSlice, 0) == GRAPH_SUCCESS);
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, concatV2, 0, headSlice, 0) == GRAPH_SUCCESS);
    }

    // Build a downstream consumer node (Abs or Neg) connected to a source node's output.
    // es::Abs / es::Neg wrappers are not available in the math module's generated
    // es_math_ops.h (only 19 ops, no Abs/Neg), so use CompliantNodeBuilder directly.
    const auto buildConsumer = [&graphBuilder, graph](const std::string& opType, const std::string& name,
                                                      GNode& srcNode, const int32_t srcPort) {
        GNode consumer = es::CompliantNodeBuilder(graph)
                             .OpType(opType.c_str())
                             .Name(name.c_str())
                             .IrDefInputs({{"x", es::CompliantNodeBuilder::kEsIrInputRequired, ""}})
                             .IrDefOutputs({{"y", es::CompliantNodeBuilder::kEsIrOutputRequired, ""}})
                             .Build();
        assert(es::AddEdgeAndUpdatePeerDesc(*graph, srcNode, srcPort, consumer, 0) == GRAPH_SUCCESS);
        return graphBuilder.GetCGraphBuilder()->GetTensorHolderFromNode(consumer, 0);
    };

    auto absHead = buildConsumer("Abs", "abs_head", headSlice, 0);

    std::vector<es::EsTensorHolder> outputs;
    if (options.absInsteadOfTail) {
        auto absTail = buildConsumer("Abs", "abs_tail", concatV2, 0);
        outputs = {absHead, absTail};
    } else {
        auto negTail = buildConsumer("Neg", "neg_tail", tailSlice, 0);
        outputs = {absHead, negTail};
    }
    if (options.extraAbsOnConcat) {
        outputs.emplace_back(buildConsumer("Abs", "abs_extra", concatV2, 0));
    }
    return graphBuilder.BuildAndReset(outputs);
}
} // namespace

class Concatv2SliceFusionPassTest : public testing::Test {
protected:
    void SetUp() override
    {
        // 默认按 >= 9.0.0 运行时走接管分支；个别用例自行改写并恢复。
        SetGeVersion("90100000");
    }

    static void RunPassAndExpectFused(std::shared_ptr<Graph> graphPtr)
    {
        ASliceConcatV2FusionPass pass;
        CustomPassContext passContext;
        const Status status = pass.Run(graphPtr, passContext);
        EXPECT_EQ(status, SUCCESS);

        EXPECT_EQ(CountNodesOfType(graphPtr, kTypeConcatV2), 0);
        EXPECT_EQ(CountNodesOfType(graphPtr, kTypeSlice), 0);
        EXPECT_EQ(CountNodesOfType(graphPtr, kTypeAbs), 1);
        EXPECT_EQ(CountNodesOfType(graphPtr, kTypeNeg), 1);
        // The head slice consumer (Abs) now reads x0 directly, the tail slice consumer
        // (Neg) reads x1 directly.
        EXPECT_EQ(GetInputProducerNameByType(graphPtr, kTypeAbs), "x0");
        EXPECT_EQ(GetInputProducerNameByType(graphPtr, kTypeNeg), "x1");
    }

    static void RunPassAndExpectNotChanged(std::shared_ptr<Graph> graphPtr)
    {
        ASliceConcatV2FusionPass pass;
        CustomPassContext passContext;
        const Status status = pass.Run(graphPtr, passContext);
        EXPECT_EQ(status, GRAPH_NOT_CHANGED);
        EXPECT_EQ(CountNodesOfType(graphPtr, kTypeConcatV2), 1);
    }
};

TEST_F(Concatv2SliceFusionPassTest, instantiationTest)
{
    ASliceConcatV2FusionPass pass;
    SUCCEED();
}

TEST_F(Concatv2SliceFusionPassTest, fusionSuccess)
{
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_slice_ut", GraphOptions{});
    RunPassAndExpectFused(graphPtr);
    // concat_dim/offsets/size Consts become dangling nodes, kept as in the source pass.
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeConst), 5);
}

TEST_F(Concatv2SliceFusionPassTest, fusionSuccessReversedConsumerOrder)
{
    GraphOptions options;
    options.reverseWiringOrder = true;
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_slice_reversed_ut", options);
    RunPassAndExpectFused(graphPtr);
}

TEST_F(Concatv2SliceFusionPassTest, fusionSuccessInt32Offsets)
{
    GraphOptions options;
    options.int32Offsets = true;
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_slice_i32_ut", options);
    RunPassAndExpectFused(graphPtr);
}

TEST_F(Concatv2SliceFusionPassTest, notFusedWhenConcatDimNotConst)
{
    GraphOptions options;
    options.concatDimConst = false;
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_dim_not_const_ut", options);
    RunPassAndExpectNotChanged(graphPtr);
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeSlice), 2);
}

TEST_F(Concatv2SliceFusionPassTest, notFusedWhenConsumerCountNotTwo)
{
    GraphOptions options;
    options.extraAbsOnConcat = true;
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_three_consumers_ut", options);
    RunPassAndExpectNotChanged(graphPtr);
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeSlice), 2);
}

TEST_F(Concatv2SliceFusionPassTest, notFusedWhenConsumerNotSlice)
{
    GraphOptions options;
    options.absInsteadOfTail = true;
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_abs_consumer_ut", options);
    RunPassAndExpectNotChanged(graphPtr);
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeSlice), 1);
}

TEST_F(Concatv2SliceFusionPassTest, notFusedWhenBothOffsetsNonZero)
{
    GraphOptions options;
    options.headOffsetsValue = {0, 1}; // neither head nor tail offsets are all zero
    options.tailOffsetsValue = {0, 3};
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_both_nonzero_ut", options);
    RunPassAndExpectNotChanged(graphPtr);
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeSlice), 2);
}

TEST_F(Concatv2SliceFusionPassTest, notFusedWhenTailOffsetsDoNotReconstruct)
{
    GraphOptions options;
    options.tailOffsetsValue = {0, 2}; // [0,2] + {2,5} = {2,7} != concat output {2,8}
    const auto graphPtr = BuildSliceBypassGraph("concat_v2_tail_offset_ut", options);
    RunPassAndExpectNotChanged(graphPtr);
}

TEST_F(Concatv2SliceFusionPassTest, deferToBuiltInOnOldRuntime)
{
    // D1 兼容分支：< 9.0.0 运行时整体静默（defer 给内置 ASliceConcatV2FusionPass），图不变。
    SetGeVersion("80500000");
    auto graphPtr = BuildSliceBypassGraph("concat_v2_defer_ut", GraphOptions{});
    ASliceConcatV2FusionPass pass;
    CustomPassContext passContext;
    const Status status = pass.Run(graphPtr, passContext);
    EXPECT_EQ(status, GRAPH_NOT_CHANGED);
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeConcatV2), 1);
    EXPECT_EQ(CountNodesOfType(graphPtr, kTypeSlice), 2);
    SetGeVersion("90100000");
}

TEST_F(Concatv2SliceFusionPassTest, nullGraphFails)
{
    ASliceConcatV2FusionPass pass;
    CustomPassContext passContext;
    GraphPtr nullGraph = nullptr;
    const Status status = pass.Run(nullGraph, passContext);
    EXPECT_EQ(status, FAILED);
}
