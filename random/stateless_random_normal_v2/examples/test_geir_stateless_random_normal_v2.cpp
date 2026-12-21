/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 适用芯片: Ascend 950PR/950DT (Ascend950PR)，已在 Ascend950PR 上验证。

#include <cstdint>
#include <cstdio>
#include <map>
#include <vector>

#include "ge/ge_api.h"
#include "ge/ge_api_types.h"
#include "graph/ge_error_codes.h"
#include "graph/graph.h"
#include "graph/operator.h"
#include "graph/operator_factory.h"
#include "graph/tensor.h"
#include "graph/types.h"

#include "../op_graph/stateless_random_normal_v2_proto.h"

#define FAILED -1
#define SUCCESS 0
#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

using namespace ge;

static constexpr int64_t MAX_PRINT_ELEM_NUM = 32;
static constexpr int32_t RNG_ALG_PHILOX = 1;
static constexpr int32_t OUTPUT_DIM0 = 4;
static constexpr int32_t OUTPUT_DIM1 = 8;
static constexpr int64_t SHAPE_RANK = 2;
static constexpr int64_t KEY_SIZE = 1;
static constexpr int64_t COUNTER_SIZE = 2;
static constexpr int64_t ALG_SIZE = 1;
static constexpr uint64_t KEY_VALUE = 12345;

int CreateOppInGraph(std::vector<ge::Tensor>& input, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     ge::Graph& graph)
{
    auto op = op::StatelessRandomNormalV2("stateless_random_normal_v2");

    std::vector<int64_t> shapeShape = {SHAPE_RANK};
    ge::Operator shapeNode = ge::OperatorFactory::CreateOperator("shape_const", "Const");
    ge::TensorDesc shapeDesc(ge::Shape(shapeShape), FORMAT_ND, DT_INT32);
    shapeDesc.SetPlacement(ge::kPlacementHost);
    int32_t shapeData[] = {OUTPUT_DIM0, OUTPUT_DIM1};
    ge::Tensor shapeTensor(shapeDesc, reinterpret_cast<uint8_t*>(shapeData), sizeof(shapeData));
    shapeNode.SetAttr("value", shapeTensor);
    shapeNode.UpdateOutputDesc("y", shapeDesc);
    graph.AddOp(shapeNode);
    op.set_input_shape(shapeNode);
    op.update_input_desc_shape(shapeDesc);
    inputs.push_back(shapeNode);

    std::vector<int64_t> keyShape = {KEY_SIZE};
    ge::Operator keyNode = ge::OperatorFactory::CreateOperator("key_data", "Data");
    keyNode.SetAttr("index", 1);
    ge::TensorDesc keyDesc(ge::Shape(keyShape), FORMAT_ND, DT_UINT64);
    keyDesc.SetPlacement(ge::kPlacementHost);
    uint64_t keyData[] = {KEY_VALUE};
    ge::Tensor keyTensor(keyDesc, reinterpret_cast<uint8_t*>(keyData), sizeof(keyData));
    keyNode.UpdateOutputDesc("y", keyDesc);
    input.push_back(keyTensor);
    graph.AddOp(keyNode);
    op.set_input_key(keyNode);
    op.update_input_desc_key(keyDesc);
    inputs.push_back(keyNode);

    std::vector<int64_t> counterShape = {COUNTER_SIZE};
    ge::Operator counterNode = ge::OperatorFactory::CreateOperator("counter_data", "Data");
    counterNode.SetAttr("index", 2);
    ge::TensorDesc counterDesc(ge::Shape(counterShape), FORMAT_ND, DT_UINT64);
    counterDesc.SetPlacement(ge::kPlacementHost);
    uint64_t counterData[] = {0, 0};
    ge::Tensor counterTensor(counterDesc, reinterpret_cast<uint8_t*>(counterData), sizeof(counterData));
    counterNode.UpdateOutputDesc("y", counterDesc);
    input.push_back(counterTensor);
    graph.AddOp(counterNode);
    op.set_input_counter(counterNode);
    op.update_input_desc_counter(counterDesc);
    inputs.push_back(counterNode);

    std::vector<int64_t> algShape = {ALG_SIZE};
    ge::Operator algNode = ge::OperatorFactory::CreateOperator("alg_data", "Data");
    algNode.SetAttr("index", 3);
    ge::TensorDesc algDesc(ge::Shape(algShape), FORMAT_ND, DT_INT32);
    algDesc.SetPlacement(ge::kPlacementHost);
    int32_t algData[] = {RNG_ALG_PHILOX};
    ge::Tensor algTensor(algDesc, reinterpret_cast<uint8_t*>(algData), sizeof(algData));
    algNode.UpdateOutputDesc("y", algDesc);
    input.push_back(algTensor);
    graph.AddOp(algNode);
    op.set_input_alg(algNode);
    op.update_input_desc_alg(algDesc);
    inputs.push_back(algNode);

    op.set_attr_dtype(ge::DT_FLOAT);

    std::vector<int64_t> outShape = {OUTPUT_DIM0, OUTPUT_DIM1};
    ge::TensorDesc yDesc(ge::Shape(outShape), FORMAT_ND, DT_FLOAT);
    op.update_output_desc_y(yDesc);

    outputs.push_back(op);
    return SUCCESS;
}

int main()
{
    const char* graphName = "tc_ge_irrun_test";
    ge::Graph graph(graphName);
    std::vector<ge::Tensor> input;

    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", "stateless_random_normal_v2");
        return FAILED;
    }

    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};
    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir graph failed\n", "stateless_random_normal_v2");
        return FAILED;
    }

    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> buildOptions = {};
    ge::Session session(buildOptions);
    std::map<AscendString, AscendString> graphOptions = {};
    uint32_t graphId = 0;
    ret = session.AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Session add graph failed\n", "stateless_random_normal_v2");
        return FAILED;
    }

    std::vector<ge::Tensor> output;
    ret = session.RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Run graph failed\n", "stateless_random_normal_v2");
        return FAILED;
    }

    for (size_t i = 0; i < output.size(); i++) {
        const int64_t outputShape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        const uint8_t* outputData = output[i].GetData();
        if (outputData == nullptr || outputShape <= 0) {
            LOG_PRINT("%s - ERROR - [XIR]: invalid output\n", "stateless_random_normal_v2");
            return FAILED;
        }
        const float* resultData = reinterpret_cast<const float*>(outputData);
        for (int64_t j = 0; j < outputShape && j < MAX_PRINT_ELEM_NUM; j++) {
            LOG_PRINT("result[%lld] is: %f\n", static_cast<long long>(j), resultData[j]);
        }
    }

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Finalize failed\n", "stateless_random_normal_v2");
        return FAILED;
    }
    LOG_PRINT("stateless_random_normal_v2 GEIR example success\n");
    return SUCCESS;
}
