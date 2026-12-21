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
#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "ge/ge_api.h"
#include "ge/ge_api_types.h"
#include "graph/ge_error_codes.h"
#include "graph/graph.h"
#include "graph/operator.h"
#include "graph/operator_factory.h"
#include "graph/tensor.h"
#include "graph/types.h"

#include "../op_graph/truncated_normal_v2_proto.h"

#define FAILED -1
#define SUCCESS 0
#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

using namespace ge;

static constexpr int64_t MAX_PRINT_ELEM_NUM = 32;
static constexpr int64_t SEED = 10;
static constexpr int64_t SEED2 = 5;
static constexpr int32_t OUTPUT_DIM0 = 4;
static constexpr int32_t OUTPUT_DIM1 = 8;
static constexpr int64_t SHAPE_RANK = 2;
static constexpr int64_t OFFSET_SIZE = 1;

static Operator CreateDataNode(const std::string& name, int64_t index, const ge::TensorDesc& desc,
                               const std::vector<uint8_t>& rawData, std::vector<Tensor>& runtimeInputs,
                               ge::Graph& graph)
{
    auto dataNode = OperatorFactory::CreateOperator(name.c_str(), "Data");
    dataNode.SetAttr("index", index);
    Tensor tensor(desc, rawData.data(), rawData.size());
    runtimeInputs.push_back(tensor);
    dataNode.UpdateOutputDesc("y", desc);
    graph.AddOp(dataNode);
    return dataNode;
}

int CreateOppInGraph(std::vector<Tensor>& runtimeInputs, std::vector<Operator>& inputs, std::vector<Operator>& outputs,
                     ge::Graph& graph)
{
    std::vector<int64_t> shapeVec = {SHAPE_RANK};
    ge::TensorDesc shapeDesc(Shape(shapeVec), FORMAT_ND, DT_INT64);
    shapeDesc.SetPlacement(kPlacementHost);
    int64_t shapeData[] = {OUTPUT_DIM0, OUTPUT_DIM1};
    std::vector<uint8_t> shapeRaw(sizeof(shapeData));
    std::copy_n(reinterpret_cast<const uint8_t*>(shapeData), sizeof(shapeData), shapeRaw.begin());
    auto shapeNode = OperatorFactory::CreateOperator("shape_const", "Const");
    Tensor shapeTensor(shapeDesc, shapeRaw.data(), shapeRaw.size());
    shapeNode.SetAttr("value", shapeTensor);
    shapeNode.UpdateOutputDesc("y", shapeDesc);
    graph.AddOp(shapeNode);

    std::vector<int64_t> offsetShape = {OFFSET_SIZE};
    ge::TensorDesc offsetDesc(Shape(offsetShape), FORMAT_ND, DT_INT64);
    offsetDesc.SetPlacement(kPlacementHost);
    int64_t offsetData[] = {0};
    std::vector<uint8_t> offsetRaw(sizeof(offsetData));
    std::copy_n(reinterpret_cast<const uint8_t*>(offsetData), sizeof(offsetData), offsetRaw.begin());
    Operator offsetNode = CreateDataNode("offset_data", 0, offsetDesc, offsetRaw, runtimeInputs, graph);

    op::TruncatedNormalV2 op("truncated_normal_v2");
    op.set_input_shape(shapeNode);
    op.set_input_offset(offsetNode);
    op.update_input_desc_shape(shapeDesc);
    op.update_input_desc_offset(offsetDesc);
    op.set_attr_seed(SEED);
    op.set_attr_seed2(SEED2);
    op.set_attr_dtype(ge::DT_FLOAT);

    std::vector<int64_t> outShape = {OUTPUT_DIM0, OUTPUT_DIM1};
    ge::TensorDesc yDesc(Shape(outShape), FORMAT_ND, DT_FLOAT);
    op.update_output_desc_y(yDesc);
    op.update_output_desc_offset(offsetDesc);
    graph.AddOp(op);

    inputs.push_back(offsetNode);
    outputs.push_back(op);
    return SUCCESS;
}

int main()
{
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", "truncated_normal_v2");
        return FAILED;
    }

    ge::Graph graph("tc_ge_irrun_test");
    std::vector<Tensor> input;
    std::vector<Operator> inputs;
    std::vector<Operator> outputs;
    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Create ir graph failed\n", "truncated_normal_v2");
        return FAILED;
    }
    graph.SetInputs(inputs).SetOutputs(outputs);

    std::map<AscendString, AscendString> options;
    ge::Session session(options);
    uint32_t graphId = 0;
    ret = session.AddGraph(graphId, graph, options);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Session add graph failed\n", "truncated_normal_v2");
        return FAILED;
    }

    std::vector<Tensor> output;
    ret = session.RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Run graph failed, status=%u\n", "truncated_normal_v2", ret);
        return FAILED;
    }

    if (output.empty()) {
        LOG_PRINT("%s - ERROR - [XIR]: empty output\n", "truncated_normal_v2");
        return FAILED;
    }
    for (size_t i = 0; i < output.size(); i++) {
        const int64_t outputShape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        const uint8_t* outputData = output[i].GetData();
        if (outputData == nullptr || outputShape <= 0) {
            LOG_PRINT("%s - ERROR - [XIR]: invalid output\n", "truncated_normal_v2");
            return FAILED;
        }
        if (output[i].GetTensorDesc().GetDataType() == DT_INT64) {
            const int64_t* offsetData = reinterpret_cast<const int64_t*>(outputData);
            LOG_PRINT("offset[0] is: %lld\n", static_cast<long long>(offsetData[0]));
        } else {
            const float* resultData = reinterpret_cast<const float*>(outputData);
            for (int64_t j = 0; j < outputShape && j < MAX_PRINT_ELEM_NUM; j++) {
                LOG_PRINT("result[%lld] is: %f\n", static_cast<long long>(j), resultData[j]);
            }
        }
    }

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        LOG_PRINT("%s - ERROR - [XIR]: Finalize failed\n", "truncated_normal_v2");
        return FAILED;
    }
    LOG_PRINT("truncated_normal_v2 GEIR example success\n");
    return SUCCESS;
}
