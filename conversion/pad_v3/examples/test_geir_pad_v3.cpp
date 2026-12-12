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
 * \file test_geir_pad_v3.cpp
 * \brief GEIR example for PadV3.
 */

#include <cstdio>
#include <cstdint>
#include <ctime>
#include <iostream>
#include <map>
#include <new>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"
#include "../op_graph/pad_v3_proto.h"

#define FAILED -1
#define SUCCESS 0

using std::map;
using std::string;
using std::vector;

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

int64_t GetShapeSize(const vector<int64_t>& shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

int32_t GenSequentialFloatData(const vector<int64_t>& shape, ge::Tensor& tensor, ge::TensorDesc& tensorDesc)
{
    tensorDesc.SetRealDimCnt(shape.size());
    const int64_t elementCount = GetShapeSize(shape);
    const uint32_t dataLen = elementCount * sizeof(float);
    float* data = new (std::nothrow) float[elementCount];
    if (data == nullptr) {
        return FAILED;
    }

    for (int64_t i = 0; i < elementCount; ++i) {
        data[i] = static_cast<float>(i + 1);
    }
    tensor = ge::Tensor(tensorDesc, reinterpret_cast<uint8_t*>(data), dataLen);
    return SUCCESS;
}

int32_t GenPaddingsData(const vector<int64_t>& shape, const vector<int64_t>& paddings, ge::Tensor& tensor,
                        ge::TensorDesc& tensorDesc)
{
    tensorDesc.SetRealDimCnt(shape.size());
    const int64_t elementCount = GetShapeSize(shape);
    const uint32_t dataLen = elementCount * sizeof(int32_t);
    int32_t* data = new (std::nothrow) int32_t[elementCount];
    if (data == nullptr) {
        return FAILED;
    }

    for (int64_t i = 0; i < elementCount; ++i) {
        data[i] = static_cast<int32_t>(paddings[i]);
    }
    tensor = ge::Tensor(tensorDesc, reinterpret_cast<uint8_t*>(data), dataLen);
    return SUCCESS;
}

int CreateOppInGraph(vector<ge::Tensor>& input, vector<ge::Operator>& inputs, vector<ge::Operator>& outputs,
                     ge::Graph& graph)
{
    const vector<int64_t> xShape = {2, 3};
    const vector<int64_t> paddingsShape = {2, 2};
    const vector<int64_t> yShape = {4, 5};
    const vector<int64_t> paddingsValue = {1, 1, 1, 1};

    auto x = ge::op::Data("placeholder0").set_attr_index(0);
    ge::TensorDesc xDesc = ge::TensorDesc(ge::Shape(xShape), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(ge::FORMAT_ND);
    ge::Tensor xTensor;
    if (GenSequentialFloatData(xShape, xTensor, xDesc) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    x.update_input_desc_x(xDesc);
    x.update_output_desc_y(xDesc);
    graph.AddOp(x);
    input.push_back(xTensor);
    inputs.push_back(x);

    auto paddings = ge::op::Data("placeholder1").set_attr_index(1);
    ge::TensorDesc paddingsDesc = ge::TensorDesc(ge::Shape(paddingsShape), ge::FORMAT_ND, ge::DT_INT32);
    paddingsDesc.SetPlacement(ge::kPlacementHost);
    paddingsDesc.SetFormat(ge::FORMAT_ND);
    ge::Tensor paddingsTensor;
    if (GenPaddingsData(paddingsShape, paddingsValue, paddingsTensor, paddingsDesc) != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate paddings data failed\n", GetTime().c_str());
        return FAILED;
    }
    paddings.update_input_desc_x(paddingsDesc);
    paddings.update_output_desc_y(paddingsDesc);
    graph.AddOp(paddings);
    input.push_back(paddingsTensor);
    inputs.push_back(paddings);

    auto padV3_1 = ge::op::PadV3("pad_v3_1");
    padV3_1.set_input_x(x);
    padV3_1.set_input_paddings(paddings);
    padV3_1.set_attr_mode("constant");
    padV3_1.set_attr_paddings_contiguous(true);

    ge::TensorDesc yDesc = ge::TensorDesc(ge::Shape(yShape), ge::FORMAT_ND, ge::DT_FLOAT);
    yDesc.SetPlacement(ge::kPlacementHost);
    yDesc.SetFormat(ge::FORMAT_ND);
    padV3_1.update_output_desc_y(yDesc);

    outputs.push_back(padV3_1);
    return SUCCESS;
}

void SaveOutput(vector<ge::Tensor>& output)
{
    for (size_t i = 0; i < output.size(); ++i) {
        std::cout << "output " << i << " dtype : " << output[i].GetTensorDesc().GetDataType() << std::endl;
        int64_t outputShapeSize = output[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th output, output shape size =" << outputShapeSize << std::endl;
        float* resultData = reinterpret_cast<float*>(output[i].GetData());
        for (int64_t j = 0; j < outputShapeSize; ++j) {
            LOG_PRINT("result[%ld] is: %f\n", j, resultData[j]);
        }
    }
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    const char* graphName = "tc_ge_irrun_pad_v3";
    ge::Graph graph(graphName);
    vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    std::map<ge::AscendString, ge::AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    ge::Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }

    vector<ge::Operator> inputs{};
    vector<ge::Operator> outputs{};
    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create ir graph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    std::map<ge::AscendString, ge::AscendString> buildOptions = {};
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session session(buildOptions);

    std::map<ge::AscendString, ge::AscendString> graphOptions = {};
    uint32_t graphId = 0;
    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());
    ret = session.AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());
    vector<ge::Tensor> output;
    ret = session.RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        ge::GEFinalize();
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());

    SaveOutput(output);

    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}
