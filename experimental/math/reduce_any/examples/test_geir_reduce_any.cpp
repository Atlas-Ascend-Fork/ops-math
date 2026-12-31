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
 * \file test_geir_reduce_any.cpp
 * \brief Test ReduceAny via GE IR graph mode
 * \note Targets Ascend 950PR and 950DT.
 */

#include <cstdio>
#include <ctime>
#include <memory>
#include <new>
#include <map>
#include <string>
#include <stdint.h>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/reduce_any_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    const char* fallbackTime = "1970-01-01 00:00:00,000";
    time_t timep = time(nullptr);
    if (timep == static_cast<time_t>(-1)) {
        return fallbackTime;
    }
    char timeBuffer[64] = {};
    struct tm tmInfo = {};
    if (localtime_r(&timep, &tmInfo) == nullptr) {
        return fallbackTime;
    }
    if (strftime(timeBuffer, sizeof(timeBuffer), "%Y-%m-%d %H:%M:%S,000", &tmInfo) == 0) {
        return fallbackTime;
    }
    return timeBuffer;
}

uint32_t GetDataTypeSize(DataType dataType)
{
    if (dataType == ge::DT_BOOL || dataType == ge::DT_INT8 || dataType == ge::DT_UINT8) {
        return 1;
    }
    if (dataType == ge::DT_INT16 || dataType == ge::DT_UINT16 || dataType == ge::DT_FLOAT16 ||
        dataType == ge::DT_BF16) {
        return 2;
    }
    if (dataType == ge::DT_INT32 || dataType == ge::DT_UINT32 || dataType == ge::DT_FLOAT) {
        return 4;
    }
    if (dataType == ge::DT_INT64 || dataType == ge::DT_UINT64 || dataType == ge::DT_DOUBLE) {
        return 8;
    }
    return 0;
}

int32_t WriteDataToFile(const string& binFile, uint64_t dataSize, const uint8_t* inputData)
{
    FILE* fp = fopen(binFile.c_str(), "wb");
    if (fp == nullptr) {
        printf("Failed to open file: %s\n", binFile.c_str());
        return FAILED;
    }
    size_t written = fwrite(inputData, sizeof(uint8_t), dataSize, fp);
    fclose(fp);
    if (written != dataSize) {
        printf("Failed to write file: %s\n", binFile.c_str());
        return FAILED;
    }
    return SUCCESS;
}

int32_t GenBoolData(const vector<int64_t>& shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc,
                    const vector<bool>& values)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); ++i) {
        size *= static_cast<size_t>(shapes[i]);
    }
    if (values.size() != size) {
        return FAILED;
    }

    vector<uint8_t> rawData(size);
    for (size_t i = 0; i < size; ++i) {
        rawData[i] = static_cast<uint8_t>(values[i]);
    }
    inputTensor = Tensor(inputTensorDesc, rawData.data(), rawData.size());
    return SUCCESS;
}

int32_t GenInt32Data(const vector<int64_t>& shapes, Tensor& inputTensor, TensorDesc& inputTensorDesc,
                     const vector<int32_t>& values)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); ++i) {
        size *= static_cast<size_t>(shapes[i]);
    }
    if (values.size() != size) {
        return FAILED;
    }

    inputTensor = Tensor(inputTensorDesc, static_cast<const uint8_t*>(static_cast<const void*>(values.data())),
                         values.size() * sizeof(int32_t));
    return SUCCESS;
}

int CreateOppInGraph(vector<ge::Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs, Graph& graph)
{
    auto reduceAny = op::ReduceAny("reduce_any_graph");
    vector<int64_t> xShape = {2, 3};
    vector<int64_t> axesShape = {1};
    vector<int64_t> yShape = {2};

    auto x = op::Data("placeholder0").set_attr_index(0);
    TensorDesc xDesc(ge::Shape(xShape), FORMAT_ND, DT_BOOL);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_ND);
    Tensor xTensor;
    auto ret = GenBoolData(xShape, xTensor, xDesc, {false, false, false, true, false, false});
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return FAILED;
    }
    x.update_input_desc_x(xDesc);
    x.update_output_desc_y(xDesc);
    input.push_back(xTensor);
    graph.AddOp(x);
    reduceAny.set_input_x(x);
    inputs.push_back(x);

    auto axes = op::Data("placeholder1").set_attr_index(1);
    TensorDesc axesDesc(ge::Shape(axesShape), FORMAT_ND, DT_INT32);
    axesDesc.SetPlacement(ge::kPlacementHost);
    axesDesc.SetFormat(FORMAT_ND);
    Tensor axesTensor;
    ret = GenInt32Data(axesShape, axesTensor, axesDesc, {1});
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Generate axes data failed\n", GetTime().c_str());
        return FAILED;
    }
    axes.update_input_desc_x(axesDesc);
    axes.update_output_desc_y(axesDesc);
    input.push_back(axesTensor);
    graph.AddOp(axes);
    reduceAny.set_input_axes(axes);
    reduceAny.update_input_desc_axes(axesDesc);
    inputs.push_back(axes);

    TensorDesc yDesc(ge::Shape(yShape), FORMAT_ND, DT_BOOL);
    reduceAny.update_output_desc_y(yDesc);
    reduceAny.set_attr_keep_dims(false);
    outputs.push_back(reduceAny);
    return SUCCESS;
}

int SaveInputOutput(const vector<ge::Tensor>& input, const vector<ge::Tensor>& output)
{
    // Verify the output count and shape before comparing values.
    const vector<int64_t> expectedShape = vector<int64_t>({2});
    if (output.size() != 1) {
        printf("ReduceAny output number is %zu, expected 1\n", output.size());
        return FAILED;
    }
    ge::Shape outShape = output[0].GetTensorDesc().GetShape();
    bool shapeOk = outShape.GetDimNum() == expectedShape.size();
    for (size_t d = 0; shapeOk && d < expectedShape.size(); ++d) {
        shapeOk = outShape.GetDim(d) == expectedShape[d];
    }
    if (!shapeOk) {
        printf("ReduceAny output shape mismatch, dim number is %zu\n", outShape.GetDimNum());
        return FAILED;
    }
    for (size_t i = 0; i < input.size(); ++i) {
        string inputFile = "./tc_ge_irrun_reduce_any_npu_input_" + std::to_string(i) + ".bin";
        const uint8_t* inputData = input[i].GetData();
        int64_t inputShape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t dataSize = inputShape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(inputFile, dataSize, inputData) != SUCCESS) {
            return FAILED;
        }
    }

    const bool expected[] = {false, true};
    for (size_t i = 0; i < output.size(); ++i) {
        string outputFile = "./tc_ge_irrun_reduce_any_npu_output_" + std::to_string(i) + ".bin";
        const uint8_t* outputData = output[i].GetData();
        int64_t outputShape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t dataSize = outputShape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(outputFile, dataSize, outputData) != SUCCESS) {
            return FAILED;
        }
        for (int64_t j = 0; j < outputShape; ++j) {
            const bool actual = outputData[j] != 0;
            LOG_PRINT("result[%ld] is: %u, expected is: %u\n", j, static_cast<unsigned int>(actual),
                      static_cast<unsigned int>(expected[j]));
            if (actual != expected[j]) {
                printf("ReduceAny output mismatch at index %ld\n", j);
                return FAILED;
            }
        }
    }
    return SUCCESS;
}

int RunReduceAny()
{
    vector<ge::Tensor> input;
    const char* graphName = "tc_ge_irrun_reduce_any";
    Graph graph(graphName);

    vector<Operator> inputs;
    vector<Operator> outputs;
    auto ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    map<AscendString, AscendString> buildOptions;
    std::unique_ptr<ge::Session> session(new (std::nothrow) Session(buildOptions));
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session failed\n", GetTime().c_str());
        return FAILED;
    }

    map<AscendString, AscendString> graphOptions = {{"ge.exec.precision_mode", "allow_mix_precision"}};
    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        return FAILED;
    }

    vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        return FAILED;
    }

    return SaveInputOutput(input, output);
}

int main()
{
    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return FAILED;
    }

    const auto result = RunReduceAny();
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: GE Finalize failed\n", GetTime().c_str());
        return FAILED;
    }

    return result;
}
