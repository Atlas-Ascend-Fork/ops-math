/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdlib>
#include <iostream>
#include <fstream>
#include <cstring>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include "assert.h"

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/fills_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;
#define ADD_INPUT(inputIndex, inputName, inputDtype, inputShape)                                                    \
    vector<int64_t> placeholder##inputIndex##Shape = inputShape;                                                    \
    auto placeholder##inputIndex = op::Data("placeholder" + inputIndex).set_attr_index(0);                          \
    TensorDesc placeholder##inputIndex##Desc = TensorDesc(ge::Shape(placeholder##inputIndex##Shape), ge::FORMAT_ND, \
                                                          inputDtype);                                              \
    placeholder##inputIndex##Desc.SetPlacement(ge::kPlacementHost);                                                 \
    placeholder##inputIndex##Desc.SetFormat(ge::FORMAT_ND);                                                         \
    Tensor tensorPlaceholder##inputIndex;                                                                           \
    ret = GenInputData(placeholder##inputIndex##Shape, inputDtype, tensorPlaceholder##inputIndex,                   \
                       placeholder##inputIndex##Desc);                                                              \
    if (ret != SUCCESS) {                                                                                           \
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());                              \
        return FAILED;                                                                                              \
    }                                                                                                               \
    placeholder##inputIndex.update_input_desc_x(placeholder##inputIndex##Desc);                                     \
    input.push_back(tensorPlaceholder##inputIndex);                                                                 \
    graph.AddOp(placeholder##inputIndex);                                                                           \
    add1.set_input_##inputName(placeholder##inputIndex);                                                            \
    inputs.push_back(placeholder##inputIndex)

#define ADD_OUTPUT(outputIndex, outputName, outputDtype, outputShape)                                          \
    TensorDesc outputName##outputIndex##Desc = TensorDesc(ge::Shape(outputShape), ge::FORMAT_ND, outputDtype); \
    add1.update_output_desc_##outputName(outputName##outputIndex##Desc)

#define ADD_INPUT_ATTR(attrName, attrValue) add1.set_attr_##attrName(attrValue)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    uint32_t dilation = 1;
    uint32_t oneByte = 1;
    uint32_t twoByte = 2;
    uint32_t fourByte = 4;
    uint32_t eightByte = 8;

    if (dt == ge::DT_DOUBLE) {
        dilation = eightByte;
    } else if (dt == ge::DT_FLOAT) {
        dilation = fourByte;
    } else if (dt == ge::DT_FLOAT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_BF16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_UINT16) {
        dilation = twoByte;
    } else if (dt == ge::DT_INT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_UINT32) {
        dilation = fourByte;
    } else if (dt == ge::DT_INT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_UINT64) {
        dilation = eightByte;
    } else if (dt == ge::DT_INT8) {
        dilation = oneByte;
    }
    return dilation;
}

int32_t GenInputData(const vector<int64_t>& shapes, DataType dataType, Tensor& inputTensor, TensorDesc& inputTensorDesc)
{
    inputTensorDesc.SetRealDimCnt(shapes.size());
    size_t size = GetDataTypeSize(dataType);
    for (auto dim : shapes) {
        size *= dim;
    }
    // Fills reads only the shape and data type of x.
    vector<uint8_t> data(size, 0);
    inputTensor = Tensor(inputTensorDesc, data.data(), data.size());
    return SUCCESS;
}

int32_t WriteDataToFile(const string& binFile, uint64_t dataSize, const uint8_t* inputData)
{
    std::ofstream file(binFile, std::ios::binary);
    file.write(reinterpret_cast<const char*>(inputData), dataSize);
    file.close();
    if (!file) {
        std::cerr << "Failed to write " << binFile << std::endl;
        return FAILED;
    }
    return SUCCESS;
}

int CreateOppInGraph(DataType inDtype, std::vector<ge::Tensor>& input, std::vector<Operator>& inputs,
                     std::vector<Operator>& outputs, Graph& graph)
{
    Status ret = SUCCESS;
    auto add1 = op::Fills("fills");
    vector<int64_t> shape = {3, 4};

    ADD_INPUT(1, x, inDtype, shape);
    ADD_OUTPUT(1, y, inDtype, shape);
    ADD_INPUT_ATTR(value, inDtype == DT_BOOL ? 1.0f : 1.5f);

    outputs.push_back(add1);
    return SUCCESS;
}

bool InitEnv()
{
    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    const char* device = std::getenv("ASCEND_DEVICE_ID");
    std::map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", device ? device : "0"},
                                                          {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return false;
    }
    printf("%s - INFO - [XIR]: Initialize ge using ge global options success\n", GetTime().c_str());
    return true;
}

bool CreateAndConfigGraph(DataType inDtype, Graph& graph, std::vector<ge::Tensor>& input)
{
    printf("%s - INFO - [XIR]: Start to CreateAndConfigGraph\n", GetTime().c_str());
    std::vector<Operator> inputs{};
    std::vector<Operator> outputs{};

    std::cout << inDtype << std::endl;

    Status ret = CreateOppInGraph(inDtype, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - [XIR]: Create ir session using build options failed\n", GetTime().c_str());
        return false;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }
    return true;
}

bool AddGraphToSession(ge::Session* session, const Graph& graph, uint32_t graphId)
{
    printf("%s - INFO - [XIR]: Create ir session using build options success\n", GetTime().c_str());

    printf("%s - INFO - [XIR]: Start to add compute graph to ir session\n", GetTime().c_str());

    std::map<AscendString, AscendString> graphOptions = {

    };

    Status ret = session->AddGraph(graphId, graph, graphOptions);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Add graph failed\n", GetTime().c_str());
        return false;
    }
    printf("%s - INFO - [XIR]: Session add ir compute graph to ir session success\n", GetTime().c_str());

    return true;
}

bool DumpAndRunGraph(ge::Session* session, const Graph& graph, const std::vector<ge::Tensor>& input, uint32_t graphId,
                     std::vector<ge::Tensor>& output)
{
    printf("%s - INFO - [XIR]: dump graph to txt\n", GetTime().c_str());
    std::string filePath = "./dump";
    aclgrphDumpGraph(graph, filePath.c_str(), filePath.length());

    printf("%s - INFO - [XIR]: Start to run ir compute graph\n", GetTime().c_str());

    Status ret = session->RunGraph(graphId, input, output);
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Run graph failed\n", GetTime().c_str());
        return false;
    }
    printf("%s - INFO - [XIR]: Session run ir compute graph success\n", GetTime().c_str());
    return true;
}

bool ProcessInputData(const std::vector<ge::Tensor>& input)
{
    int inputNum = input.size();
    for (int i = 0; i < inputNum; i++) {
        std::cout << "input " << i << " dtype :  " << input[i].GetTensorDesc().GetDataType() << std::endl;
        string inputFile = "./tc_ge_irrun_test_0008_npu_input_" + std::to_string(i) + ".bin";
        const uint8_t* inputDataI = input[i].GetData();
        int64_t inputShape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        std::cout << "this is " << i << "th input, input shape size =" << inputShape << std::endl;
        uint32_t dataSize = inputShape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(inputFile, dataSize, inputDataI) != SUCCESS) {
            return false;
        }
    }
    return true;
}

template <typename T>
bool CheckOutput(const Tensor& output, T expected)
{
    const size_t count = output.GetTensorDesc().GetShape().GetShapeSize();
    if (count == 0 || output.GetSize() != count * sizeof(T) || output.GetData() == nullptr) {
        std::cerr << "Invalid output buffer for " << count << " elements, got " << output.GetSize() << " bytes."
                  << std::endl;
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (memcmp(output.GetData() + i * sizeof(T), &expected, sizeof(T)) != 0) {
            std::cerr << "Unexpected output at index " << i << std::endl;
            return false;
        }
    }
    return true;
}

bool ProcessOutputData(const std::vector<ge::Tensor>& output, DataType dtype)
{
    if (output.size() != 1 || output[0].GetTensorDesc().GetDataType() != dtype ||
        output[0].GetTensorDesc().GetShape().GetDims() != vector<int64_t>{3, 4}) {
        std::cerr << "Expected one output of shape [3, 4] and dtype " << dtype << ", got " << output.size()
                  << " outputs." << std::endl;
        return false;
    }
    if (WriteDataToFile("./tc_ge_irrun_test_0008_npu_output_0.bin", output[0].GetSize(), output[0].GetData()) !=
        SUCCESS) {
        return false;
    }
    switch (dtype) {
        case DT_FLOAT:
            return CheckOutput(output[0], 1.5f);
        case DT_DOUBLE:
            return CheckOutput(output[0], 1.5);
        case DT_INT16:
            return CheckOutput(output[0], int16_t{1});
        case DT_BOOL:
            return CheckOutput(output[0], true);
        default:
            return false;
    }
}

int FinalizeRes()
{
    ge::AscendString errorMsg = ge::GEGetErrorMsgV2();
    const char* errorStr = errorMsg.GetString();
    std::cout << "Error message: " << (errorStr != nullptr ? errorStr : "") << std::endl;
    ge::AscendString warningMsg = ge::GEGetWarningMsgV2();
    const char* warningStr = warningMsg.GetString();
    std::cout << "Warning message: " << (warningStr != nullptr ? warningStr : "") << std::endl;
    printf("%s - INFO - [XIR]: Start to finalize ir graph session\n", GetTime().c_str());
    Status ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - INFO - [XIR]: Finalize ir graph session failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Finalize ir graph session success\n", GetTime().c_str());
    return SUCCESS;
}

bool RunFills(DataType dtype)
{
    const char* graphName = "tc_ge_irrun_test";
    Graph graph(graphName);
    std::vector<ge::Tensor> input;
    if (!CreateAndConfigGraph(dtype, graph, input)) {
        return false;
    }

    std::map<AscendString, AscendString> buildOptions = {

    };
    printf("%s - INFO - [XIR]: Start to create ir session using build options\n", GetTime().c_str());
    ge::Session session(buildOptions);

    uint32_t graphId = 0;
    if (!AddGraphToSession(&session, graph, graphId)) {
        return false;
    }

    std::vector<ge::Tensor> output;
    if (!DumpAndRunGraph(&session, graph, input, graphId, output)) {
        return false;
    }
    return ProcessInputData(input) && ProcessOutputData(output, dtype);
}

int main(int argc, char* argv[])
{
    const std::map<string, DataType> types = {
        {"float", DT_FLOAT}, {"int16", DT_INT16}, {"double", DT_DOUBLE}, {"bool", DT_BOOL}};
    auto it = types.find(argc > 1 ? argv[1] : "float");
    if (it == types.end()) {
        std::cerr << "Expected float, int16, double or bool" << std::endl;
        return FAILED;
    }
    if (!InitEnv()) {
        return FAILED;
    }

    const bool passed = RunFills(it->second);
    const int status = FinalizeRes();
    if (!passed || status != SUCCESS) {
        return FAILED;
    }
    printf("%s - INFO - [XIR]: Precision is ok\n", GetTime().c_str());
    return SUCCESS;
}
