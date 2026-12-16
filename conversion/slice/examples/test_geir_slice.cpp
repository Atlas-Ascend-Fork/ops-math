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
 * \file test_geir_slice.cpp
 * \brief Test Slice via GE IR graph mode
 * \note 适用芯片: Ascend 950PR/950DT (Ascend950PR)，已在 Ascend950PR 上验证
 */

#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <string.h>
#include <stdint.h>
#include <vector>
#include <time.h>

#include "assert.h"
#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "graph/error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "tensor.h"
#include "types.h"

#include "../op_graph/slice_proto.h"

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
} // namespace

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    struct tm tm_info;
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime_r(&timep, &tm_info));
    return tmp;
}

uint32_t GetDataTypeSize(DataType dt)
{
    if (dt == ge::DT_BOOL || dt == ge::DT_INT8 || dt == ge::DT_UINT8) {
        return 1;
    }
    if (dt == ge::DT_INT16 || dt == ge::DT_UINT16 || dt == ge::DT_FLOAT16 || dt == ge::DT_BF16) {
        return 2;
    }
    if (dt == ge::DT_INT32 || dt == ge::DT_UINT32 || dt == ge::DT_FLOAT) {
        return 4;
    }
    if (dt == ge::DT_INT64 || dt == ge::DT_UINT64 || dt == ge::DT_DOUBLE) {
        return 8;
    }
    return 0;
}

int32_t WriteDataToFile(const string& bin_file, uint64_t data_size, const uint8_t* input_data)
{
    FILE* fp = fopen(bin_file.c_str(), "wb");
    if (fp == nullptr) {
        printf("Failed to open file: %s\n", bin_file.c_str());
        return kFailed;
    }
    size_t written = fwrite(input_data, sizeof(uint8_t), data_size, fp);
    fclose(fp);
    if (written != data_size) {
        printf("Failed to write file: %s\n", bin_file.c_str());
        return kFailed;
    }
    return kSuccess;
}

int32_t GenFloatData(const vector<int64_t>& shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                     const vector<float>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); ++i) {
        size *= static_cast<size_t>(shapes[i]);
    }
    if (values.size() != size) {
        return kFailed;
    }

    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<const uint8_t*>(values.data()),
                          values.size() * sizeof(float));
    return kSuccess;
}

int32_t GenInt32Data(const vector<int64_t>& shapes, Tensor& input_tensor, TensorDesc& input_tensor_desc,
                     const vector<int32_t>& values)
{
    input_tensor_desc.SetRealDimCnt(shapes.size());
    size_t size = 1;
    for (size_t i = 0; i < shapes.size(); ++i) {
        size *= static_cast<size_t>(shapes[i]);
    }
    if (values.size() != size) {
        return kFailed;
    }

    input_tensor = Tensor(input_tensor_desc, reinterpret_cast<const uint8_t*>(values.data()),
                          values.size() * sizeof(int32_t));
    return kSuccess;
}

int32_t CreateOppInGraph(vector<ge::Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs, Graph& graph)
{
    Status ret = ge::SUCCESS;
    auto slice = op::Slice("slice_graph");
    vector<int64_t> x_shape = {3, 4};
    vector<int64_t> offsets_shape = {2};
    vector<int64_t> size_shape = {2};
    vector<int64_t> y_shape = {2, 2};

    auto x = op::Data("placeholder0").set_attr_index(0);
    TensorDesc x_desc(ge::Shape(x_shape), FORMAT_ND, DT_FLOAT);
    x_desc.SetPlacement(ge::kPlacementHost);
    x_desc.SetFormat(FORMAT_ND);
    Tensor x_tensor;
    ret = GenFloatData(x_shape, x_tensor, x_desc, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
    if (ret != kSuccess) {
        printf("%s - ERROR - [XIR]: Generate input data failed\n", GetTime().c_str());
        return kFailed;
    }
    x.update_input_desc_x(x_desc);
    x.update_output_desc_y(x_desc);
    input.push_back(x_tensor);
    graph.AddOp(x);
    slice.set_input_x(x);
    inputs.push_back(x);

    auto offsets = op::Const("offsets");
    TensorDesc offsets_desc(ge::Shape(offsets_shape), FORMAT_ND, DT_INT32);
    offsets_desc.SetPlacement(ge::kPlacementHost);
    offsets_desc.SetFormat(FORMAT_ND);
    Tensor offsets_tensor;
    ret = GenInt32Data(offsets_shape, offsets_tensor, offsets_desc, {1, 1});
    if (ret != kSuccess) {
        printf("%s - ERROR - [XIR]: Generate offsets data failed\n", GetTime().c_str());
        return kFailed;
    }
    offsets.SetAttr("value", offsets_tensor);
    offsets.update_output_desc_y(offsets_desc);
    graph.AddOp(offsets);
    slice.set_input_offsets(offsets);
    slice.update_input_desc_offsets(offsets_desc);

    auto size = op::Const("size");
    TensorDesc size_desc(ge::Shape(size_shape), FORMAT_ND, DT_INT32);
    size_desc.SetPlacement(ge::kPlacementHost);
    size_desc.SetFormat(FORMAT_ND);
    Tensor size_tensor;
    ret = GenInt32Data(size_shape, size_tensor, size_desc, {2, 2});
    if (ret != kSuccess) {
        printf("%s - ERROR - [XIR]: Generate size data failed\n", GetTime().c_str());
        return kFailed;
    }
    size.SetAttr("value", size_tensor);
    size.update_output_desc_y(size_desc);
    graph.AddOp(size);
    slice.set_input_size(size);
    slice.update_input_desc_size(size_desc);

    TensorDesc y_desc(ge::Shape(y_shape), FORMAT_ND, DT_FLOAT);
    slice.update_output_desc_y(y_desc);
    outputs.push_back(slice);
    return kSuccess;
}

int32_t SaveInputOutput(const vector<ge::Tensor>& input, const vector<ge::Tensor>& output)
{
    // 输出必须恰好 1 个，且各维长度与预期一致，避免空输出或形状错误时跳过逐元素比较
    const vector<int64_t> expected_shape = vector<int64_t>({2, 2});
    if (output.size() != 1) {
        printf("Slice output number is %zu, expected 1\n", output.size());
        return kFailed;
    }
    ge::Shape out_shape = output[0].GetTensorDesc().GetShape();
    bool shape_ok = out_shape.GetDimNum() == expected_shape.size();
    for (size_t d = 0; shape_ok && d < expected_shape.size(); ++d) {
        shape_ok = out_shape.GetDim(d) == expected_shape[d];
    }
    if (!shape_ok) {
        printf("Slice output shape mismatch, dim number is %zu\n", out_shape.GetDimNum());
        return kFailed;
    }
    for (size_t i = 0; i < input.size(); ++i) {
        string input_file = "./tc_ge_irrun_slice_npu_input_" + std::to_string(i) + ".bin";
        const uint8_t* input_data = input[i].GetData();
        int64_t input_shape = input[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t data_size = input_shape * GetDataTypeSize(input[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(input_file, data_size, input_data) != kSuccess) {
            return kFailed;
        }
    }

    const float expected[] = {5, 6, 9, 10};
    int64_t expected_num = static_cast<int64_t>(sizeof(expected) / sizeof(expected[0]));
    for (size_t i = 0; i < output.size(); ++i) {
        string output_file = "./tc_ge_irrun_slice_npu_output_" + std::to_string(i) + ".bin";
        const uint8_t* output_data = output[i].GetData();
        int64_t output_shape = output[i].GetTensorDesc().GetShape().GetShapeSize();
        uint32_t data_size = output_shape * GetDataTypeSize(output[i].GetTensorDesc().GetDataType());
        if (WriteDataToFile(output_file, data_size, output_data) != kSuccess) {
            return kFailed;
        }
        if (output_data == nullptr || output_shape != expected_num) {
            printf("Slice output element number is %ld, expected %ld\n", output_shape, expected_num);
            return kFailed;
        }
        const float* result_data = reinterpret_cast<const float*>(output_data);
        for (int64_t j = 0; j < output_shape; ++j) {
            LOG_PRINT("result[%ld] is: %f\n", j, result_data[j]);
            if (result_data[j] != expected[j]) {
                printf("Slice output mismatch at index %ld, got %f, expected %f\n", j, result_data[j], expected[j]);
                return kFailed;
            }
        }
    }
    return kSuccess;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    const char* graph_name = "tc_ge_irrun_slice";
    vector<ge::Tensor> input;

    printf("%s - INFO - [XIR]: Start to initialize ge using ge global options\n", GetTime().c_str());
    map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Initialize ge using ge global options failed\n", GetTime().c_str());
        return kFailed;
    }

    Graph graph(graph_name);
    vector<Operator> inputs;
    vector<Operator> outputs;
    ret = CreateOppInGraph(input, inputs, outputs, graph);
    if (ret != kSuccess) {
        ge::GEFinalize();
        return kFailed;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    map<AscendString, AscendString> build_options;
    ge::Session* session = new (std::nothrow) Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - [XIR]: Create ir session failed\n", GetTime().c_str());
        ge::GEFinalize();
        return kFailed;
    }

    map<AscendString, AscendString> graph_options = {{"ge.exec.precision_mode", "allow_mix_precision"}};
    uint32_t graph_id = 0;
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Add graph failed\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: Run graph failed\n", GetTime().c_str());
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    int32_t check_ret = SaveInputOutput(input, output);
    delete session;
    if (check_ret != kSuccess) {
        ge::GEFinalize();
        return kFailed;
    }

    ret = ge::GEFinalize();
    if (ret != ge::SUCCESS) {
        printf("%s - ERROR - [XIR]: GE Finalize failed\n", GetTime().c_str());
        return kFailed;
    }

    return kSuccess;
}
