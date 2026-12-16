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
 * \file test_geir_zeros_like.cpp
 * \brief Test ZerosLike via GE IR graph mode
 * \note 适用芯片: Ascend 950PR/950DT (Ascend950PR)，已在 Ascend950PR 上验证
 */

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "ge_api.h"
#include "ge_api_types.h"
#include "graph/error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "graph/operator_factory.h"
#include "tensor.h"
#include "types.h"

using namespace ge;
using std::map;
using std::string;
using std::vector;

namespace {
constexpr int32_t kFailed = -1;
constexpr int32_t kSuccess = 0;
} // namespace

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

int32_t SaveInputOutput(const vector<ge::Tensor>& input, const vector<ge::Tensor>& output)
{
    // 输出必须恰好 1 个，且各维长度与预期一致，避免空输出或形状错误时跳过逐元素比较
    const vector<int64_t> expected_shape = vector<int64_t>({2, 3});
    if (output.size() != 1) {
        printf("ZerosLike output number is %zu, expected 1\n", output.size());
        return kFailed;
    }
    ge::Shape out_shape = output[0].GetTensorDesc().GetShape();
    bool shape_ok = out_shape.GetDimNum() == expected_shape.size();
    for (size_t d = 0; shape_ok && d < expected_shape.size(); ++d) {
        shape_ok = out_shape.GetDim(d) == expected_shape[d];
    }
    if (!shape_ok) {
        printf("ZerosLike output shape mismatch, dim number is %zu\n", out_shape.GetDimNum());
        return kFailed;
    }
    for (size_t i = 0; i < input.size(); ++i) {
        string input_file = "./tc_ge_irrun_zeros_like_npu_input_" + std::to_string(i) + ".bin";
        const uint8_t* input_data = input[i].GetData();
        int64_t input_num = input[i].GetTensorDesc().GetShape().GetShapeSize();
        if (WriteDataToFile(input_file, input_num * sizeof(float), input_data) != kSuccess) {
            return kFailed;
        }
    }

    const int64_t expected_num = 6;
    const float expected = 0.0;
    for (size_t i = 0; i < output.size(); ++i) {
        string output_file = "./tc_ge_irrun_zeros_like_npu_output_" + std::to_string(i) + ".bin";
        const uint8_t* output_data = output[i].GetData();
        int64_t output_num = output[i].GetTensorDesc().GetShape().GetShapeSize();
        if (WriteDataToFile(output_file, output_num * sizeof(float), output_data) != kSuccess) {
            return kFailed;
        }
        if (output_data == nullptr || output_num != expected_num) {
            printf("ZerosLike output element number is %ld, expected %ld\n", output_num, expected_num);
            return kFailed;
        }
        const float* yData = reinterpret_cast<const float*>(output_data);
        for (int64_t j = 0; j < output_num; ++j) {
            printf("result[%ld] is: %f\n", j, yData[j]);
            if (yData[j] != expected) {
                printf("ZerosLike output mismatch at index %ld, got %f, expected %f\n", j, yData[j], expected);
                return kFailed;
            }
        }
    }
    return kSuccess;
}

int32_t main(int32_t argc, char* argv[])
{
    (void)argc;
    (void)argv;

    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    if (ret != ge::SUCCESS) {
        printf("GEInitialize failed, status=%u\n", ret);
        return kFailed;
    }

    Graph graph("tc_ge_irrun_zeros_like");
    vector<int64_t> shape = {2, 3};
    int64_t numel = 1;
    for (int64_t dim : shape) {
        numel *= dim;
    }

    auto x = OperatorFactory::CreateOperator("placeholder0", "Data").SetAttr("index", static_cast<int64_t>(0));
    TensorDesc xDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_ND);
    vector<float> xData(numel);
    for (int64_t i = 0; i < numel; ++i) {
        xData[i] = static_cast<float>(i + 1);
    }
    Tensor xTensor(xDesc, reinterpret_cast<const uint8_t*>(xData.data()), xData.size() * sizeof(float));
    x.UpdateInputDesc("x", xDesc);
    x.UpdateOutputDesc("y", xDesc);
    graph.AddOp(x);

    Operator zerosLike = OperatorFactory::CreateOperator("zeros_like", "ZerosLike");
    zerosLike.SetInput("x", x);
    TensorDesc yDesc(ge::Shape(shape), FORMAT_ND, DT_FLOAT);
    zerosLike.UpdateOutputDesc("y", yDesc);

    vector<Operator> inputs{x};
    vector<Operator> outputs{zerosLike};
    graph.SetInputs(inputs).SetOutputs(outputs);

    ge::Session* session = new (std::nothrow) Session(map<AscendString, AscendString>());
    if (session == nullptr) {
        ge::GEFinalize();
        return kFailed;
    }
    uint32_t graphId = 0;
    ret = session->AddGraph(graphId, graph, map<AscendString, AscendString>());
    if (ret != ge::SUCCESS) {
        printf("AddGraph failed, status=%u, msg=%s\n", ret, ge::GEGetErrorMsgV2().GetString());
        delete session;
        ge::GEFinalize();
        return kFailed;
    }

    vector<ge::Tensor> input{xTensor};
    vector<ge::Tensor> output;
    ret = session->RunGraph(graphId, input, output);
    if (ret != ge::SUCCESS) {
        printf("RunGraph failed, status=%u\n", ret);
        delete session;
        ge::GEFinalize();
        return kFailed;
    }
    delete session;

    int32_t check_ret = SaveInputOutput(input, output);

    ret = ge::GEFinalize();
    if (ret != ge::SUCCESS) {
        printf("GEFinalize failed, status=%u\n", ret);
        return kFailed;
    }
    return check_ret == kSuccess ? kSuccess : kFailed;
}
