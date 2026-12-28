/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include "ge_api.h"
#include "../../../ge/data/op_graph/data_proto.h"
#include "../op_graph/tensor_equal_proto.h"

namespace {
template <typename T, size_t N>
bool CheckOutput(const ge::Tensor& tensor, const ge::TensorDesc& desc, const T (&expected)[N], size_t index)
{
    const auto actualDesc = tensor.GetTensorDesc();
    if (actualDesc.GetShape().GetDims() != desc.GetShape().GetDims() ||
        actualDesc.GetDataType() != desc.GetDataType() || tensor.GetData() == nullptr ||
        tensor.GetSize() < sizeof(expected)) {
        return false;
    }
    for (size_t i = 0; i < N; ++i) {
        T actual{};
        auto* bytes = static_cast<uint8_t*>(static_cast<void*>(&actual));
        std::copy_n(tensor.GetData() + i * sizeof(T), sizeof(T), bytes);
        std::cout << "output[" << index << "][" << i << "] = " << actual << std::endl;
        if (actual != expected[i]) {
            return false;
        }
    }
    return true;
}

bool RunTensorEqual()
{
    ge::Graph graph("tensor_equal_graph");
    const double inputXData[] = {1, 2};
    ge::TensorDesc inputXDesc(ge::Shape(std::vector<int64_t>{2}), ge::FORMAT_ND, ge::DT_DOUBLE);
    inputXDesc.SetRealDimCnt(1);
    inputXDesc.SetPlacement(ge::kPlacementHost);
    ge::Tensor inputXTensor(inputXDesc);
    auto inputX = ge::op::Data("input_x").set_attr_index(0);
    if (inputXTensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(inputXData)), sizeof(inputXData)) !=
            ge::SUCCESS ||
        inputX.update_input_desc_x(inputXDesc) != ge::SUCCESS ||
        inputX.update_output_desc_y(inputXDesc) != ge::SUCCESS || graph.AddOp(inputX) != ge::SUCCESS) {
        return false;
    }

    const double inputYData[] = {1, 2};
    ge::TensorDesc inputYDesc(ge::Shape(std::vector<int64_t>{2}), ge::FORMAT_ND, ge::DT_DOUBLE);
    inputYDesc.SetRealDimCnt(1);
    inputYDesc.SetPlacement(ge::kPlacementHost);
    ge::Tensor inputYTensor(inputYDesc);
    auto inputY = ge::op::Data("input_y").set_attr_index(1);
    if (inputYTensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(inputYData)), sizeof(inputYData)) !=
            ge::SUCCESS ||
        inputY.update_input_desc_x(inputYDesc) != ge::SUCCESS ||
        inputY.update_output_desc_y(inputYDesc) != ge::SUCCESS || graph.AddOp(inputY) != ge::SUCCESS) {
        return false;
    }

    auto op = ge::op::TensorEqual("tensor_equal").set_input_input_x(inputX).set_input_input_y(inputY);
    const ge::TensorDesc outputDesc(ge::Shape(std::vector<int64_t>{1}), ge::FORMAT_ND, ge::DT_BOOL);
    if (op.update_output_desc_output_z(outputDesc) != ge::SUCCESS) {
        return false;
    }
    graph.SetInputs({inputX, inputY}).SetOutputs(std::vector<std::pair<ge::Operator, std::vector<size_t>>>{{op, {0}}});

    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(0, graph) != ge::SUCCESS ||
        session.RunGraph(0, {inputXTensor, inputYTensor}, outputs) != ge::SUCCESS || outputs.size() != 1) {
        return false;
    }
    const bool expected[] = {true};
    return CheckOutput(outputs[0], outputDesc, expected, 0);
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return 1;
    }
    const bool passed = RunTensorEqual();
    if (!passed) {
        const auto error = ge::GEGetErrorMsgV2();
        std::cerr << "TensorEqual example failed. " << (error.GetString() ? error.GetString() : "") << std::endl;
    }
    return ge::GEFinalize() == ge::SUCCESS && passed ? 0 : 1;
}
