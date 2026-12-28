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
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include "ge_api.h"
#include "../../../ge/data/op_graph/data_proto.h"
#include "../op_graph/affine_grid_proto.h"

namespace {
constexpr double OUTPUT_ABS_TOLERANCE = 1e-6;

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
        if (!(std::abs(actual - expected[i]) <= OUTPUT_ABS_TOLERANCE)) {
            return false;
        }
    }
    return true;
}

bool RunAffineGrid()
{
    ge::Graph graph("affine_grid_graph");
    const float thetaData[] = {1, 0, 0, 0, 1, 0};
    ge::TensorDesc thetaDesc(ge::Shape(std::vector<int64_t>{1, 2, 3}), ge::FORMAT_ND, ge::DT_FLOAT);
    thetaDesc.SetRealDimCnt(3);
    thetaDesc.SetPlacement(ge::kPlacementHost);
    ge::Tensor thetaTensor(thetaDesc);
    auto theta = ge::op::Data("theta").set_attr_index(0);
    if (thetaTensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(thetaData)), sizeof(thetaData)) !=
            ge::SUCCESS ||
        theta.update_input_desc_x(thetaDesc) != ge::SUCCESS || theta.update_output_desc_y(thetaDesc) != ge::SUCCESS ||
        graph.AddOp(theta) != ge::SUCCESS) {
        return false;
    }

    const int32_t outputSizeData[] = {1, 1, 1, 2};
    ge::TensorDesc outputSizeDesc(ge::Shape(std::vector<int64_t>{4}), ge::FORMAT_ND, ge::DT_INT32);
    outputSizeDesc.SetRealDimCnt(1);
    outputSizeDesc.SetPlacement(ge::kPlacementHost);
    ge::Tensor outputSizeTensor(outputSizeDesc);
    auto outputSize = ge::op::Data("output_size").set_attr_index(1);
    if (outputSizeTensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(outputSizeData)),
                                 sizeof(outputSizeData)) != ge::SUCCESS ||
        outputSize.update_input_desc_x(outputSizeDesc) != ge::SUCCESS ||
        outputSize.update_output_desc_y(outputSizeDesc) != ge::SUCCESS || graph.AddOp(outputSize) != ge::SUCCESS) {
        return false;
    }

    auto op = ge::op::AffineGrid("affine_grid")
                  .set_input_theta(theta)
                  .set_input_output_size(outputSize)
                  .set_attr_align_corners(false);
    const ge::TensorDesc outputDesc(ge::Shape(std::vector<int64_t>{1, 1, 2, 2}), ge::FORMAT_ND, ge::DT_FLOAT);
    if (op.update_output_desc_y(outputDesc) != ge::SUCCESS) {
        return false;
    }
    graph.SetInputs({theta, outputSize})
        .SetOutputs(std::vector<std::pair<ge::Operator, std::vector<size_t>>>{{op, {0}}});

    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(0, graph) != ge::SUCCESS ||
        session.RunGraph(0, {thetaTensor, outputSizeTensor}, outputs) != ge::SUCCESS || outputs.size() != 1) {
        return false;
    }
    const float expected[] = {-0.5F, 0, 0.5F, 0};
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
    const bool passed = RunAffineGrid();
    if (!passed) {
        const auto error = ge::GEGetErrorMsgV2();
        std::cerr << "AffineGrid example failed. " << (error.GetString() ? error.GetString() : "") << std::endl;
    }
    return ge::GEFinalize() == ge::SUCCESS && passed ? 0 : 1;
}
