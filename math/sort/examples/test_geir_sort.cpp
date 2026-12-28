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
#include "../op_graph/sort_proto.h"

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

bool RunSort()
{
    ge::Graph graph("sort_graph");
    const int64_t xData[] = {4, 2, 1, 3};
    ge::TensorDesc xDesc(ge::Shape(std::vector<int64_t>{2, 2}), ge::FORMAT_ND, ge::DT_INT64);
    xDesc.SetRealDimCnt(2);
    xDesc.SetPlacement(ge::kPlacementHost);
    ge::Tensor xTensor(xDesc);
    auto x = ge::op::Data("x").set_attr_index(0);
    if (xTensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(xData)), sizeof(xData)) != ge::SUCCESS ||
        x.update_input_desc_x(xDesc) != ge::SUCCESS || x.update_output_desc_y(xDesc) != ge::SUCCESS ||
        graph.AddOp(x) != ge::SUCCESS) {
        return false;
    }

    auto op = ge::op::Sort("sort").set_input_x(x).set_attr_axis(0).set_attr_descending(false).set_attr_stable(true);
    const ge::TensorDesc outputValuesDesc(ge::Shape(std::vector<int64_t>{2, 2}), ge::FORMAT_ND, ge::DT_INT64);
    const ge::TensorDesc outputIndicesDesc(ge::Shape(std::vector<int64_t>{2, 2}), ge::FORMAT_ND, ge::DT_INT32);
    if (op.update_output_desc_y1(outputValuesDesc) != ge::SUCCESS ||
        op.update_output_desc_y2(outputIndicesDesc) != ge::SUCCESS) {
        return false;
    }
    graph.SetInputs({x}).SetOutputs(std::vector<std::pair<ge::Operator, std::vector<size_t>>>{{op, {0, 1}}});

    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(0, graph) != ge::SUCCESS || session.RunGraph(0, {xTensor}, outputs) != ge::SUCCESS ||
        outputs.size() != 2) {
        return false;
    }
    const int64_t expectedValues[] = {1, 2, 4, 3};
    const int32_t expectedIndices[] = {1, 0, 0, 1};
    return CheckOutput(outputs[0], outputValuesDesc, expectedValues, 0) &&
           CheckOutput(outputs[1], outputIndicesDesc, expectedIndices, 1);
}
} // namespace

int main()
{
    std::map<ge::AscendString, ge::AscendString> options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    if (ge::GEInitialize(options) != ge::SUCCESS) {
        std::cerr << "GEInitialize failed" << std::endl;
        return 1;
    }
    const bool passed = RunSort();
    if (!passed) {
        const auto error = ge::GEGetErrorMsgV2();
        std::cerr << "Sort example failed. " << (error.GetString() ? error.GetString() : "") << std::endl;
    }
    return ge::GEFinalize() == ge::SUCCESS && passed ? 0 : 1;
}
