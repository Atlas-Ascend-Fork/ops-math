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
#include <complex>
#include <cstdint>
#include <iostream>
#include <map>
#include <vector>
#include "ge_api.h"
#include "../../../ge/data/op_graph/data_proto.h"
#include "../op_graph/stft_proto.h"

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

bool RunSTFT()
{
    ge::Graph graph("stft_graph");
    const std::complex<double> xData[] = {1, 0, 0, 0};
    ge::TensorDesc xDesc(ge::Shape(std::vector<int64_t>{4}), ge::FORMAT_ND, ge::DT_COMPLEX128);
    xDesc.SetRealDimCnt(1);
    xDesc.SetPlacement(ge::kPlacementHost);
    ge::Tensor xTensor(xDesc);
    auto x = ge::op::Data("x").set_attr_index(0);
    if (xTensor.SetData(static_cast<const uint8_t*>(static_cast<const void*>(xData)), sizeof(xData)) != ge::SUCCESS ||
        x.update_input_desc_x(xDesc) != ge::SUCCESS || x.update_output_desc_y(xDesc) != ge::SUCCESS ||
        graph.AddOp(x) != ge::SUCCESS) {
        return false;
    }

    auto op = ge::op::STFT("stft")
                  .set_input_x(x)
                  .set_attr_n_fft(4)
                  .set_attr_hop_length(1)
                  .set_attr_win_length(4)
                  .set_attr_onesided(false)
                  .set_attr_return_complex(true);
    const ge::TensorDesc outputDesc(ge::Shape(std::vector<int64_t>{4, 1}), ge::FORMAT_ND, ge::DT_COMPLEX128);
    if (op.update_output_desc_y(outputDesc) != ge::SUCCESS) {
        return false;
    }
    graph.SetInputs({x}).SetOutputs(std::vector<std::pair<ge::Operator, std::vector<size_t>>>{{op, {0}}});

    std::map<ge::AscendString, ge::AscendString> options;
    ge::Session session(options);
    std::vector<ge::Tensor> outputs;
    if (session.AddGraph(0, graph) != ge::SUCCESS || session.RunGraph(0, {xTensor}, outputs) != ge::SUCCESS ||
        outputs.size() != 1) {
        return false;
    }
    const std::complex<double> expected[] = {1, 1, 1, 1};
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
    const bool passed = RunSTFT();
    if (!passed) {
        const auto error = ge::GEGetErrorMsgV2();
        std::cerr << "STFT example failed. " << (error.GetString() ? error.GetString() : "") << std::endl;
    }
    return ge::GEFinalize() == ge::SUCCESS && passed ? 0 : 1;
}
