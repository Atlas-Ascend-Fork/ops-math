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
 * \file test_geir_drop_out_do_mask.cpp
 * \brief DropOutDoMask graph-mode example.
 */

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "graph/graph.h"
#include "graph/operator.h"
#include "graph/operator_factory.h"
#include "graph/operator_reg.h"
#include "graph/tensor.h"
#include "graph/types.h"
#include "graph/ge_error_codes.h"
#include "ge/ge_api.h"
#include "ge/ge_api_types.h"
#include "ge/ge_ir_build.h"

#include "../op_graph/drop_out_do_mask_proto.h"

namespace {
constexpr int64_t kRow = 4;
constexpr int64_t kCol = 2;
constexpr int64_t kElemNum = kRow * kCol;
// bit mask is uint8 and must be aligned: align(kElemNum, 128) / 8 = 16
constexpr int64_t kMaskBytes = 16;
constexpr uint8_t kMaskValue = 0xAA;
constexpr float kKeepProb = 0.5f;
} // namespace

// Create a generic Data node holding one graph input tensor.
ge::Operator MakeDataNode(const char* name, int64_t index, const ge::TensorDesc& desc)
{
    ge::Operator data = ge::OperatorFactory::CreateOperator(name, "Data");
    data.SetAttr("index", index);
    data.UpdateOutputDesc("y", desc);
    return data;
}

// Run the graph and verify the output. The session is a local object, so it is always
// destroyed before this function returns, that is, before the caller calls GEFinalize.
int RunGraphAndCheck(const std::map<ge::AscendString, ge::AscendString>& options, const ge::Graph& graph,
                     const std::vector<ge::Tensor>& inputs)
{
    ge::Session session(options);
    uint32_t graphId = 0;
    ge::Status ret = session.AddGraph(graphId, graph, options);
    if (ret != ge::SUCCESS) {
        std::cerr << "AddGraph failed, ret = " << ret << std::endl;
        return -1;
    }

    std::vector<ge::Tensor> outputs;
    ret = session.RunGraph(graphId, inputs, outputs);
    if (ret != ge::SUCCESS) {
        std::cerr << "RunGraph failed, ret = " << ret << std::endl;
        return -1;
    }

    if (outputs.empty()) {
        std::cerr << "RunGraph returned empty output" << std::endl;
        return -1;
    }
    const ge::TensorDesc outDesc = outputs[0].GetTensorDesc();
    const int64_t outSize = outDesc.GetShape().GetShapeSize();
    if (outSize != kElemNum) {
        std::cerr << "unexpected output size: " << outSize << std::endl;
        return -1;
    }
    const float* outData = reinterpret_cast<const float*>(outputs[0].GetData());
    for (int64_t i = 0; i < outSize; ++i) {
        std::cout << "result[" << i << "] is: " << outData[i] << std::endl;
    }
    return 0;
}

int main()
{
    // 1. GEInitialize: initialize the graph engine.
    std::map<ge::AscendString, ge::AscendString> options = {
        {"ge.exec.deviceId", "0"},
        {"ge.graphRunMode", "1"},
    };
    ge::Status ret = ge::GEInitialize(options);
    if (ret != ge::SUCCESS) {
        std::cerr << "GEInitialize failed, ret = " << ret << std::endl;
        return -1;
    }

    // 2. Build graph: three inputs (x, mask, keep_prob) and one output (y).
    ge::Graph graph("drop_out_do_mask_graph");

    ge::TensorDesc xDesc(ge::Shape({kRow, kCol}), ge::FORMAT_ND, ge::DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetRealDimCnt(2);
    ge::TensorDesc maskDesc(ge::Shape({kMaskBytes}), ge::FORMAT_ND, ge::DT_UINT8);
    maskDesc.SetPlacement(ge::kPlacementHost);
    maskDesc.SetRealDimCnt(1);
    ge::TensorDesc probDesc(ge::Shape({1}), ge::FORMAT_ND, ge::DT_FLOAT);
    probDesc.SetPlacement(ge::kPlacementHost);
    probDesc.SetRealDimCnt(1);
    ge::TensorDesc yDesc(ge::Shape({kRow, kCol}), ge::FORMAT_ND, ge::DT_FLOAT);
    yDesc.SetPlacement(ge::kPlacementHost);
    yDesc.SetRealDimCnt(2);

    ge::Operator dataX = MakeDataNode("data_x", 0, xDesc);
    ge::Operator dataMask = MakeDataNode("data_mask", 1, maskDesc);
    ge::Operator dataProb = MakeDataNode("data_keep_prob", 2, probDesc);

    ge::op::DropOutDoMask dropout("drop_out_do_mask");
    dropout.set_input_x(dataX);
    dropout.set_input_mask(dataMask);
    dropout.set_input_keep_prob(dataProb);
    dropout.update_output_desc_y(yDesc);

    graph.AddOp(dataX);
    graph.AddOp(dataMask);
    graph.AddOp(dataProb);
    graph.AddOp(dropout);
    graph.SetInputs({dataX, dataMask, dataProb}).SetOutputs({dropout});

    // 3. Prepare input dataset (row-major x, bit mask stored as uint8, keep_prob scalar).
    std::vector<float> xHost(kElemNum);
    for (int64_t i = 0; i < kElemNum; ++i) {
        xHost[i] = static_cast<float>(i);
    }
    std::vector<uint8_t> maskHost(kMaskBytes, kMaskValue);
    std::vector<float> probHost{kKeepProb};

    ge::Tensor xTensor(xDesc, reinterpret_cast<uint8_t*>(xHost.data()), xHost.size() * sizeof(float));
    ge::Tensor maskTensor(maskDesc, maskHost.data(), maskHost.size());
    ge::Tensor probTensor(probDesc, reinterpret_cast<uint8_t*>(probHost.data()), probHost.size() * sizeof(float));
    std::vector<ge::Tensor> inputs{xTensor, maskTensor, probTensor};

    // 4. AddGraph + RunGraph and verify the output. RunGraphAndCheck returns only after
    //    its session is destroyed, so the session is always destroyed before GEFinalize below.
    const int runStatus = RunGraphAndCheck(options, graph, inputs);

    // 5. GEFinalize: release graph engine resources after the session is destroyed.
    ret = ge::GEFinalize();
    if (ret != ge::SUCCESS) {
        std::cerr << "GEFinalize failed, ret = " << ret << std::endl;
        return -1;
    }
    return runStatus;
}
