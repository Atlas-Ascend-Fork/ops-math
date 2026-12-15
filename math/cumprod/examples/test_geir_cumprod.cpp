/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// GEIR（图模式）端到端测试：Cumprod四模式（exclusive/reverse组合）在Ascend950上
// 走PyPTO Pro AICore kernel，fp32逐位对齐CPU golden。
//
// 编译（路径按实际安装调整；Cumprod proto来自内置selection_ops.h，Data来自array_ops.h）：
//   G=$ASCEND_TOOLKIT_HOME/x86_64-linux/include
//   g++ -O2 -std=c++17 test_geir_cumprod.cpp -o t \
//       -I$G -I$G/ge -I$G/graph -I$ASCEND_OPP_PATH/built-in/op_graph/inc \
//       -L$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib/linux/x86_64 -lge_runner \
//       -L$ASCEND_TOOLKIT_HOME/lib64 -lascendcl
//   source <VENDORS>/custom_math/bin/set_env.bash && ./t

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "array_ops.h"
#include "ge_api.h"
#include "ge_api_types.h"
#include "ge_error_codes.h"
#include "ge_ir_build.h"
#include "graph.h"
#include "selection_ops.h"
#include "tensor.h"
#include "types.h"

#define FAILED -1
#define SUCCESS 0

using ge::AscendString;
using ge::DataType;
using ge::DT_FLOAT;
using ge::DT_INT32;
using ge::FORMAT_ND;
using ge::Graph;
using ge::Operator;
using ge::Session;
using ge::Status;
using ge::Tensor;
using ge::TensorDesc;
using std::map;
using std::string;
using std::vector;

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

template <typename T>
static int32_t GenTensor(const vector<int64_t>& shape, const vector<T>& values, DataType dataType, Tensor& tensor)
{
    size_t elementCount = 1;
    for (int64_t dim : shape) {
        elementCount *= static_cast<size_t>(dim);
    }
    if (values.size() != elementCount) {
        return FAILED;
    }
    TensorDesc desc(ge::Shape(shape), FORMAT_ND, dataType);
    desc.SetPlacement(ge::kPlacementHost);
    desc.SetFormat(FORMAT_ND);
    desc.SetRealDimCnt(shape.size());
    tensor = Tensor(desc, reinterpret_cast<const uint8_t*>(values.data()), values.size() * sizeof(T));
    return SUCCESS;
}

// CPU golden：fp32顺序折叠，四模式（与kernel及TF的乘法结合顺序逐位一致）
static vector<float> GoldenCumprod(const vector<float>& x, const vector<int64_t>& shape, int64_t axis, bool exclusive,
                                   bool reverse)
{
    if (axis < 0) {
        axis += static_cast<int64_t>(shape.size());
    }
    int64_t outer = 1, red = 1, inner = 1;
    for (int64_t i = 0; i < axis; i++) {
        outer *= shape[i];
    }
    red = shape[axis];
    for (size_t i = axis + 1; i < shape.size(); i++) {
        inner *= shape[i];
    }
    vector<float> y(x.size());
    for (int64_t o = 0; o < outer; o++) {
        for (int64_t i = 0; i < inner; i++) {
            float acc = 1.0f;
            const int64_t n = red;
            for (int64_t s = 0; s < n; s++) {
                // 正向：位置从头到尾；反向：从尾到头（首个乘因子为x[n-1]，与TF一致）
                const int64_t r = reverse ? (n - 1 - s) : s;
                const int64_t idx = (o * red + r) * inner + i;
                if (exclusive) {
                    y[idx] = acc;
                    acc = acc * x[idx];
                } else {
                    acc = acc * x[idx];
                    y[idx] = acc;
                }
            }
        }
    }
    return y;
}

// 运行一个图：shape x axis x (exclusive, reverse)，与golden逐位比对
static int RunCase(const vector<int64_t>& xShape, int32_t axisValue, bool exclusive, bool reverse,
                   vector<float>& hostData, uint32_t& graphIdSeed, Session* session)
{
    Graph graph("cumprod_ge_" + std::to_string(graphIdSeed));
    vector<Tensor> input;
    vector<Operator> inputs;
    vector<Operator> outputs;

    auto op = ge::op::Cumprod("cumprod_op");
    auto x = ge::op::Data("x").set_attr_index(0);
    TensorDesc xDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_ND);
    Tensor xTensor;
    CHECK_RET(GenTensor(xShape, hostData, DT_FLOAT, xTensor) == SUCCESS, return FAILED);
    x.update_input_desc_x(xDesc);
    x.update_output_desc_y(xDesc);
    graph.AddOp(x);
    input.push_back(xTensor);
    inputs.push_back(x);
    op.set_input_x(x);

    auto axis = ge::op::Data("axis").set_attr_index(1);
    TensorDesc axisDesc(ge::Shape({1}), FORMAT_ND, DT_INT32);
    axisDesc.SetPlacement(ge::kPlacementHost);
    axisDesc.SetFormat(FORMAT_ND);
    Tensor axisTensor;
    CHECK_RET(GenTensor({1}, vector<int32_t>{axisValue}, DT_INT32, axisTensor) == SUCCESS, return FAILED);
    axis.update_input_desc_x(axisDesc);
    axis.update_output_desc_y(axisDesc);
    graph.AddOp(axis);
    input.push_back(axisTensor);
    inputs.push_back(axis);
    op.set_input_axis(axis);

    op.set_attr_exclusive(exclusive);
    op.set_attr_reverse(reverse);
    TensorDesc yDesc(ge::Shape(xShape), FORMAT_ND, DT_FLOAT);
    op.update_output_desc_y(yDesc);
    outputs.push_back(op);

    graph.SetInputs(inputs).SetOutputs(outputs);
    map<AscendString, AscendString> graphOptions;
    Status ret = session->AddGraph(graphIdSeed, graph, graphOptions);
    CHECK_RET(ret == SUCCESS, printf("%s - ERROR - AddGraph failed: %u\n", GetTime().c_str(), ret); return FAILED);

    vector<Tensor> output;
    ret = session->RunGraph(graphIdSeed, input, output);
    CHECK_RET(ret == SUCCESS, printf("%s - ERROR - RunGraph failed: %u\n", GetTime().c_str(), ret); return FAILED);
    CHECK_RET(output.size() == 1, return FAILED);
    session->RemoveGraph(graphIdSeed);
    graphIdSeed++;

    const uint8_t* data = output[0].GetData();
    int64_t elementCount = output[0].GetTensorDesc().GetShape().GetShapeSize();
    const float* result = reinterpret_cast<const float*>(data);
    auto golden = GoldenCumprod(hostData, xShape, axisValue, exclusive, reverse);

    int failCount = 0;
    for (int64_t i = 0; i < elementCount; ++i) {
        if (result[i] != golden[i]) { // fp32逐位
            failCount++;
        }
    }
    printf("  shape=[");
    for (auto d : xShape) {
        printf("%ld,", d);
    }
    printf("] axis=%d %s/%s exact=%s (%ld/%ld match)\n", axisValue, exclusive ? "excl" : "incl",
           reverse ? "rev" : "fwd", failCount == 0 ? "PASS" : "FAIL", static_cast<long>(elementCount - failCount),
           static_cast<long>(elementCount));
    return failCount == 0 ? SUCCESS : FAILED;
}

int main()
{
    printf("%s - INFO - GE initialize\n", GetTime().c_str());
    map<AscendString, AscendString> globalOptions = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(globalOptions);
    CHECK_RET(ret == SUCCESS, printf("GEInitialize failed: %u\n", ret); return FAILED);

    map<AscendString, AscendString> buildOptions;
    Session* session = new Session(buildOptions);
    CHECK_RET(session != nullptr, ge::GEFinalize(); return FAILED);

    uint32_t graphId = 100;
    int failed = 0;
    srand(42);

    struct CaseDef {
        vector<int64_t> shape;
        int32_t axis;
    };
    const vector<CaseDef> cases = {
        {{2, 4}, 1},    // B流短轴
        {{2, 3, 4}, 1}, // A流
        {{3, 1000}, 1}, // B流多chunk + 尾行
        {{2, 4}, -1},   // 负索引
    };

    for (const auto& c : cases) {
        int64_t n = 1;
        for (auto d : c.shape) {
            n *= d;
        }
        vector<float> host(n);
        for (int64_t i = 0; i < n; i++) {
            host[i] = (rand() / static_cast<float>(RAND_MAX)) * 0.5f + 0.5f;
        }
        for (int mode = 0; mode < 4; mode++) {
            const bool exclusive = (mode & 1) != 0;
            const bool reverse = (mode & 2) != 0;
            failed += RunCase(c.shape, c.axis, exclusive, reverse, host, graphId, session) == SUCCESS ? 0 : 1;
        }
    }

    delete session;
    ge::GEFinalize();
    printf("GEIR %s\n", failed == 0 ? "ALL PASS" : "FAILED");
    return failed;
}
