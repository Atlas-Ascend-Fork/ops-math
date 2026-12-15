/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * MaskedScale GE IR 调用示例
 *
 * 演示通过 GE IR 图模式调用 MaskedScale 算子：
 * 1. ge::GEInitialize() 初始化（graphRunMode=1，deviceId=0）
 * 2. 构建 Data(x), Data(mask) -> MaskedScale -> y 计算图
 * 3. ge::Session AddGraph + RunGraph 执行（加载自定义 Ascend C kernel）
 * 4. 读取输出张量并与 CPU golden 逐元素比对
 * 5. ge::GEFinalize() 资源释放
 *
 * 算子语义：
 *   y = x * mask * value，逐元素掩码缩放：mask 为 0 处输出 0，mask 非零处按 mask 值与属性 value 缩放。
 *
 * 覆盖：
 *   Test 1 - FP32 x + FP32 mask（0/1），输出 [2,4]
 *   Test 2 - FP32 x + INT8 mask（0/1/2，验证非 0/1 掩码同样按乘法语义参与缩放），输出 [2,4]
 *
 * 编译运行：bash build.sh --run_example masked_scale graph --soc=ascend960dt
 *   ⚠ GE IR 执行触发 TBE 动态编译，需环境已配置可用的 Python。
 */

#include <iostream>
#include <cstdio>
#include <ctime>
#include <stdint.h>
#include <vector>
#include <string>
#include <map>
#include <cmath>

#include "graph.h"
#include "types.h"
#include "tensor.h"
#include "ge_error_codes.h"
#include "ge_api_types.h"
#include "ge_api.h"
#include "array_ops.h"
#include "ge_ir_build.h"

#include "../op_graph/masked_scale_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

static int64_t NumElements(const vector<int64_t>& shape)
{
    int64_t n = 1;
    for (auto d : shape) {
        n *= d;
    }
    return n;
}

static string ShapeToString(const vector<int64_t>& shape)
{
    string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            result += ",";
        }
        result += std::to_string(shape[i]);
    }
    result += "]";
    return result;
}

// ---- dtype 映射
static DataType GeDataTypeOf(float) { return DT_FLOAT; }

static DataType GeDataTypeOf(int32_t) { return DT_INT32; }

static DataType GeDataTypeOf(int8_t) { return DT_INT8; }

static DataType GeDataTypeOf(uint8_t) { return DT_BOOL; }

static DataType GeOutDataTypeOf(float) { return DT_FLOAT; }

static DataType GeOutDataTypeOf(int32_t) { return DT_INT32; }

static DataType GeOutDataTypeOf(uint8_t) { return DT_BOOL; }

static vector<float> MakeAData(float, int64_t n)
{
    vector<float> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        data[static_cast<size_t>(i)] = static_cast<float>((i * 7 % 17) - 8) * 0.25f;
    }
    return data;
}

static vector<float> MakeBData(float, int64_t n)
{
    const float kMask[8] = {1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f};
    vector<float> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        data[static_cast<size_t>(i)] = kMask[i % 8];
    }
    return data;
}

static vector<int8_t> MakeBData(int8_t, int64_t n)
{
    const int8_t kMask[8] = {1, 0, 2, 1, 0, 1, 0, 1};
    vector<int8_t> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        data[static_cast<size_t>(i)] = kMask[i % 8];
    }
    return data;
}

// ---- 结果比对：浮点用容差，整型/布尔精确相等
static bool ValueMatch(float got, float exp)
{
    const float rtol = 1e-5f;
    const float atol = 1e-6f;
    return std::isfinite(got) && std::fabs(got - exp) <= atol + rtol * std::fabs(exp);
}

static bool ValueMatch(int32_t got, int32_t exp) { return got == exp; }

static bool ValueMatch(uint8_t got, uint8_t exp) { return got == exp; }

static vector<float> ComputeGolden(const vector<float>& x, const vector<float>& mask)
{
    // 与属性保持一致：value = 2.5；y = x * mask * value
    const float kScale = 2.5f;
    vector<float> golden(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        golden[i] = x[i] * mask[i] * kScale;
    }
    return golden;
}

static vector<float> ComputeGolden(const vector<float>& x, const vector<int8_t>& mask)
{
    const float kScale = 2.5f;
    vector<float> golden(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        golden[i] = x[i] * static_cast<float>(mask[i]) * kScale;
    }
    return golden;
}

// 构建 MaskedScale 计算图：Data(a), Data(b) -> MaskedScale -> y
template <typename T1, typename T2, typename OutT>
static int CreateGraph(DataType d1, DataType d2, DataType outDtype, const vector<int64_t>& tensorShape,
                       const vector<int64_t>& outShape, vector<ge::Tensor>& input, vector<Operator>& inputs,
                       vector<Operator>& outputs, Graph& graph)
{
    int64_t n = NumElements(tensorShape);

    // ---- 输入 a（Data 占位）
    auto dataA = op::Data("a");
    dataA.set_attr_index(0);
    TensorDesc aDesc(ge::Shape(tensorShape), FORMAT_ND, d1);
    aDesc.SetPlacement(ge::kPlacementHost);
    aDesc.SetFormat(FORMAT_ND);
    aDesc.SetRealDimCnt(tensorShape.size());
    dataA.update_input_desc_x(aDesc);
    dataA.update_output_desc_y(aDesc);

    vector<T1> hA = MakeAData(T1{}, n);
    uint32_t aLen = static_cast<uint32_t>(n) * sizeof(T1);
    Tensor aTensor(aDesc, reinterpret_cast<uint8_t*>(hA.data()), aLen);
    input.push_back(aTensor);
    graph.AddOp(dataA);
    inputs.push_back(dataA);

    // ---- 输入 b（Data 占位）
    auto dataB = op::Data("b");
    dataB.set_attr_index(1);
    TensorDesc bDesc(ge::Shape(tensorShape), FORMAT_ND, d2);
    bDesc.SetPlacement(ge::kPlacementHost);
    bDesc.SetFormat(FORMAT_ND);
    bDesc.SetRealDimCnt(tensorShape.size());
    dataB.update_input_desc_x(bDesc);
    dataB.update_output_desc_y(bDesc);

    vector<T2> hB = MakeBData(T2{}, n);
    uint32_t bLen = static_cast<uint32_t>(n) * sizeof(T2);
    Tensor bTensor(bDesc, reinterpret_cast<uint8_t*>(hB.data()), bLen);
    input.push_back(bTensor);
    graph.AddOp(dataB);
    inputs.push_back(dataB);

    // ---- MaskedScale 节点
    auto opNode = op::MaskedScale("masked_scale_0");
    opNode.set_input_x(dataA);
    opNode.update_input_desc_x(aDesc);
    opNode.set_input_mask(dataB);
    opNode.update_input_desc_mask(bDesc);
    opNode.set_attr_value(2.5f);
    TensorDesc yDesc(ge::Shape(outShape), FORMAT_ND, outDtype);
    yDesc.SetFormat(FORMAT_ND);
    opNode.update_output_desc_y(yDesc);

    graph.AddOp(opNode);
    outputs.push_back(opNode);

    return SUCCESS;
}

// 单个测试用例
template <typename T1, typename T2, typename OutT>
static int RunTestCase(const char* testName, const vector<int64_t>& tensorShape, uint32_t graph_id)
{
    const vector<int64_t>& outShape = tensorShape;
    const int64_t n = NumElements(tensorShape);

    Graph graph(testName);
    vector<ge::Tensor> input;
    vector<Operator> inputs{};
    vector<Operator> outputs{};

    int ret = CreateGraph<T1, T2, OutT>(GeDataTypeOf(T1{}), GeDataTypeOf(T2{}), GeOutDataTypeOf(OutT{}), tensorShape,
                                        outShape, input, inputs, outputs, graph);
    if (ret != SUCCESS) {
        printf("%s - ERROR - Create graph failed\n", GetTime().c_str());
        return FAILED;
    }

    if (!inputs.empty() && !outputs.empty()) {
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    map<AscendString, AscendString> build_options = {};
    ge::Session* session = new Session(build_options);
    if (session == nullptr) {
        printf("%s - ERROR - Create session failed\n", GetTime().c_str());
        return FAILED;
    }

    map<AscendString, AscendString> graph_options = {};
    ret = session->AddGraph(graph_id, graph, graph_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - AddGraph failed\n", GetTime().c_str());
        delete session;
        return FAILED;
    }

    printf("%s - INFO - Run graph: %s\n", GetTime().c_str(), testName);
    vector<ge::Tensor> output;
    ret = session->RunGraph(graph_id, input, output);
    if (ret != SUCCESS) {
        printf("%s - ERROR - RunGraph failed\n", GetTime().c_str());
        ge::AscendString error_msg = ge::GEGetErrorMsgV2();
        std::cout << "Error: " << error_msg.GetString() << std::endl;
        delete session;
        return FAILED;
    }
    printf("%s - INFO - RunGraph success\n", GetTime().c_str());

    // ---- 结果验证
    bool passed = true;
    if (output.size() != 1) {
        printf("%s - ERROR - Expected exactly one output, got %zu\n", GetTime().c_str(), output.size());
        passed = false;
    } else {
        vector<T1> hA = MakeAData(T1{}, n);
        vector<T2> hB = MakeBData(T2{}, n);
        vector<OutT> hGolden = ComputeGolden(hA, hB);

        const TensorDesc outputDesc = output[0].GetTensorDesc();
        const ge::Shape outputShape = outputDesc.GetShape();
        if (outputDesc.GetDataType() != GeOutDataTypeOf(OutT{})) {
            printf("%s - ERROR - Output dtype mismatch\n", GetTime().c_str());
            passed = false;
        }
        if (outputShape.GetDimNum() != outShape.size()) {
            printf("%s - ERROR - Output rank mismatch: expected %zu, got %zu\n", GetTime().c_str(), outShape.size(),
                   outputShape.GetDimNum());
            passed = false;
        } else {
            for (size_t i = 0; i < outShape.size(); ++i) {
                if (outputShape.GetDim(i) != outShape[i]) {
                    printf("%s - ERROR - Output dim %zu mismatch: expected %ld, got %ld\n", GetTime().c_str(), i,
                           outShape[i], outputShape.GetDim(i));
                    passed = false;
                }
            }
        }

        const int64_t outRealNum = outputShape.GetShapeSize();
        if (outRealNum != n) {
            printf("%s - ERROR - Output element count mismatch: expected %ld, got %ld\n", GetTime().c_str(), n,
                   outRealNum);
            passed = false;
        }
        const size_t expectedBytes = static_cast<size_t>(n) * sizeof(OutT);
        const OutT* outData = reinterpret_cast<const OutT*>(output[0].GetData());
        if (outData == nullptr || output[0].GetSize() != expectedBytes) {
            printf("%s - ERROR - Output buffer mismatch: expected %zu bytes, got %zu\n", GetTime().c_str(),
                   expectedBytes, output[0].GetSize());
            passed = false;
        }

        std::cout << "--- " << testName << ": input " << ShapeToString(tensorShape) << " -> output "
                  << ShapeToString(outShape) << " ---" << std::endl;
        std::cout << "  output shape size = " << outRealNum << std::endl;

        if (passed && outData != nullptr && outRealNum == n) {
            for (int64_t i = 0; i < n; ++i) {
                bool ok = ValueMatch(outData[i], hGolden[static_cast<size_t>(i)]);
                if (!ok) {
                    passed = false;
                }
                std::cout << "  out[" << i << "]=" << outData[i] << " (expected " << hGolden[static_cast<size_t>(i)]
                          << ")" << (ok ? " OK" : " FAIL") << std::endl;
            }
        }
    }

    if (passed) {
        std::cout << "Shape, dtype and values PASSED for " << ShapeToString(outShape) << std::endl;
    }
    std::cout << (passed ? "[PASS]" : "[FAIL]") << " " << testName << std::endl << std::endl;
    delete session;
    return passed ? SUCCESS : FAILED;
}

int main(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    printf("%s - INFO - Start to initialize ge\n", GetTime().c_str());
    map<AscendString, AscendString> global_options = {{"ge.exec.deviceId", "0"}, {"ge.graphRunMode", "1"}};
    Status ret = ge::GEInitialize(global_options);
    if (ret != SUCCESS) {
        printf("%s - ERROR - Initialize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - Initialize ge success\n", GetTime().c_str());

    std::cout << "=== MaskedScale GE IR Test ===" << std::endl << std::endl;

    int r1 = RunTestCase<float, float, float>("GEIR_Test1_float_mask_float", {2, 4}, 0);
    int r2 = RunTestCase<float, int8_t, float>("GEIR_Test2_float_mask_int8", {2, 4}, 1);

    printf("%s - INFO - Finalize ge\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - Finalize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - Finalize ge success\n", GetTime().c_str());

    const bool allPassed = (r1 == SUCCESS && r2 == SUCCESS);
    std::cout << (allPassed ? "[PASS] All GE IR tests passed." : "[FAIL] Some GE IR tests failed.") << std::endl;
    if (allPassed) {
        std::cout << "MaskedScale static GEIR verification PASSED" << std::endl;
    }

    return allPassed ? SUCCESS : FAILED;
}
