/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Diag GE IR 调用示例
 *
 * 演示通过 GE IR 图模式调用 Diag 算子：
 * 1. ge::GEInitialize() 初始化（graphRunMode=1，deviceId=0）
 * 2. 构建 Data(x) -> Diag 计算图
 * 3. ge::Session AddGraph + RunGraph 执行（加载自定义 Ascend C kernel）
 * 4. 读取输出张量并与 CPU golden 逐元素比对
 * 5. ge::GEFinalize() 资源释放
 *
 * 算子语义：
 *   输入 x 的 rank 为 k（1 <= k <= 4），输出 y 的 shape 为 x 的 shape 重复两次（rank 2k）。
 *   将 x 按内存展平视为长度 n 的一维向量，y[i0,...,ik-1, i0,...,ik-1] = x[i0,...,ik-1]，
 *   即展平后 y[r * n + c] = (r == c) ? x[r] : 0，其余元素为 0。
 *
 * 覆盖：
 *   Test 1 - FP32, 1D 输入 [8]，输出 [8,8]（基础对角矩阵场景）
 *   Test 2 - FP32, 2D 输入 [2,3]，输出 [2,3,2,3]（高维输入，验证输出 shape 为输入 shape 复制两次）
 *   Test 3 - INT32, 1D 输入 [12]，输出 [12,12]（整型数据类型覆盖）
 *
 * 编译运行：bash build.sh --run_example diag graph --soc=ascend950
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

#include "../op_graph/diag_proto.h"

#define FAILED -1
#define SUCCESS 0

using namespace ge;
using std::map;
using std::string;
using std::vector;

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

static string GetTime()
{
    time_t timep;
    time(&timep);
    char tmp[64];
    strftime(tmp, sizeof(tmp), "%Y-%m-%d %H:%M:%S,000", localtime(&timep));
    return tmp;
}

// ---- dtype 映射与测试数据生成
static DataType GeDataTypeOf(float) { return DT_FLOAT; }

static DataType GeDataTypeOf(int32_t) { return DT_INT32; }

static vector<float> MakeInputData(float, int64_t n)
{
    vector<float> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        data[static_cast<size_t>(i)] = static_cast<float>((i * 7 % 17) - 8) * 0.25f;
    }
    return data;
}

static vector<int32_t> MakeInputData(int32_t, int64_t n)
{
    vector<int32_t> data(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        data[static_cast<size_t>(i)] = static_cast<int32_t>((i * 5 % 23) - 11);
    }
    return data;
}

// ---- 结果比对：浮点用容差，整型精确相等
static bool ValueMatch(float got, float exp)
{
    const float rtol = 1e-5f;
    const float atol = 1e-6f;
    return std::isfinite(got) && std::fabs(got - exp) <= atol + rtol * std::fabs(exp);
}

static bool ValueMatch(int32_t got, int32_t exp) { return got == exp; }

// ---- CPU golden：y 展平后 y[r * n + c] = (r == c) ? x[r] : 0
template <typename T>
static vector<T> ComputeGolden(const vector<T>& x, int64_t n)
{
    vector<T> golden(static_cast<size_t>(n * n), static_cast<T>(0));
    for (int64_t r = 0; r < n; ++r) {
        golden[static_cast<size_t>(r * n + r)] = x[static_cast<size_t>(r)];
    }
    return golden;
}

// 构建 Diag 计算图：Data(x) -> Diag -> y
template <typename T>
static int CreateGraph(DataType inDtype, const vector<int64_t>& tensorShape, const vector<int64_t>& outShape,
                       vector<ge::Tensor>& input, vector<Operator>& inputs, vector<Operator>& outputs, Graph& graph)
{
    int64_t n = 1;
    for (auto d : tensorShape) {
        n *= d;
    }

    // ---- 输入 x（Data 占位）
    auto dataX = op::Data("x");
    dataX.set_attr_index(0);
    TensorDesc xDesc(ge::Shape(tensorShape), FORMAT_ND, inDtype);
    xDesc.SetPlacement(ge::kPlacementHost);
    xDesc.SetFormat(FORMAT_ND);
    xDesc.SetRealDimCnt(tensorShape.size());
    dataX.update_input_desc_x(xDesc);
    dataX.update_output_desc_y(xDesc);

    vector<T> hX = MakeInputData(T{}, n);
    uint32_t dataLen = static_cast<uint32_t>(n) * sizeof(T);
    Tensor xTensor(xDesc, reinterpret_cast<uint8_t*>(hX.data()), dataLen);
    input.push_back(xTensor);
    graph.AddOp(dataX);
    inputs.push_back(dataX);

    // ---- Diag 节点
    auto diagOp = op::Diag("diag_0");
    diagOp.set_input_x(dataX);
    diagOp.update_input_desc_x(xDesc);

    TensorDesc yDesc(ge::Shape(outShape), FORMAT_ND, inDtype);
    yDesc.SetFormat(FORMAT_ND);
    diagOp.update_output_desc_y(yDesc);

    graph.AddOp(diagOp);
    outputs.push_back(diagOp);

    return SUCCESS;
}

// 单个测试用例
template <typename T>
static int RunTestCase(const char* testName, const vector<int64_t>& tensorShape, uint32_t graph_id)
{
    // ---- 输出 shape = 输入 shape 重复两次
    vector<int64_t> outShape;
    for (size_t r = 0; r < 2; ++r) {
        for (auto d : tensorShape) {
            outShape.push_back(d);
        }
    }
    int64_t n = 1;
    for (auto d : tensorShape) {
        n *= d;
    }
    int64_t outNum = n * n;

    Graph graph(testName);
    vector<ge::Tensor> input;
    vector<Operator> inputs{};
    vector<Operator> outputs{};

    DataType inDtype = GeDataTypeOf(T{});
    int ret = CreateGraph<T>(inDtype, tensorShape, outShape, input, inputs, outputs, graph);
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
        vector<T> hX = MakeInputData(T{}, n);
        vector<T> hGolden = ComputeGolden(hX, n);

        const TensorDesc outputDesc = output[0].GetTensorDesc();
        const ge::Shape outputShape = outputDesc.GetShape();
        if (outputDesc.GetDataType() != inDtype) {
            printf("%s - ERROR - Output dtype mismatch: expected %d, got %d\n", GetTime().c_str(),
                   static_cast<int>(inDtype), static_cast<int>(outputDesc.GetDataType()));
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
        if (outRealNum != outNum) {
            printf("%s - ERROR - Output element count mismatch: expected %ld, got %ld\n", GetTime().c_str(), outNum,
                   outRealNum);
            passed = false;
        }
        const size_t expectedBytes = static_cast<size_t>(outNum) * sizeof(T);
        const T* outData = reinterpret_cast<const T*>(output[0].GetData());
        if (outData == nullptr || output[0].GetSize() != expectedBytes) {
            printf("%s - ERROR - Output buffer mismatch: expected %zu bytes, got %zu\n", GetTime().c_str(),
                   expectedBytes, output[0].GetSize());
            passed = false;
        }

        std::cout << "--- " << testName << ": input " << ShapeToString(tensorShape) << " -> output "
                  << ShapeToString(outShape) << " ---" << std::endl;
        std::cout << "  output shape size = " << outRealNum << std::endl;

        if (passed && outData != nullptr && outRealNum == outNum) {
            for (int64_t i = 0; i < outNum; ++i) {
                bool ok = ValueMatch(outData[i], hGolden[i]);
                if (!ok) {
                    passed = false;
                }
                std::cout << "  out[" << i << "]=" << outData[i] << " (expected " << hGolden[i] << ")"
                          << (ok ? " OK" : " FAIL") << std::endl;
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

    std::cout << "=== Diag GE IR Test ===" << std::endl << std::endl;

    // Test 1: FP32, 1D 输入 [8] -> 输出 [8,8]
    int r1 = RunTestCase<float>("GEIR_Test1_float_1d", {8}, 0);

    // Test 2: FP32, 2D 输入 [2,3] -> 输出 [2,3,2,3]
    int r2 = RunTestCase<float>("GEIR_Test2_float_2d", {2, 3}, 1);

    // Test 3: INT32, 1D 输入 [12] -> 输出 [12,12]
    int r3 = RunTestCase<int32_t>("GEIR_Test3_int32_1d", {12}, 2);

    printf("%s - INFO - Finalize ge\n", GetTime().c_str());
    ret = ge::GEFinalize();
    if (ret != SUCCESS) {
        printf("%s - ERROR - Finalize ge failed\n", GetTime().c_str());
        return FAILED;
    }
    printf("%s - INFO - Finalize ge success\n", GetTime().c_str());

    const bool allPassed = (r1 == SUCCESS && r2 == SUCCESS && r3 == SUCCESS);
    std::cout << (allPassed ? "[PASS] All GE IR tests passed." : "[FAIL] Some GE IR tests failed.") << std::endl;
    if (allPassed) {
        std::cout << "Diag static GEIR verification PASSED" << std::endl;
    }

    return allPassed ? SUCCESS : FAILED;
}
