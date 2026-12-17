/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <limits>
#include "math_onnx_json_util.h"
#include "stub_ops.h"
#include "base/err_msg.h"
#include "math/topk/op_graph/topk_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {
static Status ParseParamsTopK(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int64_t axis = -1;
        bool sorted = true;
        bool largest = true;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "sorted" && attr.value("type", 0) == OnnxAttrType::INT) {
                sorted = static_cast<bool>(attr.value("i", int64_t{0}));
            } else if (attr.value("name", std::string{}) == "largest" && attr.value("type", 0) == OnnxAttrType::INT) {
                largest = static_cast<bool>(attr.value("i", int64_t{0}));
            } else if (attr.value("name", std::string{}) == "axis" && attr.value("type", 0) == OnnxAttrType::INT) {
                axis = attr.value("i", int64_t{0});
            }
        }

        op_dest.SetAttr("name", GetOpName(op_src));
        op_dest.SetAttr("sorted", sorted);
        op_dest.SetAttr("dim", axis);
        op_dest.SetAttr("largest", largest);

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

static Status ParseParamsTopKV9(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        // 1.add dynamic input and out
        int op_input_size = GetMathOnnxInputCount(op_src);
        int op_output_size = GetMathOnnxOutputCount(op_src);
        op_dest.DynamicInputRegister("x", op_input_size);
        op_dest.DynamicOutputRegister("y", op_output_size);

        // 2.set original_type
        op_dest.SetAttr("original_type", "ai.onnx::9::TopK");

        int64_t axis = -1;
        int64_t data = -1;

        // 3.set attr if needed
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "k" && attr.value("type", 0) == OnnxAttrType::INT) {
                data = attr.value("i", int64_t{0});
            }
            if (attr.value("name", std::string{}) == "axis" && attr.value("type", 0) == OnnxAttrType::INT) {
                axis = attr.value("i", int64_t{0});
            }
        }
        if (data == -1) {
            OP_LOGE("TopK", "onnx TopK has no K attr.");
            return PARAM_INVALID;
        }
        if (data < std::numeric_limits<int32_t>::min() || data > std::numeric_limits<int32_t>::max()) {
            OP_LOGE("TopK", "onnx TopK k[%lld] exceeds INT32 range.", static_cast<long long>(data));
            return FAILED;
        }

        const int32_t k_i32 = static_cast<int32_t>(data);
        const ge::Tensor scalar_k = CreateScalar(k_i32, ge::DT_INT32);
        op_dest.SetAttr("k", scalar_k);
        op_dest.SetAttr("dim", axis);
        op_dest.SetAttr("name", GetOpName(op_src));
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

static Status ParseOpToGraphTopKV9(const ge::Operator& op, ge::Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    auto data0 = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    ge::Tensor k_value;
    if (op.GetAttr("k", k_value) != SUCCESS) {
        OP_LOGE("TopK", "get value from op failed");
        return FAILED;
    }

    int64_t dim = -1;
    if (op.GetAttr("dim", dim) != SUCCESS) {
        OP_LOGE("TopK", "get dim from op failed");
        return FAILED;
    }

    auto data1 = op::Const((ori_name + "_data1").c_str()).set_attr_value(k_value);
    auto topk = op::TopK((ori_name + "_TopK").c_str()).set_input_x(data0).set_input_k(data1).set_attr_dim(dim);
    std::vector<Operator> inputs{data0};
    std::vector<std::pair<Operator, std::vector<size_t> > > output_indexs;
    output_indexs.emplace_back(topk, vector<std::size_t>{0});
    output_indexs.emplace_back(topk, vector<std::size_t>{1});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType(std::vector<ge::AscendString>{ge::AscendString("ai.onnx::8::TopK"),
                                                ge::AscendString("ai.onnx::9::TopK")})
    .ParseParamsByOperatorFn(ParseParamsTopKV9)
    .ParseOpToGraphFn(ParseOpToGraphTopKV9)
    .ImplyType(ImplyType::TVM);

REGISTER_CUSTOM_OP("TopK")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::10::TopK"), ge::AscendString("ai.onnx::11::TopK"),
                   ge::AscendString("ai.onnx::12::TopK"), ge::AscendString("ai.onnx::13::TopK"),
                   ge::AscendString("ai.onnx::14::TopK"), ge::AscendString("ai.onnx::15::TopK"),
                   ge::AscendString("ai.onnx::16::TopK"), ge::AscendString("ai.onnx::17::TopK"),
                   ge::AscendString("ai.onnx::18::TopK")})
    .ParseParamsByOperatorFn(ParseParamsTopK)
    .ImplyType(ImplyType::TVM);

} // namespace domi
