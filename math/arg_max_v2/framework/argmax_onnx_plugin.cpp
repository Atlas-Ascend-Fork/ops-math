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
#include "conversion/expand_dims/op_graph/expand_dims_proto.h"
#include "math/arg_max_v2/op_graph/arg_max_v2_proto.h"

using namespace ge;
namespace domi {
static Status ParseParamsArgMax(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        // 1.add dynamic input and out
        op_dest.DynamicInputRegister("x", 1);
        op_dest.DynamicOutputRegister("y", 1);
        // 2.set original_type
        op_dest.SetAttr("original_type", "ai.onnx::11::ArgMax");
        // 3.set attr if needed

        int axis = 0;
        int keep_dims = 1;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axis" && attr.value("type", 0) == OnnxAttrType::INT) {
                const int64_t axis_val = attr.value("i", int64_t{0});
                if (axis_val < std::numeric_limits<int32_t>::min() || axis_val > std::numeric_limits<int32_t>::max()) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "ArgMax axis[%lld] exceeds INT32 range.",
                            static_cast<long long>(axis_val));
                    return FAILED;
                }
                axis = static_cast<int>(axis_val);
            }
            if (attr.value("name", std::string{}) == "keepdims" && attr.value("type", 0) == OnnxAttrType::INT) {
                const int64_t kd_val = attr.value("i", int64_t{0});
                if (kd_val < std::numeric_limits<int32_t>::min() || kd_val > std::numeric_limits<int32_t>::max()) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "ArgMax keepdims[%lld] exceeds INT32 range.",
                            static_cast<long long>(kd_val));
                    return FAILED;
                }
                keep_dims = static_cast<int>(kd_val);
            }
            if (attr.value("name", std::string{}) == "select_last_index" &&
                attr.value("type", 0) == OnnxAttrType::INT && attr.value("i", int64_t{0}) == 1) {
                OP_LOGE(GetOpName(op_dest).c_str(), "Only support select_last_index=0, but 1 is obtained now");
                return FAILED;
            }
        }

        op_dest.SetAttr("name", GetOpName(op_src));
        ge::Tensor scalar_axis = CreateScalar(axis, ge::DT_INT32);
        op_dest.SetAttr("dimension", scalar_axis);
        op_dest.SetAttr("keep_dims", keep_dims);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

static Status ParseOpToGraphArgMax(const Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    int keep_dims = 1;
    if (op.GetAttr("keep_dims", keep_dims) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get keep_dims from op failed");
        return FAILED;
    }
    ge::Tensor axis;
    if (op.GetAttr("dimension", axis) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get dimension from op failed");
        return FAILED;
    }

    auto data0 = op::Data((ori_name + "_data0").c_str()).set_attr_index(0);
    std::vector<Operator> inputs{data0};
    std::vector<std::pair<Operator, std::vector<size_t>>> outputs;

    auto const_op = op::Const((ori_name + "_const_data").c_str()).set_attr_value(axis);
    auto ArgMaxV2 = op::ArgMaxV2((ori_name + "_ArgMaxV2").c_str())
                        .set_input_x(data0)
                        .set_input_dimension(const_op)
                        .set_attr_dtype(DT_INT64);

    if (keep_dims == 1) {
        auto data1 = op::Const((ori_name + "_data1").c_str()).set_attr_value(axis);

        auto
            expandDims = op::ExpandDims((ori_name + "_ExpandDims").c_str()).set_input_x(ArgMaxV2).set_input_axis(data1);
        outputs.emplace_back(expandDims, vector<std::size_t>{0});
    } else {
        outputs.emplace_back(ArgMaxV2, vector<std::size_t>{0});
    }
    graph.SetInputs(inputs).SetOutputs(outputs);
    return SUCCESS;
}

// register ArgMax op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::ArgMax"), ge::AscendString("ai.onnx::9::ArgMax"),
                   ge::AscendString("ai.onnx::10::ArgMax"), ge::AscendString("ai.onnx::11::ArgMax"),
                   ge::AscendString("ai.onnx::12::ArgMax"), ge::AscendString("ai.onnx::13::ArgMax"),
                   ge::AscendString("ai.onnx::14::ArgMax"), ge::AscendString("ai.onnx::15::ArgMax"),
                   ge::AscendString("ai.onnx::16::ArgMax"), ge::AscendString("ai.onnx::17::ArgMax"),
                   ge::AscendString("ai.onnx::18::ArgMax")})
    .ParseParamsByOperatorFn(ParseParamsArgMax)
    .ParseOpToGraphFn(ParseOpToGraphArgMax)
    .ImplyType(ImplyType::TVM);
} // namespace domi
