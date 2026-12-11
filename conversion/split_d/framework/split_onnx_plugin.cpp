/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include "math_onnx_json_util.h"
#include "nlohmann/json.hpp"
#include "stub_ops.h"
#include "base/err_msg.h"
#include "op_math_proto_extend.h"
#include "conversion/split_v/op_graph/split_v_proto.h"
#include "conversion/split/op_graph/split_proto.h"

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {
static Status ParseParamsSplitAttribute(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int axis = 0;
        bool has_num_outputs = false;
        int64_t num_outputs_raw = 0;
        std::vector<int64_t> split;
        for (auto attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axis") {
                const auto axis_value = attr.value("i", int64_t{0});
                if (axis_value < std::numeric_limits<int32_t>::min() ||
                    axis_value > std::numeric_limits<int32_t>::max()) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "Split axis exceeds the range of the INT32 split_dim input.");
                    return FAILED;
                }
                axis = static_cast<int32_t>(axis_value);
            } else if (attr.value("name", std::string{}) == "split") {
                for (auto dim : attr.value("ints", std::vector<int64_t>{})) {
                    split.push_back(dim);
                }
            }
            if (attr.value("name", std::string{}) == "num_outputs") {
                num_outputs_raw = attr.value("i", int64_t{0});
                has_num_outputs = true;
            }
        }
        int input_size = GetMathOnnxInputCount(op_src);
        int output_size = GetMathOnnxOutputCount(op_src);
        int split_size = (int)split.size();
        if (split_size != 0 && split_size != output_size) {
            OP_LOGE(GetOpName(op_dest).c_str(), "output size[%d] is not equal to split size[%d].", output_size,
                    split_size);
            return FAILED;
        }
        int num_outputs = 0;
        if (has_num_outputs) {
            if (num_outputs_raw < std::numeric_limits<int32_t>::min() ||
                num_outputs_raw > std::numeric_limits<int32_t>::max() ||
                num_outputs_raw != static_cast<int64_t>(output_size)) {
                OP_LOGE(GetOpName(op_dest).c_str(), "output size[%d] is not equal to num_outputs[%lld].", output_size,
                        static_cast<long long>(num_outputs_raw));
                return FAILED;
            }
            num_outputs = static_cast<int>(num_outputs_raw);
        }
        op_dest.SetAttr("split_dim", axis);
        op_dest.SetAttr("size_splits", split);
        op_dest.SetAttr("input_size", input_size);
        op_dest.SetAttr("num_outputs", num_outputs);
        op_dest.SetAttr("num_split", output_size);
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

static Status ParseParamsSplitNew(const ge::Operator& op_src, ge::Operator& op_dest)
{
    int input_size = GetMathOnnxInputCount(op_src);
    int output_size = GetMathOnnxOutputCount(op_src);
    if (ParseParamsSplitAttribute(op_src, op_dest) != SUCCESS) {
        return FAILED;
    }
    op_dest.SetAttr("original_type", "ai.onnx::13::Split");
    op_dest.DynamicInputRegister("x", input_size);
    op_dest.DynamicOutputRegister("y", output_size);
    return SUCCESS;
}

namespace {
struct SplitNewProp {
    std::string ori_name;
    int32_t split_dim = 0;
    int num_split = 0;
    int num_outputs = 0;
    int input_size = 1;
};

Status GetProperty(const ge::Operator& op, SplitNewProp& prop)
{
    std::string ori_name;
    if (op.GetAttr("name", prop.ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    if (op.GetAttr("split_dim", prop.split_dim) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr split_dim from op failed!.");
        return FAILED;
    }

    if (op.GetAttr("num_split", prop.num_split) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr num_split from op failed!.");
        return FAILED;
    }

    if (op.GetAttr("num_outputs", prop.num_outputs) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr num_outputs from op failed!.");
        return FAILED;
    }

    if (op.GetAttr("input_size", prop.input_size) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr input_size from op failed!.");
        return FAILED;
    }
    return SUCCESS;
}

Status SingleSizeParse(const ge::Operator& op, const SplitNewProp& prop, ge::Operator& const_split_dim_2, Graph& graph)
{
    std::vector<int64_t> size_splits;
    ge::Operator split_op;
    if (op.GetAttr("size_splits", size_splits) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get attr size_splits from op failed!.");
        return FAILED;
    }
    auto input_x_0 = op::Data((prop.ori_name + "_x").c_str()).set_attr_index(0);
    if (size_splits.empty()) {
        if (prop.num_split <= 0) {
            OP_LOGE(GetOpName(op).c_str(), "num_split must be positive, got %d.", prop.num_split);
            return FAILED;
        }
        const auto dims = op.GetInputDesc(0).GetShape().GetDims();
        // GE 用 {-2} 表示未知秩；缺少形状时也必须将长度计算推迟到运行时。
        const bool unknown_rank = dims.empty() || (dims.size() == 1 && dims.front() == -2);
        if (!unknown_rank) {
            const auto rank = static_cast<int64_t>(dims.size());
            const int64_t axis = prop.split_dim;
            if (axis < -rank || axis >= rank) {
                OP_LOGE(GetOpName(op).c_str(), "Split axis %d is out of range for rank %ld.", prop.split_dim, rank);
                return FAILED;
            }
            const int64_t dim_size = dims[axis < 0 ? axis + rank : axis];
            if (prop.num_outputs != 0 && dim_size >= 0) {
                if (dim_size % prop.num_split != 0) {
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        GetOpName(op).c_str(), "input", nlohmann::json(dims).dump(),
                        "This Split conversion requires the length of axis " + std::to_string(prop.split_dim) + " (" +
                            std::to_string(dim_size) + ") to be divisible by the number of outputs (" +
                            std::to_string(prop.num_split) + ")");
                    return FAILED;
                }
                size_splits.assign(prop.num_split, dim_size / prop.num_split);
            }
        }
    }
    if (size_splits.empty()) {
        split_op = op::Split((prop.ori_name + "_Split").c_str())
                       .create_dynamic_output_y(prop.num_split)
                       .set_input_x(input_x_0)
                       .set_input_split_dim(const_split_dim_2)
                       .set_attr_num_split(prop.num_split);
    } else {
        const std::vector<int64_t> dims = {static_cast<int64_t>(size_splits.size())};
        auto size_splits_tensor = Vec2Tensor(size_splits, dims, ge::DT_INT64);
        auto const_size_splits = op::Const((prop.ori_name + "_size_splits").c_str()).set_attr_value(size_splits_tensor);
        split_op = op::SplitV((prop.ori_name + "_SplitV").c_str())
                       .create_dynamic_output_y(prop.num_split)
                       .set_input_x(input_x_0)
                       .set_input_size_splits(const_size_splits)
                       .set_input_split_dim(const_split_dim_2)
                       .set_attr_num_split(prop.num_split);
    }
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < (std::size_t)prop.num_split; i++) {
        idx.push_back(i);
    }
    std::vector<ge::Operator> inputs = {input_x_0};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
    output_indexs.emplace_back(split_op, idx);
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

} // namespace

static Status ParseOpToGraphSplitNew(const ge::Operator& op, Graph& graph)
{
    SplitNewProp prop;
    if (GetProperty(op, prop) != SUCCESS) {
        return FAILED;
    }

    ge::Tensor scalar_split_dim = CreateScalar(prop.split_dim, ge::DT_INT32);
    auto const_split_dim_2 = op::Const((prop.ori_name + "_split_dim").c_str()).set_attr_value(scalar_split_dim);

    if (prop.input_size == 1) {
        if (SingleSizeParse(op, prop, const_split_dim_2, graph) != SUCCESS) {
            return FAILED;
        }
    } else {
        auto input_x_0 = op::Data((prop.ori_name + "_x").c_str()).set_attr_index(0);
        auto input_size_splits_1 = op::Data((prop.ori_name + "_size_splits").c_str()).set_attr_index(1);
        auto split_v = op::SplitV((prop.ori_name + "_SplitV").c_str())
                           .create_dynamic_output_y(prop.num_split)
                           .set_input_x(input_x_0)
                           .set_input_size_splits(input_size_splits_1)
                           .set_input_split_dim(const_split_dim_2)
                           .set_attr_num_split(prop.num_split);
        std::vector<std::size_t> idx;
        for (std::size_t i = 0; i < (std::size_t)prop.num_split; i++) {
            idx.push_back(i);
        }

        std::vector<ge::Operator> inputs{input_x_0, input_size_splits_1};
        std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
        output_indexs.emplace_back(split_v, idx);
        graph.SetInputs(inputs).SetOutputs(output_indexs);
    }
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Split"), ge::AscendString("ai.onnx::9::Split"),
                   ge::AscendString("ai.onnx::10::Split"), ge::AscendString("ai.onnx::11::Split"),
                   ge::AscendString("ai.onnx::12::Split"), ge::AscendString("ai.onnx::13::Split"),
                   ge::AscendString("ai.onnx::14::Split"), ge::AscendString("ai.onnx::15::Split"),
                   ge::AscendString("ai.onnx::16::Split"), ge::AscendString("ai.onnx::17::Split"),
                   ge::AscendString("ai.onnx::18::Split")})
    .ParseParamsByOperatorFn(ParseParamsSplitNew)
    .ParseOpToGraphFn(ParseOpToGraphSplitNew)
    .ImplyType(ImplyType::TVM);
} // namespace domi
