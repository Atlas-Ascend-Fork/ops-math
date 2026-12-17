/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <limits>
#include "math_onnx_json_util.h"
#include "stub_ops.h"
#include "base/err_msg.h"
#include "op_math_proto_extend.h"
#include "math/cast/op_graph/cast_proto.h"
#include "math/muls/op_graph/muls_proto.h"
#include "math/adds/op_graph/adds_proto.h"
#include "math/shape/op_graph/shape_proto.h"

using namespace ge;
namespace domi {
namespace {
bool ConvertInt64ToInt32(int64_t value, int& out)
{
    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int>(value);
    return true;
}

bool ConvertFloatToInt32(float value, int32_t& out)
{
    if (!std::isfinite(value)) {
        return false;
    }
    const double d = static_cast<double>(value);
    if (d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(d);
    return true;
}
} // namespace

static Status ParseParamsRandomuniform(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        const int input = 3;
        const int output = 1;
        op_dest.DynamicInputRegister("x", input);
        op_dest.DynamicOutputRegister("y", output);
        op_dest.SetAttr("original_type", "ai.onnx::11::RandomUniform");

        float high = 1.0;
        float low = 0.0;
        std::vector<int> op_shape;
        bool has_shape = false;
        int seed = 0;
        int dtype = 1;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "dtype" && attr.value("type", 0) == OnnxAttrType::INT) {
                const int64_t dtype_val = attr.value("i", int64_t{0});
                if (!ConvertInt64ToInt32(dtype_val, dtype)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "RandomUniform dtype[%lld] exceeds INT32 range.",
                            static_cast<long long>(dtype_val));
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "high" && attr.value("type", 0) == OnnxAttrType::FLOAT) {
                high = GetMathOnnxFloat(attr);
            } else if (attr.value("name", std::string{}) == "low" && attr.value("type", 0) == OnnxAttrType::FLOAT) {
                low = GetMathOnnxFloat(attr);
            } else if (attr.value("name", std::string{}) == "seed" && attr.value("type", 0) == OnnxAttrType::FLOAT) {
                const float seed_val = GetMathOnnxFloat(attr);
                int32_t seed_i32 = 0;
                if (!ConvertFloatToInt32(seed_val, seed_i32)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "RandomUniform seed exceeds INT32 range or is not finite.");
                    return FAILED;
                }
                seed = static_cast<int>(seed_i32);
            } else if (attr.value("name", std::string{}) == "shape" && attr.value("type", 0) == OnnxAttrType::INTS) {
                has_shape = true;
                for (const int64_t dim_val : attr.value("ints", std::vector<int64_t>{})) {
                    int dim = 0;
                    if (!ConvertInt64ToInt32(dim_val, dim)) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "RandomUniform shape dim[%lld] exceeds INT32 range.",
                                static_cast<long long>(dim_val));
                        return FAILED;
                    }
                    op_shape.push_back(dim);
                }
            }
        }
        if (!has_shape) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(op_dest).c_str(), "shape", "missing",
                                                  "Attr of shape is required.");
            return FAILED;
        }

        int num = static_cast<int>(op_shape.size());
        std::vector<int64_t> dims = {num};
        ge::Tensor tensor = Vec2Tensor(op_shape, dims, ge::DT_INT32);

        op_dest.SetAttr("name", GetOpName(op_src));
        op_dest.SetAttr("shape", tensor);
        op_dest.SetAttr("max", high);
        op_dest.SetAttr("min", low);
        op_dest.SetAttr("seed", seed);
        op_dest.SetAttr("dtype", dtype);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

namespace {
struct RandomuniformProp {
    std::string ori_name;
    float max_f = 0.0;
    float min_f = 0.0;
    int dtype = 1;
    int seed = 0;
    ge::Tensor shape;
};

Status GetProperty(const ge::Operator& op, RandomuniformProp& prop)
{
    if (op.GetAttr("name", prop.ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get attribute name from op.");
        return FAILED;
    }

    if (op.GetAttr("shape", prop.shape) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get attribute shape from op.");
        return FAILED;
    }

    if (op.GetAttr("max", prop.max_f) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get attribute max from op.");
        return FAILED;
    }

    if (op.GetAttr("min", prop.min_f) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get attribute min from op.");
        return FAILED;
    }

    if (op.GetAttr("dtype", prop.dtype) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get attribute dtype from op.");
        return FAILED;
    }

    if (op.GetAttr("seed", prop.seed) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "Failed to get attribute seed from op.");
        return FAILED;
    }
    return SUCCESS;
}

} // namespace

static Status ParseOpToGraphRandomuniform(const ge::Operator& op, ge::Graph& graph)
{
    RandomuniformProp prop;
    if (GetProperty(op, prop) != SUCCESS) {
        return FAILED;
    }
    auto data0 = op::Const((prop.ori_name + "_data0").c_str()).set_attr_value(prop.shape);
    // cast output to dst_dtype(onnx : Ascend)
    // float32, float16, int32, uint8
    std::map<int, int> kvlist = {{1, 0}, {10, 1}, {6, 3}, {2, 9}};
    if (kvlist.find(prop.dtype) == kvlist.end()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(op).c_str(), "dtype", std::to_string(prop.dtype).c_str(),
                                              "supported values are 1(float32), 10(float16), 6(int32) and 2(uint8)");
        return FAILED;
    }
    ge::DataType temp_type = GetOmDtypeFromOnnxDtype(prop.dtype);

    std::vector<std::pair<ge::Operator, std::vector<size_t>>> outputs;
    if (static_cast<DataTypeOnnx>(prop.dtype) == DataTypeOnnx::DTO_INT32 ||
        static_cast<DataTypeOnnx>(prop.dtype) == DataTypeOnnx::DTO_UINT8) {
        int32_t max = 0;
        int32_t min = 0;
        if (!ConvertFloatToInt32(prop.max_f, max) || !ConvertFloatToInt32(prop.min_f, min)) {
            OP_LOGE(GetOpName(op).c_str(), "RandomUniform max/min exceeds INT32 range or is not finite.");
            return FAILED;
        }
        if (min >= max) {
            OP_LOGE(GetOpName(op).c_str(), "RandomUniform integer range requires min[%d] < max[%d].",
                    static_cast<int>(min), static_cast<int>(max));
            return FAILED;
        }
        const bool is_uint8 = (static_cast<DataTypeOnnx>(prop.dtype) == DataTypeOnnx::DTO_UINT8);
        // RandomUniformInt generates integers in the half-open interval [min, max).
        // For UINT8 output, require 0 <= min < max <= 256 so every generated value lies in [0, 255] without wraparound.
        constexpr int32_t UINT8_MIN_BOUND = 0;
        constexpr int32_t UINT8_MAX_EXCLUSIVE = 256;
        if (is_uint8 && (min < UINT8_MIN_BOUND || max > UINT8_MAX_EXCLUSIVE)) {
            OP_LOGE(GetOpName(op).c_str(), "RandomUniform UINT8 requires 0 <= min[%d] < max[%d] <= 256.",
                    static_cast<int>(min), static_cast<int>(max));
            return FAILED;
        }

        // RandomUniformInt prototype only accepts INT32/INT64 bounds and output; use DT_INT32 4-byte scalars
        // matching int32_t storage, then Cast to DT_UINT8 when UINT8 output is requested.
        ge::Tensor scalar_max = CreateScalar(max, ge::DT_INT32);
        auto data1 = op::Const((prop.ori_name + "_data1").c_str()).set_attr_value(scalar_max);

        ge::Tensor scalar_min = CreateScalar(min, ge::DT_INT32);
        auto data2 = op::Const((prop.ori_name + "_data2").c_str()).set_attr_value(scalar_min);

        auto random_int = op::RandomUniformInt((prop.ori_name + "_RandomUniformInt").c_str())
                              .set_input_shape(data0)
                              .set_input_min(data2)
                              .set_input_max(data1)
                              .set_attr_seed(prop.seed)
                              .set_attr_seed2(prop.seed);
        std::vector<ge::Operator> inputs{data0, data1, data2};
        if (is_uint8) {
            auto cast_op = op::Cast((prop.ori_name + "_Cast").c_str())
                               .set_input_x(random_int)
                               .set_attr_dst_type(ge::DT_UINT8);
            outputs.emplace_back(cast_op, std::vector<std::size_t>{0});
        } else {
            outputs.emplace_back(random_int, std::vector<std::size_t>{0});
        }
        graph.SetInputs(inputs).SetOutputs(outputs);
    } else {
        auto random = op::RandomUniform((prop.ori_name + "_RandomUniform").c_str())
                          .set_input_shape(data0)
                          .set_attr_dtype(temp_type)
                          .set_attr_seed(prop.seed)
                          .set_attr_seed2(prop.seed);
        float mul_num = prop.max_f - prop.min_f;
        auto random_mul = op::Muls((prop.ori_name + "_Muls").c_str()).set_input_x(random).set_attr_value(mul_num);
        auto random_float = op::Adds((prop.ori_name + "_Adds").c_str())
                                .set_input_x(random_mul)
                                .set_attr_value(prop.min_f);
        std::vector<ge::Operator> inputs{data0};
        outputs.emplace_back(random_float, std::vector<std::size_t>{0});
        graph.SetInputs(inputs).SetOutputs(outputs);
    }

    return SUCCESS;
}

// register Addcmul op info to GE
REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::RandomUniform"), ge::AscendString("ai.onnx::9::RandomUniform"),
                   ge::AscendString("ai.onnx::10::RandomUniform"), ge::AscendString("ai.onnx::11::RandomUniform"),
                   ge::AscendString("ai.onnx::12::RandomUniform"), ge::AscendString("ai.onnx::13::RandomUniform"),
                   ge::AscendString("ai.onnx::14::RandomUniform"), ge::AscendString("ai.onnx::15::RandomUniform"),
                   ge::AscendString("ai.onnx::16::RandomUniform"), ge::AscendString("ai.onnx::17::RandomUniform"),
                   ge::AscendString("ai.onnx::18::RandomUniform")})
    .ParseParamsByOperatorFn(ParseParamsRandomuniform)
    .ParseOpToGraphFn(ParseOpToGraphRandomuniform)
    .ImplyType(ImplyType::TVM);
} // namespace domi
