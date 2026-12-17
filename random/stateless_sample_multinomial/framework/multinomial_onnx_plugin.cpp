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

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {
using OpDesc = std::shared_ptr<ge::OpDesc>;
static const int32_t DATA_TYPE_INT32 = 6;
namespace {
bool ConvertInt64ToInt32(int64_t value, int32_t& out)
{
    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(value);
    return true;
}

bool ConvertFloatSeedToInt32(float value, int32_t& out)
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

static Status ParseParamsMultinomialCall(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        op_dest.DynamicInputRegister("x", 1);
        op_dest.DynamicOutputRegister("y", 1);
        int32_t data_type = DATA_TYPE_INT32;
        float seed = 0.0f;
        int32_t sample_size = 1;
        for (auto attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "dtype") {
                const int64_t dtype_val = attr.value("i", int64_t{0});
                if (!ConvertInt64ToInt32(dtype_val, data_type)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "Multinomial dtype[%lld] exceeds INT32 range.",
                            static_cast<long long>(dtype_val));
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "sample_size") {
                const int64_t sample_size_val = attr.value("i", int64_t{0});
                if (!ConvertInt64ToInt32(sample_size_val, sample_size)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "Multinomial sample_size[%lld] exceeds INT32 range.",
                            static_cast<long long>(sample_size_val));
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "seed") {
                const float seed_val = GetMathOnnxFloat(attr);
                int32_t checked_seed = 0;
                if (!ConvertFloatSeedToInt32(seed_val, checked_seed)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "Multinomial seed exceeds INT32 range or is not finite.");
                    return FAILED;
                }
                seed = seed_val;
            }
        }
        op_dest.SetAttr("dtype", data_type);
        op_dest.SetAttr("sample_size", sample_size);
        op_dest.SetAttr("seed", seed);
        op_dest.SetAttr("name", GetOpName(op_src));
        op_dest.SetAttr("original_type", "ai.onnx::11::Multinomial");
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

static Status ParseOpToGraphMultinomial(const ge::Operator& op, Graph& graph)
{
    std::string ori_name;
    if (op.GetAttr("name", ori_name) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get name from op failed.");
        return FAILED;
    }

    int32_t sample_size = 1;
    if (op.GetAttr("sample_size", sample_size) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get sample_size from op failed.");
        return FAILED;
    }
    int32_t data_type = DATA_TYPE_INT32;
    if (op.GetAttr("dtype", data_type) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get dtype from op failed.");
        return FAILED;
    }
    float seed = 0.0f;
    if (op.GetAttr("seed", seed) != SUCCESS) {
        OP_LOGE(GetOpName(op).c_str(), "get seed from op failed.");
        return FAILED;
    }
    ge::DataType dtype_om = GetOmDtypeFromOnnxDtype(data_type);
    if (dtype_om != ge::DT_INT32 && dtype_om != ge::DT_INT64) {
        OP_LOGE(GetOpName(op).c_str(),
                "dtype[%d] is invalid, supported ONNX dtypes are int32 and int64 for the Multinomial output dtype.",
                data_type);
        return FAILED;
    }
    int32_t int_seed = 0;
    if (!ConvertFloatSeedToInt32(seed, int_seed)) {
        OP_LOGE(GetOpName(op).c_str(), "Multinomial seed exceeds INT32 range or is not finite.");
        return FAILED;
    }
    ge::Tensor scalar_const_value = CreateScalar(sample_size, ge::DT_INT32);
    auto data_op = op::Data((ori_name + "_input1").c_str()).set_attr_index(0);
    auto const_op = op::Const((ori_name + "_data1").c_str()).set_attr_value(scalar_const_value);
    auto muti_op = op::Multinomial((ori_name + "_Muti").c_str())
                       .set_input_logits(data_op)
                       .set_input_num_samples(const_op)
                       .set_attr_dtype(dtype_om)
                       .set_attr_seed(int_seed);
    std::vector<ge::Operator> inputs{data_op};
    std::vector<std::pair<ge::Operator, std::vector<size_t>>> output_indexs;
    output_indexs.emplace_back(muti_op, std::vector<size_t>{0});
    graph.SetInputs(inputs).SetOutputs(output_indexs);
    return SUCCESS;
}

REGISTER_CUSTOM_OP("PartitionedCall")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Multinomial"), ge::AscendString("ai.onnx::9::Multinomial"),
                   ge::AscendString("ai.onnx::10::Multinomial"), ge::AscendString("ai.onnx::11::Multinomial"),
                   ge::AscendString("ai.onnx::12::Multinomial"), ge::AscendString("ai.onnx::13::Multinomial"),
                   ge::AscendString("ai.onnx::14::Multinomial"), ge::AscendString("ai.onnx::15::Multinomial"),
                   ge::AscendString("ai.onnx::16::Multinomial"), ge::AscendString("ai.onnx::17::Multinomial"),
                   ge::AscendString("ai.onnx::18::Multinomial")})
    .ParseParamsByOperatorFn(ParseParamsMultinomialCall)
    .ParseOpToGraphFn(ParseOpToGraphMultinomial)
    .ImplyType(ImplyType::TVM);
} // namespace domi
