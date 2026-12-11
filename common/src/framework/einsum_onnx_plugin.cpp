/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "math_onnx_json_util.h"
#include "stub_ops.h"
#include "base/err_msg.h"

namespace domi {
static Status ParseParamsEinsum(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        std::string equation_value;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "equation" && attr.value("type", 0) == OnnxAttrType::STRING) {
                equation_value = attr.value("s", std::string{});
            }
        }
        if (equation_value.empty()) {
            OP_LOGE(GetOpName(op_dest).c_str(), "Attr of equation must be not null.");
            return FAILED;
        }
        int input_size = GetMathOnnxInputCount(op_src);
        op_dest.DynamicInputRegister("x", input_size);
        op_dest.SetAttr("equation", equation_value);
        op_dest.SetAttr("N", input_size);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}
// register Einsum op info to GE
REGISTER_CUSTOM_OP("Einsum")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Einsum"), ge::AscendString("ai.onnx::9::Einsum"),
                   ge::AscendString("ai.onnx::10::Einsum"), ge::AscendString("ai.onnx::11::Einsum"),
                   ge::AscendString("ai.onnx::12::Einsum"), ge::AscendString("ai.onnx::13::Einsum"),
                   ge::AscendString("ai.onnx::14::Einsum"), ge::AscendString("ai.onnx::15::Einsum"),
                   ge::AscendString("ai.onnx::16::Einsum"), ge::AscendString("ai.onnx::17::Einsum"),
                   ge::AscendString("ai.onnx::18::Einsum")})
    .ParseParamsByOperatorFn(ParseParamsEinsum)
    .ImplyType(ImplyType::TVM);
} // namespace domi
