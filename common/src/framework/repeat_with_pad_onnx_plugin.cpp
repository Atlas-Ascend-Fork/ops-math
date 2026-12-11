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
#include "math_onnx_json_util.h"
#include "stub_ops.h"
#include "base/err_msg.h"

namespace domi {
static Status parseParamsRepeatWithPad(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int64_t axis = 0;
        int64_t capacity = 0;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axis") {
                axis = attr.value("i", int64_t{0});
            }
            if (attr.value("name", std::string{}) == "capacity") {
                capacity = attr.value("i", int64_t{0});
            }
        }
        op_dest.SetAttr("capacity", capacity);
        op_dest.SetAttr("axis", axis);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

// register RepeatWithPad op info to GE
REGISTER_CUSTOM_OP("RepeatWithPad")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::RepeatWithPad"), ge::AscendString("ai.onnx::9::RepeatWithPad"),
                   ge::AscendString("ai.onnx::10::RepeatWithPad"), ge::AscendString("ai.onnx::11::RepeatWithPad"),
                   ge::AscendString("ai.onnx::12::RepeatWithPad"), ge::AscendString("ai.onnx::13::RepeatWithPad"),
                   ge::AscendString("ai.onnx::14::RepeatWithPad"), ge::AscendString("ai.onnx::15::RepeatWithPad"),
                   ge::AscendString("ai.onnx::16::RepeatWithPad"), ge::AscendString("ai.onnx::17::RepeatWithPad"),
                   ge::AscendString("ai.onnx::18::RepeatWithPad")})
    .ParseParamsByOperatorFn(parseParamsRepeatWithPad)
    .ImplyType(ImplyType::TVM);
} // namespace domi
