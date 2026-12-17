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
static Status ParseParamsIsinf(const ge::Operator& op_src, ge::Operator& op_dst)
{
    try {
        int64_t detect_negative = 1;
        int64_t detect_positive = 1;
        for (auto attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "detect_negative" && attr.value("type", 0) == OnnxAttrType::INT) {
                detect_negative = attr.value("i", int64_t{0});
            } else if (attr.value("name", std::string{}) == "detect_positive" &&
                       attr.value("type", 0) == OnnxAttrType::INT) {
                detect_positive = attr.value("i", int64_t{0});
            }
        }
        if (detect_negative != 1 || detect_positive != 1) {
            OP_LOGE(GetOpName(op_dst).c_str(), "The operator will compute both positive and negative cases!");
            return FAILED;
        }

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dst).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dst).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("IsInf")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::10::IsInf"), ge::AscendString("ai.onnx::11::IsInf"),
                   ge::AscendString("ai.onnx::12::IsInf"), ge::AscendString("ai.onnx::13::IsInf"),
                   ge::AscendString("ai.onnx::14::IsInf"), ge::AscendString("ai.onnx::15::IsInf"),
                   ge::AscendString("ai.onnx::16::IsInf"), ge::AscendString("ai.onnx::17::IsInf"),
                   ge::AscendString("ai.onnx::18::IsInf")})
    .ParseParamsByOperatorFn(ParseParamsIsinf)
    .ImplyType(ImplyType::TVM);
} // namespace domi
