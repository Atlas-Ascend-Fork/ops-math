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

using namespace std;
using namespace ge;
using ge::Operator;

namespace domi {

static Status ParseParamConcatFromSequence(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        // required
        int64_t axis = 0;
        bool has_axis = false;
        // optional
        int64_t new_axis = 0;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axis" && attr.value("type", 0) == OnnxAttrType::INT) {
                axis = attr.value("i", int64_t{0});
                has_axis = true;
            } else if (attr.value("name", std::string{}) == "new_axis" && attr.value("type", 0) == OnnxAttrType::INT) {
                new_axis = attr.value("i", int64_t{0});
            }
        }
        if (!has_axis) {
            OP_LOGE(GetOpName(op_dest).c_str(), "ConcatFromSequence missing required attr axis.");
            return FAILED;
        }
        op_dest.SetAttr("name", GetOpName(op_src));
        op_dest.SetAttr("axis", axis);
        op_dest.SetAttr("new_axis", new_axis);
        op_dest.SetAttr("original_type", "ai.onnx::11::ConcatFromSequence");
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("ConcatFromSequence")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::11::ConcatFromSequence"), ge::AscendString("ai.onnx::12::ConcatFromSequence"),
         ge::AscendString("ai.onnx::13::ConcatFromSequence"), ge::AscendString("ai.onnx::14::ConcatFromSequence"),
         ge::AscendString("ai.onnx::15::ConcatFromSequence"), ge::AscendString("ai.onnx::16::ConcatFromSequence"),
         ge::AscendString("ai.onnx::17::ConcatFromSequence"), ge::AscendString("ai.onnx::18::ConcatFromSequence")})
    .ParseParamsByOperatorFn(ParseParamConcatFromSequence)
    .ImplyType(ImplyType::TVM);
} // namespace domi
