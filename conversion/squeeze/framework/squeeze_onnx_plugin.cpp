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

using domi::ONNX;

namespace domi {
static Status ParseParamsSqueeze(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        std::vector<int64_t> axes = {};
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axes" && attr.value("type", 0) == OnnxAttrType::INTS) {
                for (int i = 0; i < static_cast<int>(attr.value("ints", std::vector<int64_t>{}).size()); i++) {
                    axes.push_back(attr.value("ints", std::vector<int64_t>{}).at(i));
                }
            }
        }

        op_dest.SetAttr("axis", axes);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

static Status ParseParamsSqueezeV3(const ge::Operator& op_src, ge::Operator& op_dest) { return SUCCESS; }

// register Add op info to GE
REGISTER_CUSTOM_OP("Squeeze")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Squeeze"), ge::AscendString("ai.onnx::9::Squeeze"),
                   ge::AscendString("ai.onnx::10::Squeeze"), ge::AscendString("ai.onnx::11::Squeeze"),
                   ge::AscendString("ai.onnx::12::Squeeze")})
    .ParseParamsByOperatorFn(ParseParamsSqueeze)
    .ImplyType(ImplyType::GELOCAL);

REGISTER_CUSTOM_OP("SqueezeV3")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::13::Squeeze"), ge::AscendString("ai.onnx::14::Squeeze"),
                   ge::AscendString("ai.onnx::15::Squeeze"), ge::AscendString("ai.onnx::16::Squeeze"),
                   ge::AscendString("ai.onnx::17::Squeeze"), ge::AscendString("ai.onnx::18::Squeeze")})
    .ParseParamsByOperatorFn(ParseParamsSqueezeV3)
    .ImplyType(ImplyType::GELOCAL);
} // namespace domi
