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

namespace domi {

static Status ParseParamsReshape(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int32_t allow_zero = 0;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "allowzero" && attr.value("type", 0) == OnnxAttrType::INT) {
                const int64_t val = attr.value("i", int64_t{0});
                if (val < std::numeric_limits<int32_t>::min() || val > std::numeric_limits<int32_t>::max()) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "Reshape allowzero[%lld] exceeds INT32 range.",
                            static_cast<long long>(val));
                    return FAILED;
                }
                allow_zero = static_cast<int32_t>(val);
            }
        }
        op_dest.SetAttr("allowzero", allow_zero);
        op_dest.SetAttr("_allowzero", allow_zero);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

// register Add op info to GE
REGISTER_CUSTOM_OP("Reshape")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::Reshape"), ge::AscendString("ai.onnx::9::Reshape"),
                   ge::AscendString("ai.onnx::10::Reshape"), ge::AscendString("ai.onnx::11::Reshape"),
                   ge::AscendString("ai.onnx::12::Reshape"), ge::AscendString("ai.onnx::13::Reshape"),
                   ge::AscendString("ai.onnx::14::Reshape"), ge::AscendString("ai.onnx::15::Reshape"),
                   ge::AscendString("ai.onnx::16::Reshape"), ge::AscendString("ai.onnx::17::Reshape"),
                   ge::AscendString("ai.onnx::18::Reshape")})
    .ParseParamsByOperatorFn(ParseParamsReshape)
    .ImplyType(ImplyType::GELOCAL);
} // namespace domi
