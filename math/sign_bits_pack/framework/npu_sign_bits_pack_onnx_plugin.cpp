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
// Required attr judge
static const int REQ_ATTR_NUM = 1;
static Status ParseParamsNpuSignBitsPack(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int64_t size = 0;
        // The initialization of required attribute count
        int req_attr_count = 0;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "size" && attr.value("type", 0) == OnnxAttrType::INT) {
                size = attr.value("i", int64_t{0});
                op_dest.SetAttr("size", size);
                ++req_attr_count;
            }
        }

        // Node must have required attribute size.
        if (req_attr_count != REQ_ATTR_NUM) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(GetOpName(op_dest).c_str(), "size", "Node must have attr size");
            return FAILED;
        }

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

// register SignBitsPack op info to GE
REGISTER_CUSTOM_OP("SignBitsPack")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("npu::1::NPUSignBitsPack"), ge::AscendString("ai.onnx::11::NPUSignBitsPack"),
                   ge::AscendString("ai.onnx::12::NPUSignBitsPack"), ge::AscendString("ai.onnx::13::NPUSignBitsPack"),
                   ge::AscendString("ai.onnx::14::NPUSignBitsPack"), ge::AscendString("ai.onnx::15::NPUSignBitsPack"),
                   ge::AscendString("ai.onnx::16::NPUSignBitsPack"), ge::AscendString("ai.onnx::17::NPUSignBitsPack"),
                   ge::AscendString("ai.onnx::18::NPUSignBitsPack")})
    .ParseParamsByOperatorFn(ParseParamsNpuSignBitsPack)
    .ImplyType(ImplyType::TVM);
} // namespace domi
