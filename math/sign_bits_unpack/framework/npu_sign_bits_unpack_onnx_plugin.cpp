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
#include <map>
#include "math_onnx_json_util.h"
#include "stub_ops.h"
#include "base/err_msg.h"

namespace domi {

// Required attr judge
static const int REQ_ATTR_COUNT = 1;

static Status ParseParamsNpuSignBitsUnpack(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        ge::AscendString op_name;
        (void)op_dest.GetName(op_name);

        // 分别统计必选属性 size 与 dtype 的命中次数，防止同名重复凑足总数，齐备后统一写入。
        int size_attr_count = 0;
        int dtype_attr_count = 0;
        int64_t size = 0;
        int64_t dtype = 0;

        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "size" && attr.value("type", 0) == OnnxAttrType::INT) {
                size = attr.value("i", int64_t{0});
                ++size_attr_count;
            } else if (attr.value("name", std::string{}) == "dtype" && attr.value("type", 0) == OnnxAttrType::INT) {
                dtype = attr.value("i", int64_t{0});
                ++dtype_attr_count;
            }
        }

        // Node must have required attribute size and dtype exactly once each.
        if (size_attr_count != REQ_ATTR_COUNT || dtype_attr_count != REQ_ATTR_COUNT) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(op_name.GetString(), "size, dtype", "missing",
                                                  "The node must have both attr size and dtype");
            return FAILED;
        }

        op_dest.SetAttr("size", size);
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

// register SignBitsUnpack op info to GE
REGISTER_CUSTOM_OP("SignBitsUnpack")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("npu::1::NPUSignBitsUnpack"), ge::AscendString("ai.onnx::11::NPUSignBitsUnpack"),
         ge::AscendString("ai.onnx::12::NPUSignBitsUnpack"), ge::AscendString("ai.onnx::13::NPUSignBitsUnpack"),
         ge::AscendString("ai.onnx::14::NPUSignBitsUnpack"), ge::AscendString("ai.onnx::15::NPUSignBitsUnpack"),
         ge::AscendString("ai.onnx::16::NPUSignBitsUnpack"), ge::AscendString("ai.onnx::17::NPUSignBitsUnpack"),
         ge::AscendString("ai.onnx::18::NPUSignBitsUnpack")})
    .ParseParamsByOperatorFn(ParseParamsNpuSignBitsUnpack)
    .ImplyType(ImplyType::TVM);
} // namespace domi
