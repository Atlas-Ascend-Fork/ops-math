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

static Status ParseParamsReduceL1(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        float p_num = 1.0;
        std::vector<int> v_axes = {};
        bool keep_dims = true;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axes" && attr.value("type", 0) == OnnxAttrType::INTS) {
                for (const int64_t axis_val : attr.value("ints", std::vector<int64_t>{})) {
                    if (axis_val < std::numeric_limits<int32_t>::min() ||
                        axis_val > std::numeric_limits<int32_t>::max()) {
                        OP_LOGE(GetOpName(op_dest).c_str(), "ReduceL1 axis[%lld] exceeds INT32 range.",
                                static_cast<long long>(axis_val));
                        return FAILED;
                    }
                    v_axes.push_back(static_cast<int>(axis_val));
                }
            } else if (attr.value("name", std::string{}) == "keepdims" && attr.value("type", 0) == OnnxAttrType::INT) {
                keep_dims = (attr.value("i", int64_t{0}) == 1);
            }
            if (attr.value("name", std::string{}) == "noop_with_empty_axes" &&
                attr.value("type", 0) == OnnxAttrType::INT && attr.value("i", int64_t{0}) == 1) {
                OP_LOGW(GetOpName(op_dest).c_str(), "Only support noop_with_empty_axes=0, but 1 is obtained now");
            }
        }

        op_dest.SetAttr("axes", v_axes);
        op_dest.SetAttr("keepdim", keep_dims);
        op_dest.SetAttr("p", p_num);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

// register ReduceMean op info to GE
REGISTER_CUSTOM_OP("LpNormV2")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::ReduceL1"), ge::AscendString("ai.onnx::9::ReduceL1"),
                   ge::AscendString("ai.onnx::10::ReduceL1"), ge::AscendString("ai.onnx::11::ReduceL1"),
                   ge::AscendString("ai.onnx::12::ReduceL1"), ge::AscendString("ai.onnx::13::ReduceL1"),
                   ge::AscendString("ai.onnx::14::ReduceL1"), ge::AscendString("ai.onnx::15::ReduceL1"),
                   ge::AscendString("ai.onnx::16::ReduceL1"), ge::AscendString("ai.onnx::17::ReduceL1")})
    .ParseParamsByOperatorFn(ParseParamsReduceL1)
    .ImplyType(ImplyType::TVM);
} // namespace domi
