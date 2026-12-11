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

static Status ParseParamSplitToSequence(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        // optional (default 0 per ONNX SplitToSequence spec)
        int64_t axis = 0;
        // optional
        int64_t keep_dims = 1;
        for (auto attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "axis") {
                axis = attr.value("i", int64_t{0});
            } else if (attr.value("name", std::string{}) == "keepdims") {
                keep_dims = attr.value("i", int64_t{0});
            }
        }
        op_dest.SetAttr("name", GetOpName(op_src));
        op_dest.SetAttr("axis", axis);
        op_dest.SetAttr("keepdims", keep_dims);
        op_dest.SetAttr("original_type", "ai.onnx::11::SplitToSequence");
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("SplitToSequence")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::11::SplitToSequence"), ge::AscendString("ai.onnx::12::SplitToSequence"),
                   ge::AscendString("ai.onnx::13::SplitToSequence"), ge::AscendString("ai.onnx::14::SplitToSequence"),
                   ge::AscendString("ai.onnx::15::SplitToSequence"), ge::AscendString("ai.onnx::16::SplitToSequence"),
                   ge::AscendString("ai.onnx::17::SplitToSequence"), ge::AscendString("ai.onnx::18::SplitToSequence")})
    .ParseParamsByOperatorFn(ParseParamSplitToSequence)
    .ImplyType(ImplyType::TVM);
} // namespace domi
