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

using namespace std;
using namespace ge;
using ge::Operator;
namespace domi {

static Status ParseParamsPhonyConcat(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        std::vector<int64_t> concat_dim = {0};
        std::vector<int64_t> N = {GetMathOnnxInputCount(op_src)};
        bool keep_input_offset = true;

        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "concat_dim" && attr.value("type", 0) == OnnxAttrType::INTS) {
                int num = static_cast<int>(attr.value("ints", std::vector<int64_t>{}).size());
                if (num > 0) {
                    concat_dim.clear();
                }
                for (int i = 0; i < num; ++i) {
                    concat_dim.push_back(attr.value("ints", std::vector<int64_t>{}).at(i));
                }
            } else if (attr.value("name", std::string{}) == "N" && attr.value("type", 0) == OnnxAttrType::INTS) {
                int num = static_cast<int>(attr.value("ints", std::vector<int64_t>{}).size());
                if (num > 0) {
                    N.clear();
                }
                for (int i = 0; i < num; ++i) {
                    N.push_back(attr.value("ints", std::vector<int64_t>{}).at(i));
                }
            } else if (attr.value("name", std::string{}) == "keep_input_offset" &&
                       attr.value("type", 0) == OnnxAttrType::INT) {
                if (attr.value("i", int64_t{0}) == 0) {
                    keep_input_offset = false;
                }
            }
        }

        op_dest.SetAttr("concat_dim", concat_dim);
        op_dest.SetAttr("N", N);
        op_dest.SetAttr("keep_input_offset", keep_input_offset);
        op_dest.SetAttr("original_type", "ai.onnx::12::PhonyConcat");
        op_dest.DynamicInputRegister("x", GetMathOnnxInputCount(op_src));

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("PhonyConcat")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::PhonyConcat"), ge::AscendString("ai.onnx::9::PhonyConcat"),
                   ge::AscendString("ai.onnx::10::PhonyConcat"), ge::AscendString("ai.onnx::11::PhonyConcat"),
                   ge::AscendString("ai.onnx::12::PhonyConcat"), ge::AscendString("ai.onnx::13::PhonyConcat"),
                   ge::AscendString("ai.onnx::14::PhonyConcat"), ge::AscendString("ai.onnx::15::PhonyConcat"),
                   ge::AscendString("ai.onnx::16::PhonyConcat"), ge::AscendString("ai.onnx::17::PhonyConcat"),
                   ge::AscendString("ai.onnx::18::PhonyConcat")})
    .ParseParamsByOperatorFn(ParseParamsPhonyConcat)
    .ImplyType(ImplyType::TVM);
} // namespace domi
