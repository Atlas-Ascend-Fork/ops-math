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

static Status ParseParamsPhonySplit(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        std::vector<int64_t> split_dim = {0};
        std::vector<int64_t> num_split = {GetMathOnnxOutputCount(op_src)};
        bool keep_output_offset = true;

        for (auto attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "split_dim" && attr.value("type", 0) == OnnxAttrType::INTS) {
                int num = static_cast<int>(attr.value("ints", std::vector<int64_t>{}).size());
                if (num > 0) {
                    split_dim.clear();
                }
                for (int i = 0; i < num; ++i) {
                    split_dim.push_back(attr.value("ints", std::vector<int64_t>{}).at(i));
                }
            } else if (attr.value("name", std::string{}) == "num_split" &&
                       attr.value("type", 0) == OnnxAttrType::INTS) {
                int num = static_cast<int>(attr.value("ints", std::vector<int64_t>{}).size());
                if (num > 0) {
                    num_split.clear();
                }
                for (int i = 0; i < num; ++i) {
                    num_split.push_back(attr.value("ints", std::vector<int64_t>{}).at(i));
                }
            } else if (attr.value("name", std::string{}) == "keep_output_offset" &&
                       attr.value("type", 0) == OnnxAttrType::INT) {
                if (attr.value("i", int64_t{0}) == 0) {
                    keep_output_offset = false;
                }
            }
        }

        op_dest.SetAttr("split_dim", split_dim);
        op_dest.SetAttr("num_split", num_split);
        op_dest.SetAttr("keep_output_offset", keep_output_offset);
        op_dest.SetAttr("original_type", "ai.onnx::12::PhonySplit");
        op_dest.DynamicOutputRegister("y", GetMathOnnxOutputCount(op_src));

        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("PhonySplit")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::PhonySplit"), ge::AscendString("ai.onnx::9::PhonySplit"),
                   ge::AscendString("ai.onnx::10::PhonySplit"), ge::AscendString("ai.onnx::11::PhonySplit"),
                   ge::AscendString("ai.onnx::12::PhonySplit"), ge::AscendString("ai.onnx::13::PhonySplit"),
                   ge::AscendString("ai.onnx::14::PhonySplit"), ge::AscendString("ai.onnx::15::PhonySplit"),
                   ge::AscendString("ai.onnx::16::PhonySplit"), ge::AscendString("ai.onnx::17::PhonySplit"),
                   ge::AscendString("ai.onnx::18::PhonySplit")})
    .ParseParamsByOperatorFn(ParseParamsPhonySplit)
    .ImplyType(ImplyType::TVM);
} // namespace domi
