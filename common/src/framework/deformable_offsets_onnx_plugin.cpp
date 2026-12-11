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
#include "op_math_proto_extend.h"

using namespace ge;

namespace domi {
static const int ONNX_1D_ATTR_LEN = 1;

static bool ConvertInt64ToInt32(int64_t value, int32_t& out)
{
    if (value < std::numeric_limits<int32_t>::min() || value > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(value);
    return true;
}

static bool SetAllIntListValue(const nlohmann::json& attr, std::vector<int32_t>& int_list)
{
    for (const int64_t val : attr.value("ints", std::vector<int64_t>{})) {
        int32_t converted = 0;
        if (!ConvertInt64ToInt32(val, converted)) {
            return false;
        }
        int_list.push_back(converted);
    }
    return true;
}

static bool SetAttrListValue(const nlohmann::json& attr, std::vector<int32_t>& attr_list)
{
    const auto vals = attr.value("ints", std::vector<int64_t>{});
    if (static_cast<int>(vals.size()) == ONNX_1D_ATTR_LEN) {
        int32_t converted = 0;
        if (!ConvertInt64ToInt32(vals.at(0), converted)) {
            return false;
        }
        attr_list.push_back(1);
        attr_list.push_back(1);
        attr_list.push_back(converted);
        attr_list.push_back(converted);
    } else {
        for (const int64_t val : vals) {
            int32_t converted = 0;
            if (!ConvertInt64ToInt32(val, converted)) {
                return false;
            }
            attr_list.push_back(converted);
        }
    }
    return true;
}

static Status ParseParamsDeformableOffsets(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        std::vector<int> strides = {};
        std::vector<int> pads = {};
        std::vector<int> dilations = {1, 1, 1, 1};
        std::vector<int> ksize = {};
        std::string data_format = "NCHW";
        int deformable_groups = 1;
        bool modulated = true;

        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "strides" && attr.value("type", 0) == OnnxAttrType::INTS) {
                if (!SetAttrListValue(attr, strides)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "DeformableOffsets strides element exceeds INT32 range.");
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "pads" && attr.value("type", 0) == OnnxAttrType::INTS) {
                if (!SetAttrListValue(attr, pads)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "DeformableOffsets pads element exceeds INT32 range.");
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "dilations" &&
                       attr.value("type", 0) == OnnxAttrType::INTS) {
                dilations.clear();
                if (!SetAttrListValue(attr, dilations)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "DeformableOffsets dilations element exceeds INT32 range.");
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "ksize" && attr.value("type", 0) == OnnxAttrType::INTS) {
                if (!SetAllIntListValue(attr, ksize)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "DeformableOffsets ksize element exceeds INT32 range.");
                    return FAILED;
                }
            } else if (attr.value("name", std::string{}) == "data_format" &&
                       attr.value("type", 0) == OnnxAttrType::STRING) {
                data_format = attr.value("s", std::string{});
            } else if (attr.value("name", std::string{}) == "deformable_groups" &&
                       attr.value("type", 0) == OnnxAttrType::INT) {
                const int64_t groups_val = attr.value("i", int64_t{0});
                int32_t groups_i32 = 0;
                if (!ConvertInt64ToInt32(groups_val, groups_i32)) {
                    OP_LOGE(GetOpName(op_dest).c_str(), "DeformableOffsets deformable_groups exceeds INT32 range.");
                    return FAILED;
                }
                deformable_groups = static_cast<int>(groups_i32);
            } else if (attr.value("name", std::string{}) == "modulated" && attr.value("type", 0) == OnnxAttrType::INT) {
                modulated = (attr.value("i", int64_t{0}) != 0);
            }
        }

        op_dest.SetAttr("strides", strides);
        op_dest.SetAttr("pads", pads);
        op_dest.SetAttr("dilations", dilations);
        op_dest.SetAttr("ksize", ksize);
        op_dest.SetAttr("data_format", data_format);
        op_dest.SetAttr("deformable_groups", deformable_groups);
        op_dest.SetAttr("modulated", modulated);

        if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true) != SUCCESS ||
            ChangeFormatFromOnnx(op_dest, 1, ge::FORMAT_NCHW, true) != SUCCESS ||
            ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
            OP_LOGE(GetOpName(op_dest).c_str(), "ChangeFormatFromOnnx failed.");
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

// register DeformableOffsets op info to GE
REGISTER_CUSTOM_OP("DeformableOffsets")
    .FrameworkType(ONNX)
    .OriginOpType(
        {ge::AscendString("ai.onnx::9::DeformableOffsets"), ge::AscendString("ai.onnx::10::DeformableOffsets"),
         ge::AscendString("ai.onnx::11::DeformableOffsets"), ge::AscendString("ai.onnx::12::DeformableOffsets"),
         ge::AscendString("ai.onnx::13::DeformableOffsets"), ge::AscendString("ai.onnx::14::DeformableOffsets"),
         ge::AscendString("ai.onnx::15::DeformableOffsets"), ge::AscendString("ai.onnx::16::DeformableOffsets")})
    .ParseParamsByOperatorFn(ParseParamsDeformableOffsets)
    .ImplyType(ImplyType::TVM);
} // namespace domi
