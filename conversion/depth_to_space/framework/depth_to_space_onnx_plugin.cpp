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
static Status ParseParamsDepthToSpace(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int64_t block_size_raw = 0;
        std::string mode = "DCR";
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "blocksize" && attr.value("type", 0) == OnnxAttrType::INT) {
                block_size_raw = attr.value("i", int64_t{0});
            } else if (attr.value("name", std::string{}) == "mode" && attr.value("type", 0) == OnnxAttrType::STRING) {
                mode = attr.value("s", std::string{});
            }
        }
        const int64_t support_block_size = 2;
        if (block_size_raw < support_block_size || block_size_raw > std::numeric_limits<int32_t>::max()) {
            OP_LOGE(GetOpName(op_dest).c_str(),
                    "blocksize, specifying the size of the spatial block, should be in [2, INT32_MAX].");
            return FAILED;
        }
        const int block_size = static_cast<int>(block_size_raw);

        if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true) != SUCCESS ||
            ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
            return FAILED;
        }

        op_dest.SetAttr("block_size", block_size);
        op_dest.SetAttr("mode", mode);
        // set attr data format to NCHW.
        std::string output_format = "NCHW";
        op_dest.SetAttr("data_format", output_format);
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}
// register DepthToSpace op info to GE
REGISTER_CUSTOM_OP("DepthToSpace")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::DepthToSpace"), ge::AscendString("ai.onnx::9::DepthToSpace"),
                   ge::AscendString("ai.onnx::10::DepthToSpace"), ge::AscendString("ai.onnx::11::DepthToSpace"),
                   ge::AscendString("ai.onnx::12::DepthToSpace"), ge::AscendString("ai.onnx::13::DepthToSpace"),
                   ge::AscendString("ai.onnx::14::DepthToSpace"), ge::AscendString("ai.onnx::15::DepthToSpace"),
                   ge::AscendString("ai.onnx::16::DepthToSpace"), ge::AscendString("ai.onnx::17::DepthToSpace"),
                   ge::AscendString("ai.onnx::18::DepthToSpace")})
    .ParseParamsByOperatorFn(ParseParamsDepthToSpace)
    .ImplyType(ImplyType::TVM);
} // namespace domi
