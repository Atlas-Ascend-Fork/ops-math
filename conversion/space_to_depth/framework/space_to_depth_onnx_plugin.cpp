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
static Status ParseParamsSpaceToDepth(const ge::Operator& op_src, ge::Operator& op_dest)
{
    try {
        int64_t blocksize_raw = -1;
        for (const auto& attr : GetMathOnnxAttributes(op_src)) {
            if (attr.value("name", std::string{}) == "blocksize" && attr.value("type", 0) == OnnxAttrType::INT) {
                blocksize_raw = attr.value("i", int64_t{0});
            }
        }
        if (blocksize_raw <= 0 || blocksize_raw > std::numeric_limits<int32_t>::max()) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(GetOpName(op_dest).c_str(), "blocksize",
                                                  std::to_string(blocksize_raw).c_str(),
                                                  "The value of blocksize must be a positive INT32 integer");
            return FAILED;
        }
        const int blocksize_val = static_cast<int>(blocksize_raw);

        if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, false) != SUCCESS) {
            return FAILED;
        }
        if (ChangeFormatFromOnnx(op_dest, 0, ge::FORMAT_NCHW, true) != SUCCESS) {
            return FAILED;
        }

        op_dest.SetAttr("block_size", blocksize_val);
        op_dest.SetAttr("data_format", "NCHW");
        return SUCCESS;
    } catch (const std::exception& e) {
        OP_LOGE(GetOpName(op_dest).c_str(), "ONNX attribute parse failed: %s", e.what());
        return FAILED;
    } catch (...) {
        OP_LOGE(GetOpName(op_dest).c_str(), "Unknown ONNX attribute parse exception.");
        return FAILED;
    }
}

REGISTER_CUSTOM_OP("SpaceToDepth")
    .FrameworkType(ONNX)
    .OriginOpType({ge::AscendString("ai.onnx::8::SpaceToDepth"), ge::AscendString("ai.onnx::9::SpaceToDepth"),
                   ge::AscendString("ai.onnx::10::SpaceToDepth"), ge::AscendString("ai.onnx::11::SpaceToDepth"),
                   ge::AscendString("ai.onnx::12::SpaceToDepth"), ge::AscendString("ai.onnx::13::SpaceToDepth"),
                   ge::AscendString("ai.onnx::14::SpaceToDepth"), ge::AscendString("ai.onnx::15::SpaceToDepth"),
                   ge::AscendString("ai.onnx::16::SpaceToDepth"), ge::AscendString("ai.onnx::17::SpaceToDepth"),
                   ge::AscendString("ai.onnx::18::SpaceToDepth")})
    .ParseParamsByOperatorFn(ParseParamsSpaceToDepth)
    .ImplyType(ImplyType::TVM);
} // namespace domi
