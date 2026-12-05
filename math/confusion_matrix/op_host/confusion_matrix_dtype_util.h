/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONFUSION_MATRIX_DTYPE_UTIL_H
#define CONFUSION_MATRIX_DTYPE_UTIL_H

#include "graph/types.h"
#include <cctype>
#include <string>

namespace ops {
namespace confusion_matrix {
// 本算子支持的 5 种输入/输出 dtype 与 dtype 属性字符串之间的映射，供 InferShape / InferDataType /
// tiling CheckDtype 三处共用，保证校验口径与诊断文本一致。

inline bool IsSupportedDtype(ge::DataType dtype)
{
    return dtype == ge::DT_FLOAT || dtype == ge::DT_INT32 || dtype == ge::DT_INT8 || dtype == ge::DT_FLOAT16 ||
           dtype == ge::DT_UINT8;
}

// dtype 属性字符串 → ge::DataType；非法字符串返回 DT_UNDEFINED
inline ge::DataType DTypeAttrToDataType(const char* dtypeStr)
{
    if (dtypeStr == nullptr) {
        return ge::DT_UNDEFINED;
    }
    const std::string s(dtypeStr);
    if (s == "float32") {
        return ge::DT_FLOAT;
    }
    if (s == "int32") {
        return ge::DT_INT32;
    }
    if (s == "int8") {
        return ge::DT_INT8;
    }
    if (s == "float16") {
        return ge::DT_FLOAT16;
    }
    if (s == "uint8") {
        return ge::DT_UINT8;
    }
    return ge::DT_UNDEFINED;
}

// ge::DataType → 用户可读类型名。覆盖 CANN 常见类型，未知类型回落 "dtype(<枚举值>)"
// 而非笼统的 "unsupported"，便于定位非法输入的真实类型。
inline std::string DTypeToName(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT:
            return "float32";
        case ge::DT_FLOAT16:
            return "float16";
        case ge::DT_INT32:
            return "int32";
        case ge::DT_INT8:
            return "int8";
        case ge::DT_UINT8:
            return "uint8";
        case ge::DT_INT64:
            return "int64";
        case ge::DT_UINT32:
            return "uint32";
        case ge::DT_INT16:
            return "int16";
        case ge::DT_UINT16:
            return "uint16";
        case ge::DT_BF16:
            return "bfloat16";
        case ge::DT_DOUBLE:
            return "float64";
        case ge::DT_BOOL:
            return "bool";
        case ge::DT_UNDEFINED:
            return "undefined";
        default:
            return "dtype(" + std::to_string(static_cast<int>(dtype)) + ")";
    }
}
} // namespace confusion_matrix
} // namespace ops

#endif // CONFUSION_MATRIX_DTYPE_UTIL_H
