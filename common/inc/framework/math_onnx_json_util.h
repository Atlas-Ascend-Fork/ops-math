/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATH_COMMON_MATH_ONNX_JSON_UTIL_H
#define MATH_COMMON_MATH_ONNX_JSON_UTIL_H

#include <cerrno>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <locale.h>
#include "math_onnx_plugin_util.h"
#include "nlohmann/json.hpp"

namespace domi {
namespace detail {
// Parse protobuf-JSON ONNX FLOAT strings under a fixed C numeric locale so
// parsing is thread-safe and unaffected by process/thread LC_NUMERIC settings.
class CLocaleHandle {
public:
    CLocaleHandle() : handle_(newlocale(LC_NUMERIC_MASK, "C", static_cast<locale_t>(0))) {}
    ~CLocaleHandle()
    {
        if (handle_ != static_cast<locale_t>(0)) {
            freelocale(handle_);
        }
    }
    CLocaleHandle(const CLocaleHandle&) = delete;
    CLocaleHandle& operator=(const CLocaleHandle&) = delete;
    locale_t Get() const { return handle_; }

private:
    locale_t handle_ = static_cast<locale_t>(0);
};

class ScopedThreadCLocale {
public:
    explicit ScopedThreadCLocale(locale_t target)
    {
        if (target == static_cast<locale_t>(0)) {
            throw std::runtime_error("failed to create C numeric locale");
        }
        prev_ = uselocale(target);
        if (prev_ == static_cast<locale_t>(0)) {
            throw std::runtime_error("failed to activate C numeric locale");
        }
    }
    ~ScopedThreadCLocale()
    {
        if (prev_ != static_cast<locale_t>(0)) {
            (void)uselocale(prev_);
        }
    }
    ScopedThreadCLocale(const ScopedThreadCLocale&) = delete;
    ScopedThreadCLocale& operator=(const ScopedThreadCLocale&) = delete;

private:
    locale_t prev_ = static_cast<locale_t>(0);
};

inline float StrToFloatCLocale(const char* text, char** end, int& err_out)
{
    static const CLocaleHandle kCLocale;
    ScopedThreadCLocale guard(kCLocale.Get());
    errno = 0;
    const float value = std::strtof(text, end);
    err_out = errno;
    return value;
}
} // namespace detail

// The parser supplies a JSON node document in the attribute string. Missing
// attributes retain the plugin's existing defaults or required-field checks.
inline nlohmann::json GetMathOnnxAttributes(const ge::Operator& source)
{
    ge::AscendString text;
    if (source.GetAttr("attribute", text) != ge::GRAPH_SUCCESS) {
        return nlohmann::json::array();
    }
    const auto node = nlohmann::json::parse(text.GetString());
    if (node.contains("attribute") && node["attribute"].is_array()) {
        return node["attribute"];
    }
    return nlohmann::json::array();
}

// Message2Operator maps ONNX repeated string fields to Operator attributes;
// callback sources need not have registered graph ports yet.
inline int GetMathOnnxInputCount(const ge::Operator& source)
{
    std::vector<std::string> names;
    return source.GetAttr("input", names) == ge::GRAPH_SUCCESS ? static_cast<int>(names.size()) :
                                                                 static_cast<int>(source.GetInputsSize());
}

inline int GetMathOnnxOutputCount(const ge::Operator& source)
{
    std::vector<std::string> names;
    return source.GetAttr("output", names) == ge::GRAPH_SUCCESS ? static_cast<int>(names.size()) :
                                                                  static_cast<int>(source.GetOutputsSize());
}

inline float GetMathOnnxFloat(const nlohmann::json& attr)
{
    if (!attr.contains("f")) {
        return 0.0F; // proto3 omits zero-valued scalar fields.
    }
    const auto text = attr["f"].get<std::string>();
    char* end = nullptr;
    int parse_errno = 0;
    const float value = detail::StrToFloatCLocale(text.c_str(), &end, parse_errno);
    // ERANGE can also report a valid rounded subnormal (or zero). Preserve it.
    if (parse_errno == ERANGE && std::isinf(value)) {
        throw std::out_of_range("ONNX floating-point attribute overflow");
    }
    if (end == text.c_str() || end != text.c_str() + text.size()) {
        throw std::invalid_argument("invalid ONNX floating-point attribute");
    }
    return value;
}
} // namespace domi
#endif
