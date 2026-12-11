/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <clocale>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include "math_onnx_json_util.h"

namespace {
class ScopedNumericLocale {
public:
    explicit ScopedNumericLocale(const char* target)
    {
        const char* prev = std::setlocale(LC_NUMERIC, nullptr);
        saved_ = (prev != nullptr) ? prev : "C";
        active_ = (std::setlocale(LC_NUMERIC, target) != nullptr);
    }

    ~ScopedNumericLocale() { (void)std::setlocale(LC_NUMERIC, saved_.c_str()); }
    ScopedNumericLocale(const ScopedNumericLocale&) = delete;
    ScopedNumericLocale& operator=(const ScopedNumericLocale&) = delete;

    bool IsActive() const { return active_; }

private:
    std::string saved_;
    bool active_ = false;
};
} // namespace

TEST(MathOnnxJsonUtil, PreservesSubnormalFloats)
{
    EXPECT_EQ(domi::GetMathOnnxFloat({{"f", "1e-40"}}), 1e-40F);
    EXPECT_EQ(domi::GetMathOnnxFloat({{"f", "-1e-40"}}), -1e-40F);
    EXPECT_EQ(domi::GetMathOnnxFloat({{"f", "1.401298464324817e-45"}}), std::numeric_limits<float>::denorm_min());
}

TEST(MathOnnxJsonUtil, RejectsInvalidFloats)
{
    for (const auto* value : {"", ".", "invalid", "1.0garbage", "1.2.3", "0,25", "1e100"}) {
        EXPECT_THROW(domi::GetMathOnnxFloat({{"f", value}}), std::exception);
    }
    EXPECT_EQ(domi::GetMathOnnxFloat(nlohmann::json::object()), 0.0F);
    EXPECT_TRUE(std::signbit(domi::GetMathOnnxFloat({{"f", "-0"}})));
}

TEST(MathOnnxJsonUtil, ParsesDotDecimalUnderCommaNumericLocale)
{
    constexpr const char* kCommaLocales[] = {
        "de_DE.UTF-8",
        "de_DE.utf8",
        "fr_FR.UTF-8",
        "fr_FR.utf8",
    };
    for (const char* candidate : kCommaLocales) {
        ScopedNumericLocale guard(candidate);
        if (!guard.IsActive()) {
            continue;
        }
        const std::lconv* conv = std::localeconv();
        if (conv == nullptr || conv->decimal_point == nullptr || std::string(conv->decimal_point) != ",") {
            continue;
        }
        EXPECT_EQ(domi::GetMathOnnxFloat({{"f", "0.25"}}), 0.25F);
        EXPECT_EQ(domi::GetMathOnnxFloat({{"f", "-0.5"}}), -0.5F);
        EXPECT_EQ(domi::GetMathOnnxFloat({{"f", "1.401298464324817e-45"}}), std::numeric_limits<float>::denorm_min());
        EXPECT_TRUE(std::signbit(domi::GetMathOnnxFloat({{"f", "-0.0"}})));
        EXPECT_THROW(domi::GetMathOnnxFloat({{"f", "0,25"}}), std::invalid_argument);
        EXPECT_THROW(domi::GetMathOnnxFloat({{"f", "1.2.3"}}), std::invalid_argument);

        // Verify caller's active comma-decimal locale was preserved after both success and exception.
        char* end = nullptr;
        EXPECT_EQ(std::strtof("0,5", &end), 0.5F);
        EXPECT_NE(end, nullptr);
        EXPECT_EQ(*end, '\0');
        return;
    }
    GTEST_SKIP() << "No comma-decimal LC_NUMERIC locale installed in test environment.";
}

TEST(MathOnnxJsonUtil, UsesOnnxPortNamesBeforeRegisteredPorts)
{
    ge::Operator source("src", "TestOp");
    source.DynamicInputRegister("x", 1);
    source.DynamicOutputRegister("y", 1);
    EXPECT_EQ(domi::GetMathOnnxInputCount(source), 1);
    EXPECT_EQ(domi::GetMathOnnxOutputCount(source), 1);
    source.SetAttr("input", std::vector<std::string>{"x", "", "max"});
    source.SetAttr("output", std::vector<std::string>{"a", "b"});
    EXPECT_EQ(domi::GetMathOnnxInputCount(source), 3);
    EXPECT_EQ(domi::GetMathOnnxOutputCount(source), 2);
}
