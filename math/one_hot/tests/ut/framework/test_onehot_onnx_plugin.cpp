/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * 用例说明：OneHot onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/one_hot/framework/onehot_onnx_plugin.cpp（注册算子名 "PartitionedCall"，
 * OriginOpType 为 ai.onnx::9~18::OneHot），期望迁移后的解析函数保持签名
 * domi::ParseParamsOnehotCall(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *
 *   - axis（**迁移前无 type 校验**，只按属性名命中）：初值 -1；
 *       命中第一个 name=="axis" 的属性即取值并 break → **同名属性重复时首个生效**；
 *       i 键缺省（GE 序列化省略值为 0 的标量）按 0 处理——因此 type=FLOAT 且只有 f 键
 *       （无 i 键）的 axis 属性会把 axis 覆盖为 0，而不是保持默认 -1；
 *       任意 type（INT/FLOAT/INTS...）都能命中；
 *   - axis 缺失（含无 "attribute" 键 / 空数组）→ 保持默认 -1，返回 SUCCESS；
 *   - 恒定写出（解析成功时）：SetAttr("axis", axis)（int32）、SetAttr("name", op_src 名称)
 *     （迁移前为 node->name()）、DynamicInputRegister("x", 3)、DynamicOutputRegister("y", 1)
 *     （固定常量注册，由 UT 以 GetDynamicInputNum/GetDynamicOutputNum 断言）、
 *     SetAttr("original_type", "ai.onnx::11::OneHot")；
 *   - 非法 attribute JSON → FAILED（此时不写任何属性：全部写出动作都在解析之后）；
 *   - ParseOpToGraphFn 拆图函数（含 values 为 bool 时的 Cast 插入）不在本次迁移范围，UT 不覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/one_hot/tests/ut/framework/test_onehot_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "../../../framework/onehot_onnx_plugin.cpp"

// UT 打桩：math_op_host_ut 不链接 runtime 动态库，而 onehot_onnx_plugin.cpp 的
// REGISTER_CUSTOM_OP 引用了 ParseOpToGraphOnehot -> IsIndexModeSupported -> rtGetSocSpec。
// 按仓内统一约定从 ASCEND_NPU_ARCH 环境变量注入架构；弱定义在链接真实运行库或强桩时自动让位。
extern "C" {
__attribute__((weak)) int32_t rtGetSocSpec(const char* label, const char* key, char* val, const uint32_t maxLen)
{
    const char* arch = std::getenv("ASCEND_NPU_ARCH");
    if (arch == nullptr || label == nullptr || key == nullptr || val == nullptr || maxLen == 0 ||
        std::strcmp(label, "version") != 0 || std::strcmp(key, "NpuArch") != 0) {
        return 1;
    }
    const int written = std::snprintf(val, maxLen, "%s", arch);
    return (written >= 0 && static_cast<uint32_t>(written) < maxLen) ? 0 : 1;
}
}

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, const std::string& name = "src")
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt32Attr(const ge::Operator& op, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectSourceName(const ge::Operator& op, const std::string& expect)
{
    std::string name;
    ASSERT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, expect);
}
} // namespace

// 场景1：正常解析——axis=1 写入 axis 属性（int32）；恒定写 original_type 与 name
TEST(OnnxOneHotPluginTest, ParseAxisAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", 1);
    ExpectSourceName(op_dest, "src");
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::OneHot");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3); // 固定注册 3 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：axis 为负值（ONNX 允许）——原值透传，不做合法性校验
TEST(OnnxOneHotPluginTest, ParseNegativeAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", -2);
}

// 场景2：axis 缺失（attribute 为空数组）→ 默认 -1，SUCCESS
TEST(OnnxOneHotPluginTest, UseDefaultAxisWhenAttributeEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", -1);
    ExpectSourceName(op_dest, "src");
}

// 场景2：无 "attribute" 键 → 默认 -1，SUCCESS
TEST(OnnxOneHotPluginTest, UseDefaultAxisWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("onehot_src");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", -1);
    ExpectSourceName(op_dest, "onehot_src");
}

// 场景4：axis=0（GE 省略零值 i 键）→ i 键缺省按 0，仍覆盖默认 -1
TEST(OnnxOneHotPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", 0);
}

// 场景4：axis 属性重复——迁移前命中首个即 break，首个生效
TEST(OnnxOneHotPluginTest, ParseFirstAxisWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":2},{"name":"axis","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", 2);
}

// 场景4：axis 的 type 非 INT（误标为 FLOAT，只有 f 键）——迁移前无 type 校验：
// 命中后取 i（缺省）→ 0，即**覆盖默认值 -1 为 0**（与"type 不符按缺失"的其它算子在行为上不同）
TEST(OnnxOneHotPluginTest, ParseFloatTypedAxisStillOverridesDefaultWithZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", 0);
}

// 场景2：无关属性（含名为 axes 的近似属性）一律忽略 → 默认 -1
TEST(OnnxOneHotPluginTest, IgnoreAttributesNotNamedAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":2,"i":3},{"name":"other","type":3,"s":"x"}]})");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "axis", -1);
}

// 场景3：非法 attribute JSON → FAILED；此时不写任何属性（写出动作都在解析之后）
TEST(OnnxOneHotPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("onehot");

    EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::FAILED);
    int32_t axis = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败路径不注册
}

// 场景4：axis 超出 INT32 范围（如 2^32-1 不可截断为合法轴 -1）→ FAILED
TEST(OnnxOneHotPluginTest, ReturnFailedWhenAxisExceedsInt32Range)
{
    const char* bad_axes[] = {"4294967295", "-4294967297"};
    for (const char* bad_axis : bad_axes) {
        SCOPED_TRACE(bad_axis);
        const std::string attrs = std::string(R"({"attribute":[{"name":"axis","type":2,"i":)") + bad_axis + R"(}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("onehot");

        EXPECT_EQ(domi::ParseParamsOnehotCall(op_src, op_dest), domi::FAILED);
        int32_t axis = 0;
        EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    }
}
