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
 * 用例说明：PhonyConcat onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/phony_concat_onnx_plugin.cpp（注册算子名 "PhonyConcat"，
 * OriginOpType ai.onnx::8~18::PhonyConcat），期望迁移后的解析函数保持签名
 * domi::ParseParamsPhonyConcat(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *
 *   - 初值：concat_dim = {0}（int64 列表）、N = {node->input_size()} → 迁移后
 *     {op_src.GetInputsSize()}、keep_input_offset = true（bool）；
 *   - concat_dim / N（INTS，type=7）：命中且 ints 非空时**先 clear 再整表替换**；
 *     ints 为空数组或 ints 键缺省（proto3 省略空列表）时**不 clear、不追加**，
 *     即保持当前值（初值或前一个同名属性的结果）；
 *   - keep_input_offset（INT，type=2）：**只有显式取到 0 才置 false**（非 0 不做任何修改，
 *     属性缺失保持初值 true）；i 键缺省（GE 省略零值）按 0 → false；
 *   - type 非对应类型（INTS/INT）的属性按缺失处理，不失败；无关属性忽略；
 *   - 恒定写出：concat_dim、N、keep_input_offset（bool）、original_type
 *     "ai.onnx::12::PhonyConcat"（字符串）、DynamicInputRegister("x", 输入个数)
 *     （注册结果由 UT 以 GetDynamicInputNum("x") 断言）；
 *   - 本插件**无业务失败分支**：无 "attribute" 键 / 空数组 → SUCCESS + 初值；
 *   - 非法 attribute JSON → FAILED。
 *
 * 输入个数说明：迁移前取 node->input_size()，迁移后取 op_src.GetInputsSize()；
 * UT 用 DynamicInputRegister("x", n) 在 op_src 上挂载 n 个输入构造（注册的 num 计入
 * GetInputsSize()；裸 op_src 返回 0，与迁移前空 NodeProto 的 input_size()=0 一致）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_phony_concat_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/phony_concat_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt64ListAttr(const ge::Operator& op, const char* name, const std::vector<int64_t>& expect)
{
    std::vector<int64_t> value;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectOriginalType(const ge::Operator& op)
{
    std::string original_type;
    ASSERT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::12::PhonyConcat");
}
} // namespace

// 场景1：正常解析——concat_dim=[1,2]、N=[3]，keep_input_offset 缺省保持 true
TEST(OnnxPhonyConcatPluginTest, ParseConcatDimAndN)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"concat_dim","type":7,"ints":[1,2]},{"name":"N","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{1, 2});
    ExpectInt64ListAttr(op_dest, "N", std::vector<int64_t>{3});
    ExpectBoolAttr(op_dest, "keep_input_offset", true);
    ExpectOriginalType(op_dest);
}

// 场景2：无 "attribute" 键——NULL 属性下 concat_dim 取初值 {0}、N 取输入个数、keep 为 true
TEST(OnnxPhonyConcatPluginTest, UseDefaultValuesWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 3); // 已挂载 3 个输入（迁移前 node->input_size()=3）
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{0});
    ExpectInt64ListAttr(op_dest, "N", std::vector<int64_t>{3});
    ExpectBoolAttr(op_dest, "keep_input_offset", true);
    ExpectOriginalType(op_dest);
}

// 场景1：DynamicInputRegister("x", 输入个数)——个数取 op_src.GetInputsSize()，注册到 op_dest
TEST(OnnxPhonyConcatPluginTest, RegistersDynamicInputCountFromInputsSize)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 3);
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0); // 本插件不注册输出
}

// 场景2：attribute 为空数组 + 裸 op_src（未挂载输入）→ N 的初值为 {0}
TEST(OnnxPhonyConcatPluginTest, UseZeroInputCountWhenInputsNotAttached)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{0});
    ExpectInt64ListAttr(op_dest, "N", std::vector<int64_t>{0});
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 0 个输入 → 注册 num 为 0
}

// 场景1：负值 / 单元素列表原值透传
TEST(OnnxPhonyConcatPluginTest, ParseNegativeValues)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"concat_dim","type":7,"ints":[-1]},{"name":"N","type":7,"ints":[-2,-3]}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{-1});
    ExpectInt64ListAttr(op_dest, "N", std::vector<int64_t>{-2, -3});
}

// 场景4：空 ints 列表**不清空**之前的值（迁移前 num==0 时既不 clear 也不追加）
TEST(OnnxPhonyConcatPluginTest, ParseEmptyIntsKeepsCurrentValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"concat_dim","type":7,"ints":[5]},)"
                                               R"({"name":"concat_dim","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{5});
}

// 场景4：同名 concat_dim 非空属性重复——后者整体替换前者（先 clear 再 append）
TEST(OnnxPhonyConcatPluginTest, ReplaceOnSecondNonEmptyAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"concat_dim","type":7,"ints":[1]},)"
                                               R"({"name":"concat_dim","type":7,"ints":[7,8]}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{7, 8});
}

// 场景1：keep_input_offset=0 → false（仅显式 0 生效）
TEST(OnnxPhonyConcatPluginTest, ParseKeepInputOffsetZeroBecomesFalse)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keep_input_offset","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "keep_input_offset", false);
}

// 场景1：keep_input_offset 为非 0 值（2 / -1）→ 保持 true（迁移前不做赋值）
TEST(OnnxPhonyConcatPluginTest, ParseKeepInputOffsetNonZeroStaysTrue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keep_input_offset","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "keep_input_offset", true);
}

// 场景4：keep_input_offset 取 0 值但 GE 省略 i 键 → 按 0 → false（不落回默认 true）
TEST(OnnxPhonyConcatPluginTest, ParseKeepInputOffsetZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keep_input_offset","type":2}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "keep_input_offset", false);
}

// 场景4：type 不符（concat_dim 误标 INT、keep_input_offset 误标 FLOAT）→ 按缺失处理，不失败
TEST(OnnxPhonyConcatPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"concat_dim","type":2,"i":4},)"
                                               R"({"name":"keep_input_offset","type":1,"f":"0.0"},)"
                                               R"({"name":"other","type":7,"ints":[9,9]}]})");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "concat_dim", std::vector<int64_t>{0});
    ExpectBoolAttr(op_dest, "keep_input_offset", true);
}

// 场景3：非法 attribute JSON → FAILED（本插件唯一业务失败分支之外的新增分支）
TEST(OnnxPhonyConcatPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":)");
    ge::Operator op_dest = CreateOperator("phony_concat");

    EXPECT_EQ(domi::ParseParamsPhonyConcat(op_src, op_dest), domi::FAILED);
    std::vector<int64_t> value;
    EXPECT_EQ(op_dest.GetAttr("concat_dim", value), ge::GRAPH_FAILED);
}
