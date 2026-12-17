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
 * 用例说明：Max onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsMaxCall(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - N（int32）：迁移前取 node->input_size()（变长输入个数），迁移后取 op_src.GetInputsSize()；
 *     恒写出（含 0 个输入 = 迁移前空 NodeProto 的 input_size() == 0，仍 SUCCESS）；
 *   - name（string）：迁移前取 node->name()，迁移后取 op_src 的算子名（源名为空时回退 op_dest 名）；
 *   - original_type（string）：恒为 "ai.onnx::11::Max"（硬编码，不随注册 opset 变化）；
 *   - Max 无 ONNX 属性：迁移前不读取任何 protobuf attribute；迁移后 "attribute" JSON 若存在
 *     仅做合法性校验——非法 JSON → FAILED（迁移约定新增分支，失败先于任何属性写出），
 *     JSON 合法时不影响 N/name/original_type（无关属性一律忽略）；
 *   - 无 attribute 键 / attribute 数组为空 / attribute 非数组：SUCCESS。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，并以
 *     op_dest.GetDynamicInputNum("x") / GetDynamicOutputNum("y") 断言注册结果；
 *   - 迁移前 dynamic_cast 判空 → FAILED 的分支在解耦后不可达（无 Message 入参），不在覆盖范围；
 *   - Max 的数值语义（逐元素取大）由 om 端整网行为覆盖（见 om/gen_model_max.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/maximum/tests/ut/framework/test_max_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/max_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前输入个数来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
ge::Operator CreateSourceOperatorWithInputs(const std::string& attrs, size_t input_num)
{
    ge::Operator op_src = CreateSourceOperator(attrs);
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

// 同上：不带 "attribute" 键时也以 DynamicInputRegister 挂载 n 个输入
ge::Operator CreateSourceOperatorWithInputCount(size_t input_num)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

int32_t GetNAttr(const ge::Operator& op)
{
    int32_t n = -99;
    EXPECT_EQ(op.GetAttr("N", n), ge::GRAPH_SUCCESS);
    return n;
}

void ExpectNameAndOriginalType(const ge::Operator& op)
{
    std::string name;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    std::string original_type;
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Max");
}
} // namespace

// 场景1：正常解析——3 个输入 → N=3，同时写 name/original_type
TEST(OnnxMaxPluginTest, ParseWithThreeInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 3);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 3);
    ExpectNameAndOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：单输入——N=1（迁移前 input_size()==1 走 identity 分支）
TEST(OnnxMaxPluginTest, ParseWithSingleInput)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 1);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 1);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：未挂载输入（等价迁移前空 NodeProto）→ N=0 仍 SUCCESS 且照常写 name/original_type
TEST(OnnxMaxPluginTest, UseZeroNWhenNoInputsMounted)
{
    ge::Operator op_src = CreateSourceOperatorWithInputCount(0);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 0);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：无 attribute 键 → N 仍取自输入个数，SUCCESS
TEST(OnnxMaxPluginTest, SuccessWhenNoAttributeKey)
{
    ge::Operator op_src = CreateSourceOperatorWithInputCount(2);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：属性 JSON 合法但与 N/name 无关（Max 无 ONNX 属性）——属性内容被忽略，N 仍来自输入个数
TEST(OnnxMaxPluginTest, IgnoreAttributeJsonContentForInputsCount)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"unused","type":2,"i":7},{"name":"axis","type":7,"ints":[1,2]}]})", 2);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：attribute 顶层键存在但非数组（如 {"attribute":5}）→ 与空属性等价，SUCCESS
TEST(OnnxMaxPluginTest, SuccessWhenAttributeValueIsNotArray)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":5})", 3);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 3);
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：源算子名为空 → name 回退 op_dest 名（迁移前节点名为空串的对应行为）
TEST(OnnxMaxPluginTest, FallbackToDestNameWhenSourceNameEmpty)
{
    ge::Operator op_src = CreateOperator("");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "max_node");
}

// 场景4：大数量输入（16 路）——N 原样透传，不做上限校验
TEST(OnnxMaxPluginTest, ParseLargeInputCountPassthrough)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 16);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 16);
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写任何属性之前
TEST(OnnxMaxPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs("{", 2);
    ge::Operator op_dest = CreateOperator("max_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::FAILED);
    int32_t n = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败先于任何写出，含动态注册
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
}
