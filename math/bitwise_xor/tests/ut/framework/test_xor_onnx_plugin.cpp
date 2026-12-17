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
 * 用例说明：Xor onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前拼写 domi::parseParamsXor(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - name（string）：迁移前取 node->name()，迁移后取 op_src 的算子名（为空回退 op_dest 名）；
 *   - original_type（string）：恒为 "ai.onnx::11::Xor"（硬编码，不随注册 opset 变化）；
 *   - 输入/输出个数为**编译期常量** 2 / 1（迁移前 const int input = 2 / output = 1，不读
 *     node->input_size()；迁移后同样**不用** op_src.GetInputsSize()）；
 *   - Xor 无 ONNX 属性：迁移后 "attribute" JSON 若存在仅做合法性校验，非法 JSON → FAILED
 *     （迁移约定新增分支，失败先于任何属性写出）；合法时不影响 name/original_type；
 *   - 无 attribute 键 / attribute 数组为空 / attribute 非数组：SUCCESS；
 *   - 除上述外不写任何其它属性（无 N 等）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - DynamicInputRegister("x", 2) / DynamicOutputRegister("y", 1) 为编译期常量注册，注册结果
 *     由 UT 以 GetDynamicInputNum("x") / GetDynamicOutputNum("y") 断言；
 *   - 迁移前 dynamic_cast 判空 → FAILED 的分支在解耦后不可达（无 Message 入参），不在覆盖范围；
 *   - Xor 的数值语义（bool 逐元素异或，经 Cast(bool→int32) → BitwiseXor → Cast(int32→bool)
 *     组合实现）由 om 端整网行为覆盖（见 om/gen_model_xor.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/bitwise_xor/tests/ut/framework/test_xor_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/xor_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectNameAndOriginalType(const ge::Operator& op, const std::string& expect_name)
{
    std::string name;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, expect_name);
    std::string original_type;
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Xor");
}

// 迁移前只写 name / original_type：N 等属性不应出现
void ExpectOnlyNameAndOriginalType(const ge::Operator& op)
{
    int32_t n = -1;
    EXPECT_EQ(op.GetAttr("N", n), ge::GRAPH_FAILED);
    std::string upper;
    EXPECT_EQ(op.GetAttr("upper", upper), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——name 取源算子名，original_type 恒为 11::Xor
TEST(OnnxXorPluginTest, ParseWritesNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
    ExpectOnlyNameAndOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2); // 常量 2/1，与 op_src 挂载无关
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景4：输入个数与解析无关——迁移前即常量 2，不读节点输入个数；未挂载输入仍 SUCCESS
TEST(OnnxXorPluginTest, SuccessWhenNoInputsMounted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_src.GetInputsSize(), 0U);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景2：无 attribute 键 → SUCCESS
TEST(OnnxXorPluginTest, SuccessWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景2：attribute 数组为空 → SUCCESS
TEST(OnnxXorPluginTest, SuccessWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景4：属性 JSON 合法但内容与 Xor 无关（Xor 无 ONNX 属性）——内容被忽略
TEST(OnnxXorPluginTest, IgnoreAttributeJsonContent)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":-1},{"name":"f","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
    ExpectOnlyNameAndOriginalType(op_dest);
}

// 场景4：attribute 顶层键存在但非数组（{"attribute":0}）→ 与空属性等价，SUCCESS
TEST(OnnxXorPluginTest, SuccessWhenAttributeValueIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":0})");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景4：源算子名为空 → name 回退 op_dest 名
TEST(OnnxXorPluginTest, FallbackToDestNameWhenSourceNameEmpty)
{
    ge::Operator op_src = CreateOperator("");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "xor_node");
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写任何属性之前
TEST(OnnxXorPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[})");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::FAILED);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败路径不注册
}

// 场景3：非法 attribute JSON（非 JSON 文本）→ FAILED
TEST(OnnxXorPluginTest, ReturnFailedWhenAttributeJsonNotJson)
{
    ge::Operator op_src = CreateSourceOperator("not a json");
    ge::Operator op_dest = CreateOperator("xor_node");

    EXPECT_EQ(domi::parseParamsXor(op_src, op_dest), domi::FAILED);
    ExpectOnlyNameAndOriginalType(op_dest);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}
