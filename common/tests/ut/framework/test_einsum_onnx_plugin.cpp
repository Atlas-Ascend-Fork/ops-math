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
 * 用例说明：Einsum onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/einsum_onnx_plugin.cpp（注册 ATC 算子 "Einsum"，
 * OriginOpType ai.onnx::8..18::Einsum），期望迁移后保持函数名
 * domi::ParseParamsEinsum(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - equation：仅采信 name=="equation" 且 type==STRING（JSON type=3）的属性；同名属性
 *     出现多次时后出现者生效（迁移前循环无 break）；
 *   - equation 缺失 / 无 attribute 键 / 空属性数组 / type 不符（如误标为 INT）/ 属性存在但
 *     s 键缺省（proto3 省略空串）→ equation_value 为空串 → FAILED
 *     （"Attr of equation must be not null."）——迁移前该判定本就基于"值为空"，与属性是否
 *     存在无关，迁移后保持一致；
 *   - N 与动态输入：迁移前 input_size = node->input_size()，解耦后等价读取
 *     op_src.GetInputsSize()；值为 0 合法（不判失败），写出 N(int) 并
 *     DynamicInputRegister("x", input_size)（UT 以 op_dest.GetDynamicInputNum("x") 断言）；
 *   - 成功时写出的属性只有 equation（std::string）与 N（int），不写 name/original_type 等；
 *   - 迁移后新增失败分支：非法 attribute JSON / s 键类型非字符串（nlohmann 抛异常）→ FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，构造"op_src 已挂载 n 个输入"；
 *   - 本插件不读取输入数据（无 GetInputConstData / GetInputDesc），全部语义来自
 *     op_src 的 "attribute" JSON 字符串；
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失，不在覆盖范围；
 *   - equation 的取值合法性（如 "ij,jk->ik" 的矩阵乘法语义）不属于插件解析契约，
 *     由 om 端整网/精度验证覆盖（见 om/gen_model_einsum.py）。
 * 建议放置：common/tests/ut/framework/test_einsum_onnx_plugin.cpp，
 * include 相对路径写 "../../../src/framework/einsum_onnx_plugin.cpp"。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../src/framework/einsum_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前 input_size 来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
ge::Operator CreateSourceOperatorWithInputs(const std::string& attrs, size_t input_num)
{
    ge::Operator op_src = CreateSourceOperator(attrs);
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

void ExpectNoAttributes(const ge::Operator& op_dest)
{
    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
    int32_t int_value = 0;
    EXPECT_EQ(op_dest.GetAttr("N", int_value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——equation 与 N（输入个数）逐一校验
TEST(OnnxEinsumPluginTest, ParseEquationAndInputNum)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"equation","type":3,"s":"ij,jk->ik"}]})", 2);
    ge::Operator op_dest = CreateOperator("einsum");
    std::string equation;
    int32_t input_num = -1;

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("equation", equation), ge::GRAPH_SUCCESS);
    EXPECT_EQ(equation, "ij,jk->ik");
    EXPECT_EQ(op_dest.GetAttr("N", input_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_num, 2);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
}

// 场景1：正常解析——单输入/多输入变体，N 随 GetInputsSize() 变化
TEST(OnnxEinsumPluginTest, ParseInputNumFromSourceOp)
{
    const size_t input_num_cases[] = {0, 1, 5};
    for (size_t input_num : input_num_cases) {
        ge::Operator op_src = CreateSourceOperatorWithInputs(
            R"({"attribute":[{"name":"equation","type":3,"s":"...->..."}]})", input_num);
        ge::Operator op_dest = CreateOperator("einsum");
        int32_t n_value = -1;

        EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::SUCCESS);
        EXPECT_EQ(op_dest.GetAttr("N", n_value), ge::GRAPH_SUCCESS);
        EXPECT_EQ(n_value, static_cast<int32_t>(input_num));
        EXPECT_EQ(op_dest.GetDynamicInputNum("x"), static_cast<int32_t>(input_num));
    }
}

// 场景4：同名 equation 属性重复出现——迁移前循环无 break，后者生效
TEST(OnnxEinsumPluginTest, LastEquationWinsWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"equation","type":3,"s":"ij,jk->ik"},{"name":"equation","type":3,"s":"i->ii"}]})", 3);
    ge::Operator op_dest = CreateOperator("einsum");
    std::string equation;

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("equation", equation), ge::GRAPH_SUCCESS);
    EXPECT_EQ(equation, "i->ii");
}

// 场景2/3：equation 缺失（无 attribute 键）→ FAILED，且不写任何属性
TEST(OnnxEinsumPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景2/3：空属性数组 → FAILED
TEST(OnnxEinsumPluginTest, ReturnFailedWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：equation 属性存在但 s 键缺省（proto3 省略空串）→ 空串 → FAILED
TEST(OnnxEinsumPluginTest, ReturnFailedWhenSKeyOmitted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"equation","type":3}]})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}

// 场景3：equation 为空串（显式 s=""）→ FAILED
TEST(OnnxEinsumPluginTest, ReturnFailedWhenEquationEmptyString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"equation","type":3,"s":""}]})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}

// 场景4：type 不符（误标为 INT）→ 按缺失处理 → FAILED（即使带了 i 值也不采纳）
TEST(OnnxEinsumPluginTest, IgnoreEquationWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"equation","type":2,"i":42}]})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}

// 场景4：未知属性一律忽略 → equation 仍缺失 → FAILED
TEST(OnnxEinsumPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"alpha","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增分支）
TEST(OnnxEinsumPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}

// 场景3：s 键值类型非字符串（GE 序列化不会产生，属非法 JSON）→ nlohmann 抛异常 → FAILED
TEST(OnnxEinsumPluginTest, ReturnFailedWhenSValueNotString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"equation","type":3,"s":5}]})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}

// 场景4：attribute 键存在但不是数组（如对象）——按无属性处理 → FAILED
TEST(OnnxEinsumPluginTest, ReturnFailedWhenAttributeNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"equation","type":3,"s":"i->i"}})");
    ge::Operator op_dest = CreateOperator("einsum");

    EXPECT_EQ(domi::ParseParamsEinsum(op_src, op_dest), domi::FAILED);
}
