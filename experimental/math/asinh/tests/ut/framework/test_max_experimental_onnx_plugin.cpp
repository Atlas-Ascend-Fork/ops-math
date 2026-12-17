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
 * 用例说明：Max onnx 插件 protobuf 解耦迁移的行为契约（experimental 目录版本，
 * 对应 experimental/math/asinh/framework/max_onnx_plugin.cpp）。
 * 该文件与 math/maximum/framework/max_onnx_plugin.cpp 是同一个算子 Max 的两份独立注册
 * （各自一份 ParseParamsMaxCall，迁移前仅有日志文案差异），迁移后的可观测语义一致：
 *   - N（int32）：迁移前取 node->input_size()，迁移后取 op_src.GetInputsSize()，恒写出
 *     （0 个输入 = 迁移前空 NodeProto 的 input_size() == 0，仍 SUCCESS）；
 *   - name（string）：迁移前取 node->name()，迁移后取 op_src 的算子名（为空回退 op_dest 名）；
 *   - original_type（string）：恒为 "ai.onnx::11::Max"（硬编码，不随注册 opset 变化）；
 *   - Max 无 ONNX 属性：迁移后 "attribute" JSON 若存在仅做合法性校验，非法 JSON → FAILED
 *     （迁移约定新增分支，失败先于任何属性写出）；合法时不影响 N/name/original_type；
 *   - 无 attribute 键 / attribute 数组为空 / attribute 非数组：SUCCESS。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，并以
 *     op_dest.GetDynamicInputNum("x") / GetDynamicOutputNum("y") 断言注册结果；
 *   - 迁移前 dynamic_cast 判空 → FAILED 的分支在解耦后不可达（无 Message 入参），不在覆盖范围；
 *   - Max 的数值语义（逐元素取大）由 om 端整网行为覆盖；本文件与 maximum 版本共用
 *     om/gen_model_max.py。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * experimental/math/asinh/tests/ut/framework/test_max_experimental_onnx_plugin.cpp）。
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

int32_t GetNAttr(const ge::Operator& op)
{
    int32_t n = -99;
    EXPECT_EQ(op.GetAttr("N", n), ge::GRAPH_SUCCESS);
    return n;
}

void ExpectNameAndOriginalType(const ge::Operator& op, const std::string& expect_name)
{
    std::string name;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, expect_name);
    std::string original_type;
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Max");
}
} // namespace

// 场景1：正常解析——3 个输入 → N=3，name 取源算子名，original_type 恒为 11::Max
TEST(OnnxMaxExperimentalPluginTest, ParseThreeInputsWritesNNameAndOriginalType)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 3);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 3);
    ExpectNameAndOriginalType(op_dest, "src");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：单输入——N=1
TEST(OnnxMaxExperimentalPluginTest, ParseOneInputWritesN)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 1);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 1);
}

// 场景2：未挂载输入（等价迁移前空 NodeProto）→ N=0 仍 SUCCESS
TEST(OnnxMaxExperimentalPluginTest, ZeroNWhenNoInputsMounted)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 0);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景2：无 attribute 键 → 直接从输入个数取 N，SUCCESS
TEST(OnnxMaxExperimentalPluginTest, SuccessWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 4);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 4);
}

// 场景4：attribute 数组为空 → N 仍来自输入个数，SUCCESS
TEST(OnnxMaxExperimentalPluginTest, SuccessWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 3);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 3);
}

// 场景4：属性 JSON 合法但内容与 N/name 无关（Max 无 ONNX 属性）——内容被忽略
TEST(OnnxMaxExperimentalPluginTest, JsonAttributeContentIgnored)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"keepdims","type":2,"i":1},{"name":"axes","type":7,"ints":[]}]})", 5);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 5);
    ExpectNameAndOriginalType(op_dest, "src");
}

// 场景4：源算子名为空 → name 回退 op_dest 名
TEST(OnnxMaxExperimentalPluginTest, FallbackToDestNameWhenSourceNameEmpty)
{
    ge::Operator op_src = CreateOperator("");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    ExpectNameAndOriginalType(op_dest, "max_exp_node");
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED，且未写任何属性
TEST(OnnxMaxExperimentalPluginTest, ReturnFailedWhenAttributeJsonMalformed)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[})", 2);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::FAILED);
    int32_t n = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n), ge::GRAPH_FAILED);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败先于任何写出，含动态注册
}

// 场景3：非法 attribute JSON（根节点截断）→ FAILED
TEST(OnnxMaxExperimentalPluginTest, ReturnFailedWhenAttributeJsonTruncated)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs("[1,", 3);
    ge::Operator op_dest = CreateOperator("max_exp_node");

    EXPECT_EQ(domi::ParseParamsMaxCall(op_src, op_dest), domi::FAILED);
    int32_t n = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n), ge::GRAPH_FAILED);
}
