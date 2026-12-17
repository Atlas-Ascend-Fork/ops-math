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
 * 用例说明：Min onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持迁移前签名与拼写：
 *   domi::OpMinUpdateInfo / ParseParamsMinCall / ParseParamsMinCallV9 / ParseParamsMinCallV12 /
 *   ParseParamsMinCallV13（均为 const ge::Operator&, ge::Operator&），并保持迁移前语义：
 *   - OpMinUpdateInfo（四个包装函数共用的公共解析）：
 *       · N（int32）：迁移前取 node->input_size()，迁移后取 op_src.GetInputsSize()，恒写出
 *         （0 个输入 = 迁移前空 NodeProto 的 input_size() == 0，仍 SUCCESS）；
 *       · name（string）：迁移前取 node->name()，迁移后取 op_src 的算子名（为空回退 op_dest 名）；
 *       · **不写 original_type**（由包装函数负责）；
 *   - ParseParamsMinCall / V9 / V12 / V13：OpMinUpdateInfo 失败即 FAILED（不写 original_type）；
 *     成功后再写 original_type，值分别为 "ai.onnx::11::Min" / "ai.onnx::9::Min" /
 *     "ai.onnx::12::Min" / "ai.onnx::13::Min"（硬编码，不随注册 opset 变化）；
 *   - Min 无 ONNX 属性：迁移后 "attribute" JSON 若存在仅做合法性校验，非法 JSON → FAILED
 *     （迁移约定新增分支，失败先于任何属性写出，四个包装函数统一传播）；
 *   - 无 attribute 键 / attribute 数组为空 / attribute 非数组：SUCCESS。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，并以
 *     op_dest.GetDynamicInputNum("x") / GetDynamicOutputNum("y") 断言注册结果；
 *   - 迁移前 dynamic_cast 判空 → FAILED 的分支在解耦后不可达（无 Message 入参），不在覆盖范围；
 *   - Min 的数值语义（逐元素取小）由 om 端整网行为覆盖（见 om/gen_model_min.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/minimum/tests/ut/framework/test_min_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/min_onnx_plugin.cpp"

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

void ExpectNameAndOriginalType(const ge::Operator& op, const std::string& expect_original_type)
{
    std::string name;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    std::string original_type;
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, expect_original_type);
}
} // namespace

// 场景1：ParseParamsMinCall（opset 11 组）——3 个输入 → N=3 + name + original_type=11::Min
TEST(OnnxMinPluginTest, ParseParamsMinCallWritesOriginalTypeV11)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 3);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 3);
    ExpectNameAndOriginalType(op_dest, "ai.onnx::11::Min");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：ParseParamsMinCallV9（opset 8/9/10 组）——original_type=9::Min
TEST(OnnxMinPluginTest, ParseParamsMinCallV9WritesOriginalTypeV9)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCallV9(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    ExpectNameAndOriginalType(op_dest, "ai.onnx::9::Min");
}

// 场景1：ParseParamsMinCallV12（opset 12 组）——original_type=12::Min
TEST(OnnxMinPluginTest, ParseParamsMinCallV12WritesOriginalTypeV12)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCallV12(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    ExpectNameAndOriginalType(op_dest, "ai.onnx::12::Min");
}

// 场景1：ParseParamsMinCallV13（opset 13..18 组）——original_type=13::Min
TEST(OnnxMinPluginTest, ParseParamsMinCallV13WritesOriginalTypeV13)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 4);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCallV13(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 4);
    ExpectNameAndOriginalType(op_dest, "ai.onnx::13::Min");
}

// 场景1：公共解析 OpMinUpdateInfo 单独调用——只写 N/name，**不写** original_type
TEST(OnnxMinPluginTest, OpMinUpdateInfoWritesNAndNameButNotOriginalType)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::OpMinUpdateInfo(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
}

// 场景2：未挂载输入（等价迁移前空 NodeProto）→ N=0 仍 SUCCESS
TEST(OnnxMinPluginTest, UseZeroNWhenNoInputsMounted)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 0);
    ExpectNameAndOriginalType(op_dest, "ai.onnx::11::Min");
}

// 场景2：无 attribute 键 → 直接从输入个数取 N，SUCCESS
TEST(OnnxMinPluginTest, SuccessWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 5);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCallV13(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 5);
}

// 场景4：属性 JSON 合法但与 N/name 无关（Min 无 ONNX 属性）——内容被忽略
TEST(OnnxMinPluginTest, IgnoreAttributeJsonContentForInputsCount)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"axis","type":2,"i":-1},{"name":"ints","type":7,"ints":[]}]})", 4);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 4);
    ExpectNameAndOriginalType(op_dest, "ai.onnx::11::Min");
}

// 场景4：attribute 顶层键存在但非数组 → 与空属性等价，SUCCESS
TEST(OnnxMinPluginTest, SuccessWhenAttributeValueIsNotArray)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":{"name":"x"}})", 2);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
}

// 场景4：源算子名为空 → name 回退 op_dest 名
TEST(OnnxMinPluginTest, FallbackToDestNameWhenSourceNameEmpty)
{
    ge::Operator op_src = CreateOperator("");
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCallV9(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetNAttr(op_dest), 2);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "min_node");
}

// 场景3：非法 attribute JSON → FAILED；四个包装函数都经 OpMinUpdateInfo 传播 FAILED，
// 且失败发生在写任何属性之前（N/name/original_type 均未写出）
TEST(OnnxMinPluginTest, ReturnFailedWhenAttributeJsonInvalidForAllVersions)
{
    const char* invalid_json = R"({"attribute":[)";
    ge::Operator op_dest_v11 = CreateOperator("min_node");
    ge::Operator op_dest_v9 = CreateOperator("min_node");
    ge::Operator op_dest_v12 = CreateOperator("min_node");
    ge::Operator op_dest_v13 = CreateOperator("min_node");

    EXPECT_EQ(domi::ParseParamsMinCall(CreateSourceOperatorWithInputs(invalid_json, 3), op_dest_v11), domi::FAILED);
    EXPECT_EQ(domi::ParseParamsMinCallV9(CreateSourceOperatorWithInputs(invalid_json, 3), op_dest_v9), domi::FAILED);
    EXPECT_EQ(domi::ParseParamsMinCallV12(CreateSourceOperatorWithInputs(invalid_json, 3), op_dest_v12), domi::FAILED);
    EXPECT_EQ(domi::ParseParamsMinCallV13(CreateSourceOperatorWithInputs(invalid_json, 3), op_dest_v13), domi::FAILED);

    for (ge::Operator* op_dest : {&op_dest_v11, &op_dest_v9, &op_dest_v12, &op_dest_v13}) {
        int32_t n = -1;
        EXPECT_EQ(op_dest->GetAttr("N", n), ge::GRAPH_FAILED);
        std::string name;
        EXPECT_EQ(op_dest->GetAttr("name", name), ge::GRAPH_FAILED);
        std::string original_type;
        EXPECT_EQ(op_dest->GetAttr("original_type", original_type), ge::GRAPH_FAILED);
        EXPECT_EQ(op_dest->GetDynamicInputNum("x"), 0); // 失败先于任何写出，含动态注册
        EXPECT_EQ(op_dest->GetDynamicOutputNum("y"), 0);
    }
}
