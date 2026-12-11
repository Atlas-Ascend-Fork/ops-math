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
 * 用例说明：Transpose onnx 插件 protobuf 解耦迁移的行为契约（对应插件文件
 * conversion/transpose/framework/transpose_onnx_plugin.cpp，注册 origin op type
 * ai.onnx::8..18::Transpose，PartitionedCall + ImplyType::TVM）。
 * 期望迁移后的解析函数保持签名与拼写 domi::ParseParamsTranspose(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前 ParseParamsTranspose(const ge::onnx::NodeProto*, ge::Operator&) 的语义：
 *   - perm（INTS，repeated int64 收窄为 std::vector<int32_t>）→ op_dest 属性 perm
 *     （std::vector<int32_t>，恒写出：perm 缺失/attribute 数组为空/无 attribute 键时写空列表）；
 *     perm 顺序原样保留，含 0 元素（如 [0,2,1]）不得被当作"零值省略"丢弃；
 *     迁移前不做 type 校验之外的范围校验，负值/越界值原样透传；
 *   - 迁移前 name 取 NodeProto::name()（节点名，非 attribute）；迁移后 NodeProto 不可达，
 *     按仓内迁移约定改由 op_src 的算子名承载，源算子名为空时回退 op_dest 算子名；
 *   - perm 属性名不符（如其他属性）/ perm 的 type 不是 INTS（如误标为 FLOAT）：
 *     按缺失处理（迁移前取 ints 字段为空），写空列表并返回 SUCCESS；
 *   - perm 为 INTS 但 ints 键缺失（proto3 省略空 repeated 字段）或 ints 为 []：写空列表，
 *     返回 SUCCESS；图构建保留空 perm Const，待推导出输入秩后由融合 Pass 填充逆序轴；
 *   - 非法 attribute JSON → FAILED；JSON 结构非法（如 ints 非数组）→ FAILED，均不写属性。
 *
 *   - 成功路径固定注册：DynamicInputRegister("args", N)（N = 迁移前 node->input_size() /
 *     迁移后 op_src.GetInputsSize()）、DynamicOutputRegister("output", 1)；注册结果由 UT 断言
 *     （含挂载 2 输入的用例），注册在属性写出之后、返回 SUCCESS 之前执行；
 *
 * 本 UT 不覆盖的部分（已确认不影响上述契约用例）：
 *   - 迁移前"dynamic_cast 到 NodeProto 失败即 FAILED"的分支随 protobuf 解耦消失，无对应场景；
 *   - 输入数据（迁移前/后均来自算子输入而非 "attribute" JSON）本插件未读取，无相关用例；
 *   - 空 perm Const 到逆序轴的替换由 test_transpose_empty_perm_fusion_pass.cpp 覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/transpose/tests/ut/framework/test_transpose_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/transpose_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——perm=[0,2,1]（含 0 元素）顺序原样转写为 int32 列表；
// name 取源算子名；original_type 固定为 ai.onnx::11::Transpose
TEST(OnnxTransposePluginTest, ParsesPermWithZeroElement)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":[0,2,1]}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9, 9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{0, 2, 1}));

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Transpose");

    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 0); // 裸 op_src：N = GetInputsSize() = 0
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
}

// 场景1：正常解析——4 维 perm=[1,3,0,2] 多元素列表保持顺序（不得重排/去零）
TEST(OnnxTransposePluginTest, ParsesFourDimPermKeepingOrder)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":[1,3,0,2]}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{1, 3, 0, 2}));
}

// 场景1：N 取 op_src.GetInputsSize()——挂载 2 个输入 → DynamicInputRegister("args", 2) 生效
TEST(OnnxTransposePluginTest, RegistersArgsCountFromSourceInputs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":[1,0]}]})");
    op_src.DynamicInputRegister("args", 2); // 已挂载 2 个输入
    ge::Operator op_dest = CreateOperator("transpose");

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
}

// 场景2：源算子名为空——name 回退为 op_dest 的算子名（迁移后 NodeProto 节点名不可达）
TEST(OnnxTransposePluginTest, FallsBackToDestOpNameWhenSourceNameEmpty)
{
    ge::Operator op_src = ge::Operator("", "TestOp");
    op_src.SetAttr("attribute", ge::AscendString(R"({"attribute":[{"name":"perm","type":7,"ints":[2,1,0]}]})"));
    ge::Operator op_dest = CreateOperator("transpose");

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "transpose");
}

// 场景2：perm 缺失（attribute 数组为空）——写空列表，返回 SUCCESS
// （迁移前 perm 默认即空列表，且 SetAttr("perm", ...) 恒执行，属性必须存在）
TEST(OnnxTransposePluginTest, UsesEmptyPermWhenPermMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9, 9};

    ASSERT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{}));

    ge::Graph graph("transpose_default_perm");
    EXPECT_EQ(domi::ParseOpToGraphTranspose(op_dest, graph), domi::SUCCESS);
}

// 场景2：无 attribute 键——写空列表，返回 SUCCESS；name 仍按源算子名写出
TEST(OnnxTransposePluginTest, UsesEmptyPermWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{}));
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景2：attribute 数组里只有非 perm 属性——perm 保持空列表，返回 SUCCESS
TEST(OnnxTransposePluginTest, IgnoresUnrelatedAttributeAndKeepsPermEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{}));
}

// 场景4：perm 的 type 不是 INTS（误标为 FLOAT）——迁移前按 ints 字段缺失处理，
// 写空列表并返回 SUCCESS
TEST(OnnxTransposePluginTest, IgnoresPermWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{}));
}

// 场景4：perm 为 INTS 但 ints 键缺失（proto3 省略空 repeated 字段）——写空列表，返回 SUCCESS
TEST(OnnxTransposePluginTest, UsesEmptyPermWhenIntsKeyMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{}));
}

// 场景4：perm 的 ints 为显式空数组 []——写空列表，返回 SUCCESS
TEST(OnnxTransposePluginTest, UsesEmptyPermWhenIntsEmptyArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{}));
}

// 场景4：perm 含负值——迁移前不做合法性/范围校验（ONNX 侧校验），原值透传
TEST(OnnxTransposePluginTest, PassesThroughNegativePermWithoutValidation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":[-1,0]}]})");
    ge::Operator op_dest = CreateOperator("transpose");
    std::vector<int32_t> perm = {9};

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_SUCCESS);
    EXPECT_EQ(perm, (std::vector<int32_t>{-1, 0}));
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxTransposePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("transpose");

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 0); // 失败路径不注册
}

// 场景3：JSON 合法但 perm 的 ints 字段类型非法（非数组）——解析抛异常，返回 FAILED
TEST(OnnxTransposePluginTest, ReturnFailedWhenIntsIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":"bad"}]})");
    ge::Operator op_dest = CreateOperator("transpose");

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::FAILED);
}

// 场景4：perm 元素超出 INT32 范围（如 2^32 不可截断为轴 0）→ FAILED
TEST(OnnxTransposePluginTest, ReturnFailedWhenPermElementExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"perm","type":7,"ints":[4294967296,1]}]})");
    ge::Operator op_dest = CreateOperator("transpose");

    EXPECT_EQ(domi::ParseParamsTranspose(op_src, op_dest), domi::FAILED);
    std::vector<int32_t> perm;
    EXPECT_EQ(op_dest.GetAttr("perm", perm), ge::GRAPH_FAILED);
}
