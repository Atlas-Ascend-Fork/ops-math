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
 * 用例说明：sequence_onnx_plugin.cpp（6 个算子：SequenceAt / SequenceConstruct / SequenceEmpty /
 * SequenceErase / SequenceInsert / SequenceLength，OriginOpType ai.onnx::11..18::<算子名>）
 * protobuf 解耦迁移的行为契约。
 * 期望迁移后保持函数名与拼写 domi::ParseParamsSequenceConstruct / ParseParamsSequenceInsert /
 * ParseParamsSequenceErase / ParseParamsSequenceEmpty / ParseParamsSequenceAt /
 * ParseParamsSequenceLength(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - 六个算子迁移前**不读取任何 attribute**（无属性名匹配、无 i/f/s 取值），因此迁移后不解析
 *     "attribute" JSON，也**没有失败分支**：一律返回 SUCCESS；attribute JSON 非法或缺失同样
 *     SUCCESS（这是与"非法 JSON → FAILED"类插件的关键区别，属显式覆盖的边界）；
 *   - 每个算子写出 original_type（"ai.onnx::11::<算子名>"，逐字一致）与 name
 *     （迁移前取 ONNX 节点名 node->name()，迁移后取 op_src 自身名称；空名写空串）；
 *   - SequenceConstruct：迁移前 n = node->input_size() 并 DynamicInputRegister("inputs", n)，
 *     迁移后 n = op_src.GetInputsSize()；本 UT 用 op_src.DynamicInputRegister("x", n) 挂载 n 个
 *     输入，经 op_dest.GetDynamicInputNum("inputs") 断言注册个数（0/1/3 三档），
 *     其余五个算子不注册动态输入（GetDynamicInputNum("inputs") 恒为 0）；
 *   - 仅写这两个属性（name / original_type），不多写、键名与类型（std::string）不变。
 * 说明：DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()（多次注册求和语义），
 * 因此 op_src 挂载 n 个输入等价于迁移前 NodeProto::input_size() == n。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_sequence_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/sequence_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, size_t inputs_size = 0)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    // 迁移前输入个数来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
    // DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(inputs_size));
    return op_src;
}

ge::Operator CreateSourceOperatorNoAttrs(const std::string& name = "src") { return CreateOperator(name); }

// 校验只写了 name / original_type 两个字符串属性
void ExpectNameAndOriginalType(const ge::Operator& op_dest, const std::string& name, const std::string& original_type)
{
    std::string actual_name;
    std::string actual_type;
    EXPECT_EQ(op_dest.GetAttr("name", actual_name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", actual_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(actual_name, name);
    EXPECT_EQ(actual_type, original_type);
}
} // namespace

// 场景1：SequenceConstruct 正常解析——3 个输入 → DynamicInputRegister("inputs", 3)，写 original_type/name
TEST(OnnxsequencePluginTest, ParseSequenceConstructRegistersInputsAndAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":1}]})", 3);
    ge::Operator op_dest = CreateOperator("seqconstruct");

    EXPECT_EQ(domi::ParseParamsSequenceConstruct(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceConstruct");

    EXPECT_EQ(op_dest.GetDynamicInputNum("inputs"), 3);
}

// 场景1：SequenceConstruct 单输入——注册个数 1（对齐迁移前 node->input_size()）
TEST(OnnxsequencePluginTest, ParseSequenceConstructWithSingleInput)
{
    ge::Operator op_src = CreateSourceOperator("{}", 1);
    ge::Operator op_dest = CreateOperator("seqconstruct");

    EXPECT_EQ(domi::ParseParamsSequenceConstruct(op_src, op_dest), domi::SUCCESS);

    EXPECT_EQ(op_dest.GetDynamicInputNum("inputs"), 1);
}

// 场景2/4：SequenceConstruct 无输入——注册个数 0，返回 SUCCESS
TEST(OnnxsequencePluginTest, ParseSequenceConstructRegistersZeroInputs)
{
    ge::Operator op_src = CreateSourceOperatorNoAttrs();
    op_src.DynamicInputRegister("x", 0);
    ge::Operator op_dest = CreateOperator("seqconstruct");

    EXPECT_EQ(domi::ParseParamsSequenceConstruct(op_src, op_dest), domi::SUCCESS);

    EXPECT_EQ(op_dest.GetDynamicInputNum("inputs"), 0);
}

// 场景1：SequenceInsert——只写 original_type/name，不注册动态输入
TEST(OnnxsequencePluginTest, ParseSequenceInsertSetsOriginalTypeAndName)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("seqinsert");

    EXPECT_EQ(domi::ParseParamsSequenceInsert(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceInsert");
    EXPECT_EQ(op_dest.GetDynamicInputNum("inputs"), 0);
}

// 场景1：SequenceErase
TEST(OnnxsequencePluginTest, ParseSequenceEraseSetsOriginalTypeAndName)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("seqerase");

    EXPECT_EQ(domi::ParseParamsSequenceErase(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceErase");
}

// 场景1：SequenceEmpty（源实现 OP_LOGE 用固定串 "SequenceEmpty"，属性仍为节点名）
TEST(OnnxsequencePluginTest, ParseSequenceEmptySetsOriginalTypeAndName)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("seqempty");

    EXPECT_EQ(domi::ParseParamsSequenceEmpty(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceEmpty");
}

// 场景1：SequenceAt
TEST(OnnxsequencePluginTest, ParseSequenceAtSetsOriginalTypeAndName)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})", 2);
    ge::Operator op_dest = CreateOperator("seqat");

    EXPECT_EQ(domi::ParseParamsSequenceAt(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceAt");
}

// 场景1/边界：SequenceLength + 源算子空名——name 写空串（迁移前节点名为空同样写空串）
TEST(OnnxsequencePluginTest, ParseSequenceLengthSetsOriginalTypeAndEmptyName)
{
    ge::Operator op_src = CreateOperator("");
    ge::Operator op_dest = CreateOperator("seqlength");

    EXPECT_EQ(domi::ParseParamsSequenceLength(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "", "ai.onnx::11::SequenceLength");
}

// 场景2：无 "attribute" 键——六个算子都不读属性，仍 SUCCESS 且属性照写（以 SequenceEmpty 为例）
TEST(OnnxsequencePluginTest, SucceedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateSourceOperatorNoAttrs();
    ge::Operator op_dest = CreateOperator("seqempty");

    EXPECT_EQ(domi::ParseParamsSequenceEmpty(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceEmpty");
}

// 场景3/4：attribute JSON 非法——本文件六个算子不解析属性，故 **不失败**（迁移后无新增失败分支）
TEST(OnnxsequencePluginTest, SucceedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{", 2);
    ge::Operator op_dest = CreateOperator("seqat");

    EXPECT_EQ(domi::ParseParamsSequenceAt(op_src, op_dest), domi::SUCCESS);
    ExpectNameAndOriginalType(op_dest, "src", "ai.onnx::11::SequenceAt");
}
