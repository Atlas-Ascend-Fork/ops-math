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
 * 用例说明：ConcatFromSequence onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/concat_from_sequence_onnx_plugin.cpp
 * （OriginOpType ai.onnx::11..18::ConcatFromSequence）。期望迁移后保持函数名与拼写
 * domi::ParseParamConcatFromSequence(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - axis：**required 属性**（仅 name=="axis" 且 type==INT(2) 生效），缺失或 type 不符 → 返回 FAILED
 *     且不写属性；显式给出 axis=0（含 proto3 省略零值 "i" 键）→ SUCCESS；保留 int64 原值写入；
 *   - new_axis：optional 默认 0（name=="new_axis" 且 type==INT(2) 生效），保留 int64 原值写入；
 *   - 无关属性忽略；同名属性多次出现后者覆盖前者（迁移前循环无 break）；
 *   - 负值不校验、原样透传；
 *   - 成功时写 name（迁移前 ONNX 节点名 node->name()，迁移后取 op_src 名称）、axis(int)、
 *     new_axis(int)、original_type="ai.onnx::11::ConcatFromSequence"；
 *   - 迁移后新增失败分支：非法 attribute JSON / "i" 键非数字 → FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_concat_from_sequence_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/concat_from_sequence_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=1、new_axis=1（含 name 与 original_type）
TEST(OnnxConcatFromSequencePluginTest, ParseAxisAndNewAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"new_axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = -1;
    int32_t new_axis = -1;
    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("new_axis", new_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
    EXPECT_EQ(new_axis, 1);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(original_type, "ai.onnx::11::ConcatFromSequence");
}

// 场景1：负值原样透传（迁移前不做合法性校验）
TEST(OnnxConcatFromSequencePluginTest, ParseNegativeAxisAndNewAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":-2},{"name":"new_axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = 0;
    int32_t new_axis = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("new_axis", new_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -2);
    EXPECT_EQ(new_axis, -1);
}

// 场景3：attribute 数组为空 → 缺少 required 属性 axis → FAILED，不写任何属性
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);

    int64_t axis = -1;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：无 "attribute" 键 → 缺少 required 属性 axis → FAILED
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);

    int64_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景4：显式 axis=0（含 proto3 省略零值 "i" 键）→ SUCCESS，与缺属性失败形成对照
TEST(OnnxConcatFromSequencePluginTest, ParseExplicitZeroAxisAndOmittedIField)
{
    ge::Operator op_src_explicit = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":0}]})");
    ge::Operator op_dest_explicit = CreateOperator("concatfromseq_explicit");
    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src_explicit, op_dest_explicit), domi::SUCCESS);
    int64_t axis = -1;
    int64_t new_axis = -1;
    EXPECT_EQ(op_dest_explicit.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest_explicit.GetAttr("new_axis", new_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(new_axis, 0);

    ge::Operator op_src_omitted = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2},{"name":"new_axis","type":2}]})");
    ge::Operator op_dest_omitted = CreateOperator("concatfromseq_omitted");
    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src_omitted, op_dest_omitted), domi::SUCCESS);
    axis = -1;
    new_axis = -1;
    EXPECT_EQ(op_dest_omitted.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest_omitted.GetAttr("new_axis", new_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(new_axis, 0);
}

// 场景4：axis type 不符（误标 FLOAT）→ 视作未提供合法 axis → FAILED
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenAxisTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":1,"f":"5.0"},{"name":"new_axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);
    int64_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景4：同名属性多次出现 → 后者覆盖前者（迁移前循环无 break）
TEST(OnnxConcatFromSequencePluginTest, LastDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":-1},{"name":"axis","type":2,"i":2},)"
        R"({"name":"new_axis","type":2,"i":0},{"name":"new_axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = 0;
    int32_t new_axis = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("new_axis", new_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 2);
    EXPECT_EQ(new_axis, 1);
}

// 场景4：仅有无关属性缺少 required axis → FAILED
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenAxisMissingWithUnrelatedAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"keepdims","type":2,"i":1},{"name":"split","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);
    int64_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景4："attribute" 键存在但值不是数组 → 视作无属性 → 缺 axis → FAILED
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenNonArrayAttributeValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);
    int64_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景4：超 INT32 范围的 axis / new_axis 按 64 位原值保留，不得静默截断为 0/1
TEST(OnnxConcatFromSequencePluginTest, PreservesInt64AxisAndNewAxisWithoutTruncation)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":4294967296},{"name":"new_axis","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::SUCCESS);
    int64_t axis = 0;
    int64_t new_axis = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("new_axis", new_axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, int64_t{4294967296LL});
    EXPECT_EQ(new_axis, int64_t{4294967297LL});
}

// 场景3：非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);

    int32_t axis = -1;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：属性 "i" 键非数字（JSON 结构非法，GE 不会产生）→ FAILED
TEST(OnnxConcatFromSequencePluginTest, ReturnFailedWhenIFieldNotNumber)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"3"}]})");
    ge::Operator op_dest = CreateOperator("concatfromseq");

    EXPECT_EQ(domi::ParseParamConcatFromSequence(op_src, op_dest), domi::FAILED);
}
