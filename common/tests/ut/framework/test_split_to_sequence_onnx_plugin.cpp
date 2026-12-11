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
 * 用例说明：SplitToSequence onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/split_to_sequence_onnx_plugin.cpp
 * （OriginOpType ai.onnx::11..18::SplitToSequence）。期望迁移后保持函数名与拼写
 * domi::ParseParamSplitToSequence(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - axis：注释标 "required" 但实例默认 0；**迁移前只按属性名匹配、无 type 校验**
 *     （if (attr.name() == "axis") { axis = attr.i(); }），非 INT 属性经 attr.i() 取 protobuf
 *     零值 0，proto3 省略零值（"i" 键缺失）同样取 0；负值原样透传；
 *   - keepdims：optional 默认 **1**，同样的只按名匹配语义——**"i" 键缺失时必须取 0，不得回落
 *     默认值 1**（本文件最关键的可区分边界）；
 *   - 写出键名："keepdims"（不是 keep_dims）、axis、name（迁移前 node->name()，迁移后 op_src 名）、
 *     original_type="ai.onnx::11::SplitToSequence"；无关属性忽略，同名后者覆盖前者；
 *   - 迁移后新增失败分支：非法 attribute JSON / "i" 键非数字 → FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_split_to_sequence_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/split_to_sequence_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=2、keepdims=0（含 name 与 original_type）
TEST(OnnxSplitToSequencePluginTest, ParseAxisAndKeepdims)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":2},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = -1;
    int32_t keepdims = -1;
    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 2);
    EXPECT_EQ(keepdims, 0);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(original_type, "ai.onnx::11::SplitToSequence");
}

// 场景1：负值 axis 原样透传 + keepdims=1（显式写出默认值）
TEST(OnnxSplitToSequencePluginTest, ParseNegativeAxisAndExplicitKeepdims)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":-1},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = 0;
    int32_t keepdims = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -1);
    EXPECT_EQ(keepdims, 1);
}

// 场景2：attribute 数组为空 → axis=0、keepdims=1（默认值不同于 axis 的 0）
TEST(OnnxSplitToSequencePluginTest, UseDefaultsWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = -1;
    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(keepdims, 1);
}

// 场景2：无 "attribute" 键 → 默认值 axis=0 / keepdims=1 + SUCCESS
TEST(OnnxSplitToSequencePluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = -1;
    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(keepdims, 1);
}

// 场景2/4：只给 axis 不给 keepdims → keepdims 保持默认 1（属性缺失与"零值缺键"必须区分）
TEST(OnnxSplitToSequencePluginTest, KeepdimsStaysDefaultWhenOnlyAxisGiven)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keepdims, 1);
}

// 场景4：proto3 省略零值——keepdims 属性存在但缺 "i" 键 → 0（**不回落默认值 1**）；
// axis 同样缺键 → 0
TEST(OnnxSplitToSequencePluginTest, TakeZeroWhenIFieldMissingNotDefaultOne)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2},{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = -1;
    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
    EXPECT_EQ(keepdims, 0);
}

// 场景4：type 与声明不符（keepdims 误标 FLOAT）→ 迁移前 attr.i() 取零值 → 0（非默认 1）
TEST(OnnxSplitToSequencePluginTest, TakeZeroWhenKeepdimsTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":1,"f":"0.0"}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keepdims, 0);
}

// 场景4：同名属性多次出现 → 后者覆盖前者（迁移前循环无 break）。
// keepdims 末值取 0（与默认值 1 可区分，可捕获"属性名匹配写错导致回落默认值"一类错误）
TEST(OnnxSplitToSequencePluginTest, LastDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":2},)"
        R"({"name":"keepdims","type":2,"i":1},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t axis = 0;
    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 2);
    EXPECT_EQ(keepdims, 0);
}

// 场景4：无关属性一律忽略（"split" 在新版 ONNX 是输入而非属性，不应被当作 keepdims）
TEST(OnnxSplitToSequencePluginTest, IgnoreUnrelatedAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"keep_dims","type":2,"i":0},{"name":"split","type":7,"ints":[2,2]}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);

    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keepdims, 1);
}

// 场景3：非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxSplitToSequencePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("[");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::FAILED);

    int32_t axis = -1;
    int32_t keepdims = -1;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_FAILED);
}

// 场景4：大 int64 axis / keepdims 按 64 位原值保留，不得截断
TEST(OnnxSplitToSequencePluginTest, PreservesInt64AxisAndKeepDimsWithoutTruncation)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":4294967296},{"name":"keepdims","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("split2seq");

    EXPECT_EQ(domi::ParseParamSplitToSequence(op_src, op_dest), domi::SUCCESS);
    int64_t axis = 0;
    int64_t keepdims = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("keepdims", keepdims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, int64_t{4294967296LL});
    EXPECT_EQ(keepdims, int64_t{4294967297LL});
}
