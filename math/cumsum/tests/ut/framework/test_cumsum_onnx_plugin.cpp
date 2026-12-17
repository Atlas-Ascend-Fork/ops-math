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
 * 用例说明：CumSum onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsCumSum(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - exclusive（INT，type=2，迁移前有 type 校验）→ op_dest 属性 exclusive（bool），
 *     语义为 `exclusive = (attr.i() == 1)`——**只有恰好等于 1 才为 true**，
 *     0/2/-1 等其它取值一律 false；
 *   - reverse：同上（`reverse = (attr.i() == 1)`）→ op_dest 属性 reverse（bool）；
 *   - 默认值：两者均默认 false；属性缺失 / 无 "attribute" 键 / attribute 数组为空 /
 *     type 与 INT 不符（如误标为 FLOAT）→ 保持 false，返回 SUCCESS；
 *   - i 键缺省（proto3 省略零值 0）→ 按 0 处理（0 == 1 → false，不落回其它值）；
 *   - **axis 不是本插件读取的属性**（ONNX CumSum 的 axis 是输入，由引擎/构图环节处理）：
 *     attribute JSON 中的 axis 属无关属性，一律忽略，op_dest 上不写 axis；
 *   - 同名属性出现多次时后者覆盖前者（迁移前无 break）；
 *   - 非法 attribute JSON → FAILED（解耦后新增失败分支），且失败发生在写属性之前。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 迁移前 op_src 为空 NodeProto → FAILED 的分支在 protobuf 解耦后不可达（无 Message 入参），
 *     不在本用例覆盖范围；
 *   - axis 在迁移前同样不可达（插件从未读取节点输入/axis），其数据通路语义由 om 端整网行为覆盖
 *     （见 om/gen_model_cumsum.py：exclusive/reverse 属性错则输出数值不同）；
 *   - exclusive/reverse 的实际累加效果（是否排他、是否反向）由 om 端覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/cumsum/tests/ut/framework/test_cumsum_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/cumsum_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

bool GetBoolAttr(const ge::Operator& op, const char* key)
{
    bool value = true;
    EXPECT_EQ(op.GetAttr(key, value), ge::GRAPH_SUCCESS);
    return value;
}
} // namespace

// 场景1：正常解析——exclusive=1、reverse=1 均转写为 bool true
TEST(OnnxCumSumPluginTest, ParseExclusiveAndReverseTrue)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"exclusive","type":2,"i":1},{"name":"reverse","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_TRUE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_TRUE(GetBoolAttr(op_dest, "reverse"));
}

// 场景1：正常解析——exclusive=1、reverse=0
TEST(OnnxCumSumPluginTest, ParseExclusiveOnly)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"exclusive","type":2,"i":1},{"name":"reverse","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_TRUE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_FALSE(GetBoolAttr(op_dest, "reverse"));
}

// 场景1：正常解析——exclusive=0、reverse=1
TEST(OnnxCumSumPluginTest, ParseReverseOnly)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"exclusive","type":2,"i":0},{"name":"reverse","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_TRUE(GetBoolAttr(op_dest, "reverse"));
}

// 场景2：exclusive/reverse 缺失（attribute 数组为空 / 无 "attribute" 键）→ 默认 false + SUCCESS
TEST(OnnxCumSumPluginTest, UseDefaultFalseWhenMissing)
{
    ge::Operator op_dest_empty = CreateOperator("cumsum");
    EXPECT_EQ(domi::ParseParamsCumSum(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest_empty, "exclusive"));
    EXPECT_FALSE(GetBoolAttr(op_dest_empty, "reverse"));

    ge::Operator op_dest_no_key = CreateOperator("cumsum");
    EXPECT_EQ(domi::ParseParamsCumSum(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest_no_key, "exclusive"));
    EXPECT_FALSE(GetBoolAttr(op_dest_no_key, "reverse"));
}

// 场景4：边界——只有恰好 ==1 才为 true：exclusive=2、reverse=-1 均为 false（迁移前语义）
TEST(OnnxCumSumPluginTest, NonOneIntValueIsFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"exclusive","type":2,"i":2},{"name":"reverse","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_FALSE(GetBoolAttr(op_dest, "reverse"));
}

// 场景4：proto3 省略零值——属性存在但 i 键缺省 → 按 0 处理（0 == 1 → false）；
// 同一用例验证 reverse=1 仍为 true（缺键只影响缺键的那个属性）
TEST(OnnxCumSumPluginTest, ParseZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"exclusive","type":2},{"name":"reverse","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_TRUE(GetBoolAttr(op_dest, "reverse"));
}

// 场景4：exclusive 的 type 不是 INT（误标为 FLOAT，f 以字符串承载）→ 迁移前 type 校验
// 不通过按缺失处理，保持默认 false
TEST(OnnxCumSumPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"exclusive","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_FALSE(GetBoolAttr(op_dest, "reverse"));
}

// 场景4：axis 不是本插件读取的属性（ONNX CumSum 的 axis 是输入）——轴属性与无关 FLOATS
// 属性（数字列表形态）一律忽略，op_dest 上不写 axis，exclusive/reverse 保持默认 false
TEST(OnnxCumSumPluginTest, IgnoreAxisAndUnrelatedFloatsAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1},)"
                                               R"({"name":"other","type":6,"floats":[0.1,0.2]}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_FALSE(GetBoolAttr(op_dest, "reverse"));

    int32_t axis = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景1：同名属性出现两次——后者覆盖前者（迁移前无 break）
TEST(OnnxCumSumPluginTest, LastDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"exclusive","type":2,"i":1},)"
        R"({"name":"exclusive","type":2,"i":0},{"name":"reverse","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::SUCCESS);
    EXPECT_FALSE(GetBoolAttr(op_dest, "exclusive"));
    EXPECT_TRUE(GetBoolAttr(op_dest, "reverse"));
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写 exclusive/reverse 之前
TEST(OnnxCumSumPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("cumsum");

    EXPECT_EQ(domi::ParseParamsCumSum(op_src, op_dest), domi::FAILED);

    bool value = true;
    EXPECT_EQ(op_dest.GetAttr("exclusive", value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("reverse", value), ge::GRAPH_FAILED);
}
