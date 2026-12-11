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
 * 用例说明：Flatten onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsFlatten(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 属性 axis（INT，type=2）→ op_dest 属性 axis（int32_t）；
 *   - axis 缺失 / type 不是 INT（如误标为 FLOAT）/ 无 attribute 键：使用默认值 1，
 *     返回 SUCCESS；
 *   - axis 为负值（ONNX 允许，如 -1）：按原值透传，不做合法性校验；
 *   - 非法 attribute JSON：返回 FAILED。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/flatten/tests/ut/framework/test_flatten_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/flatten_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=3 写入 axis 属性
TEST(OnnxFlattenPluginTest, ParseAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("flatten");
    int32_t axis = -1;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 3);
}

// 场景1：正常解析——axis=0（GE 会省略零值 INT 属性的 i 字段）仍应生效为 0
TEST(OnnxFlattenPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("flatten");
    int32_t axis = -1;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 0);
}

// 场景1：axis 为负值——按原值透传（ONNX Flatten 允许负 axis，迁移前不做合法性校验）
TEST(OnnxFlattenPluginTest, ParseNegativeAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("flatten");
    int32_t axis = 9;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, -1);
}

// 场景2：axis 缺失——使用默认值 1，返回 SUCCESS
TEST(OnnxFlattenPluginTest, UseDefaultAxisWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("flatten");
    int32_t axis = -1;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
}

// 场景2：无 attribute 键——使用默认值 1，返回 SUCCESS
TEST(OnnxFlattenPluginTest, UseDefaultAxisWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("flatten");
    int32_t axis = -1;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
}

// 场景4：axis 的 type 不是 INT（误标为 FLOAT）——迁移前 type 校验不通过按缺失处理，
// 使用默认值 1，返回 SUCCESS
TEST(OnnxFlattenPluginTest, IgnoreAxisWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("flatten");
    int32_t axis = -1;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, 1);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxFlattenPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("flatten");

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::FAILED);
}

// 场景4：大 int64 axis 按 64 位原值保留，不得静默截断为轴 0
TEST(OnnxFlattenPluginTest, PreservesInt64AxisWithoutTruncation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":4294967296}]})");
    ge::Operator op_dest = CreateOperator("flatten");
    int64_t axis = 0;

    EXPECT_EQ(domi::ParseParamsFlatten(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, int64_t{4294967296LL});
}
