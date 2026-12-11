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
 * 用例说明：Squeeze onnx 插件 protobuf 解耦迁移的行为契约（对应插件文件
 * conversion/squeeze/framework/squeeze_onnx_plugin.cpp，该文件同时注册 Squeeze
 * 与 SqueezeV3 两个算子，均需迁移）。
 * 期望迁移后保持迁移前语义：
 *   - ParseParamsSqueeze：axes（INTS，type=7）→ op_dest 属性 axis（std::vector<int64_t>）；
 *     axes 缺失 / attribute 数组为空 / 无 attribute 键：写空列表并返回 SUCCESS；
 *     axes 的 type 不是 INTS（如误标为 INT）：按缺失处理（迁移前有 type 校验），返回 SUCCESS；
 *     axes 为空数组 []：axis 为空列表；axes 含负值（如 -1）：按原值透传，不做合法性校验；
 *   - ParseParamsSqueezeV3：不解析任何属性（opset13+ 的 axes 为输入），返回 SUCCESS，
 *     不写 axis 属性；
 *   - 非法 attribute JSON：返回 FAILED。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/squeeze/tests/ut/framework/test_squeeze_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/squeeze_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axes=[2] 写入 axis 属性（int64 列表）
TEST(OnnxSqueezePluginTest, ParseAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis = {9, 9};

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{2}));
}

// 场景1：正常解析——axes=[1,2] 多元素列表保持顺序
TEST(OnnxSqueezePluginTest, ParseMultipleAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis;

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{1, 2}));
}

// 场景1：axes 为空数组 []——写入空列表，返回 SUCCESS
TEST(OnnxSqueezePluginTest, ParseEmptyAxesArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis = {9};

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{}));
}

// 场景1：axes 含负值——按原值透传（迁移前不做合法性校验）
TEST(OnnxSqueezePluginTest, ParseNegativeAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[-1]}]})");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis;

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{-1}));
}

// 场景2：axes 缺失——写空列表，返回 SUCCESS
TEST(OnnxSqueezePluginTest, UseEmptyAxesWhenMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis = {9};

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{}));
}

// 场景2：无 attribute 键——写空列表，返回 SUCCESS
TEST(OnnxSqueezePluginTest, UseEmptyAxesWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis = {9};

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{}));
}

// 场景4：axes 的 type 不是 INTS（误标为 INT）——迁移前 type 校验不通过按缺失处理，
// 返回 SUCCESS 且 axis 为空列表
TEST(OnnxSqueezePluginTest, IgnoreAxesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("squeeze");
    std::vector<int64_t> axis = {9};

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, (std::vector<int64_t>{}));
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxSqueezePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("squeeze");

    EXPECT_EQ(domi::ParseParamsSqueeze(op_src, op_dest), domi::FAILED);
}

// SqueezeV3（同文件注册，opset13+）：不解析属性，返回 SUCCESS 且不写 axis
TEST(OnnxSqueezePluginTest, SqueezeV3ParsesNothingAndReturnsSuccess)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("squeeze_v3");
    std::vector<int64_t> axis;

    EXPECT_EQ(domi::ParseParamsSqueezeV3(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}
