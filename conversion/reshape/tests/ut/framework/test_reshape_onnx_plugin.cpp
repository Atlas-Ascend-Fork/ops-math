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
 * 用例说明：Reshape onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsReshape(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - allowzero（INT，type=2，迁移前有 type 校验）→ op_dest 属性 allowzero 和 _allowzero（int32_t）；
 *   - 迁移前默认值 0（`int32_t allow_zero = 0`）：属性缺失 / 无 "attribute" 键 /
 *     attribute 数组为空 / type 与 INT 不符（如误标为 FLOAT/INTS）→ 保持 0，返回 SUCCESS；
 *   - i 键缺省（proto3 省略零值 0）→ 按 0 处理（不落回其它值）；
 *   - 取值不做合法性校验/归一化：0/1 之外的数值（2）、负值（-1）均原样透传；
 *   - 同名属性出现多次时后者覆盖前者（迁移前无 break）；
 *   - 非法 attribute JSON → FAILED（解耦后新增失败分支），且失败发生在写属性之前。
 *
 * 覆盖范围与限制（如实说明）：
 *   - Reshape 的 shape 是算子**输入**（本解析函数只解析 allowzero 属性、不读输入），
 *     输入侧数据通路不在本用例范围；allowzero 的实际效果（shape 中 0 是"拷贝对应输入维"
 *     还是"字面 0 维"）由 om 端整网行为覆盖（见 om/gen_model_reshape.py）；
 *   - 迁移前实现未对 op_src 做空指针校验（直接解引用 dynamic_cast 结果），解耦后该问题
 *     自然不存在，属实现细节、不可观测，不设用例；
 *   - protobuf 解耦带来的唯一新增失败分支是非法 JSON → FAILED（见失败用例）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/reshape/tests/ut/framework/test_reshape_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/reshape_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

int32_t GetAllowZeroAttr(const ge::Operator& op)
{
    int32_t allow_zero = -99;
    EXPECT_EQ(op.GetAttr("allowzero", allow_zero), ge::GRAPH_SUCCESS);
    int32_t private_allow_zero = -99;
    EXPECT_EQ(op.GetAttr("_allowzero", private_allow_zero), ge::GRAPH_SUCCESS);
    EXPECT_EQ(private_allow_zero, allow_zero);
    return allow_zero;
}
} // namespace

// 场景1：正常解析——allowzero=1 写入 allowzero 属性（int32_t）
TEST(OnnxReshapePluginTest, ParseAllowZeroOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 1);
}

// 场景1：正常解析——allowzero=0 显式写入 0
TEST(OnnxReshapePluginTest, ParseAllowZeroZeroExplicit)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 0);
}

// 场景2：allowzero 缺失（attribute 数组为空 / 无 "attribute" 键）→ 默认 0 + SUCCESS
TEST(OnnxReshapePluginTest, UseDefaultZeroWhenMissing)
{
    ge::Operator op_dest_empty = CreateOperator("reshape");
    EXPECT_EQ(domi::ParseParamsReshape(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest_empty), 0);

    ge::Operator op_dest_no_key = CreateOperator("reshape");
    EXPECT_EQ(domi::ParseParamsReshape(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest_no_key), 0);
}

// 场景4：proto3 省略零值——allowzero 属性存在但 i 键缺省 → 按 0 处理（不落回其它值）
TEST(OnnxReshapePluginTest, ParseZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":2}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 0);
}

// 场景4：allowzero 的 type 不是 INT（误标为 FLOAT，f 以字符串承载）→ 迁移前 type 校验
// 不通过按缺失处理，保持默认 0
TEST(OnnxReshapePluginTest, IgnoreAllowZeroWithMismatchedFloatType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 0);
}

// 场景4：allowzero 的 type 是 INTS（数值列表形态）→ 同样 type 不符，按缺失处理，保持 0
TEST(OnnxReshapePluginTest, IgnoreAllowZeroWithIntsType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 0);
}

// 场景4：非 0/1 的取值（2）原样透传（迁移前不做合法性校验）
TEST(OnnxReshapePluginTest, PassthroughNonStandardValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 2);
}

// 场景4：负值原样透传
TEST(OnnxReshapePluginTest, PassthroughNegativeValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), -1);
}

// 场景1+4：无关属性（FLOATS 数字形态）忽略；同名 allowzero 出现两次时后者覆盖前者
TEST(OnnxReshapePluginTest, IgnoreUnrelatedAttributesAndLastDuplicateWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"other","type":6,"floats":[0.1,0.2]},)"
        R"({"name":"allowzero","type":2,"i":1},{"name":"allowzero","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetAllowZeroAttr(op_dest), 0);
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写 allowzero 之前
TEST(OnnxReshapePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::FAILED);

    int32_t allow_zero = 0;
    EXPECT_EQ(op_dest.GetAttr("allowzero", allow_zero), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("_allowzero", allow_zero), ge::GRAPH_FAILED);
}

// 场景4：allowzero 超出 INT32 范围（如 2^32 不可截断为 0）→ FAILED
TEST(OnnxReshapePluginTest, ReturnFailedWhenAllowZeroExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"allowzero","type":2,"i":4294967296}]})");
    ge::Operator op_dest = CreateOperator("reshape");

    EXPECT_EQ(domi::ParseParamsReshape(op_src, op_dest), domi::FAILED);
    int32_t allow_zero = 0;
    EXPECT_EQ(op_dest.GetAttr("allowzero", allow_zero), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("_allowzero", allow_zero), ge::GRAPH_FAILED);
}
