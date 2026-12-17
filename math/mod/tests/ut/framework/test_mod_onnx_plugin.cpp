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
 * 用例说明：Mod onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsMod(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 迁移前实现只做一件事：顺序遍历 node->attribute()，属性名命中 "fmod" 即打印告警
 *     "Current optype not support fmod, please ignore"（只告警、不拦截：无 type 校验、
 *     不读取值、不 break、重复属性重复告警）；
 *   - **不向 op_dest 写任何属性**（无 name/original_type/N），不做动态注册；
 *   - 除 dynamic_cast 判空外无失败分支，恒返回 SUCCESS；
 *   - 迁移后："attribute" JSON 若存在则解析——数组内按 name == "fmod" 匹配（不看 type，
 *     与迁移前一致）；无 attribute 键 / attribute 数组为空 / attribute 非数组 / 无关属性：
 *     SUCCESS 且不写属性；**非法 JSON → FAILED**（迁移约定新增分支，与迁移前"protobuf 由
 *     框架保证合法"等价）。
 *   由于 fmod 只产生日志、对 op_dest 无任何写入，本插件的可观测契约即
 *   "合法 JSON 一律 SUCCESS 且不写属性；非法 JSON FAILED"，用例按此断言。
 *
 * 覆盖范围与限制（如实说明）：
 *   - fmod 命中路径的告警文本输出到日志（OP_LOGW），gtest 断言层面不可见；本文件用
 *     "fmod 命中仍返回 SUCCESS" 锁定"只告警不拦截"这一可观测契约；
 *   - 迁移前 dynamic_cast 判空 → FAILED 的分支在解耦后不可达（无 Message 入参），不在覆盖范围；
 *   - Mod 的数值语义由 om 端整网行为覆盖（见 om/gen_model_mod.py；fmod=1 浮点取余为插件
 *     明确不支持的形态，om 链路不构造该模型）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/mod/tests/ut/framework/test_mod_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/mod_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 成功路径的公共断言：不向 op_dest 写任何属性（迁移前实现同样不写）
void ExpectNoAttrWritten(const ge::Operator& op_dest)
{
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
    int32_t n = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——fmod 属性（INT）存在时只告警不拦截，返回 SUCCESS 且不写属性
TEST(OnnxModPluginTest, SuccessWhenFmodAttributePresent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fmod","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景4：fmod 属性标注为 FLOAT（type=1，标量浮点以字符串承载）——迁移前按 name 匹配、
// 不看 type，仍只告警、返回 SUCCESS
TEST(OnnxModPluginTest, SuccessWhenFmodAttributeWithFloatType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fmod","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景4：fmod 属性 i 键缺省（proto3 省略 0）——迁移前不读取值，仍 SUCCESS
TEST(OnnxModPluginTest, SuccessWhenFmodWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fmod","type":2}]})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景4：fmod 重复出现——迁移前无 break、重复告警，语义仍为 SUCCESS
TEST(OnnxModPluginTest, SuccessWhenFmodRepeated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"fmod","type":2,"i":1},{"name":"fmod","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景1：只有无关属性（如名称相近的 fmod_x）——名字不完全匹配，SUCCESS 且不写属性
TEST(OnnxModPluginTest, SuccessWhenOtherAttributesOnly)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fmod_x","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景2：无 attribute 键 → SUCCESS（无属性可看）
TEST(OnnxModPluginTest, SuccessWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景2：attribute 数组为空 → SUCCESS
TEST(OnnxModPluginTest, SuccessWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景4：attribute 顶层键存在但非数组（{"attribute":1}）→ 与空属性等价，SUCCESS
TEST(OnnxModPluginTest, SuccessWhenAttributeValueIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":1})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景4：attribute JSON 合法但根节点不是对象（数组）→ contains("attribute") 不命中，SUCCESS
TEST(OnnxModPluginTest, SuccessWhenAttributeJsonRootIsArray)
{
    ge::Operator op_src = CreateSourceOperator(R"([{"name":"fmod","type":2,"i":1}])");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::SUCCESS);
    ExpectNoAttrWritten(op_dest);
}

// 场景3：非法 attribute JSON（语法错误）→ FAILED，且不写任何属性
TEST(OnnxModPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::FAILED);
    ExpectNoAttrWritten(op_dest);
}

// 场景3：非法 attribute JSON（attribute 数组内元素截断）→ FAILED
TEST(OnnxModPluginTest, ReturnFailedWhenAttributeJsonTruncated)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"fmod",})");
    ge::Operator op_dest = CreateOperator("mod_node");

    EXPECT_EQ(domi::ParseParamsMod(op_src, op_dest), domi::FAILED);
    ExpectNoAttrWritten(op_dest);
}
