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
 * 用例说明：IsInf onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/is_inf/framework/isinf_onnx_plugin.cpp（注册算子名 "IsInf"，
 * OriginOpType：ai.onnx::10..18::IsInf，ImplyType::TVM），期望迁移后保持函数名
 * domi::ParseParamsIsinf(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - detect_negative / detect_positive：均为 INT(type=2) 属性，迁移前默认值都是 1；
 *   - 二者任一个 != 1 → FAILED（"The operator will compute both positive and negative
 *     cases!"），即本插件只接受"同时检测正负无穷"的 op；
 *   - 属性缺失 / 无 "attribute" 键 / attribute 数组为空 / type 与 INT 不符 → 保持默认值 1
 *     并返回 SUCCESS（type 不符按缺失处理，attr.i() 不参与取值，与迁移前一致）；
 *   - proto3 省略零值：i=0 时 JSON 没有 "i" 键 → 按 0 处理 → 触发 FAILED
 *     （**不得**回落默认值 1）；
 *   - 同名属性出现多次时后者覆盖前者（迁移前为无 break 的循环赋值）；
 *   - 本插件不向 op_dest 写任何属性，也不注册动态输入/输出：唯一可观测语义就是
 *     SUCCESS / FAILED，故失败/成功分支即全部行为契约；
 *   - 迁移后新增失败分支：非法 attribute JSON → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - detect_negative / detect_positive 的实际取值效果（是否把 ±inf 判成 inf）由 om 端
 *     整网行为覆盖（见 om/gen_model_isinf.py，属性取值不同时输出张量逐元素结果不同）；
 *   - 迁移前 op_src 为空 NodeProto → FAILED 的分支在 protobuf 解耦后不可达（无 Message
 *     入参），不在本用例覆盖范围。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/is_inf/tests/ut/framework/test_isinf_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/isinf_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——detect_negative=1、detect_positive=1 显式给出 → SUCCESS
TEST(OnnxIsInfPluginTest, ParseBothDetectAttributesEnabled)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":2,"i":1},{"name":"detect_positive","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::SUCCESS);
}

// 场景2：无 "attribute" 键 → 两个属性均缺失 → 默认值 1、1 → SUCCESS
TEST(OnnxIsInfPluginTest, ParseWithNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::SUCCESS);
}

// 场景2：attribute 数组为空 → 默认值 1、1 → SUCCESS
TEST(OnnxIsInfPluginTest, ParseWithEmptyAttributeArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::SUCCESS);
}

// 场景2：存在其它属性但两个 detect 属性都缺失 → 默认值 1、1 → SUCCESS
TEST(OnnxIsInfPluginTest, ParseWithUnrelatedAttributesOnly)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"other","type":2,"i":0},{"name":"detect_negative_of_other","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::SUCCESS);
}

// 场景3：detect_negative=0 → FAILED（"will compute both positive and negative cases"）
TEST(OnnxIsInfPluginTest, ReturnFailedWhenDetectNegativeIsZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":2,"i":0},{"name":"detect_positive","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::FAILED);
}

// 场景3/4：detect_negative 为 0/1 之外的负值同样 != 1 → FAILED（迁移前无取值合法性归一）
TEST(OnnxIsInfPluginTest, ReturnFailedWhenDetectNegativeIsNegative)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"detect_negative","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::FAILED);
}

// 场景3：detect_positive=0 → FAILED
TEST(OnnxIsInfPluginTest, ReturnFailedWhenDetectPositiveIsZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":2,"i":1},{"name":"detect_positive","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::FAILED);
}

// 场景3：两个都为 0 → FAILED
TEST(OnnxIsInfPluginTest, ReturnFailedWhenBothDisabled)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":2,"i":0},{"name":"detect_positive","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::FAILED);
}

// 场景4：type 与 INT 不符（误标为 FLOAT）→ 按缺失处理，保持默认值 1 → SUCCESS
// （迁移前 type 校验不通过则 attr.i() 不参与取值）
TEST(OnnxIsInfPluginTest, KeepDefaultsWhenAttributeTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":1,"f":"0.0"},{"name":"detect_positive","type":3,"s":""}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::SUCCESS);
}

// 场景4：proto3 省略零值——detect_negative 属性在、type=INT 但缺 "i" 键 → 取 0 → FAILED
// （**不得**落回默认值 1）
TEST(OnnxIsInfPluginTest, ReturnFailedWhenZeroValueOmitsIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"detect_negative","type":2}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::FAILED);
}

// 场景4：detect_negative 出现两次（0 后 1）→ 后者覆盖前者 → 两值均为 1 → SUCCESS
TEST(OnnxIsInfPluginTest, LastDuplicateDetectAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":2,"i":0},{"name":"detect_negative","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::SUCCESS);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支）
TEST(OnnxIsInfPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("is_inf");

    EXPECT_EQ(domi::ParseParamsIsinf(op_src, op_dest), domi::FAILED);
}

// 场景4：detect_negative / detect_positive 取 (2^32 + 1) 等超 int32 值时不得截断为 1 绕过校验
TEST(OnnxIsInfPluginTest, ReturnFailedWhenDetectAttrExceedsInt32Range)
{
    ge::Operator op_src_neg = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_negative","type":2,"i":4294967297}]})");
    ge::Operator op_dest_neg = CreateOperator("is_inf");
    EXPECT_EQ(domi::ParseParamsIsinf(op_src_neg, op_dest_neg), domi::FAILED);

    ge::Operator op_src_pos = CreateSourceOperator(
        R"({"attribute":[{"name":"detect_positive","type":2,"i":4294967297}]})");
    ge::Operator op_dest_pos = CreateOperator("is_inf");
    EXPECT_EQ(domi::ParseParamsIsinf(op_src_pos, op_dest_pos), domi::FAILED);
}
