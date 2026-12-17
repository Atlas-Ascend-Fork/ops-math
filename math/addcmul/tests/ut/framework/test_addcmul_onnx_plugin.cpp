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
 * 用例说明：Addcmul onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/addcmul/framework/addcmul_onnx_plugin.cpp（注册算子名 "PartitionedCall"，
 * OriginOpType：torch.onnx.symbolic_opset11.addcmul，ImplyType::GELOCAL），期望迁移后保持
 * 函数名 domi::ParseParamsAddcmul(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - value：迁移前用 std::find_if 按 **name 精确匹配**（不校验 type）取 it->f()；
 *       * JSON 中带 "f"（标量 float 以字符串承载，如 "f":"0.25"）→ 按字符串解析为 float；
 *       * 名为 "value" 但缺 "f" 键（proto3 省略零值 0.0）→ 0.0，**不失败**；
 *       * 名为 "value" 但 type 不是 FLOAT（只有 "i" 键）→ 迁移前 it->f() 取 protobuf 默认
 *         0.0 → 0.0，**不失败**；
 *       * 找不到名为 "value" 的属性 → FAILED（"get attr value failed."），且失败发生在
 *         DynamicInputRegister / SetAttr 之前（op_dest 不被写入任何属性）；
 *   - 同名属性重复时 **首个** 匹配项生效（find_if 语义，与 IsInf/ArgMin 的"后者覆盖"不同）；
 *   - 成功路径固定写出：SetAttr("original_type", "torch.onnx.symbolic_opset11.addcmul")、
 *     SetAttr("value", value)（**float**，不是 int/double），并注册动态输入 "args"(3) /
 *     动态输出 "output"(1)；本插件不写 "name" 属性；
 *   - 迁移后新增失败分支：非法 attribute JSON / "f" 非数字字符串 → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - find_if / "value" 属性值对应的整网数值效果（x0 + value*x1*x2）由 om 端整网行为覆盖
 *     （见 om/gen_model_addcmul.py，value 不同则输出数值不同）；
 *   - DynamicInputRegister("args", 3) / DynamicOutputRegister("output", 1) 为固定常量注册，
 *     注册结果由 UT 以 GetDynamicInputNum("args") / GetDynamicOutputNum("output") 断言；
 *   - ParseOpToGraphAddcmul（Mul/Muls/Add 图构建，依赖 ge::op::* 与 proto 头）不在本用例
 *     覆盖范围内，与属性解析语义无关。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/addcmul/tests/ut/framework/test_addcmul_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/addcmul_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// "value" 为普通 float 属性（迁移前 `float value` + SetAttr("value", value)）。
float GetValueAttr(const ge::Operator& op)
{
    float value = -99.0f;
    EXPECT_EQ(op.GetAttr("value", value), ge::GRAPH_SUCCESS);
    return value;
}

void ExpectOriginalType(const ge::Operator& op)
{
    std::string original_type;
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "torch.onnx.symbolic_opset11.addcmul");
}
} // namespace

// 场景1：正常解析——"f":"0.25" → value=0.25（float）
TEST(OnnxAddcmulPluginTest, ParseValueFromFloatString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::SUCCESS);

    EXPECT_FLOAT_EQ(GetValueAttr(op_dest), 0.25f);
    ExpectOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("args"), 3); // 固定注册 3 个动态输入
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);
    // 类型保真：value 必须以 float 写出——以整型（int32/int64）读取都必须失败
    // （GE 的整型与浮点不可互读；ge::Operator 无 double 重载）
    int32_t value_as_int32 = 0;
    int64_t value_as_int64 = 0;
    EXPECT_EQ(op_dest.GetAttr("value", value_as_int32), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("value", value_as_int64), ge::GRAPH_FAILED);
}

// 场景1：负值原样透传
TEST(OnnxAddcmulPluginTest, ParseNegativeValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":1,"f":"-1.5"}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::SUCCESS);

    EXPECT_FLOAT_EQ(GetValueAttr(op_dest), -1.5f);
    ExpectOriginalType(op_dest);
}

// 场景2/4：属性在、type=FLOAT 但 f 键缺省 → 0.0（proto3 省略零值，不失败、不落其它默认值）
TEST(OnnxAddcmulPluginTest, UseZeroWhenFloatFieldKeyMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":1}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::SUCCESS);

    EXPECT_FLOAT_EQ(GetValueAttr(op_dest), 0.0f);
    ExpectOriginalType(op_dest);
}

// 场景2/4：显式 "f":"0.0" 亦为 0.0
TEST(OnnxAddcmulPluginTest, ParseExplicitZeroValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":1,"f":"0.0"}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::SUCCESS);

    EXPECT_FLOAT_EQ(GetValueAttr(op_dest), 0.0f);
}

// 场景4：名为 "value" 但 type 不是 FLOAT（INT，仅 "i" 键）→ 迁移前 it->f() 取 protobuf
// 默认 0.0 → value=0.0 且不失败（迁移后不得改成"按缺失处理 → FAILED"）
TEST(OnnxAddcmulPluginTest, KeepProtoDefaultZeroWhenTypeIsNotFloat)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::SUCCESS);

    EXPECT_FLOAT_EQ(GetValueAttr(op_dest), 0.0f);
    ExpectOriginalType(op_dest);
}

// 场景4：同名属性重复 → 迁移前 find_if 取 **首个** 匹配项（0.5，而非后面的 2.0）
TEST(OnnxAddcmulPluginTest, FirstDuplicateValueAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"value","type":1,"f":"0.5"},{"name":"value","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::SUCCESS);

    EXPECT_FLOAT_EQ(GetValueAttr(op_dest), 0.5f);
}

// 场景3：无名为 "value" 的属性 → FAILED（"get attr value failed."），且不写任何属性
TEST(OnnxAddcmulPluginTest, ReturnFailedWhenValueAttributeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"other","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::FAILED);

    float value = 0.0f;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("value", value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
}

// 场景3：无 "attribute" 键 → 找不到 "value" → FAILED
TEST(OnnxAddcmulPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::FAILED);
}

// 场景3：attribute 数组为空 → FAILED
TEST(OnnxAddcmulPluginTest, ReturnFailedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支）
TEST(OnnxAddcmulPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::FAILED);
}

// 场景3：f 非数字字符串 → FAILED（标量 float 以字符串承载，解析失败即失败）
TEST(OnnxAddcmulPluginTest, ReturnFailedWhenFloatStringInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"value","type":1,"f":"abc"}]})");
    ge::Operator op_dest = CreateOperator("addcmul");

    EXPECT_EQ(domi::ParseParamsAddcmul(op_src, op_dest), domi::FAILED);
}
