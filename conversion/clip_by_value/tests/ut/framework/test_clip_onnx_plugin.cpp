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
 * 用例说明：Clip onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 conversion/clip_by_value/framework/clip_onnx_plugin.cpp 同文件注册 PartitionedCall 两组 OriginOpType，
 * 期望迁移后保持迁移前的函数名与语义，签名均为 domi::ParseParamsXxx(const ge::Operator&, ge::Operator&)：
 *
 * 一、属性路径 ParseParamsClipV9（ai.onnx::8/9/10::Clip，min/max 是属性）
 *   - max / min：仅 FLOAT（type=1）属性被采纳；输出到 op_dest 的 max / min 为
 *     ge::Tensor（CreateScalar，DT_FLOAT 标量，与迁移前 CreateScalar(max, ge::DT_FLOAT) 一致）；
 *   - 默认值：max=3.402823e+38、min=-3.402823e+38（迁移前实现即写死这两个 FP32 常量）；
 *     属性缺失 / 无 "attribute" 键 / attribute 数组为空 / type 不为 FLOAT（如误标为 INT/INTS）
 *     → 保持默认值，返回 SUCCESS（迁移前循环带 type 校验，不符即跳过，不报错）；
 *   - FLOAT 属性值以 JSON 字符串承载（如 "f":"2.5"；对应仓内迁移参考实现的 StrToFloat 读取），
 *     f 为非数字字符串时解析失败 → FAILED；
 *   - proto3 省略零值：FLOAT 属性 f=0.0 时 JSON 中可能没有 "f" 键，按 0.0 处理（不得回落到默认值）；
 *   - 无关属性一律忽略；同名属性出现多次时后者覆盖前者（迁移前无 break）；
 *   - op_dest 另写 original_type="ai.onnx::9::Clip"、name（迁移前取 ONNX 节点名 node->name()，
 *     迁移后节点名不可达，取 op_src 自身名称），并按迁移前注册动态输入 "x"(常量 3) /
 *     动态输出 "output"(常量 1)（注册结果由 UT 以 GetDynamicInputNum/GetDynamicOutputNum 断言）；
 *   - 失败分支：非法 attribute JSON → FAILED；f 为非数字字符串（StrToFloat 解析失败）→ FAILED。
 *     迁移前唯一的失败分支是 op_src 为空 NodeProto（node==nullptr），protobuf 解耦后该分支不可达（无 Message 入参）。
 *
 * 二、输入路径 ParseParamsClipV11（ai.onnx::11~18::Clip，min/max 是输入）
 *   - 迁移前以 node->input_size() 与 node->input(1)/input(2) 是否为空串判定 no_min/no_max；
 *     迁移后节点输入名不可达，缺失以"输入个数不足该序号"体现：
 *     num<2（min、max 均缺）→ FAILED（"At least 'min' or 'max' must not be None or Empty"）；
 *     num==2 → no_min=false、no_max=true；num>=3 → no_min=false、no_max=false；
 *     失败发生在写 no_min/no_max 之前（仅已写 original_type），与迁移前一致；
 *   - op_dest 写 no_max(bool)、no_min(bool)、name、original_type="ai.onnx::11::Clip"，
 *     并注册动态输入 "x"(常量 3) / 动态输出 "output"(常量 1)（同上，UT 直接断言）；注册发生在
 *     输入个数校验之前，num<2 的 FAILED 分支上注册同样已生效；
 *   - V11 不解析任何属性（迁移前 V11 不读 protobuf attribute），attribute JSON 非法也不影响其结果。
 *
 * 覆盖范围与限制（如实说明）：
 *   - max/min 的取值保存在 ge::Tensor 中：UT 校验属性存在性、dtype=DT_FLOAT、字节数=sizeof(float)
 *     与 float 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据），含迁移前默认值 ±kLegacyClipMax 与
 *     同名属性后者覆盖前者（由 UT 覆盖）；裁剪数值效果由 om 端整网行为覆盖（见 om/gen_model_clip.py）；
 *   - V11 的输入个数取自 op_src.GetInputsSize()（迁移前 NodeProto::input_size()）；UT 用
 *     DynamicInputRegister("x", n) 在 op_src 上挂载 n 个输入构造（注册的 num 计入 GetInputsSize()）；
 *     迁移前"2 个输入且 input(1) 为空串 → FAILED"这一具体 ONNX 空名形态在迁移后不可构造，属不覆盖范围。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/clip_by_value/tests/ut/framework/test_clip_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstring>
#include <string>

#include "../../../framework/clip_onnx_plugin.cpp"

namespace {
// Frozen 91c6c17 literal rounds to IEEE-754 bits 0x7f7ffffd (not FLT_MAX).
constexpr float kLegacyClipMax = 0x1.fffffap+127F;
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前 num 来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"
// （num=0 即"裸 op_src"，与迁移前空 NodeProto 一致）。
ge::Operator CreateSourceOperatorWithInputs(size_t input_num)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

// max/min 输出为 ge::Tensor（CreateScalar，DT_FLOAT 标量）：校验属性存在、类型与字节数
void ExpectFloatScalarAttr(const ge::Operator& op, const char* key)
{
    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr(key, tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_FLOAT);
    EXPECT_EQ(tensor.GetSize(), sizeof(float));
}

// max/min 的 float 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）。
// Exact equality to the frozen legacy value is required; no tolerance is used.
void ExpectFloatScalarValues(const ge::Operator& op, const char* key, float expect_value)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr(key, tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), sizeof(float));
    ASSERT_NE(tensor.GetData(), nullptr);
    float actual = 0.0F;
    std::memcpy(&actual, tensor.GetData(), sizeof(float));
    EXPECT_EQ(actual, expect_value);
}

// V9 失败分支：未写 max/min/name（original_type 在解析前已写，与迁移前一致）
void ExpectNoClipAttrs(const ge::Operator& op)
{
    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr("max", tensor), ge::GRAPH_FAILED);
    EXPECT_EQ(op.GetAttr("min", tensor), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——max/min 均为 FLOAT 属性，写入 DT_FLOAT 标量张量；name 取自 op_src 名称
TEST(OnnxClipPluginTest, ParseMaxMinAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"max","type":1,"f":"2.5"},{"name":"min","type":1,"f":"-1.5"}]})");
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV9(op_src, op_dest), domi::SUCCESS);

    ExpectFloatScalarAttr(op_dest, "max");
    ExpectFloatScalarAttr(op_dest, "min");
    ExpectFloatScalarValues(op_dest, "max", 2.5F);
    ExpectFloatScalarValues(op_dest, "min", -1.5F);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::9::Clip");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景4：proto3 省略零值——FLOAT 属性 f=0.0 时可能没有 "f" 键，按 0.0 处理（不得回落到默认值）
TEST(OnnxClipPluginTest, ParseZeroFloatWithoutFField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"min","type":1}]})");
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV9(op_src, op_dest), domi::SUCCESS);

    ExpectFloatScalarAttr(op_dest, "min");
    ExpectFloatScalarAttr(op_dest, "max");         // max 未出现 → 保持默认值
    ExpectFloatScalarValues(op_dest, "min", 0.0F); // "f" 键省略按 0.0，不得回落到默认值
    ExpectFloatScalarValues(op_dest, "max", kLegacyClipMax);
}

// 场景2：max/min 属性缺失（无 attribute 键 / attribute 数组为空）→ 保持默认值 + SUCCESS
TEST(OnnxClipPluginTest, UseDefaultMaxMinWhenAttributeMissing)
{
    ge::Operator op_dest_no_key = CreateOperator("clip");
    EXPECT_EQ(domi::ParseParamsClipV9(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    ExpectFloatScalarAttr(op_dest_no_key, "max");
    ExpectFloatScalarAttr(op_dest_no_key, "min");
    ExpectFloatScalarValues(op_dest_no_key, "max", kLegacyClipMax);
    ExpectFloatScalarValues(op_dest_no_key, "min", -kLegacyClipMax);

    ge::Operator op_dest_empty = CreateOperator("clip");
    EXPECT_EQ(domi::ParseParamsClipV9(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty), domi::SUCCESS);
    ExpectFloatScalarAttr(op_dest_empty, "max");
    ExpectFloatScalarAttr(op_dest_empty, "min");
    ExpectFloatScalarValues(op_dest_empty, "max", kLegacyClipMax);
    ExpectFloatScalarValues(op_dest_empty, "min", -kLegacyClipMax);
}

// 场景4：属性 type 与声明不符（max 误标为 INT、min 误标为 INTS）→ 迁移前带 type 校验按缺失处理，
// 仍写 DT_FLOAT 默认标量并返回 SUCCESS；无关属性忽略
TEST(OnnxClipPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"max","type":2,"i":7},{"name":"min","type":7,"ints":[-1]},)"
        R"({"name":"other","type":1,"f":"9.0"}]})");
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV9(op_src, op_dest), domi::SUCCESS);

    ExpectFloatScalarAttr(op_dest, "max");
    ExpectFloatScalarAttr(op_dest, "min");
    ExpectFloatScalarValues(op_dest, "max", kLegacyClipMax); // 误标类型按缺失 → 默认
    ExpectFloatScalarValues(op_dest, "min", -kLegacyClipMax);
}

// 场景4：同名 max 属性出现多次 → 后者覆盖前者（迁移前 attr 循环无 break）；min 保持默认
TEST(OnnxClipPluginTest, ParseDuplicateMaxAttributeLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"max","type":1,"f":"1.0"},{"name":"max","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV9(op_src, op_dest), domi::SUCCESS);

    ExpectFloatScalarValues(op_dest, "max", 2.0F);
    ExpectFloatScalarValues(op_dest, "min", -kLegacyClipMax);
}

// 场景3：非法 attribute JSON → FAILED（迁移后的新增失败分支），且失败发生在写 max/min 之前
TEST(OnnxClipPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV9(op_src, op_dest), domi::FAILED);
    ExpectNoClipAttrs(op_dest);
}

// 场景3：f 为非数字字符串（GE 不会产生；参考实现 StrToFloat 解析失败 → FAILED）
TEST(OnnxClipPluginTest, ReturnFailedWhenFFieldNotParsable)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"max","type":1,"f":"not-float"}]})");
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV9(op_src, op_dest), domi::FAILED);
    ExpectNoClipAttrs(op_dest);
}

// 场景1：V9/V11 均注册动态输入 "x"(常量 3) / 动态输出 "output"(常量 1)
TEST(OnnxClipPluginTest, V9V11RegisterDynamicInputAndOutputNames)
{
    ge::Operator op_dest_v9 = CreateOperator("clip");
    EXPECT_EQ(domi::ParseParamsClipV9(CreateSourceOperator(R"({"attribute":[]})"), op_dest_v9), domi::SUCCESS);
    EXPECT_EQ(op_dest_v9.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest_v9.GetDynamicOutputNum("output"), 1);

    ge::Operator op_dest_v11 = CreateOperator("clip");
    EXPECT_EQ(domi::ParseParamsClipV11(CreateSourceOperatorWithInputs(3), op_dest_v11), domi::SUCCESS);
    EXPECT_EQ(op_dest_v11.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest_v11.GetDynamicOutputNum("output"), 1);
}

// 场景3：V11 无输入（num=0）——min、max 均缺失 → FAILED（迁移前 num < ATTR_NUM 即失败）
TEST(OnnxClipPluginTest, V11ReturnFailedWhenNoInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(0);
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV11(op_src, op_dest), domi::FAILED);

    bool value = true;
    EXPECT_EQ(op_dest.GetAttr("no_max", value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("no_min", value), ge::GRAPH_FAILED);
}

// 场景3：V11 仅 1 个输入（x）——min、max 均缺失 → FAILED
TEST(OnnxClipPluginTest, V11ReturnFailedWhenOnlyOneInput)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(1);
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV11(op_src, op_dest), domi::FAILED);

    bool value = true;
    EXPECT_EQ(op_dest.GetAttr("no_max", value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("no_min", value), ge::GRAPH_FAILED);
}

// 场景1：V11 两个输入（x + min）——no_max=true、no_min=false（迁移前 2 输入即 no_max=true）
TEST(OnnxClipPluginTest, V11MinOnlyWithTwoInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(2);
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV11(op_src, op_dest), domi::SUCCESS);

    bool no_max = false;
    bool no_min = true;
    EXPECT_EQ(op_dest.GetAttr("no_max", no_max), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("no_min", no_min), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(no_max);
    EXPECT_FALSE(no_min);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Clip");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：V11 三个输入（x + min + max）——no_min、no_max 均为 false（ClipByValue 分支）
TEST(OnnxClipPluginTest, V11BothMinMaxWithThreeInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(3);
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV11(op_src, op_dest), domi::SUCCESS);

    bool no_max = true;
    bool no_min = true;
    EXPECT_EQ(op_dest.GetAttr("no_max", no_max), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("no_min", no_min), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(no_max);
    EXPECT_FALSE(no_min);
}

// 场景4：V11 不解析属性——attribute JSON 非法也返回 SUCCESS（迁移前 V11 不读 protobuf attribute）
TEST(OnnxClipPluginTest, V11IgnoresAttributeJson)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(3);
    op_src.SetAttr("attribute", ge::AscendString("not-a-json"));
    ge::Operator op_dest = CreateOperator("clip");

    EXPECT_EQ(domi::ParseParamsClipV11(op_src, op_dest), domi::SUCCESS);

    bool no_max = true;
    EXPECT_EQ(op_dest.GetAttr("no_max", no_max), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(no_max);
}
