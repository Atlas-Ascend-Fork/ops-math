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
 * 用例说明：Pad onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 conversion/pad_v3/framework/pad_onnx_plugin.cpp 同文件注册两个算子，均迁移为
 * ParseParamsByOperatorFn，保持迁移前函数名与语义：
 *   PartitionedCall（ai.onnx::8/9/10::Pad）→ domi::parse_params_pad_v9，pads/value 是属性；
 *   PadV3（ai.onnx::11~18::Pad）→ domi::parse_params_pad_v11，pads/value 是输入（只读 mode）。
 *
 * 一、parse_params_pad_v9
 *   - 固定先写：name（迁移前取 ONNX 节点名，解耦后取 op_src 名称）、
 *     original_type="ai.onnx::9::Pad"、动态输入 "x"(1) / 动态输出 "output"(1)（这些写入在
 *     失败之前完成，与迁移前一致；注册结果由 UT 以 GetDynamicInputNum/GetDynamicOutputNum 断言）；
 *   - mode（STRING，type=3）→ op_dest 属性 mode（std::string），默认 "constant"；
 *     s 键缺省（proto3 省略空串）→ 空串并覆盖默认值（迁移前 attr.s() 同样行为）；type 不符 → 忽略；
 *   - pads（**迁移前无 type 校验**，只按属性名命中）：读 ints 列表，
 *     长度必须为偶数（len & 1 → FAILED，失败发生在写 paddings/constant_values/mode 之前）；
 *     按 ONNX 语义 [x1_begin..xn_begin, x1_end..xn_end] 转写为内部 PadV3 的 [b0,e0,b1,e1,...]
 *     交错顺序，输出 op_dest 属性 paddings（DT_INT32 一维 ge::Tensor）；
 *     ints 键缺省（proto3 省略空列表）→ 空列表（长度 0，偶数）→ 写空 paddings，返回 SUCCESS；
 *     pads 属性缺失（含无 "attribute" 键 / attribute 数组为空）→ FAILED（迁移前唯一业务失败分支）；
 *   - value（FLOAT，type=1）→ op_dest 属性 constant_values（DT_FLOAT 标量 ge::Tensor）；
 *     值以 JSON **字符串**承载（"f":"0.25"），非数字字符串解析失败 → FAILED；
 *     属性存在但 f 键缺省（proto3 省略值为 0 的标量）→ 取 0.0，**不得**落回默认值（默认同为 0.0）；
 *     type 不符 → 忽略，保持默认 0.0；无关属性一律忽略；
 *   - 非法 attribute JSON → FAILED（解耦后新增失败分支）。
 *
 * 二、parse_params_pad_v11（pads/value 在 opset 11+ 是输入，本函数不读输入数据）
 *   - 只解析 mode（同 parse_params_pad_v9 的语义，默认 "constant"）；
 *   - 写 paddings_contiguous=false（bool）与 mode；不写 name / original_type；
 *   - 非法 attribute JSON → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - paddings / constant_values 的取值由 UT 直接断言（真实 GE 中 SetAttr/GetAttr 往返保留
 *     Tensor 数据），含 pads → 内部交错顺序 [b0,e0,b1,e1,...] 的逐元素校验；
 *     mode 的实际填充效果由 om 端整网行为覆盖（见 om/gen_model_pad.py：opset 9 使 pads/value
 *     仍是属性，observation 点在输出数值）；
 *   - 迁移前 op_src 为空 NodeProto → FAILED 的分支在 protobuf 解耦后不可达（无 Message 入参），
 *     不在本用例覆盖范围；
 *   - pads 读取顺序（先 begin 后 end）在迁移前的实现即按 attr.ints(i)/attr.ints(i+half) 取，
 *     本文件以 paddings 张量的逐元素取值校验长度与交错顺序。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/pad_v3/tests/ut/framework/test_pad_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstring>
#include <string>
#include <vector>

#include "../../../framework/pad_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// paddings：DT_INT32 一维张量，元素个数 = 4 字节 * 元素数
void ExpectInt32TensorAttr(const ge::Operator& op, const char* key, size_t elem_count)
{
    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr(key, tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(tensor.GetSize(), elem_count * sizeof(int32_t));
}

// paddings 的 int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）
void ExpectInt32TensorValues(const ge::Operator& op, const std::vector<int32_t>& expect)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr("paddings", tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), expect.size() * sizeof(int32_t));
    ASSERT_NE(tensor.GetData(), nullptr);
    std::vector<int32_t> actual(expect.size());
    std::memcpy(actual.data(), tensor.GetData(), tensor.GetSize());
    EXPECT_EQ(actual, expect);
}

// constant_values：DT_FLOAT 标量张量（CreateScalar）
void ExpectFloatScalarAttr(const ge::Operator& op, const char* key)
{
    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr(key, tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_FLOAT);
    EXPECT_EQ(tensor.GetSize(), sizeof(float));
}

// constant_values 的 float 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）
void ExpectFloatScalarValues(const ge::Operator& op, float expect_value)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr("constant_values", tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), sizeof(float));
    ASSERT_NE(tensor.GetData(), nullptr);
    float actual = 0.0F;
    std::memcpy(&actual, tensor.GetData(), sizeof(float));
    EXPECT_EQ(actual, expect_value);
}

// V9 失败分支：paddings/constant_values/mode 均未写入（name/original_type 在解析前已写）
void ExpectNoPadValueAttrs(const ge::Operator& op)
{
    ge::Tensor tensor;
    std::string mode;
    EXPECT_EQ(op.GetAttr("paddings", tensor), ge::GRAPH_FAILED);
    EXPECT_EQ(op.GetAttr("constant_values", tensor), ge::GRAPH_FAILED);
    EXPECT_EQ(op.GetAttr("mode", mode), ge::GRAPH_FAILED);
}

void ExpectNameAndOriginalType(const ge::Operator& op)
{
    std::string name;
    std::string original_type;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::9::Pad");
}
} // namespace

// 场景1：正常解析——pads（ints，4 元素）+ value（f 字符串 "0.25"）+ mode，全部转写
TEST(OnnxPadPluginTest, ParsePadsModeAndValueWithStringCarrier)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"mode","type":3,"s":"constant"},)"
                                               R"({"name":"pads","type":7,"ints":[1,2,3,4]},)"
                                               R"({"name":"value","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::SUCCESS);

    ExpectInt32TensorAttr(op_dest, "paddings", 4);
    ExpectFloatScalarAttr(op_dest, "constant_values");
    ExpectInt32TensorValues(op_dest, {1, 3, 2, 4}); // [x1b,x2b,x1e,x2e] → [b0,e0,b1,e1]
    ExpectFloatScalarValues(op_dest, 0.25F);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 注册动态输入 "x"(1) / 动态输出 "output"(1)
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 1);

    std::string mode;
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "constant");
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：pads 的 ints 为空数组（proto3 空列表）——长度 0 为偶数，写空 paddings 并 SUCCESS
TEST(OnnxPadPluginTest, ParseEmptyPadsIntsList)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "paddings", 0);
}

// 场景4：pads 属性 type 不是 INTS（迁移前对 pads 无 type 校验）——仍按属性名采纳，
// 无 ints 键 → 空列表 → 写空 paddings 并 SUCCESS（不得因 type 不符而忽略或报错）
TEST(OnnxPadPluginTest, PadsWithMismatchedTypeIsStillAdopted)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":1,"f":"0.5"}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "paddings", 0);
}

// 场景4：pads 属性存在但 ints 键缺省（proto3 省略空列表）——按空列表处理，SUCCESS
TEST(OnnxPadPluginTest, PadsWithoutIntsKeyIsEmptyList)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "paddings", 0);
}

// 场景4：proto3 省略零值——value 属性存在但 f 键缺省 → 取 0.0 且仍写 constant_values
// （默认值同为 0.0；此处按 0.0 断言取值）
TEST(OnnxPadPluginTest, ParseZeroValueWithoutFField)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"pads","type":7,"ints":[1,2]},{"name":"value","type":1}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "paddings", 2);
    ExpectFloatScalarAttr(op_dest, "constant_values");
    ExpectInt32TensorValues(op_dest, {1, 2});
    ExpectFloatScalarValues(op_dest, 0.0F); // "f" 键缺省按 0.0，不落回默认值（默认同为 0.0）
}

// 场景2+4：value 的 type 不是 FLOAT（误标为 INT，i 数字形态）→ 忽略、保持默认 0.0；
// 无关属性（FLOATS 数字形态）一律忽略；pads 正常生效
TEST(OnnxPadPluginTest, IgnoreValueWithMismatchedTypeAndUnrelatedFloats)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7,"ints":[0,0,1,1]},)"
                                               R"({"name":"value","type":2,"i":5},)"
                                               R"({"name":"other","type":6,"floats":[0.1,0.2]}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "paddings", 4);
    ExpectFloatScalarAttr(op_dest, "constant_values");
    ExpectInt32TensorValues(op_dest, {0, 1, 0, 1}); // pads [0,0,1,1] → [b0,e0,b1,e1]
    ExpectFloatScalarValues(op_dest, 0.0F);         // value 误标 INT → 忽略、保持 0.0
}

// 场景2+4：mode 的 type 不是 STRING（误标为 INT）→ 忽略、保持默认 "constant"；
// mode 是 STRING 但 s 键缺省（proto3 省略空串）→ 取空串并覆盖默认值
TEST(OnnxPadPluginTest, ModeTypeMismatchKeepsDefaultAndMissingSKeyKeepsEmptyString)
{
    ge::Operator op_src_default = CreateSourceOperator(
        R"({"attribute":[{"name":"pads","type":7,"ints":[1,2]},{"name":"mode","type":2,"i":1}]})");
    ge::Operator op_dest_default = CreateOperator("pad");
    std::string mode_default;
    EXPECT_EQ(domi::parse_params_pad_v9(op_src_default, op_dest_default), domi::SUCCESS);
    EXPECT_EQ(op_dest_default.GetAttr("mode", mode_default), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode_default, "constant");

    ge::Operator op_src_empty = CreateSourceOperator(
        R"({"attribute":[{"name":"pads","type":7,"ints":[1,2]},{"name":"mode","type":3}]})");
    ge::Operator op_dest_empty = CreateOperator("pad");
    std::string mode_empty = "DCR";
    EXPECT_EQ(domi::parse_params_pad_v9(op_src_empty, op_dest_empty), domi::SUCCESS);
    EXPECT_EQ(op_dest_empty.GetAttr("mode", mode_empty), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode_empty, "");
}

// 场景3：pads 属性缺失（attribute 数组中无 pads / 无 "attribute" 键 / 数组为空）→ FAILED，
// 且失败发生在写 paddings/constant_values/mode 之前（仅 name/original_type 已写）
TEST(OnnxPadPluginTest, ReturnFailedWhenPadsMissing)
{
    const char* attr_jsons[] = {R"({"attribute":[{"name":"mode","type":3,"s":"constant"}]})", R"({"attribute":[]})"};
    for (const char* attrs : attr_jsons) {
        ge::Operator op_dest = CreateOperator("pad");
        EXPECT_EQ(domi::parse_params_pad_v9(CreateSourceOperator(attrs), op_dest), domi::FAILED);
        ExpectNoPadValueAttrs(op_dest);
        ExpectNameAndOriginalType(op_dest);
    }

    ge::Operator op_dest_no_key = CreateOperator("pad");
    EXPECT_EQ(domi::parse_params_pad_v9(CreateOperator("src"), op_dest_no_key), domi::FAILED);
    ExpectNoPadValueAttrs(op_dest_no_key);
    ExpectNameAndOriginalType(op_dest_no_key);
}

// 场景3：pads 元素个数为奇数 → FAILED（迁移前 len & 1 校验），失败在写属性之前
TEST(OnnxPadPluginTest, ReturnFailedWhenPadsLengthOdd)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"pads","type":7,"ints":[1,2,3]},)"
        R"({"name":"value","type":1,"f":"0.25"},{"name":"mode","type":3,"s":"constant"}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::FAILED);
    ExpectNoPadValueAttrs(op_dest);
    ExpectNameAndOriginalType(op_dest);
}

// 场景3：f 为非数字字符串（StrToFloat 解析失败）→ FAILED；
// 非法 attribute JSON（截断 / 非 JSON 文本）→ FAILED
TEST(OnnxPadPluginTest, ReturnFailedWhenFFieldNotParsableOrJsonInvalid)
{
    ge::Operator op_src_bad_f = CreateSourceOperator(
        R"({"attribute":[{"name":"pads","type":7,"ints":[1,2]},{"name":"value","type":1,"f":"not-float"}]})");
    ge::Operator op_dest_bad_f = CreateOperator("pad");
    EXPECT_EQ(domi::parse_params_pad_v9(op_src_bad_f, op_dest_bad_f), domi::FAILED);
    ExpectNoPadValueAttrs(op_dest_bad_f);

    ge::Operator op_src_bad_json = CreateSourceOperator("{");
    ge::Operator op_dest_bad_json = CreateOperator("pad");
    EXPECT_EQ(domi::parse_params_pad_v9(op_src_bad_json, op_dest_bad_json), domi::FAILED);
    ExpectNoPadValueAttrs(op_dest_bad_json);
}

// 场景1：V11（opset 11+，pads/value 是输入）——解析 mode 并写 paddings_contiguous=false
TEST(OnnxPadPluginTest, V11ParseModeAndPaddingsContiguousFlag)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"mode","type":3,"s":"reflect"}]})");
    ge::Operator op_dest = CreateOperator("pad");

    EXPECT_EQ(domi::parse_params_pad_v11(op_src, op_dest), domi::SUCCESS);

    bool contiguous = true;
    EXPECT_EQ(op_dest.GetAttr("paddings_contiguous", contiguous), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(contiguous);

    std::string mode;
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "reflect");
}

// 场景2+3：V11 属性缺失 / 无 "attribute" 键 / 数组为空 → 默认 mode="constant" + SUCCESS；
// 非法 JSON → FAILED（V11 也解析属性，故同样有该失败分支）
TEST(OnnxPadPluginTest, V11UseDefaultModeWhenAttributeMissingAndFailOnInvalidJson)
{
    const char* attr_jsons[] = {R"({"attribute":[]})", R"({"attribute":[{"name":"pads","type":7,"ints":[1,2]}]})"};
    for (const char* attrs : attr_jsons) {
        ge::Operator op_dest = CreateOperator("pad");
        EXPECT_EQ(domi::parse_params_pad_v11(CreateSourceOperator(attrs), op_dest), domi::SUCCESS);
        std::string mode;
        EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
        EXPECT_EQ(mode, "constant");
    }

    ge::Operator op_dest_no_key = CreateOperator("pad");
    EXPECT_EQ(domi::parse_params_pad_v11(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    std::string mode;
    EXPECT_EQ(op_dest_no_key.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "constant");

    ge::Operator op_dest_bad_json = CreateOperator("pad");
    EXPECT_EQ(domi::parse_params_pad_v11(CreateSourceOperator("{"), op_dest_bad_json), domi::FAILED);
}

// 场景4：V9 pads 元素超出 INT32 范围（如 2^32 不可截断为零填充）→ FAILED
TEST(OnnxPadPluginTest, V9ReturnFailedWhenPadElementExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"pads","type":7,"ints":[4294967296,0]}]})");
    ge::Operator op_dest = CreateOperator("pad_v9");

    EXPECT_EQ(domi::parse_params_pad_v9(op_src, op_dest), domi::FAILED);
    ge::Tensor paddings;
    EXPECT_EQ(op_dest.GetAttr("paddings", paddings), ge::GRAPH_FAILED);
}
