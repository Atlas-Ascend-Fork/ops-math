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
 * 用例说明：DeformableOffsets onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：common/src/framework/deformable_offsets_onnx_plugin.cpp（注册 ATC 算子
 * "DeformableOffsets"，OriginOpType ai.onnx::9..16::DeformableOffsets），期望迁移后保持
 * 函数名 domi::ParseParamsDeformableOffsets(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - strides / pads（仅 type=INTS，JSON type=7）：初值空表；长度为 1 时展开为 [1,1,v,v]，
 *     否则原样拷贝；属性缺失或 type 不符时写空表（不落任何默认）；
 *   - dilations（仅 INTS）：初值 {1,1,1,1}；属性**命中即先 clear 再**填充，故属性存在但
 *     ints 键缺省（proto3 省略空列表）或 ints 为空列表时写出的是**空表**而非默认
 *     {1,1,1,1}；属性缺失/type 不符时保留默认 {1,1,1,1}；1 元同样展开 [1,1,v,v]；
 *   - ksize（仅 INTS）：初值空表，**无 1 元展开**，原样拷贝；
 *   - data_format（仅 STRING，JSON type=3）：初值 "NCHW"；属性命中时取 s，s 键缺省
 *     （proto3 省略空串）取 ""，**不外落默认值**；
 *   - deformable_groups（仅 INT，JSON type=2）：初值 1；属性命中时取 i，i 键缺省取 0；
 *   - modulated（仅 INT）：初值 true；属性命中时取 i（int 隐式转 bool），i 键缺省取 0 → false；
 *   - 同名重复：strides/pads/ksize **追加**（不清空），dilations 每次先 clear 后追加（后者
 *     覆盖前者），data_format/deformable_groups/modulated 后者覆盖前者；
 *   - 无关属性（未知 name）与 type 不符的属性一律忽略；
 *   - 成功写出的属性：strides/pads/dilations/ksize（std::vector<int>）、data_format
 *     （std::string）、deformable_groups（int）、modulated（bool）；随后三次
 *     ChangeFormatFromOnnx（改输入 0/1 与输出 0 的 TensorDesc 格式），任一非 SUCCESS →
 *     FAILED；
 *   - 迁移后新增失败分支：非法 attribute JSON / ints、s、i 键类型非法（nlohmann 抛异常）→
 *     FAILED（此时 op_dest 不写任何属性）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 本插件不读取算子输入数据（无 GetInputConstData），ChangeFormatFromOnnx 只改 TensorDesc
 *     格式；本 UT 的 op_dest 注册 2 个输入与 1 个输出；缺端口失败分支由
 *     test_runtime_contract_onnx_plugin.cpp 单独覆盖，生产错误处理保持不变；
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失，不在覆盖范围；
 *   - 属性值语义（如 strides 与 pads 对卷积几何的影响）不属于插件解析契约，由 om 端整网/
 *     数值验证覆盖（见 om/gen_model_deformable_offsets.py）。
 * 建议放置：common/tests/ut/framework/test_deformable_offsets_onnx_plugin.cpp，
 * include 相对路径写 "../../../src/framework/deformable_offsets_onnx_plugin.cpp"。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/deformable_offsets_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// GE updates existing TensorDesc entries; a bare TestOp has no ports.
// Keep the source bare and give destinations the production port counts.
ge::Operator CreateDestinationOperator(const std::string& name)
{
    ge::Operator op = CreateOperator(name);
    op.DynamicInputRegister("x", 2);
    op.DynamicOutputRegister("y", 1);
    return op;
}

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

struct DeformableOffsetsAttrs {
    std::vector<int> strides;
    std::vector<int> pads;
    std::vector<int> dilations;
    std::vector<int> ksize;
    std::string data_format;
    int deformable_groups;
    bool modulated;
};

// 默认值：strides/pads/ksize 空表、dilations {1,1,1,1}、data_format "NCHW"、groups 1、modulated true。
DeformableOffsetsAttrs DefaultAttrs()
{
    DeformableOffsetsAttrs attrs;
    attrs.dilations = {1, 1, 1, 1};
    attrs.data_format = "NCHW";
    attrs.deformable_groups = 1;
    attrs.modulated = true;
    return attrs;
}

// 逐一校验 7 个属性的**存储类型与取值**（GetAttr 传入类型与被存属性类型不一致时返回
// GRAPH_FAILED，同样判错）。
void ExpectAttrs(const ge::Operator& op_dest, const DeformableOffsetsAttrs& expected)
{
    std::vector<int> ints_value;
    EXPECT_EQ(op_dest.GetAttr("strides", ints_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ints_value, expected.strides);
    EXPECT_EQ(op_dest.GetAttr("pads", ints_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ints_value, expected.pads);
    EXPECT_EQ(op_dest.GetAttr("dilations", ints_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ints_value, expected.dilations);
    EXPECT_EQ(op_dest.GetAttr("ksize", ints_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ints_value, expected.ksize);

    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("data_format", str_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(str_value, expected.data_format);

    int32_t int_value = 0;
    EXPECT_EQ(op_dest.GetAttr("deformable_groups", int_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(int_value, expected.deformable_groups);

    bool bool_value = false;
    EXPECT_EQ(op_dest.GetAttr("modulated", bool_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bool_value, expected.modulated);
}

void ExpectNoAttributes(const ge::Operator& op_dest)
{
    std::vector<int> ints_value;
    EXPECT_EQ(op_dest.GetAttr("strides", ints_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dilations", ints_value), ge::GRAPH_FAILED);
    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("data_format", str_value), ge::GRAPH_FAILED);
    bool bool_value = false;
    EXPECT_EQ(op_dest.GetAttr("modulated", bool_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
}

// INTS(7) 属性构造
std::string IntsAttr(const std::string& name, const std::string& ints_json)
{
    return std::string("{\"name\":\"") + name + "\",\"type\":7,\"ints\":" + ints_json + "}";
}
} // namespace

// 场景1：全属性显式给出——7 个属性逐一校验取值与类型
TEST(OnnxDeformableOffsetsPluginTest, ParseAllAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":7,"ints":[1,1,2,2]},{"name":"pads","type":7,"ints":[0,0,1,1]},)"
        R"({"name":"dilations","type":7,"ints":[2,2,1,1]},{"name":"ksize","type":7,"ints":[3,3]},)"
        R"({"name":"data_format","type":3,"s":"NHWC"},{"name":"deformable_groups","type":2,"i":4},)"
        R"({"name":"modulated","type":2,"i":0}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
    DeformableOffsetsAttrs expected;
    expected.strides = {1, 1, 2, 2};
    expected.pads = {0, 0, 1, 1};
    expected.dilations = {2, 2, 1, 1};
    expected.ksize = {3, 3};
    expected.data_format = "NHWC";
    expected.deformable_groups = 4;
    expected.modulated = false;

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景2：op_src 无 attribute 键——全部落默认值
TEST(OnnxDeformableOffsetsPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, DefaultAttrs());
}

// 场景2：空属性数组——全部落默认值
TEST(OnnxDeformableOffsetsPluginTest, UseDefaultsWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, DefaultAttrs());
}

// 场景4：1 元列表展开为 [1,1,v,v]（strides/pads/dilations 走 SetAttrListValue，ksize 不展开）
TEST(OnnxDeformableOffsetsPluginTest, OneElementListExpandsTo1V1V)
{
    ge::Operator op_src = CreateSourceOperator("{\"attribute\":[" + IntsAttr("strides", "[2]") + "," +
                                               IntsAttr("pads", "[1]") + "," + IntsAttr("dilations", "[3]") + "," +
                                               IntsAttr("ksize", "[5]") + "]}");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
    DeformableOffsetsAttrs expected = DefaultAttrs();
    expected.strides = {1, 1, 2, 2};
    expected.pads = {1, 1, 1, 1};
    expected.dilations = {1, 1, 3, 3};
    expected.ksize = {5}; // ksize 原样拷贝，不做 1 元展开

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4（关键差异）：dilations 属性命中即先清空——ints 键缺省/空列表写出空表，不是默认 {1,1,1,1}
TEST(OnnxDeformableOffsetsPluginTest, DilationsHitWithEmptyIntsBecomesEmptyList)
{
    // ints 键缺省（proto3 省略空列表）
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dilations","type":7}]})");
        ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
        DeformableOffsetsAttrs expected = DefaultAttrs();
        expected.dilations = {};

        EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, expected);
    }
    // ints 显式空列表
    {
        ge::Operator op_src = CreateSourceOperator("{\"attribute\":[" + IntsAttr("dilations", "[]") + "]}");
        ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
        DeformableOffsetsAttrs expected = DefaultAttrs();
        expected.dilations = {};

        EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, expected);
    }
    // 对照：strides 属性命中但 ints 为空——初值即空表，结果同样是空表
    {
        ge::Operator op_src = CreateSourceOperator("{\"attribute\":[" + IntsAttr("strides", "[]") + "]}");
        ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

        EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, DefaultAttrs());
    }
}

// 场景4：proto3 零值省略——命中的标量属性缺 i/s 键时取 0/""，**不**回落到算子默认值
TEST(OnnxDeformableOffsetsPluginTest, Proto3ZeroValueOmittedKeysDoNotFallBackToDefaults)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"data_format","type":3},{"name":"deformable_groups","type":2},)"
        R"({"name":"modulated","type":2}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
    DeformableOffsetsAttrs expected = DefaultAttrs();
    expected.data_format = "";
    expected.deformable_groups = 0;
    expected.modulated = false;

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4：type 不符的属性一律忽略——列表类回默认/空表，标量类回默认值
TEST(OnnxDeformableOffsetsPluginTest, TypeMismatchAttributesAreIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":6,"floats":[2.0]},)"
                                               R"({"name":"dilations","type":6,"floats":[2.0]},)"
                                               R"({"name":"ksize","type":1,"f":"3.0"},)"
                                               R"({"name":"data_format","type":2,"i":3},)"
                                               R"({"name":"deformable_groups","type":7,"ints":[4]},)"
                                               R"({"name":"modulated","type":3,"s":"0"}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, DefaultAttrs()); // strides 空、dilations {1,1,1,1}、ksize 空，其余默认
}

// 场景4：未知属性（其它插件的属性名）不影响解析
TEST(OnnxDeformableOffsetsPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"equation","type":3,"s":"ij->ji"},)"
        R"({"name":"strides","type":7,"ints":[2,2,2,2]}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
    DeformableOffsetsAttrs expected = DefaultAttrs();
    expected.strides = {2, 2, 2, 2};

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4：同名重复——列表类 strides/ksize 追加，dilations 清空后重填（后者生效）
TEST(OnnxDeformableOffsetsPluginTest, RepeatedAttrsAccumulateExceptDilationsReset)
{
    ge::Operator op_src = CreateSourceOperator("{\"attribute\":[" + IntsAttr("strides", "[1]") + "," +
                                               IntsAttr("ksize", "[2]") + "," + IntsAttr("dilations", "[1]") + "," +
                                               IntsAttr("strides", "[2]") + "," + IntsAttr("ksize", "[3]") + "," +
                                               IntsAttr("dilations", "[2]") + "]}");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
    DeformableOffsetsAttrs expected = DefaultAttrs();
    expected.strides = {1, 1, 1, 1, 1, 1, 2, 2}; // [1]→[1,1,1,1] 后 [2]→[1,1,2,2] 追加
    expected.ksize = {2, 3};                     // ksize 纯追加
    expected.dilations = {1, 1, 2, 2};           // 第二次命中先清空，只留 [1,1,2,2]

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4：同名标量属性重复——后者覆盖前者
TEST(OnnxDeformableOffsetsPluginTest, RepeatedScalarAttrsLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"data_format","type":3,"s":"NHWC"},{"name":"deformable_groups","type":2,"i":2},)"
        R"({"name":"modulated","type":2,"i":0},{"name":"data_format","type":3,"s":"NCHW"},)"
        R"({"name":"deformable_groups","type":2,"i":4},{"name":"modulated","type":2,"i":1}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");
    DeformableOffsetsAttrs expected = DefaultAttrs();
    expected.data_format = "NCHW";
    expected.deformable_groups = 4;
    expected.modulated = true;

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景3：非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxDeformableOffsetsPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：attribute 键存在但不是数组 → 无属性可解析 → 全部落默认值（仍 SUCCESS）
TEST(OnnxDeformableOffsetsPluginTest, AttributeNotArrayFallsBackToDefaults)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"strides","type":7,"ints":[2]}})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, DefaultAttrs());
}

// 场景3：ints 键值类型非法（标量而非列表）→ nlohmann 抛异常 → FAILED
TEST(OnnxDeformableOffsetsPluginTest, ReturnFailedWhenIntsValueNotList)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"strides","type":7,"ints":5}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：s 键值类型非法（数字而非字符串）→ 抛异常 → FAILED
TEST(OnnxDeformableOffsetsPluginTest, ReturnFailedWhenSValueNotString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"data_format","type":3,"s":5}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：i 键值类型非法（字符串而非整数）→ 抛异常 → FAILED
TEST(OnnxDeformableOffsetsPluginTest, ReturnFailedWhenIValueNotInt)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"deformable_groups","type":2,"i":"4"}]})");
    ge::Operator op_dest = CreateDestinationOperator("deformable_offsets");

    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景4：INTS 列表元素或 deformable_groups 超出 INT32 范围 → FAILED
TEST(OnnxDeformableOffsetsPluginTest, ReturnFailedWhenIntAttrExceedsInt32Range)
{
    ge::Operator op_src_list = CreateSourceOperator(
        R"({"attribute":[{"name":"strides","type":7,"ints":[4294967297]}]})");
    ge::Operator op_dest_list = CreateDestinationOperator("deformable_offsets");
    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src_list, op_dest_list), domi::FAILED);
    ExpectNoAttributes(op_dest_list);

    ge::Operator op_src_group = CreateSourceOperator(
        R"({"attribute":[{"name":"deformable_groups","type":2,"i":4294967297}]})");
    ge::Operator op_dest_group = CreateDestinationOperator("deformable_offsets");
    EXPECT_EQ(domi::ParseParamsDeformableOffsets(op_src_group, op_dest_group), domi::FAILED);
    ExpectNoAttributes(op_dest_group);
}
