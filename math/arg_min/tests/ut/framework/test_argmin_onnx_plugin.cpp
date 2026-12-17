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
 * 用例说明：ArgMin onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/arg_min/framework/argmin_onnx_plugin.cpp（注册算子名 "PartitionedCall"，
 * OriginOpType：ai.onnx::8..18::ArgMin，ImplyType::TVM），期望迁移后保持函数名
 * domi::ParseParamsArgMin(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - 属性解析前先无条件执行 DynamicInputRegister("x", 1) / DynamicOutputRegister("y", 1) /
 *     SetAttr("original_type", "ai.onnx::11::ArgMin")——失败返回时这三步已生效（迁移前同样如此）；
 *     注册结果由 UT 以 GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言；
 *   - axis：INT(2) 属性，默认 0；type 不符按缺失处理（保持默认 0）；proto3 省略零值
 *     （缺 "i" 键）按 0；负值原样透传；成功时以 CreateScalar(axis, DT_INT32) 写入
 *     "dimension"（DT_INT32 标量张量）；
 *   - keepdims：INT(2) 属性，默认 1；按原值写入 "keep_dims"（int，不做 0/1 归一）；
 *     type 不符按缺失处理（保持默认 1）；属性存在但缺 "i" 键 → 0（proto3 零值，
 *     不落回默认值 1）；
 *   - **取值失败分支**：select_last_index 为 INT(2) 属性且取值 == 1 → FAILED
 *     （"select_last_index should be 0, but now it's 1"）；取值 0 不失败；type 不符按缺失
 *     处理（不参与比较）；缺 "i" 键 → 0 → 不失败；失败发生在写 name/dimension/keep_dims
 *     之前；
 *   - 同名属性出现多次时后者覆盖前者（迁移前为无 break 的循环赋值）；
 *   - 成功时写 name（迁移前取 ONNX 节点名 node->name()，解耦后取 op_src 名称）；
 *   - 迁移后新增失败分支：非法 attribute JSON → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - "dimension" 为 ge::Tensor（CreateScalar，DT_INT32 标量）：UT 校验属性存在性、
 *     dtype=DT_INT32、字节数 sizeof(int32_t) 与 axis 取值（真实 GE 中 SetAttr/GetAttr
 *     往返保留 Tensor 数据）；整网效果另由 om 端覆盖（见 om/gen_model_argmin.py，
 *     axis 改变时输出 shape 与索引值随之变化）；
 *   - ParseOpToGraphArgMin（ArgMin + ExpandDims 图构建，依赖 ge::op::*、arg_min_proto.h
 *     与 platform/soc_spec.h）不在本用例覆盖范围内；
 *   - 迁移前 op_src 为空 NodeProto → FAILED 的分支在 protobuf 解耦后不可达（无 Message
 *     入参），不在本用例覆盖范围。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/arg_min/tests/ut/framework/test_argmin_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "../../../framework/argmin_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// "dimension" 为 ge::Tensor（CreateScalar(axis, DT_INT32)）：校验属性存在、类型与字节数
void ExpectAxisTensorAttr(const ge::Operator& op)
{
    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr("dimension", tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(tensor.GetSize(), sizeof(int32_t));
}

// dimension 的 int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）
void ExpectAxisTensorValues(const ge::Operator& op, int32_t expect_axis)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr("dimension", tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), sizeof(int32_t));
    ASSERT_NE(tensor.GetData(), nullptr);
    int32_t actual = 0;
    std::memcpy(&actual, tensor.GetData(), sizeof(int32_t));
    EXPECT_EQ(actual, expect_axis);
}

// name / original_type：original_type 在属性解析前写出，name 在成功路径末尾写出
void ExpectNameAndOriginalType(const ge::Operator& op)
{
    std::string name;
    std::string original_type;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ArgMin");
}

int32_t GetKeepDimsAttr(const ge::Operator& op)
{
    int32_t keep_dims = -99;
    EXPECT_EQ(op.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    return keep_dims;
}
} // namespace

// 场景1：正常解析——axis=2、keepdims=1
TEST(OnnxArgMinPluginTest, ParseAxisAndKeepdims)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":2},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 2);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 注册动态输入 "x"(1) / 动态输出 "y"(1)
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
    EXPECT_EQ(GetKeepDimsAttr(op_dest), 1);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：无 "attribute" 键 → axis=0、keepdims=1 默认值，仍写 name/dimension/keep_dims
TEST(OnnxArgMinPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 0); // axis 缺失 → 默认 0
    EXPECT_EQ(GetKeepDimsAttr(op_dest), 1);
    ExpectNameAndOriginalType(op_dest);
}

// 场景4：axis 属性在、type=INT 但缺 "i" 键（proto3 省略零值）→ 按 0 处理，SUCCESS
TEST(OnnxArgMinPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 0); // "i" 键省略按 0
    EXPECT_EQ(GetKeepDimsAttr(op_dest), 1);
}

// 场景1：axis 为负值 → 原样透传（迁移前不做合法性校验），SUCCESS
TEST(OnnxArgMinPluginTest, ParseNegativeAxisTransparent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, -1); // 负值原样透传
}

// 场景4：keepdims 属性在、type=INT 但缺 "i" 键 → 0（proto3 零值，**不得**落回默认值 1）
TEST(OnnxArgMinPluginTest, ParseKeepdimsZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    EXPECT_EQ(GetKeepDimsAttr(op_dest), 0);
}

// 场景4：keepdims 取 0/1 之外的值（如 2）原样透传，不做归一化
TEST(OnnxArgMinPluginTest, ParseKeepdimsValueTransparent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    EXPECT_EQ(GetKeepDimsAttr(op_dest), 2);
}

// 场景4：keepdims 的 type 与 INT 不符（误标为 FLOAT）→ 按缺失处理，保持默认值 1
TEST(OnnxArgMinPluginTest, IgnoreKeepdimsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":1,"f":"0.0"}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    EXPECT_EQ(GetKeepDimsAttr(op_dest), 1);
}

// 场景3：select_last_index=1 → FAILED；失败发生在写 name/dimension/keep_dims 之前，
// 但解析前写出的 original_type 已生效（与迁移前一致）
TEST(OnnxArgMinPluginTest, ReturnFailedWhenSelectLastIndexIsOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"select_last_index","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::FAILED);

    std::string original_type;
    std::string name;
    ge::Tensor tensor;
    int32_t keep_dims = -99;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ArgMin");
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dimension", tensor), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_FAILED);
}

// 场景4：select_last_index 属性在、type=INT 但缺 "i" 键 → 取 0 → 不失败
TEST(OnnxArgMinPluginTest, SelectLastIndexZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"select_last_index","type":2}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 0); // axis 未出现 → 默认 0
}

// 场景4：select_last_index 的 type 与 INT 不符（误标为 FLOAT 且 f=1.0）→ 按缺失处理，
// attr.i() 不参与比较 → 不失败（迁移前 type 校验同样挡住了该属性）
TEST(OnnxArgMinPluginTest, IgnoreSelectLastIndexWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"select_last_index","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 0); // axis 未出现 → 默认 0
}

// 场景4：keepdims 同名属性重复 → 后者覆盖前者（迁移前无 break）
TEST(OnnxArgMinPluginTest, LastDuplicateKeepdimsWins)
{
    ge::Operator op_src_1 = CreateSourceOperator(
        R"({"attribute":[{"name":"keepdims","type":2,"i":0},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest_1 = CreateOperator("argmin");
    EXPECT_EQ(domi::ParseParamsArgMin(op_src_1, op_dest_1), domi::SUCCESS);
    EXPECT_EQ(GetKeepDimsAttr(op_dest_1), 1);

    ge::Operator op_src_2 = CreateSourceOperator(
        R"({"attribute":[{"name":"keepdims","type":2,"i":1},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest_2 = CreateOperator("argmin");
    EXPECT_EQ(domi::ParseParamsArgMin(op_src_2, op_dest_2), domi::SUCCESS);
    EXPECT_EQ(GetKeepDimsAttr(op_dest_2), 0);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支）
TEST(OnnxArgMinPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("argmin");

    EXPECT_EQ(domi::ParseParamsArgMin(op_src, op_dest), domi::FAILED);
}

// 场景4：axis / keepdims 超出 INT32 范围（如 2^32 / 2^32+1 不可截断）→ FAILED
TEST(OnnxArgMinPluginTest, ReturnFailedWhenAxisOrKeepDimsExceedsInt32Range)
{
    ge::Operator op_src_axis = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":4294967296}]})");
    ge::Operator op_dest_axis = CreateOperator("argmin");
    EXPECT_EQ(domi::ParseParamsArgMin(op_src_axis, op_dest_axis), domi::FAILED);

    ge::Operator op_src_kd = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":4294967297}]})");
    ge::Operator op_dest_kd = CreateOperator("argmin");
    EXPECT_EQ(domi::ParseParamsArgMin(op_src_kd, op_dest_kd), domi::FAILED);
}
