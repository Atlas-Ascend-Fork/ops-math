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
 * 用例说明：ArgMax onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/arg_max_v2/framework/argmax_onnx_plugin.cpp（OriginOpType：
 * ai.onnx::8..18::ArgMax，PartitionedCall），期望迁移后保持函数名
 * domi::ParseParamsArgMax(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - axis：INT(2) 属性，默认 0；type 不符按缺失处理（保持默认 0）；proto3 省略零值
 *     （缺 "i" 键）按 0；成功时以 CreateScalar(axis, DT_INT32) 写入 op_dest 属性
 *     "dimension"（DT_INT32 标量张量）；负值原样透传；
 *   - keepdims：INT(2) 属性，默认 1，按原值写入 "keep_dims"（int，不做 0/1 归一）；
 *     属性存在但缺 "i" 键 → 0（proto3 零值，不落回默认值 1）；
 *   - **取值失败分支**：select_last_index 为 INT(2) 属性且取值 == 1 → FAILED
 *     （"Only support select_last_index=0"）；取值 0 或其它值不失败；type 不符按缺失处理；
 *     失败发生在写 name/dimension/keep_dims 之前（original_type 已在解析前写出）；
 *   - 动态注册动态输入 "x"(1) / 动态输出 "y"(1) 与 original_type="ai.onnx::11::ArgMax"
 *     均在属性解析前执行（失败返回时同样已生效，与迁移前一致）；成功时另写 name
 *     （迁移前取 ONNX 节点名 node->name()，迁移后取 op_src 名称）；注册结果由 UT 断言；
 *   - 迁移后新增失败分支：非法 attribute JSON / "i" 键非数字 → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - "dimension" 为 ge::Tensor（CreateScalar，DT_INT32 标量）：UT 校验属性存在性、
 *     dtype=DT_INT32、字节数 sizeof(int32_t) 与 axis 取值（真实 GE 中 SetAttr/GetAttr
 *     往返保留 Tensor 数据）；整网效果另由 om 端覆盖（见 om/gen_model_argmax.py，
 *     axis 改变时输出 shape 与索引值随之变化）；
 *   - ParseOpToGraph 阶段（ArgMaxV2 + ExpandDims 图构建）不在本 UT 覆盖范围内。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/arg_max_v2/tests/ut/framework/test_argmax_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "../../../framework/argmax_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// "dimension" 为 ge::Tensor（CreateScalar，DT_INT32 标量）：校验属性存在、类型与字节数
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
} // namespace

// 场景1：正常解析——axis=2、keepdims=1 写入 dimension（DT_INT32 标量张量）与 keep_dims
TEST(OnnxArgMaxPluginTest, ParseAxisAndKeepdims)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":2},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 2);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1); // 注册动态输入 "x"(1) / 动态输出 "y"(1)
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);

    int32_t keep_dims = 5;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 1);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ArgMax");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：keepdims=0 按原值透传（不做 0/1 归一之外的处理）
TEST(OnnxArgMaxPluginTest, ParseKeepdimsZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    int32_t keep_dims = 5;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 0);
}

// 场景1：axis 为负值（ONNX 允许，如 -1）——按原值透传，写入 dimension 标量张量
TEST(OnnxArgMaxPluginTest, ParseNegativeAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, -1); // 负值原样透传
}

// 场景4：proto3 省略零值——keepdims 属性存在但缺 "i" 键 → 0（不落回默认值 1）
TEST(OnnxArgMaxPluginTest, ParseKeepdimsZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    int32_t keep_dims = 5;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 0);
}

// 场景2：无 "attribute" 键 → axis/keepdims 均缺失 → 默认值（keep_dims=1）+ SUCCESS
TEST(OnnxArgMaxPluginTest, UseDefaultKeepdimsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    ExpectAxisTensorAttr(op_dest);
    ExpectAxisTensorValues(op_dest, 0); // axis 缺失 → 默认 0
    int32_t keep_dims = 0;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 1);
}

// 场景2：attribute 数组为空 → 默认值 + SUCCESS
TEST(OnnxArgMaxPluginTest, UseDefaultKeepdimsWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    int32_t keep_dims = 0;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 1);
}

// 场景3：select_last_index=1 → FAILED；name/dimension/keep_dims 均未写出，original_type 已写
TEST(OnnxArgMaxPluginTest, ReturnFailedWhenSelectLastIndexIsOne)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"select_last_index","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::FAILED);

    std::string name;
    int32_t keep_dims = 0;
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("dimension", tensor), ge::GRAPH_FAILED);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
}

// 场景3：select_last_index=0（显式写出）→ 不失败
TEST(OnnxArgMaxPluginTest, SucceedWhenSelectLastIndexIsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"select_last_index","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    int32_t keep_dims = 0;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 1);
}

// 场景3：select_last_index 取非 0/1 的其它值（如 2）→ 迁移前仅判 ==1，不失败
TEST(OnnxArgMaxPluginTest, SucceedWhenSelectLastIndexIsOtherValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"select_last_index","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);
}

// 场景4：select_last_index 的 type 不符（误标为 FLOAT）→ 按缺失处理，不触发失败分支
TEST(OnnxArgMaxPluginTest, IgnoreSelectLastIndexWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"select_last_index","type":1,"f":"1.0"}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);
}

// 场景4：axis/keepdims 的 type 与声明不符（误标为 INTS/FLOAT）→ 按缺失处理，保持默认值
TEST(OnnxArgMaxPluginTest, IgnoreAxisAndKeepdimsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":7,"ints":[1]},{"name":"keepdims","type":1,"f":"0.0"}]})");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::SUCCESS);

    int32_t keep_dims = 0;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_EQ(keep_dims, 1);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支）
TEST(OnnxArgMaxPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("argmax");

    EXPECT_EQ(domi::ParseParamsArgMax(op_src, op_dest), domi::FAILED);

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景4：axis / keepdims 超出 INT32 范围（如 2^32 / 2^32+1 不可截断）→ FAILED
TEST(OnnxArgMaxPluginTest, ReturnFailedWhenAxisOrKeepDimsExceedsInt32Range)
{
    ge::Operator op_src_axis = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":4294967296}]})");
    ge::Operator op_dest_axis = CreateOperator("argmax");
    EXPECT_EQ(domi::ParseParamsArgMax(op_src_axis, op_dest_axis), domi::FAILED);

    ge::Operator op_src_kd = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":4294967297}]})");
    ge::Operator op_dest_kd = CreateOperator("argmax");
    EXPECT_EQ(domi::ParseParamsArgMax(op_src_kd, op_dest_kd), domi::FAILED);
}
