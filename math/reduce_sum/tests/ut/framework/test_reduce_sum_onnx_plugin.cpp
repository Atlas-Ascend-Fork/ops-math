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
 * 用例说明：ReduceSum onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/reduce_sum/framework/reduce_sum_onnx_plugin.cpp 同文件注册两组 OriginOpType，
 * 期望迁移后保持迁移前的**函数名拼写**与语义，签名均为
 * domi::ParseParamsXxx(const ge::Operator&, ge::Operator&)：
 *
 * 一、属性路径 parse_params_reduce_sum（**小写拼写，迁移前即如此**，
 *     ai.onnx::8..12::ReduceSum，axes 是属性）
 *   - 先按 node 的输入/输出个数注册动态输入 "x" / 动态输出 **"output"**（与 ReduceMin/Prod 的
 *     动态输出名 "y" 不同；UT 以 op_dest.GetDynamicInputNum("x")/GetDynamicOutputNum("output")
 *     断言，op_src 侧用 DynamicInputRegister/DynamicOutputRegister 挂载个数构造）；
 *   - 随后**立刻**写 original_type="ai.onnx::11::ReduceSum"——**在解析属性之前**，
 *     因此 JSON 非法而失败时该属性已生效（与 ReduceMin/Prod 的 opset 8~12 分支
 *     "失败即什么都不写"形成对照）；
 *   - axes：INTS(7) 属性，逐个累加（同名属性出现多次时**累加**，迁移前 push_back 无 clear）；
 *     缺失 / type 不符 / 无 "ints" 键 / 空数组 → 空列表；以
 *     Vec2Tensor(v_axes, dims, DT_INT32)（**不传 format → FORMAT_ND**，与 ReduceMin/Prod
 *     的 FORMAT_NCHW 不同）写入 op_dest 属性 "axes"
 *     （DT_INT32 张量：非空 dims={num}、字节数 num*4；空列表 dims={0}、字节数 0）；
 *   - keepdims：INT(2) 属性，按 (attr.i() == 1) 归一为 bool（变量名 keep_dims_attr），
 *     默认 true；type 不符按缺失处理；属性存在但缺 "i" 键 → 0 → false（proto3 零值）；
 *   - **不解析也不写出 noop_with_empty_axes**（该算子此路径下根本没有该属性，
 *     GetAttr 必失败；与 ReduceMin/Prod 的"恒写 0"形成对照）；
 *   - 成功时写 axes / keep_dims / name（迁移前取 ONNX 节点名 node->name()，迁移后取 op_src 名称）；
 *   - 失败分支：非法 attribute JSON / "i" 键非数字 → FAILED（迁移后新增）。
 *
 * 二、属性路径 ParseParamsReduceSum13（ai.onnx::13..18::ReduceSum，axes 改为输入、兼容仍作属性传入）
 *   - 解析前先写 original_type="ai.onnx::13::ReduceSum"（后续失败时该属性已生效，迁移前一致）；
 *   - axes：INTS(7) 累加，规则同上；keepdims：INT(2)，(i == 1) 归一为 bool，默认 true；
 *   - noop_with_empty_axes：INT(2)，**按原值透传**（无 ==1 过滤、无告警），默认 0；
 *   - axes 张量此分支为 Vec2Tensor(axes, dims, DT_INT32, FORMAT_NCHW)；
 *   - 另写 input_size（迁移前 node->input_size()，迁移后 op_src.GetInputsSize()）；
 *   - 13 分支不注册动态输入/输出（迁移前同样没有）；
 *   - 失败分支：非法 attribute JSON → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - "axes" 为 ge::Tensor（Vec2Tensor，DT_INT32）：UT 校验属性存在性、dtype、format、字节数
 *     与 int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）；axes 取值对整网输出的
 *     影响由 om 端覆盖（见 om/gen_model_reduce_sum.py）；
 *   - DynamicInputRegister/DynamicOutputRegister 的 num 与名字由 UT 直接断言（见上）；
 *   - ParseOpToGraph 阶段（axes 经 Const 输入 / input_size 决定 axes 来源的分支）不在本 UT
 *     覆盖范围内。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/reduce_sum/tests/ut/framework/test_reduce_sum_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../../framework/reduce_sum_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// opset 13+ 的 input_size 迁移前取自 node->input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
ge::Operator CreateSourceOperatorWithInputs(const std::string& attrs, size_t n_inputs)
{
    ge::Operator op_src = CreateSourceOperator(attrs);
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(n_inputs));
    return op_src;
}

// "axes" 为 ge::Tensor（Vec2Tensor，DT_INT32）：校验属性存在、dtype、format 与字节数
// （= 元素个数*4，据此可判元素个数）
void ExpectAxesTensorAttr(const ge::Operator& op, size_t expect_bytes, ge::Format expect_format)
{
    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr("axes", tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(tensor.GetTensorDesc().GetFormat(), expect_format);
    EXPECT_EQ(tensor.GetSize(), expect_bytes);
}

// axes 张量的 int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据与 desc）
void ExpectAxesTensorValues(const ge::Operator& op, const std::vector<int32_t>& expect_values)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr("axes", tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), expect_values.size() * sizeof(int32_t));
    ASSERT_NE(tensor.GetData(), nullptr);
    std::vector<int32_t> actual(expect_values.size());
    std::memcpy(actual.data(), tensor.GetData(), tensor.GetSize());
    EXPECT_EQ(actual, expect_values);
}
} // namespace

// 场景1：正常解析（opset 8~12）——axes=[1]、keepdims=1 写入 axes 张量（FORMAT_ND）与 keep_dims
TEST(OnnxReduceSumPluginTest, ParseAxesAndKeepdims)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::parse_params_reduce_sum(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, sizeof(int32_t), ge::FORMAT_ND);
    ExpectAxesTensorValues(op_dest, {1});

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ReduceSum");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：opset 8~12 先注册动态输入 "x" / 动态输出 "output"——个数取 op_src 的挂载输入/输出数
TEST(OnnxReduceSumPluginTest, V11RegistersDynamicInputAndOutputNames)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    op_src.DynamicInputRegister("x", 2);
    op_src.DynamicOutputRegister("y1", 3);
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::parse_params_reduce_sum(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 3); // 输出注册名为 "output"
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);      // 不是 ReduceMin/Prod 的 "y"
}

// 场景1：多元素 axes（含负值原样透传）+ keepdims=0 → keep_dims=false
TEST(OnnxReduceSumPluginTest, ParseMultiAxesAndKeepdimsFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[0,-1]},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::parse_params_reduce_sum(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 2 * sizeof(int32_t), ge::FORMAT_ND);
    ExpectAxesTensorValues(op_dest, {0, -1});

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);
}

// 场景4：proto3 省略零值——keepdims 属性存在但缺 "i" 键 → 0 → (0 == 1) 为 false（不落回默认 true）
TEST(OnnxReduceSumPluginTest, ParseKeepdimsFalseWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::parse_params_reduce_sum(op_src, op_dest), domi::SUCCESS);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);
}

// 场景2：axes 缺失的多种形态（attribute 空数组 / axes 属性无 ints 键 / attribute 非数组 /
// 无 attribute 键）→ 空 axes 张量（字节数 0）+ 默认 keep_dims=true
TEST(OnnxReduceSumPluginTest, UseEmptyAxesAndDefaultKeepdimsWhenAxesMissing)
{
    const char* cases[] = {
        R"({"attribute":[]})",
        R"({"attribute":[{"name":"axes","type":7}]})",
        R"({"attribute":{"name":"axes"}})",
    };
    for (const char* attrs : cases) {
        ge::Operator op_dest = CreateOperator("reduce_sum");
        EXPECT_EQ(domi::parse_params_reduce_sum(CreateSourceOperator(attrs), op_dest), domi::SUCCESS);
        ExpectAxesTensorAttr(op_dest, 0, ge::FORMAT_ND);
        bool keep_dims = false;
        EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
        EXPECT_TRUE(keep_dims);
    }

    ge::Operator op_dest_no_key = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::parse_params_reduce_sum(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    ExpectAxesTensorAttr(op_dest_no_key, 0, ge::FORMAT_ND);
    bool keep_dims_no_key = false;
    EXPECT_EQ(op_dest_no_key.GetAttr("keep_dims", keep_dims_no_key), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims_no_key);
}

// 场景4：axes 的 type 与声明不符（误标为 INT 标量）→ 迁移前 type 校验不通过按缺失处理（空列表）
TEST(OnnxReduceSumPluginTest, IgnoreAxesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::parse_params_reduce_sum(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 0, ge::FORMAT_ND);
}

// 场景4：keepdims type 不符（误标为 INTS）按缺失处理 → 保持默认 true；
// 同名 keepdims 出现多次 → 后者生效；同名 axes 出现多次 → 累加（非后者覆盖）
TEST(OnnxReduceSumPluginTest, IgnoreKeepdimsTypedAndDuplicates)
{
    ge::Operator op_dest_typed = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::parse_params_reduce_sum(
                  CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":7,"ints":[0]}]})"), op_dest_typed),
              domi::SUCCESS);
    bool keep_dims_typed = false;
    EXPECT_EQ(op_dest_typed.GetAttr("keep_dims", keep_dims_typed), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims_typed);

    ge::Operator op_dest_dup = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::parse_params_reduce_sum(CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":1},)"
                                                                 R"({"name":"keepdims","type":2,"i":0}]})"),
                                            op_dest_dup),
              domi::SUCCESS);
    bool keep_dims_dup = true;
    EXPECT_EQ(op_dest_dup.GetAttr("keep_dims", keep_dims_dup), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims_dup);

    ge::Operator op_dest_axes_dup = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::parse_params_reduce_sum(CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1]},)"
                                                                 R"({"name":"axes","type":7,"ints":[2,3]}]})"),
                                            op_dest_axes_dup),
              domi::SUCCESS);
    ExpectAxesTensorAttr(op_dest_axes_dup, 3 * sizeof(int32_t), ge::FORMAT_ND);
    ExpectAxesTensorValues(op_dest_axes_dup, {1, 2, 3}); // 累加语义：1 + [2,3]
}

// 场景4：opset 8~12 **不写出 noop_with_empty_axes**——即使 JSON 中显式给出该属性
// （取值 1）也不解析、不落属性（GetAttr 必失败），与 ReduceMin/Prod 的"恒写 0"形成对照
TEST(OnnxReduceSumPluginTest, V11DoesNotWriteNoopWithEmptyAxes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":1},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::parse_params_reduce_sum(op_src, op_dest), domi::SUCCESS);

    int32_t noop_with_empty_axes = 0;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_FAILED);

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支）；original_type 在解析前已写
// （迁移前时序一致），其余属性未写
TEST(OnnxReduceSumPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest_invalid = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::parse_params_reduce_sum(CreateSourceOperator("{"), op_dest_invalid), domi::FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest_invalid.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ReduceSum");
    std::string name;
    ge::Tensor tensor;
    EXPECT_EQ(op_dest_invalid.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest_invalid.GetAttr("axes", tensor), ge::GRAPH_FAILED);

    ge::Operator op_dest_type_err = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::parse_params_reduce_sum(
                  CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":"x"}]})"), op_dest_type_err),
              domi::FAILED);
}

// 场景1：opset 13+ 正常解析——axes 属性 + input_size（迁移前 node->input_size()，迁移后 GetInputsSize()）；
// axes 张量此分支为 FORMAT_NCHW（与 opset 8~12 的 FORMAT_ND 形成对照）
TEST(OnnxReduceSumPluginTest, V13ParseAxesAndInputSize)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":1}]})", 2);
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::ParseParamsReduceSum13(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, sizeof(int32_t), ge::FORMAT_NCHW);

    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 2);

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::ReduceSum");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");

    // 13 分支不注册动态输入/输出（迁移前同样没有）；op_src 已挂载 2 个输入，
    // 若误注册会表现为 GetDynamicInputNum("x") == 2
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 0);
}

// 场景4：opset 13+ 的 noop_with_empty_axes 按原值透传（与 opset 8~12 的"根本不写"形成对照）；
// 同时 keepdims=0 → false、缺 "i" 键的 noop 属性 → 0
TEST(OnnxReduceSumPluginTest, V13ParseKeepdimsFalseAndNoopPassthrough)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":1},{"name":"keepdims","type":2,"i":0}]})", 1);
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::ParseParamsReduceSum13(op_src, op_dest), domi::SUCCESS);

    int32_t noop_with_empty_axes = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_with_empty_axes, 1);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);

    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 1);

    ge::Operator op_dest_zero = CreateOperator("reduce_sum");
    EXPECT_EQ(domi::ParseParamsReduceSum13(
                  CreateSourceOperatorWithInputs(R"({"attribute":[{"name":"noop_with_empty_axes","type":2}]})", 1),
                  op_dest_zero),
              domi::SUCCESS);
    int32_t noop_zero = 5;
    EXPECT_EQ(op_dest_zero.GetAttr("noop_with_empty_axes", noop_zero), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_zero, 0);
}

// 场景2：opset 13+ 无 attribute 键 → axes 空张量（字节数 0）、keep_dims 默认 true、
// input_size 取 op_src.GetInputsSize()、noop 默认 0
TEST(OnnxReduceSumPluginTest, V13UseEmptyAxesAndDefaults)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 1); // 迁移前为 NodeProto::input_size() == 1
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::ParseParamsReduceSum13(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 0, ge::FORMAT_NCHW);
    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);
    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 1);
    int32_t noop_with_empty_axes = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_with_empty_axes, 0);
}

// 场景3：opset 13+ 非法 attribute JSON → FAILED；original_type 在解析前已写（迁移前一致），
// 其余属性未写
TEST(OnnxReduceSumPluginTest, V13ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs("{", 2);
    ge::Operator op_dest = CreateOperator("reduce_sum");

    EXPECT_EQ(domi::ParseParamsReduceSum13(op_src, op_dest), domi::FAILED);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::ReduceSum");

    std::string name;
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", tensor), ge::GRAPH_FAILED);
    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_FAILED);
}

// 场景4：axes / noop_with_empty_axes 超出 INT32 范围（如 2^32 / 2^32+1 不可截断）→ FAILED
TEST(OnnxReduceSumPluginTest, ReturnFailedWhenAxesOrNoopExceedsInt32Range)
{
    ge::Operator op_src_v11 = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest_v11 = CreateOperator("reduce_v11");
    EXPECT_EQ(domi::parse_params_reduce_sum(op_src_v11, op_dest_v11), domi::FAILED);

    ge::Operator op_src_v13_axes = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest_v13_axes = CreateOperator("reduce_v13_axes");
    EXPECT_EQ(domi::ParseParamsReduceSum13(op_src_v13_axes, op_dest_v13_axes), domi::FAILED);

    ge::Operator op_src_v13_noop = CreateSourceOperator(
        R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":4294967297}]})");
    ge::Operator op_dest_v13_noop = CreateOperator("reduce_v13_noop");
    EXPECT_EQ(domi::ParseParamsReduceSum13(op_src_v13_noop, op_dest_v13_noop), domi::FAILED);
}
