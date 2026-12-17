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
 * 用例说明：ReduceLogSumExp onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/reduce_log_sum_exp/framework/reduce_log_sum_exp_onnx_plugin.cpp 同文件注册两组
 * OriginOpType，期望迁移后保持迁移前的函数名与语义，签名均为
 * domi::ParseParamsXxx(const ge::Operator&, ge::Operator&)：
 *
 * 一、属性路径 ParseParamsReduceLogSumExp（ai.onnx::8..12::ReduceLogSumExp，axes 是属性）
 *   - axes：INTS(7) 属性，逐个累加（同名属性多次出现时**累加**，迁移前 push_back 无 clear）；
 *     缺失 / type 不符 / 空数组 / 缺 "ints" 键 → 空列表；以 Vec2Tensor(axes, dims, DT_INT32,
 *     FORMAT_NCHW) 写入属性 "axes"（非空 dims={num}、字节数 num*4；空列表 dims={0}、字节数 0）；
 *   - keepdims：INT(2) 属性，按 (i == 1) 归一为 bool，默认 true；type 不符按缺失处理；
 *     属性存在但缺 "i" 键（proto3 零值省略）→ 0 → false，不落回默认 true；写出属性 "keep_dims"；
 *   - 本函数**不解析** noop_with_empty_axes（既不告警也不写出该属性，与 ReduceMax 不同）；
 *   - 成功时另写 name（迁移前 ONNX 节点名 node->name()，迁移后取 op_src 名称）、
 *     original_type="ai.onnx::11::ReduceLogSumExp"，并按迁移前注册动态输入 "x"(常量 2)/
 *     动态输出 "y"(常量 1)——与 ReduceLogSum 不同，个数是常量而非 op_src 的挂载输入/输出数；
 *     op_dest 侧注册结果由 UT 以 GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言；
 *   - 失败分支：非法 attribute JSON → FAILED（迁移后新增；此时所有属性均未写出）。
 *
 * 二、属性路径 ParseParamsReduceLogSumExp13（ai.onnx::13..18::ReduceLogSumExp，axes 改为输入、
 *     兼容仍作属性传入）
 *   - 解析前先写 original_type="ai.onnx::13::ReduceLogSumExp"（后续失败时该属性已生效，迁移前一致）；
 *   - axes：INTS(7) 累加，规则同上；keepdims：INT(2)，(i == 1) 归一为 bool，默认 true；
 *   - noop_with_empty_axes：INT(2)，**按原值透传**（无 ==1 过滤、无告警），默认 0
 *     —— 与 opset 8~12 路径"不解析该属性"形成对照；
 *   - 另写 axes 张量（DT_INT32/FORMAT_NCHW）、name、input_size（迁移前 node->input_size()，
 *     迁移后 op_src.GetInputsSize()，供 ParseOpToGraph 判断 axes 来自属性还是输入）；
 *   - 失败分支：非法 attribute JSON → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - "axes" 为 ge::Tensor（Vec2Tensor，DT_INT32，FORMAT_NCHW）：UT 校验属性存在性、
 *     dtype/format、字节数与 int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）；
 *     axes 取值对输出的影响由 om 端覆盖（见 om/gen_model_reduce_log_sum_exp.py）；
 *   - ParseOpToGraph 阶段（图构建、input_size 决定 axes 来源的分支）不在本 UT 覆盖范围内。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/reduce_log_sum_exp/tests/ut/framework/test_reduce_log_sum_exp_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../../framework/reduce_log_sum_exp_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// "axes" 为 ge::Tensor（Vec2Tensor，DT_INT32，FORMAT_NCHW）：校验属性存在、dtype/format 与
// 字节数（= 元素个数*4）；真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据，取值一并校验。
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

// 场景1（+场景4）：正常解析 opset 8~12——axes=[1]、keepdims=1 写入张量与 keep_dims；
// JSON 中同时带有 noop_with_empty_axes=1，但本路径不解析该属性、不写出
TEST(OnnxReduceLogSumExpPluginTest, ParseAxesKeepdimsAndAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":1},
                         {"name":"noop_with_empty_axes","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, sizeof(int32_t), ge::FORMAT_NCHW);
    ExpectAxesTensorValues(op_dest, {1});

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ReduceLogSumExp");

    // opset 8~12 路径不写出 noop_with_empty_axes
    int32_t noop = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop), ge::GRAPH_FAILED);
}

// 场景1：多元素 axes（含负值原样透传）+ keepdims=0 → keep_dims=false
TEST(OnnxReduceLogSumExpPluginTest, ParseMultiAxesAndKeepdimsFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[0,-1]},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 2 * sizeof(int32_t), ge::FORMAT_NCHW);
    ExpectAxesTensorValues(op_dest, {0, -1});

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);
}

// 场景1：opset 8~12 注册动态输入 "x"(常量 2) / 动态输出 "y"(常量 1)——个数为常量，
// 不随 op_src 的挂载输入/输出数变化（与 ReduceLogSum 的 input_size/output_size 形成对照）
TEST(OnnxReduceLogSumExpPluginTest, V11RegistersDynamicInputAndOutputNames)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1); // 输出注册名为 "y"（ReduceLogSum 为 "output"）
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 0);
}

// 场景2：属性缺失——attribute 数组为空 / 无 attribute 键 → 空 axes 张量（字节数 0，dims={0}）
// 且 keep_dims 保持默认 true，name 仍写出
TEST(OnnxReduceLogSumExpPluginTest, UseDefaultsWhenAttributesMissing)
{
    ge::Operator op_dest_empty = CreateOperator("reduce_log_sum_exp");
    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty),
              domi::SUCCESS);
    ExpectAxesTensorAttr(op_dest_empty, 0, ge::FORMAT_NCHW);
    bool keep_dims_empty = false;
    EXPECT_EQ(op_dest_empty.GetAttr("keep_dims", keep_dims_empty), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims_empty);

    ge::Operator op_dest_no_key = CreateOperator("reduce_log_sum_exp");
    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    ExpectAxesTensorAttr(op_dest_no_key, 0, ge::FORMAT_NCHW);
    std::string name;
    EXPECT_EQ(op_dest_no_key.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景4：proto3 省略零值——keepdims 属性存在但缺 "i" 键 → 0 → (0 == 1) 为 false（不落回默认 true）
TEST(OnnxReduceLogSumExpPluginTest, ParseKeepdimsFalseWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::SUCCESS);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);
}

// 场景4：type 与声明不符——axes 误标为 INT(2)（即使带 "ints" 数据键也按缺失处理，type 是唯一判据）
// → 空列表；keepdims 误标为 INTS(7)（即使带 "i" 数值键）→ 按缺失处理，保持默认 true
TEST(OnnxReduceLogSumExpPluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":2,"ints":[7]},{"name":"keepdims","type":7,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 0, ge::FORMAT_NCHW);

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);
}

// 场景4：同名 axes 属性出现多次 → 迁移前逐个累加（后者不覆盖前者）；空 ints 数组不产生元素
TEST(OnnxReduceLogSumExpPluginTest, ParseDuplicateAxesAccumulate)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"axes","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 2 * sizeof(int32_t), ge::FORMAT_NCHW);
    ExpectAxesTensorValues(op_dest, {1, 2}); // 累加语义：1 + [2]
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支），且不写任何属性
TEST(OnnxReduceLogSumExpPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src, op_dest), domi::FAILED);

    std::string name;
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", tensor), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", name), ge::GRAPH_FAILED);
}

// 场景1：opset 13+ 正常解析——axes 属性 + input_size（迁移前 node->input_size()，迁移后
// GetInputsSize()）+ noop_with_empty_axes 原值透传 + original_type 13
TEST(OnnxReduceLogSumExpPluginTest, V13ParseAxesInputSizeAndNoop)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":0},
                         {"name":"noop_with_empty_axes","type":2,"i":1}]})");
    // 迁移前输入个数来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
    // DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()。
    op_src.DynamicInputRegister("x", 2);
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp13(op_src, op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, sizeof(int32_t), ge::FORMAT_NCHW);

    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 2);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);

    // 与 opset 8~12 路径对照：13+ 路径原值透传 noop_with_empty_axes
    int32_t noop_with_empty_axes = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_with_empty_axes, 1);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::ReduceLogSumExp");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");

    // 13 分支不登记动态输入/输出（仅属性路径登记）；本用例 op_src 已挂载 2 个输入，
    // 若误注册会表现为 GetDynamicInputNum("x") == 2
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景2：opset 13+ 属性缺失——无 attribute 键 / 空数组 → 空 axes 张量、keep_dims 默认 true、
// noop_with_empty_axes 默认 0、input_size 取 op_src 输入个数
TEST(OnnxReduceLogSumExpPluginTest, V13UseDefaultsWhenAttributesMissing)
{
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp13(CreateOperator("src"), op_dest), domi::SUCCESS);

    ExpectAxesTensorAttr(op_dest, 0, ge::FORMAT_NCHW);

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);

    int32_t noop_with_empty_axes = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_with_empty_axes, 0);

    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 0);
}

// 场景3：opset 13+ 非法 attribute JSON → FAILED；original_type 在解析前已写（迁移前一致），
// 其余属性未写出
TEST(OnnxReduceLogSumExpPluginTest, V13ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    op_src.DynamicInputRegister("x", 2); // 迁移前为 NodeProto::input_size() == 2
    ge::Operator op_dest = CreateOperator("reduce_log_sum_exp");

    EXPECT_EQ(domi::ParseParamsReduceLogSumExp13(op_src, op_dest), domi::FAILED);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::ReduceLogSumExp");

    std::string name;
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", tensor), ge::GRAPH_FAILED);
    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_FAILED);
}

// 场景4：axes / noop_with_empty_axes 超出 INT32 范围（如 2^32 / 2^32+1 不可截断）→ FAILED
TEST(OnnxReduceLogSumExpPluginTest, ReturnFailedWhenAxesOrNoopExceedsInt32Range)
{
    ge::Operator op_src_v11 = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest_v11 = CreateOperator("reduce_v11");
    EXPECT_EQ(domi::ParseParamsReduceLogSumExp(op_src_v11, op_dest_v11), domi::FAILED);

    ge::Operator op_src_v13_axes = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest_v13_axes = CreateOperator("reduce_v13_axes");
    EXPECT_EQ(domi::ParseParamsReduceLogSumExp13(op_src_v13_axes, op_dest_v13_axes), domi::FAILED);

    ge::Operator op_src_v13_noop = CreateSourceOperator(
        R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":4294967297}]})");
    ge::Operator op_dest_v13_noop = CreateOperator("reduce_v13_noop");
    EXPECT_EQ(domi::ParseParamsReduceLogSumExp13(op_src_v13_noop, op_dest_v13_noop), domi::FAILED);
}
