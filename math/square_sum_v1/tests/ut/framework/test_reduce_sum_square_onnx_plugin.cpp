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
 * 用例说明：ReduceSumSquare onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/square_sum_v1/framework/reduce_sum_square_onnx_plugin.cpp 同文件注册两组
 * OriginOpType（图构建分别落到 PartitionedCall / 自定义算子 SquareSumV1），期望迁移后保持迁移前
 * 的函数名与语义，签名均为 domi::ParseParamsXxx(const ge::Operator&, ge::Operator&)：
 *
 * 一、属性路径 ParseParamsReduceSumSquare（ai.onnx::1/8..12::ReduceSumSquare，axes 是属性）
 *   - 先按 node 的输入/输出个数注册动态输入 "x" / 动态输出 **"output"**（UT 以
 *     op_dest.GetDynamicInputNum("x")/GetDynamicOutputNum("output") 断言）；
 *   - 随后写 original_type="ai.onnx::11::ReduceSumSquare"（**在解析属性之前**，JSON 非法而失败时
 *     该属性已生效，与迁移前时序一致）；
 *   - axes：INTS(7) 属性，逐个 push_back 到 **std::vector<int64_t> axis_attr**（同名属性出现多次时
 *     **累加**，迁移前 push_back 无 clear）；缺失 / type 不符 / 无 "ints" 键 / 空数组 → 空列表；
 *   - keepdims：INT(2) 属性，按 (attr.i() == 1) 归一为 bool（变量名 keep_dims_attr），默认 true；
 *     type 不符按缺失处理；属性存在但缺 "i" 键 → 0 → false（proto3 零值，不落回默认值）；
 *   - **不解析也不写出 noop_with_empty_axes**（该算子此路径下根本没有该属性，GetAttr 必失败；
 *     与 ReduceMin/Prod 的"恒写 0"形成对照）；
 *   - 写出 op_dest 属性：**"axis" 为 std::vector<int64_t>（向量属性，不是张量，也不是 "axes"）**、
 *     "keep_dims"(bool)、"name"（迁移前取 ONNX 节点名 node->name()，迁移后取 op_src 名称）
 *     —— 与 ReduceSum/ReduceMin/Prod 写 "axes" DT_INT32 张量的形态不同；
 *   - 失败分支：非法 attribute JSON / "i" 键非数字 → FAILED（迁移后新增），且不写任何属性。
 *
 * 二、属性路径 ParseParamsReduceSumSquare13（ai.onnx::13..18::ReduceSumSquare）
 *   - 先写 original_type="ai.onnx::13::ReduceSumSquare"（后续失败时该属性已生效，迁移前一致）；
 *   - axes：INTS(7) 累加到 std::vector<int64_t> axis；keepdims：INT(2)，(i == 1) 归一为 bool，
 *     默认 true；
 *   - noop_with_empty_axes：INT(2)，**按原值透传**（无 ==1 过滤、无告警），默认 0；
 *   - 另写 name、input_size（迁移前 node->input_size()，迁移后 op_src.GetInputsSize()）、
 *     axis（stays 向量属性）、keep_dims、noop_with_empty_axes；
 *   - 13 分支不注册动态输入/输出（迁移前同样没有）；
 *   - 失败分支：非法 attribute JSON → FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - "axis" 为 std::vector<int64_t> 属性（对齐 GE 的向量属性语义），UT 直接校验取值；
 *   - DynamicInputRegister/DynamicOutputRegister 的 num 与名字由 UT 直接断言（见上）；
 *   - ParseOpToGraph 阶段（SquareSumV1 建图 / axis 作为算子属性落图）不在本 UT 覆盖范围内，
 *     axis 取值对输出的影响由 om 端整网行为覆盖（见 om/gen_model_reduce_sum_square.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/square_sum_v1/tests/ut/framework/test_reduce_sum_square_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../framework/reduce_sum_square_onnx_plugin.cpp"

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

// "axis" 迁移前即为 std::vector<int64_t> 向量属性（不是张量，也不叫 "axes"）：
// 校验取值，并确认它确实不是 ge::Tensor 形态
void ExpectAxisVectorAttr(const ge::Operator& op, const std::vector<int64_t>& expect)
{
    std::vector<int64_t> axis;
    EXPECT_EQ(op.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, expect);

    ge::Tensor tensor;
    EXPECT_EQ(op.GetAttr("axis", tensor), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析（opset 1/8~12）——axes=[1]、keepdims=1 写入 axis 向量与 keep_dims
TEST(OnnxReduceSumSquarePluginTest, ParseAxisAndKeepdims)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare(op_src, op_dest), domi::SUCCESS);

    const std::vector<int64_t> expect_axis = {1};
    ExpectAxisVectorAttr(op_dest, expect_axis);

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ReduceSumSquare");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：opset 1/8~12 先注册动态输入 "x" / 动态输出 "output"——个数取 op_src 的挂载输入/输出数
TEST(OnnxReduceSumSquarePluginTest, V11RegistersDynamicInputAndOutputNames)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    op_src.DynamicInputRegister("x", 2);
    op_src.DynamicOutputRegister("y1", 3);
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 3); // 输出注册名为 "output"
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景1：多元素 axes（含负值原样透传，存为 int64）+ keepdims=0 → keep_dims=false
TEST(OnnxReduceSumSquarePluginTest, ParseMultiAxisAndKeepdimsFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[0,-1]},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare(op_src, op_dest), domi::SUCCESS);

    const std::vector<int64_t> expect_axis = {0, -1};
    ExpectAxisVectorAttr(op_dest, expect_axis);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);
}

// 场景4：proto3 省略零值——keepdims 属性存在但缺 "i" 键 → 0 → (0 == 1) 为 false（不落回默认 true）
TEST(OnnxReduceSumSquarePluginTest, ParseKeepdimsFalseWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare(op_src, op_dest), domi::SUCCESS);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);
}

// 场景2：axes 缺失的多种形态（attribute 空数组 / axes 属性无 ints 键 / attribute 非数组 /
// 无 attribute 键）→ 空 axis 向量 + 默认 keep_dims=true
TEST(OnnxReduceSumSquarePluginTest, UseEmptyAxisAndDefaultKeepdimsWhenAxisMissing)
{
    const char* cases[] = {
        R"({"attribute":[]})",
        R"({"attribute":[{"name":"axes","type":7}]})",
        R"({"attribute":{"name":"axes"}})",
    };
    for (const char* attrs : cases) {
        ge::Operator op_dest = CreateOperator("reduce_sum_square");
        EXPECT_EQ(domi::ParseParamsReduceSumSquare(CreateSourceOperator(attrs), op_dest), domi::SUCCESS);
        const std::vector<int64_t> expect_empty = {};
        ExpectAxisVectorAttr(op_dest, expect_empty);
        bool keep_dims = false;
        EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
        EXPECT_TRUE(keep_dims);
    }

    ge::Operator op_dest_no_key = CreateOperator("reduce_sum_square");
    EXPECT_EQ(domi::ParseParamsReduceSumSquare(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    const std::vector<int64_t> expect_empty_no_key = {};
    ExpectAxisVectorAttr(op_dest_no_key, expect_empty_no_key);
    bool keep_dims_no_key = false;
    EXPECT_EQ(op_dest_no_key.GetAttr("keep_dims", keep_dims_no_key), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims_no_key);
}

// 场景4：axes 的 type 与声明不符（误标为 INT 标量）→ 迁移前 type 校验不通过按缺失处理（空向量）
TEST(OnnxReduceSumSquarePluginTest, IgnoreAxisWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare(op_src, op_dest), domi::SUCCESS);

    const std::vector<int64_t> expect_empty = {};
    ExpectAxisVectorAttr(op_dest, expect_empty);
}

// 场景4：keepdims type 不符（误标为 INTS）按缺失处理 → 保持默认 true；
// 同名 keepdims 出现多次 → 后者生效；同名 axes 出现多次 → 累加（非后者覆盖）
TEST(OnnxReduceSumSquarePluginTest, IgnoreKeepdimsTypedAndDuplicates)
{
    ge::Operator op_dest_typed = CreateOperator("reduce_sum_square");
    EXPECT_EQ(domi::ParseParamsReduceSumSquare(
                  CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":7,"ints":[0]}]})"), op_dest_typed),
              domi::SUCCESS);
    bool keep_dims_typed = false;
    EXPECT_EQ(op_dest_typed.GetAttr("keep_dims", keep_dims_typed), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims_typed);

    ge::Operator op_dest_dup = CreateOperator("reduce_sum_square");
    EXPECT_EQ(
        domi::ParseParamsReduceSumSquare(CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":1},)"
                                                              R"({"name":"keepdims","type":2,"i":0}]})"),
                                         op_dest_dup),
        domi::SUCCESS);
    bool keep_dims_dup = true;
    EXPECT_EQ(op_dest_dup.GetAttr("keep_dims", keep_dims_dup), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims_dup);

    ge::Operator op_dest_axis_dup = CreateOperator("reduce_sum_square");
    EXPECT_EQ(
        domi::ParseParamsReduceSumSquare(CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1]},)"
                                                              R"({"name":"axes","type":7,"ints":[2,3]}]})"),
                                         op_dest_axis_dup),
        domi::SUCCESS);
    const std::vector<int64_t> expect_axis = {1, 2, 3};
    ExpectAxisVectorAttr(op_dest_axis_dup, expect_axis);
}

// 场景4：opset 1/8~12 **不写出 noop_with_empty_axes**（即使 JSON 中显式给出该属性也不解析），
// 也不写 "axes" 张量属性——只写单数的向量属性 "axis"，与 ReduceSum/ReduceMin/Prod 形态不同
TEST(OnnxReduceSumSquarePluginTest, V11DoesNotWriteNoopAndAxesTensor)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":1},)"
                                               R"({"name":"axes","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare(op_src, op_dest), domi::SUCCESS);

    int32_t noop_with_empty_axes = 0;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_FAILED);

    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("axes", tensor), ge::GRAPH_FAILED);

    const std::vector<int64_t> expect_axis = {1};
    ExpectAxisVectorAttr(op_dest, expect_axis);
}

// 场景3：非法 attribute JSON（截断 JSON / "i" 键非数字）→ FAILED（迁移后新增失败分支）；
// original_type 在解析前已写（迁移前时序一致），其余属性未写
TEST(OnnxReduceSumSquarePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_dest_invalid = CreateOperator("reduce_sum_square");
    EXPECT_EQ(domi::ParseParamsReduceSumSquare(CreateSourceOperator("{"), op_dest_invalid), domi::FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest_invalid.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::ReduceSumSquare");
    std::string name;
    std::vector<int64_t> axis;
    EXPECT_EQ(op_dest_invalid.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest_invalid.GetAttr("axis", axis), ge::GRAPH_FAILED);

    ge::Operator op_dest_type_err = CreateOperator("reduce_sum_square");
    EXPECT_EQ(domi::ParseParamsReduceSumSquare(
                  CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2,"i":"x"}]})"), op_dest_type_err),
              domi::FAILED);
}

// 场景1：opset 13+ 正常解析——axis 向量 + input_size（迁移前 node->input_size()，
// 迁移后 op_src.GetInputsSize()）
TEST(OnnxReduceSumSquarePluginTest, V13ParseAxisAndInputSize)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":1}]})", 2);
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare13(op_src, op_dest), domi::SUCCESS);

    const std::vector<int64_t> expect_axis = {1};
    ExpectAxisVectorAttr(op_dest, expect_axis);

    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 2);

    bool keep_dims = false;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keep_dims);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::ReduceSumSquare");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");

    // 13 分支不注册动态输入/输出（迁移前同样没有）；本用例 op_src 已挂载 2 个输入，
    // 若误注册会表现为 GetDynamicInputNum("x") == 2
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("output"), 0);
}

// 场景4：opset 13+ 的 noop_with_empty_axes 按原值透传（与 opset 1/8~12 的"根本不写"形成对照）；
// 同时 keepdims=0 → false、缺 "i" 键的 noop 属性 → 0
TEST(OnnxReduceSumSquarePluginTest, V13ParseKeepdimsFalseAndNoopPassthrough)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(
        R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":1},{"name":"keepdims","type":2,"i":0}]})", 1);
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare13(op_src, op_dest), domi::SUCCESS);

    int32_t noop_with_empty_axes = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop_with_empty_axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_with_empty_axes, 1);

    bool keep_dims = true;
    EXPECT_EQ(op_dest.GetAttr("keep_dims", keep_dims), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keep_dims);

    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(input_size, 1);

    ge::Operator op_dest_zero = CreateOperator("reduce_sum_square");
    EXPECT_EQ(domi::ParseParamsReduceSumSquare13(
                  CreateSourceOperatorWithInputs(R"({"attribute":[{"name":"noop_with_empty_axes","type":2}]})", 1),
                  op_dest_zero),
              domi::SUCCESS);
    int32_t noop_zero = 5;
    EXPECT_EQ(op_dest_zero.GetAttr("noop_with_empty_axes", noop_zero), ge::GRAPH_SUCCESS);
    EXPECT_EQ(noop_zero, 0);
}

// 场景2：opset 13+ 无 attribute 键 → 空 axis 向量、keep_dims 默认 true、
// input_size 取 op_src.GetInputsSize()、noop 默认 0
TEST(OnnxReduceSumSquarePluginTest, V13UseEmptyAxisAndDefaults)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", 1); // 迁移前为 NodeProto::input_size() == 1
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare13(op_src, op_dest), domi::SUCCESS);

    const std::vector<int64_t> expect_empty = {};
    ExpectAxisVectorAttr(op_dest, expect_empty);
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
TEST(OnnxReduceSumSquarePluginTest, V13ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs("{", 2);
    ge::Operator op_dest = CreateOperator("reduce_sum_square");

    EXPECT_EQ(domi::ParseParamsReduceSumSquare13(op_src, op_dest), domi::FAILED);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::ReduceSumSquare");

    std::string name;
    std::vector<int64_t> axis;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
    int32_t input_size = -1;
    EXPECT_EQ(op_dest.GetAttr("input_size", input_size), ge::GRAPH_FAILED);
}

// 场景4：noop_with_empty_axes 超出 INT32 范围（如 2^32+1 不可截断为 1）→ FAILED
TEST(OnnxReduceSumSquarePluginTest, ReturnFailedWhenNoopExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"noop_with_empty_axes","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("reduce_sum_square_v13");
    EXPECT_EQ(domi::ParseParamsReduceSumSquare13(op_src, op_dest), domi::FAILED);
}
