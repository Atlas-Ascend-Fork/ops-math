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
 * 用例说明：Concat onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsConcatCall(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义（Concat 注册为 PartitionedCall，同时挂 ParseOpToGraphFn，
 * 拆图函数 ParseOpToGraphConcat 不含 protobuf 依赖、不在本次迁移范围）：
 *   - axis（INT，type=2，迁移前有 type 校验）为必需属性，转写为 op_dest 属性
 *     concat_dim（int32_t）：顺序扫描 attribute 数组，取首个 name=="axis" 且 type==INT 的属性
 *     （迁移前命中即 break，多个同名属性取首个）；name 相符但 type 不符的属性既不匹配也不
 *     中断扫描，其后出现的 INT axis 仍可命中；负值按原值透传（ONNX 允许负 axis）；
 *     GE proto3 省略零值，axis=0 时 JSON 无 "i" 键，缺键按 0 处理且仍算命中；
 *   - axis 缺失（或无 attribute 键、或只有 type 不符的 axis）→ 返回 FAILED（迁移前
 *     OpConcatUpdateInfo 返回 PARAM_INVALID，外层转 FAILED），且不向 op_dest 写任何属性；
 *   - name：迁移前取 node->name()，迁移后取源算子名（用例中 op_src 名为 "src"，
 *     与 op_dest 名可区分）；
 *   - N：迁移前取 node->input_size()，迁移后取 op_src.GetInputsSize()。裸 op_src（未挂载输入）
 *     下 N==0（与迁移前空 NodeProto 的 input_size()=0 行为一致）；挂载 3 个输入时 N==3，且
 *     成功路径 DynamicInputRegister("x", N) / DynamicOutputRegister("y", 1) 的注册结果由 UT 以
 *     GetDynamicInputNum("x") / GetDynamicOutputNum("y") 断言；
 *   - 成功路径随后写 original_type = "ai.onnx::11::Concat"（迁移前即硬编码该值）；
 *   - 非法 attribute JSON、属性值 JSON 类型不符（如 i 为字符串）→ FAILED。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/concat/tests/ut/framework/test_concat_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/concat_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axis=1 转写为 concat_dim，无关属性被忽略
TEST(OnnxConcatPluginTest, ParseAxisToConcatDim)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"unused","type":2,"i":7},{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t concat_dim = 99;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(concat_dim, 1);
}

// 场景1：负 axis——按原值透传（ONNX Concat 允许负 axis，迁移前不做合法性校验）
TEST(OnnxConcatPluginTest, ParseNegativeAxisPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t concat_dim = 99;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(concat_dim, -1);
}

// 场景4：proto3 零值省略——axis=0 时 JSON 无 "i" 键，缺键按 0 处理且仍算命中（返回 SUCCESS）
TEST(OnnxConcatPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t concat_dim = 99;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(concat_dim, 0);
}

// 场景4：多个同名 INT axis——迁移前命中首个即 break，取首个（3），不是最后一个（5）
TEST(OnnxConcatPluginTest, FirstIntAxisWinsWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":3},{"name":"axis","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t concat_dim = 99;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(concat_dim, 3);
}

// 场景4：首个 axis 的 type 不是 INT（迁移前不匹配也不 break，继续扫描）——命中其后的 INT axis（4）
TEST(OnnxConcatPluginTest, SkipMismatchedTypeAxisAndUseLaterIntAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":1,"f":"2.0"},{"name":"axis","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t concat_dim = 99;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_SUCCESS);
    EXPECT_EQ(concat_dim, 4);
}

// 场景1：成功路径的 name 与 original_type——name 取源算子名（"src"，不是 op_dest 名），
// original_type 为迁移前硬编码的 "ai.onnx::11::Concat"
TEST(OnnxConcatPluginTest, WriteNameAndOriginalTypeOnSuccess)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("concat");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Concat");
}

// 场景1：动态输入个数 N——迁移前取 node->input_size()，迁移后取 op_src.GetInputsSize()；
// 裸 op_src（未挂载输入）→ N==0，与迁移前空 NodeProto 行为一致
TEST(OnnxConcatPluginTest, DynamicInputCountIsZeroWithoutInputs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t n = -1;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("N", n), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n, 0);
}

// 场景1：挂载 3 个输入 → N==3，并以 N 注册动态输入 "x"、固定注册动态输出 "y"(1)
TEST(OnnxConcatPluginTest, DynamicCountFollowsRegisteredInputs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    op_src.DynamicInputRegister("x", 3); // 已挂载 3 个输入
    ge::Operator op_dest = CreateOperator("concat");
    int32_t n = -1;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("N", n), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n, 3);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景3：axis 缺失（attribute 为空数组）——迁移前缺 axis 即失败，应返回 FAILED，
// 且不向 op_dest 写任何属性
TEST(OnnxConcatPluginTest, MissingAxisReturnsFailedWithoutWritingAttrs)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("concat");
    int32_t concat_dim = 99;
    int32_t n = 99;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("N", n), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
}

// 场景3：无 attribute 键（迁移前空 NodeProto 无 axis）——同样返回 FAILED
TEST(OnnxConcatPluginTest, NoAttributeKeyReturnsFailed)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("concat");

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::FAILED);
}

// 场景4：唯一的 axis 的 type 不是 INT（误标为 FLOAT）——迁移前 type 校验不通过，
// 等同于 axis 缺失，返回 FAILED
TEST(OnnxConcatPluginTest, MismatchedTypeOnlyAxisReturnsFailed)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("concat");

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxConcatPluginTest, MalformedJsonReturnsFailed)
{
    ge::Operator op_src = CreateSourceOperator("not-a-json");
    ge::Operator op_dest = CreateOperator("concat");

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::FAILED);
}

// 场景4：axis 的 i 字段 JSON 类型不符（字符串）——get<int> 抛异常，按失败处理返回 FAILED
TEST(OnnxConcatPluginTest, AxisValueWrongJsonTypeReturnsFailed)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"3"}]})");
    ge::Operator op_dest = CreateOperator("concat");

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::FAILED);
}

// 场景4：axis 超出 INT32 范围（如 2^32 不可截断为轴 0）→ FAILED
TEST(OnnxConcatPluginTest, ReturnFailedWhenAxisExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":4294967296}]})");
    ge::Operator op_dest = CreateOperator("concat");

    EXPECT_EQ(domi::ParseParamsConcatCall(op_src, op_dest), domi::FAILED);
    int32_t concat_dim = -1;
    EXPECT_EQ(op_dest.GetAttr("concat_dim", concat_dim), ge::GRAPH_FAILED);
}
