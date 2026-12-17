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
 * 用例说明：Multinomial onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 random/stateless_sample_multinomial/framework/multinomial_onnx_plugin.cpp（注册
 * PartitionedCall + OriginOpType ai.onnx::8..18::Multinomial）。期望迁移后的解析函数保持
 * **迁移前的函数名拼写** domi::ParseParamsMultinomialCall 与签名
 * (const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - 属性读取为"只按属性名匹配"（迁移前无 type 校验）：dtype → attr.i()、sample_size → attr.i()、
 *     seed → attr.f()；
 *   - 默认值：dtype=6（DATA_TYPE_INT32）、sample_size=1、seed=0.0；
 *     属性完全缺失 / 无 "attribute" 键 / attribute 数组为空 → 保持默认值并返回 SUCCESS；
 *   - proto3 省略零值：属性存在但省略字段时按 0 取值（**不得回落到算子默认值**）——
 *     dtype 缺 "i" 键 → 0（不是 6）、sample_size 缺 "i" 键 → 0（不是 1）、
 *     seed 缺 "f" 键 → 0.0；
 *   - **seed 以 float 类型写回**（迁移前 `float seed` 直接 SetAttr，不做取整；
 *     仅 ParseOpToGraph 内部 static_cast<int>(seed)）；dtype/sample_size 为 int；
 *     非 FLOAT 属性（如误标 INT）经 attr.f() 语义取 0.0；
 *   - ParseParams 不做取值合法性校验（dtype 由 ParseOpToGraph 校验为 INT32/INT64，
 *     sample_size 负值原值透传）；ParseOpToGraph 从 op 只读获取 sample_size/dtype/seed，
 *     不改写传入算子属性，并按实际读出值构造子图；
 *   - 无关属性忽略；同名属性出现多次时后者覆盖前者（迁移前循环无 break）；
 *   - op_dest 写 dtype(int)/sample_size(int)/seed(float)/name（迁移前为 ONNX 节点名，
 *     解耦后取 op_src 自身名称）/original_type="ai.onnx::11::Multinomial"，
 *     并注册动态输入 "x"(1)/动态输出 "y"(1)；
 *   - 非法 attribute JSON → FAILED；迁移前 original_type 等属性在循环之后才写，
 *     故失败时 op_dest 上**不写任何属性**（与原实现顺序一致）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * random/stateless_sample_multinomial/tests/ut/framework/test_multinomial_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <string>

#include "../../../framework/multinomial_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——dtype(int)/sample_size(int)/seed(**float**) 按属性值写出
TEST(OnnxMultinomialPluginTest, ParseAllAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":7},{"name":"sample_size","type":2,"i":5},)"
        R"({"name":"seed","type":1,"f":"123.5"}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t dtype = -100;
    int32_t sample_size = -100;
    float seed = -1.0f;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 7);
    EXPECT_EQ(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size, 5);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(seed, 123.5f);
}

// 场景1：seed 保持迁移前的 float 语义（**不取整**，与 RandomNormal/RandomUniform 的
// (int) 截断不同）：123.75 写回仍为 123.75f；dtype 缺省按 6
TEST(OnnxMultinomialPluginTest, ParseSeedKeepsFloatValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"seed","type":1,"f":"-0.75"}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    float seed = 0.0f;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(seed, -0.75f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 6);
}

// 场景2：无 "attribute" 键——使用默认值（dtype=6、sample_size=1、seed=0.0）并返回 SUCCESS
TEST(OnnxMultinomialPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t dtype = -100;
    int32_t sample_size = -100;
    float seed = -1.0f;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 6);
    EXPECT_EQ(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size, 1);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(seed, 0.0f);
}

// 场景2：attribute 数组为空——同"属性全缺"，使用默认值并返回 SUCCESS
TEST(OnnxMultinomialPluginTest, UseDefaultsWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t sample_size = -100;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size, 1);
}

// 场景4：proto3 省略零值——dtype/sample_size 属性存在但省略 "i" 字段 → 均取 0
// （**不回落默认值**：sample_size 为 0 而不是默认 1，dtype 为 0 而不是默认 6）
TEST(OnnxMultinomialPluginTest, ParseZeroOmittedFieldsWithoutFallback)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2},{"name":"sample_size","type":2}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t dtype = -100;
    int32_t sample_size = -100;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    EXPECT_EQ(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size, 0);
}

// 场景4：seed 误标为 INT（i=3）——迁移前无 type 校验、按 attr.f() 取值为 0.0
// （f 键缺省按 0，**不是** i=3，也不回落默认值）
TEST(OnnxMultinomialPluginTest, IntTypedSeedAttrTakesZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"seed","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    float seed = -1.0f;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(seed, 0.0f);
}

// 场景4：ParseParams 不做取值合法性校验——sample_size 负值原值透传
// （合法性由下游 Multinomial 算子/图构建处理，迁移前 ParseParams 无校验）
TEST(OnnxMultinomialPluginTest, ParseNegativeSampleSizeWithoutValidation)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sample_size","type":2,"i":-3}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t sample_size = 99;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size, -3);
}

// 场景4：无关属性忽略；同名属性出现多次时后者覆盖前者（迁移前循环无 break）
TEST(OnnxMultinomialPluginTest, IgnoreUnknownAttrAndLastDuplicatedWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"delta","type":1,"f":"9.0"},{"name":"sample_size","type":2,"i":2},)"
        R"({"name":"sample_size","type":2,"i":8},{"name":"dtype","type":2,"i":6},{"name":"dtype","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t sample_size = -100;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size, 8);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 7);
}

// 场景4：name 取 op_src 自身名称；original_type 语义不变
TEST(OnnxMultinomialPluginTest, WriteNameAndOriginalType)
{
    ge::Operator op_src = CreateOperator("multinomial_node");
    op_src.SetAttr("attribute", ge::AscendString(R"({"attribute":[{"name":"dtype","type":2,"i":7}]})"));
    ge::Operator op_dest = CreateOperator("multinomial");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "multinomial_node");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::Multinomial");
}

// 场景3：非法 attribute JSON → FAILED；迁移前所有属性（含 original_type）都在循环之后写，
// 故失败时 op_dest 上不写任何属性
TEST(OnnxMultinomialPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":7)");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t dtype = -100;
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
}

// 场景4：dtype 超出 INT32 范围（如 2^32+6 不可截断为合法 INT32=6）→ FAILED
TEST(OnnxMultinomialPluginTest, ReturnFailedWhenDtypeExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":4294967302}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
}

// 场景4：sample_size 超出 INT32 范围（如 2^32+1 不可截断为 1）→ FAILED
TEST(OnnxMultinomialPluginTest, ReturnFailedWhenSampleSizeExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sample_size","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("multinomial");
    int32_t sample_size = -100;

    EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("sample_size", sample_size), ge::GRAPH_SUCCESS);
}

// 场景4：浮点 seed 非有限或超出 INT32 范围 → FAILED
TEST(OnnxMultinomialPluginTest, ReturnFailedWhenSeedNotFiniteOrExceedsInt32Range)
{
    const char* bad_seeds[] = {"NaN", "inf", "-inf", "2147483648.0", "-1e20"};
    for (const char* bad_seed : bad_seeds) {
        SCOPED_TRACE(bad_seed);
        const std::string attrs = std::string(R"({"attribute":[{"name":"seed","type":1,"f":")") + bad_seed + R"("}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("multinomial");

        EXPECT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::FAILED);
    }
}

namespace {
bool FindNodeByName(const ge::Graph& graph, const std::string& target_name, ge::GNode& out_node)
{
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString name;
        if (node.GetName(name) == ge::GRAPH_SUCCESS && std::string(name.GetString()) == target_name) {
            out_node = node;
            return true;
        }
    }
    return false;
}
} // namespace

// 场景5：端到端 ParseParams -> ParseOpToGraph 保留非默认 sample_size/dtype/seed，且不改写传入算子属性
TEST(OnnxMultinomialPluginTest, ParseParamsThenParseOpToGraphPreservesNonDefaultAttrs)
{
    ge::Operator op_src = CreateOperator("multinomial_node");
    op_src.SetAttr(
        "attribute",
        ge::AscendString(R"({"attribute":[{"name":"sample_size","type":2,"i":3},{"name":"dtype","type":2,"i":7},)"
                         R"({"name":"seed","type":1,"f":"17.0"}]})"));
    ge::Operator op_dest = CreateOperator("multinomial");
    ASSERT_EQ(domi::ParseParamsMultinomialCall(op_src, op_dest), domi::SUCCESS);

    ge::Graph graph("multinomial_graph");
    ASSERT_EQ(domi::ParseOpToGraphMultinomial(op_dest, graph), domi::SUCCESS);

    ge::GNode muti_node;
    ASSERT_TRUE(FindNodeByName(graph, "multinomial_node_Muti", muti_node));
    ge::DataType graph_dtype = ge::DT_UNDEFINED;
    int64_t graph_seed = -1;
    ASSERT_EQ(muti_node.GetAttr("dtype", graph_dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(graph_dtype, ge::DT_INT64);
    ASSERT_EQ(muti_node.GetAttr("seed", graph_seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(graph_seed, 17);

    ge::GNode const_node;
    ASSERT_TRUE(FindNodeByName(graph, "multinomial_node_data1", const_node));
    ge::Tensor sample_tensor;
    ASSERT_EQ(const_node.GetAttr("value", sample_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    ASSERT_EQ(sample_tensor.GetSize(), sizeof(int32_t));
    ASSERT_NE(sample_tensor.GetData(), nullptr);
    int32_t sample_val = -1;
    std::memcpy(&sample_val, sample_tensor.GetData(), sizeof(int32_t));
    EXPECT_EQ(sample_val, 3);

    bool found_multinomial = false;
    bool found_netoutput = false;
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString type;
        ASSERT_EQ(node.GetType(type), ge::GRAPH_SUCCESS);
        if (std::string(type.GetString()) == "Multinomial") {
            found_multinomial = true;
            auto num_samples_in = node.GetInDataNodesAndPortIndexs(1);
            ASSERT_NE(num_samples_in.first, nullptr);
            ge::AscendString in_name;
            ASSERT_EQ(num_samples_in.first->GetName(in_name), ge::GRAPH_SUCCESS);
            EXPECT_EQ(std::string(in_name.GetString()), "multinomial_node_data1");
        } else if (std::string(type.GetString()) == "NetOutput") {
            found_netoutput = true;
            auto out_in = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(out_in.first, nullptr);
            ge::AscendString in_name;
            ASSERT_EQ(out_in.first->GetName(in_name), ge::GRAPH_SUCCESS);
            EXPECT_EQ(std::string(in_name.GetString()), "multinomial_node_Muti");
        }
    }
    EXPECT_TRUE(found_multinomial);
    EXPECT_TRUE(found_netoutput);

    // 确认构图阶段未覆写传入算子的属性
    int32_t sample_size_after = -1;
    int32_t dtype_after = -1;
    float seed_after = -1.0f;
    ASSERT_EQ(op_dest.GetAttr("sample_size", sample_size_after), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("dtype", dtype_after), ge::GRAPH_SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("seed", seed_after), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sample_size_after, 3);
    EXPECT_EQ(dtype_after, 7);
    EXPECT_FLOAT_EQ(seed_after, 17.0f);
}

// 场景5：构图阶段缺少必选属性或 dtype/seed 非法 → FAILED
TEST(OnnxMultinomialPluginTest, ParseOpToGraphReturnsFailedOnMissingOrInvalidAttrs)
{
    {
        ge::Operator op = CreateOperator("missing_sample_size");
        op.SetAttr("name", std::string("m_missing"));
        op.SetAttr("dtype", static_cast<int32_t>(7));
        op.SetAttr("seed", 0.0f);
        ge::Graph graph("g_missing_sample_size");
        EXPECT_EQ(domi::ParseOpToGraphMultinomial(op, graph), domi::FAILED);
    }
    {
        ge::Operator op = CreateOperator("invalid_dtype");
        op.SetAttr("name", std::string("m_bad_dtype"));
        op.SetAttr("sample_size", static_cast<int32_t>(2));
        op.SetAttr("dtype", static_cast<int32_t>(1)); // FLOAT 不在 Multinomial 输出支持范围 {INT32, INT64}
        op.SetAttr("seed", 0.0f);
        ge::Graph graph("g_bad_dtype");
        EXPECT_EQ(domi::ParseOpToGraphMultinomial(op, graph), domi::FAILED);
    }
    {
        ge::Operator op = CreateOperator("invalid_seed");
        op.SetAttr("name", std::string("m_bad_seed"));
        op.SetAttr("sample_size", static_cast<int32_t>(2));
        op.SetAttr("dtype", static_cast<int32_t>(6));
        op.SetAttr("seed", std::numeric_limits<float>::quiet_NaN());
        ge::Graph graph("g_bad_seed");
        EXPECT_EQ(domi::ParseOpToGraphMultinomial(op, graph), domi::FAILED);
    }
}
