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
 * 用例说明：RandomUniform onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 random/dsa_random_uniform/framework/random_uniform_onnx_plugin.cpp（注册
 * PartitionedCall + OriginOpType ai.onnx::8..18::RandomUniform）。期望迁移后的解析函数保持
 * **迁移前的函数名拼写** domi::ParseParamsRandomuniform（uniform 的 u 为小写）与签名
 * (const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - 属性读取**带 type 校验**（name 与 type 同时匹配才采纳，否则按缺失处理）：
 *     dtype（INT，type=2，默认 1）、high/low/seed（FLOAT，type=1，默认 1.0/0.0/0）、shape（INTS，type=7）；
 *   - **shape 为必需属性，区分缺失与显式空列表**：
 *     shape 缺失或 type 不符（含无 "attribute" 键 / attribute 为空数组）→ 返回 FAILED（不写 name/shape/max）；
 *     显式给出 shape（type=7）且 "ints" 为空数组或键缺省 → 空列表 → 写成 size=0 的 INT32 空张量，返回 SUCCESS；
 *   - dtype 与 shape 逐维均在 INT32 表示范围内校验，超范围返回 FAILED；
 *   - seed 须为有限值且在 INT32 表示范围内，截断取整，非有限或超范围返回 FAILED；
 *   - 输出中 shape 为 **ge::Tensor**（迁移前 Vec2Tensor(op_shape, dims, ge::DT_INT32)：
 *     INT32 张量、元素个数=shape 列表长度），max 取 high、min 取 low（均 float）；
 *   - proto3 省略零值：dtype 属性存在但省略 "i" 字段 → 0；high 属性存在但省略 "f" 字段 →
 *     0.0（**不回落默认值**，high 缺 "f" 键不是 1.0）；
 *   - seed 以 FLOAT 承载，写入 op_dest 时转 int（截断取整）；
 *   - op_dest 另写 name（迁移前为 ONNX 节点名，解耦后取 op_src 自身名称）、
 *     original_type="ai.onnx::11::RandomUniform"，并注册动态输入 "x"(3)/动态输出 "y"(1)
 *     （固定常量注册，发生在属性解析之前——失败路径亦可断言；dtype 合法性及整数/UINT8
 *     区间边界校验在 ParseOpToGraph 中完成，UINT8 构图以 4 字节 DT_INT32 标量喂给
 *     RandomUniformInt 再经 Cast 转为 DT_UINT8）；
 *   - 非法 attribute JSON → FAILED（发生在写属性之前，仅已写 original_type）。
 * 覆盖范围说明：shape 为 INT32 张量（元素个数 = shape 列表长度），其**取值**由 UT 逐元素
 * 断言（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）；shape 对 RandomUniform 输出形状的
 * 整网影响另由 om 端覆盖（gen_model_random_uniform.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * random/dsa_random_uniform/tests/ut/framework/test_random_uniform_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "../../../framework/random_uniform_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// shape 的 int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据）
void ExpectShapeTensorValues(const ge::Operator& op_dest, const std::vector<int32_t>& expect)
{
    ge::Tensor tensor;
    ASSERT_EQ(op_dest.GetAttr("shape", tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), expect.size() * sizeof(int32_t));
    ASSERT_NE(tensor.GetData(), nullptr);
    std::vector<int32_t> actual(expect.size());
    std::memcpy(actual.data(), tensor.GetData(), tensor.GetSize());
    EXPECT_EQ(actual, expect);
}
} // namespace

// 场景1：正常解析——dtype/high/low/seed 按属性值写出（max/min 取 high/low），
// shape 落成 INT32 张量（字节数=元素个数*sizeof(int32_t)）
TEST(OnnxRandomUniformPluginTest, ParseAllAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":10},{"name":"high","type":1,"f":"2.0"},)"
        R"({"name":"low","type":1,"f":"-1.5"},{"name":"seed","type":1,"f":"4.0"},)"
        R"({"name":"shape","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    int32_t dtype = -100;
    float max_value = 0.0f;
    float min_value = 0.0f;
    int32_t seed = -100;
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 10);
    EXPECT_EQ(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(max_value, 2.0f);
    EXPECT_EQ(op_dest.GetAttr("min", min_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(min_value, -1.5f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 4);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(shape_tensor.GetSize(), 2U * sizeof(int32_t));
    ExpectShapeTensorValues(op_dest, {2, 3});
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3); // 固定注册 3 输入 / 1 输出
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：负 high/low 与 seed 截断取整（-4.9 → -4，向 0 截断）；shape 单元素
TEST(OnnxRandomUniformPluginTest, ParseNegativeRangeAndSeedTruncation)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"high","type":1,"f":"-0.5"},{"name":"low","type":1,"f":"-8.25"},)"
        R"({"name":"seed","type":1,"f":"-4.9"},{"name":"shape","type":7,"ints":[5]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    float max_value = 0.0f;
    float min_value = 0.0f;
    int32_t seed = 0;
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(max_value, -0.5f);
    EXPECT_EQ(op_dest.GetAttr("min", min_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(min_value, -8.25f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, -4);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetSize(), 1U * sizeof(int32_t));
    ExpectShapeTensorValues(op_dest, {5});
}

// 场景2：仅提供必需属性 shape——其余属性使用默认值（dtype=1、high/max=1.0、low/min=0.0、seed=0）
TEST(OnnxRandomUniformPluginTest, UseDefaultsWhenOnlyShapeGiven)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[4]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    int32_t dtype = -100;
    float max_value = -1.0f;
    float min_value = -1.0f;
    int32_t seed = -100;
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(max_value, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("min", min_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(min_value, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 0);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(shape_tensor.GetSize(), 1U * sizeof(int32_t));
    ExpectShapeTensorValues(op_dest, {4});
}

// 场景3：无 "attribute" 键——缺少必需属性 shape → FAILED，不写 shape/name/max
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("random_uniform");
    ge::Tensor shape_tensor;
    std::string name;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
}

// 场景3：attribute 数组为空——缺少必需属性 shape → FAILED
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    float max_value = -1.0f;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
}

// 场景3：shape 缺失或 type 不符 → FAILED
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenShapeTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
}

// 场景3/4：显式给出 shape 且 "ints":[]（区分于缺属性）→ 写成 size=0 空张量，返回 SUCCESS
TEST(OnnxRandomUniformPluginTest, ParseEmptyShapeReturnsSuccess)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetSize(), 0U);
}

// 场景4：proto3 省略零值——dtype 属性存在但省略 "i" 字段 → 0（不是默认 1）；
// shape 元素 0 保留（INTS 元素不被省略）
TEST(OnnxRandomUniformPluginTest, ParseZeroOmittedFieldsWithoutFallback)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2},{"name":"shape","type":7,"ints":[0,7]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    int32_t dtype = -100;
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(shape_tensor.GetSize(), 2U * sizeof(int32_t));
    ExpectShapeTensorValues(op_dest, {0, 7}); // INTS 元素不被零值省略
}

// 场景4：标量 float 属性存在但省略 "f" 字段 → 取 0.0，**不回落默认值**：
// high 缺 "f" 键应为 0.0 而不是默认 1.0；low 误标为 INT（i=3）时按 attr.f() 语义取 0.0
TEST(OnnxRandomUniformPluginTest, FloatAttrWithoutFFieldTakesZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"high","type":1},{"name":"low","type":2,"i":3},)"
        R"({"name":"shape","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    float max_value = -1.0f;
    float min_value = -1.0f;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(max_value, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("min", min_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(min_value, 0.0f);
}

// 场景4：type 不符按缺失处理——dtype 误标 FLOAT、high/low 误标 INT、seed 误标 INT 均被跳过，
// 保持默认值；shape 仍正常解析
TEST(OnnxRandomUniformPluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":1,"f":"10.0"},{"name":"high","type":2,"i":5},)"
        R"({"name":"low","type":2,"i":5},{"name":"seed","type":2,"i":9},)"
        R"({"name":"shape","type":7,"ints":[6]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    int32_t dtype = -100;
    float max_value = -1.0f;
    float min_value = -1.0f;
    int32_t seed = -100;
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(max_value, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("min", min_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(min_value, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 0);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetSize(), 1U * sizeof(int32_t));
    ExpectShapeTensorValues(op_dest, {6});
}

// 场景4：无关属性忽略；同名属性出现多次时后者覆盖前者（迁移前循环无 break）
TEST(OnnxRandomUniformPluginTest, IgnoreUnknownAttrAndLastDuplicatedWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"gamma","type":1,"f":"9.0"},{"name":"high","type":1,"f":"0.25"},)"
        R"({"name":"high","type":1,"f":"4.0"},{"name":"dtype","type":2,"i":6},{"name":"dtype","type":2,"i":1},)"
        R"({"name":"shape","type":7,"ints":[2,4]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    float max_value = 0.0f;
    int32_t dtype = -100;
    ge::Tensor shape_tensor;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(max_value, 4.0f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    ASSERT_EQ(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(shape_tensor.GetSize(), 2U * sizeof(int32_t));
    ExpectShapeTensorValues(op_dest, {2, 4});
}

// 场景4：name 取 op_src 自身名称；original_type 语义不变
TEST(OnnxRandomUniformPluginTest, WriteNameAndOriginalType)
{
    ge::Operator op_src = CreateOperator("ru_node");
    op_src.SetAttr(
        "attribute",
        ge::AscendString(R"({"attribute":[{"name":"high","type":1,"f":"2.0"},{"name":"shape","type":7,"ints":[2]}]})"));
    ge::Operator op_dest = CreateOperator("random_uniform");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "ru_node");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::RandomUniform");
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写属性之前（op_dest 上只有 original_type）
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"high","type":1,"f":"2.0"})");
    ge::Operator op_dest = CreateOperator("random_uniform");
    float max_value = -1.0f;
    std::string original_type;
    std::string name;

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("max", max_value), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::RandomUniform");
    // 头部注册先于属性解析：失败路径上注册已生效
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景4：shape 维度超出 INT32 范围（如 2^32+1 不可截断为 1）→ FAILED
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenShapeDimExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[4294967297]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
    ge::Tensor shape_tensor;
    EXPECT_NE(op_dest.GetAttr("shape", shape_tensor), ge::GRAPH_SUCCESS);
}

// 场景4：dtype 超出 INT32 范围（如 2^32+1 不可截断为合法 FLOAT=1）→ FAILED
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenDtypeExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":4294967297},{"name":"shape","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("random_uniform");

    EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
    int32_t dtype = 0;
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
}

// 场景4：浮点 seed 非有限或超出 INT32 范围 → FAILED
TEST(OnnxRandomUniformPluginTest, ReturnFailedWhenSeedNotFiniteOrExceedsInt32Range)
{
    const char* bad_seeds[] = {"NaN", "inf", "-inf", "2147483648.0", "-1e20"};
    for (const char* bad_seed : bad_seeds) {
        SCOPED_TRACE(bad_seed);
        const std::string attrs = std::string(R"({"attribute":[{"name":"seed","type":1,"f":")") + bad_seed +
                                  R"("},{"name":"shape","type":7,"ints":[2]}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("random_uniform");

        EXPECT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::FAILED);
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

void ExpectInt32ScalarConst(const ge::Graph& graph, const char* op_name, int32_t expect_val)
{
    ge::GNode const_node;
    ASSERT_TRUE(FindNodeByName(graph, op_name, const_node));
    ge::Tensor value_tensor;
    ASSERT_EQ(const_node.GetAttr("value", value_tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value_tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    ASSERT_EQ(value_tensor.GetSize(), sizeof(int32_t));
    ASSERT_NE(value_tensor.GetData(), nullptr);
    int32_t actual = 0;
    std::memcpy(&actual, value_tensor.GetData(), sizeof(int32_t));
    EXPECT_EQ(actual, expect_val);
}
} // namespace

// 场景5：UINT8 构图——min/max 常量按 4 字节 DT_INT32 构造满足 RandomUniformInt 原型，输出经 Cast 转为 DT_UINT8
TEST(OnnxRandomUniformPluginTest, ParseOpToGraphUint8UsesInt32BoundsAndCastsToUint8)
{
    ge::Operator op_src = CreateOperator("ru_u8");
    op_src.SetAttr(
        "attribute",
        ge::AscendString(R"({"attribute":[{"name":"dtype","type":2,"i":2},{"name":"low","type":1,"f":"0.0"},)"
                         R"({"name":"high","type":1,"f":"10.0"},{"name":"seed","type":1,"f":"5.0"},)"
                         R"({"name":"shape","type":7,"ints":[2]}]})"));
    ge::Operator op_dest = CreateOperator("random_uniform");
    ASSERT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);

    ge::Graph graph("ru_u8_graph");
    ASSERT_EQ(domi::ParseOpToGraphRandomuniform(op_dest, graph), domi::SUCCESS);

    ExpectInt32ScalarConst(graph, "ru_u8_data1", 10);
    ExpectInt32ScalarConst(graph, "ru_u8_data2", 0);

    ge::GNode rand_node;
    ASSERT_TRUE(FindNodeByName(graph, "ru_u8_RandomUniformInt", rand_node));
    int64_t seed = -1;
    int64_t seed2 = -1;
    ASSERT_EQ(rand_node.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    ASSERT_EQ(rand_node.GetAttr("seed2", seed2), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 5);
    EXPECT_EQ(seed2, 5);

    ge::GNode cast_node;
    ASSERT_TRUE(FindNodeByName(graph, "ru_u8_Cast", cast_node));
    int64_t dst_type = -1;
    ASSERT_EQ(cast_node.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, static_cast<int64_t>(ge::DT_UINT8));

    bool found_cast = false;
    bool found_random_int = false;
    bool found_netoutput = false;
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString type;
        ASSERT_EQ(node.GetType(type), ge::GRAPH_SUCCESS);
        if (std::string(type.GetString()) == "RandomUniformInt") {
            found_random_int = true;
            auto min_in = node.GetInDataNodesAndPortIndexs(1);
            auto max_in = node.GetInDataNodesAndPortIndexs(2);
            ASSERT_NE(min_in.first, nullptr);
            ASSERT_NE(max_in.first, nullptr);
            ge::AscendString min_name;
            ge::AscendString max_name;
            ASSERT_EQ(min_in.first->GetName(min_name), ge::GRAPH_SUCCESS);
            ASSERT_EQ(max_in.first->GetName(max_name), ge::GRAPH_SUCCESS);
            EXPECT_EQ(std::string(min_name.GetString()), "ru_u8_data2");
            EXPECT_EQ(std::string(max_name.GetString()), "ru_u8_data1");
        } else if (std::string(type.GetString()) == "Cast") {
            found_cast = true;
            auto cast_in = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(cast_in.first, nullptr);
            ge::AscendString in_name;
            ASSERT_EQ(cast_in.first->GetName(in_name), ge::GRAPH_SUCCESS);
            EXPECT_EQ(std::string(in_name.GetString()), "ru_u8_RandomUniformInt");
        } else if (std::string(type.GetString()) == "NetOutput") {
            found_netoutput = true;
            auto out_in = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(out_in.first, nullptr);
            ge::AscendString in_name;
            ASSERT_EQ(out_in.first->GetName(in_name), ge::GRAPH_SUCCESS);
            EXPECT_EQ(std::string(in_name.GetString()), "ru_u8_Cast");
        }
    }
    EXPECT_TRUE(found_random_int);
    EXPECT_TRUE(found_cast);
    EXPECT_TRUE(found_netoutput);

    // 验证半开区间全量 UINT8 [0, 256) 构图合法
    ge::Operator op_full_src = CreateOperator("ru_u8_full");
    op_full_src.SetAttr(
        "attribute",
        ge::AscendString(R"({"attribute":[{"name":"dtype","type":2,"i":2},{"name":"low","type":1,"f":"0.0"},)"
                         R"({"name":"high","type":1,"f":"256.0"},{"name":"shape","type":7,"ints":[4]}]})"));
    ge::Operator op_full_dest = CreateOperator("random_uniform_full");
    ASSERT_EQ(domi::ParseParamsRandomuniform(op_full_src, op_full_dest), domi::SUCCESS);
    ge::Graph full_graph("ru_u8_full_graph");
    ASSERT_EQ(domi::ParseOpToGraphRandomuniform(op_full_dest, full_graph), domi::SUCCESS);
    ExpectInt32ScalarConst(full_graph, "ru_u8_full_data1", 256);
    ExpectInt32ScalarConst(full_graph, "ru_u8_full_data2", 0);
}

// 场景5：INT32 构图——min/max 为 4 字节 DT_INT32，直接输出 RandomUniformInt（不插多余 Cast）
TEST(OnnxRandomUniformPluginTest, ParseOpToGraphInt32UsesInt32BoundsWithoutCast)
{
    ge::Operator op_src = CreateOperator("ru_i32");
    op_src.SetAttr(
        "attribute",
        ge::AscendString(R"({"attribute":[{"name":"dtype","type":2,"i":6},{"name":"low","type":1,"f":"-5.0"},)"
                         R"({"name":"high","type":1,"f":"10.0"},{"name":"seed","type":1,"f":"3.0"},)"
                         R"({"name":"shape","type":7,"ints":[2]}]})"));
    ge::Operator op_dest = CreateOperator("random_uniform");
    ASSERT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);

    ge::Graph graph("ru_i32_graph");
    ASSERT_EQ(domi::ParseOpToGraphRandomuniform(op_dest, graph), domi::SUCCESS);

    ExpectInt32ScalarConst(graph, "ru_i32_data1", 10);
    ExpectInt32ScalarConst(graph, "ru_i32_data2", -5);

    ge::GNode cast_node;
    EXPECT_FALSE(FindNodeByName(graph, "ru_i32_Cast", cast_node));

    bool found_netoutput = false;
    for (const auto& node : graph.GetAllNodes()) {
        ge::AscendString type;
        ASSERT_EQ(node.GetType(type), ge::GRAPH_SUCCESS);
        if (std::string(type.GetString()) == "NetOutput") {
            found_netoutput = true;
            auto out_in = node.GetInDataNodesAndPortIndexs(0);
            ASSERT_NE(out_in.first, nullptr);
            ge::AscendString in_name;
            ASSERT_EQ(out_in.first->GetName(in_name), ge::GRAPH_SUCCESS);
            EXPECT_EQ(std::string(in_name.GetString()), "ru_i32_RandomUniformInt");
        }
    }
    EXPECT_TRUE(found_netoutput);
}

// 场景5：UINT8 越界（<0 或 >256）、空/倒置区间及非有限边界均在构图阶段被拒绝
TEST(OnnxRandomUniformPluginTest, ParseOpToGraphRejectsInvalidIntegerAndUint8Bounds)
{
    struct BadCase {
        int dtype;
        const char* low;
        const char* high;
    };
    const BadCase cases[] = {
        {2, "-1.0", "10.0"}, {2, "0.0", "257.0"}, {2, "10.0", "10.0"}, {2, "10.0", "5.0"},   {2, "NaN", "10.0"},
        {2, "0.0", "inf"},   {6, "5.0", "5.0"},   {6, "6.0", "5.0"},   {6, "-1e20", "10.0"},
    };
    for (const auto& c : cases) {
        SCOPED_TRACE(std::to_string(c.dtype) + ":" + c.low + ".." + c.high);
        const std::string attrs = std::string(R"({"attribute":[{"name":"dtype","type":2,"i":)") +
                                  std::to_string(c.dtype) + R"(},{"name":"low","type":1,"f":")" + c.low +
                                  R"("},{"name":"high","type":1,"f":")" + c.high +
                                  R"("},{"name":"shape","type":7,"ints":[2]}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("random_uniform");
        ASSERT_EQ(domi::ParseParamsRandomuniform(op_src, op_dest), domi::SUCCESS);

        ge::Graph graph("bad_ru_graph");
        EXPECT_EQ(domi::ParseOpToGraphRandomuniform(op_dest, graph), domi::FAILED);
    }
}
