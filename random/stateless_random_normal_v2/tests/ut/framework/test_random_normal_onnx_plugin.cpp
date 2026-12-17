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
 * 用例说明：RandomNormal onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 random/stateless_random_normal_v2/framework/random_normal_onnx_plugin.cpp（注册
 * PartitionedCall + OriginOpType ai.onnx::8..18::RandomNormal）。期望迁移后的解析函数保持签名
 * domi::ParseParamsRandomNormal(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - 属性读取**带 type 校验**（name 与 type 同时匹配才采纳，否则按缺失处理）：
 *     dtype（INT，type=2，默认 1）、mean/scale/seed（FLOAT，type=1，默认 0.0/1.0/0）、
 *     shape（INTS，type=7）；
 *   - **shape 为必需属性**：缺失 / type 不符 / "ints" 为空数组或键缺省 → shape 为空 →
 *     返回 FAILED，且失败发生在写 name/mean/scale/seed/dtype/shape 之前（仅已写 original_type）；
 *   - shape 列表为**逐元素追加**（迁移前 for (int dim : attr.ints())，同名属性出现多次时累加，
 *     元素 0 保留；负数原值透传，迁移前不做合法性校验）；
 *   - proto3 省略零值：dtype 属性存在但省略 "i" 字段 → 0；mean/scale 属性存在但省略 "f" 字段
 *     → 0.0（**不回落默认值**，scale 缺 "f" 键不是 1.0）；
 *   - seed 以 FLOAT 承载，写入 op_dest 时转 int（截断取整）；
 *   - op_dest 另写 name（迁移前为 ONNX 节点名，解耦后取 op_src 自身名称）、
 *     original_type="ai.onnx::11::RandomNormal"，并注册动态输入 "x"(1)/动态输出 "y"(1)；
 *   - 非法 attribute JSON → FAILED。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * random/stateless_random_normal_v2/tests/ut/framework/test_random_normal_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/random_normal_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——dtype/mean/scale/seed/shape 全部按属性值写出（含负 mean/scale 与
// 负维度原值透传，迁移前无合法性校验）
TEST(OnnxRandomNormalPluginTest, ParseAllAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":10},{"name":"mean","type":1,"f":"-1.5"},)"
        R"({"name":"scale","type":1,"f":"2.0"},{"name":"seed","type":1,"f":"3.0"},)"
        R"({"name":"shape","type":7,"ints":[2,-3]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    int32_t dtype = -100;
    float mean = 0.0f;
    float scale = 0.0f;
    int32_t seed = -100;
    std::vector<int> shape;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 10);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, -1.5f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 2.0f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 3);
    ASSERT_EQ(op_dest.GetAttr("shape", shape), ge::GRAPH_SUCCESS);
    ASSERT_EQ(shape.size(), 2U);
    EXPECT_EQ(shape[0], 2);
    EXPECT_EQ(shape[1], -3);
}

// 场景2：只给必需属性 shape——其余属性使用默认值（dtype=1、mean=0.0、scale=1.0、seed=0）
TEST(OnnxRandomNormalPluginTest, UseDefaultsWhenOnlyShapeGiven)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[4]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    int32_t dtype = -100;
    float mean = -1.0f;
    float scale = -1.0f;
    int32_t seed = -100;
    std::vector<int> shape;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 0);
    ASSERT_EQ(op_dest.GetAttr("shape", shape), ge::GRAPH_SUCCESS);
    ASSERT_EQ(shape.size(), 1U);
    EXPECT_EQ(shape[0], 4);
}

// 场景4：INTS 列表中的元素 0 保留（重复维度），空维度不会被 proto3 省略
TEST(OnnxRandomNormalPluginTest, ParseShapeKeepsZeroElement)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[0,3]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    std::vector<int> shape;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("shape", shape), ge::GRAPH_SUCCESS);
    ASSERT_EQ(shape.size(), 2U);
    EXPECT_EQ(shape[0], 0);
    EXPECT_EQ(shape[1], 3);
}

// 场景4：同名 shape 属性出现多次时逐元素追加（迁移前 for 循环 push_back，不清空、不覆盖）
TEST(OnnxRandomNormalPluginTest, ParseDuplicatedShapeAccumulates)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"shape","type":7,"ints":[2]},{"name":"shape","type":7,"ints":[3,4]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    std::vector<int> shape;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::SUCCESS);
    ASSERT_EQ(op_dest.GetAttr("shape", shape), ge::GRAPH_SUCCESS);
    ASSERT_EQ(shape.size(), 3U);
    EXPECT_EQ(shape[0], 2);
    EXPECT_EQ(shape[1], 3);
    EXPECT_EQ(shape[2], 4);
}

// 场景4：proto3 省略零值——dtype 属性存在但省略 "i" 字段 → 0（dtype=0 非法，由 ParseOpToGraph
// 的枚举映射判失败，ParseParams 不校验）；mean 缺 "f" 键 → 0.0、scale 缺 "f" 键 → 0.0
// （**不回落默认值 1.0**）
TEST(OnnxRandomNormalPluginTest, ParseZeroOmittedFieldsWithoutFallback)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2},{"name":"mean","type":1},{"name":"scale","type":1},)"
        R"({"name":"shape","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    int32_t dtype = -100;
    float mean = -1.0f;
    float scale = -1.0f;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
}

// 场景4：type 不符按缺失处理（迁移前 name 与 type 需同时匹配）——dtype 误标为 FLOAT、
// mean/scale 误标为 INT、seed 误标为 INT 均被跳过，保持默认值；shape 仍正常解析
TEST(OnnxRandomNormalPluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":1,"f":"10.0"},{"name":"mean","type":2,"i":5},)"
        R"({"name":"scale","type":2,"i":5},{"name":"seed","type":2,"i":9},)"
        R"({"name":"shape","type":7,"ints":[6]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    int32_t dtype = -100;
    float mean = -1.0f;
    float scale = -1.0f;
    int32_t seed = -100;
    std::vector<int> shape;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 0);
    ASSERT_EQ(op_dest.GetAttr("shape", shape), ge::GRAPH_SUCCESS);
    ASSERT_EQ(shape.size(), 1U);
    EXPECT_EQ(shape[0], 6);
}

// 场景3：shape 缺失（迁移前的既有失败分支）→ FAILED，且失败发生在写属性之前
// （op_dest 上只有 original_type，与迁移前"return FAILED 早于 SetAttr"一致）
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenShapeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("random_normal");
    int32_t dtype = -100;
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::RandomNormal");
}

// 场景3：shape 属性存在但 "ints" 为空数组 → 列表为空 → FAILED（迁移前 shape_list.empty()）
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenShapeEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
}

// 场景3/4：shape 属性 type 不符（误标为 INT）→ 按缺失处理 → 列表为空 → FAILED
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenShapeTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("random_normal");

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON → FAILED
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[2,})");
    ge::Operator op_dest = CreateOperator("random_normal");

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
}

// 场景4：shape 维度超出 INT32 范围（如 2^32+1 不可截断为 1）→ FAILED
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenShapeDimExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"shape","type":7,"ints":[4294967297]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
    std::vector<int> shape;
    EXPECT_NE(op_dest.GetAttr("shape", shape), ge::GRAPH_SUCCESS);
}

// 场景4：dtype 超出 INT32 范围（如 2^32+1 不可截断为合法 FLOAT=1）→ FAILED
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenDtypeExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":4294967297},{"name":"shape","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("random_normal");

    EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
    int32_t dtype = 0;
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
}

// 场景4：浮点 seed 非有限或超出 INT32 范围 → FAILED（避免浮点转整数未定义行为）
TEST(OnnxRandomNormalPluginTest, ReturnFailedWhenSeedNotFiniteOrExceedsInt32Range)
{
    const char* bad_seeds[] = {"NaN", "inf", "-inf", "2147483648.0", "-1e20"};
    for (const char* bad_seed : bad_seeds) {
        SCOPED_TRACE(bad_seed);
        const std::string attrs = std::string(R"({"attribute":[{"name":"seed","type":1,"f":")") + bad_seed +
                                  R"("},{"name":"shape","type":7,"ints":[2]}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("random_normal");

        EXPECT_EQ(domi::ParseParamsRandomNormal(op_src, op_dest), domi::FAILED);
    }
}
