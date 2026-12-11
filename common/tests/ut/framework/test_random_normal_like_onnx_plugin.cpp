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
 * 用例说明：RandomNormalLike onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/random_normal_like_onnx_plugin.cpp（注册 PartitionedCall +
 * OriginOpType ai.onnx::8..18::RandomNormalLike）。期望迁移后的解析函数保持签名
 * domi::ParseParamsRandomNormalLike(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - 属性读取为"只按属性名匹配"（迁移前无 type 校验）：dtype → attr.i()、mean/scale/seed → attr.f()；
 *   - 默认值：dtype=-1（KDtypeNotProvided）、mean=0.0、scale=1.0、seed=0、has_dtype_attr=false；
 *     属性完全缺失 / 无 "attribute" 键 / attribute 数组为空 → 保持默认值并返回 SUCCESS；
 *   - proto3 省略零值：属性存在但省略 "i"/"f" 字段时按 0 取值（**不得回落到算子默认值**）——
 *     dtype 缺 "i" 键 → 0（且 has_dtype_attr 仍为 true）；scale 属性存在但缺 "f" 键 → 0.0（不是 1.0）；
 *   - seed 以 FLOAT 承载，写入 op_dest 时转 int（截断取整，负值向 0 截断）；
 *   - 无关属性忽略；同名属性出现多次时后者覆盖前者（迁移前循环无 break）；
 *   - op_dest 另写 name（迁移前为 ONNX 节点名，解耦后取 op_src 自身名称）、
 *     original_type="ai.onnx::11::RandomNormalLike"，并注册动态输入 "x"(1)/动态输出 "y"(1)；
 *   - 非法 attribute JSON → FAILED，且失败发生在写 name/mean/scale/seed/dtype 之前
 *     （仅已写 original_type）——与迁移前"cast 失败即返回"的顺序一致。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_random_normal_like_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/random_normal_like_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——dtype/mean/scale/seed 全部按属性值写出（int / float / int 类型逐一核对）
TEST(OnnxRandomNormalLikePluginTest, ParseAllAttrs)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":1},{"name":"mean","type":1,"f":"2.5"},)"
        R"({"name":"scale","type":1,"f":"0.5"},{"name":"seed","type":1,"f":"5.0"}]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    int32_t dtype = -100;
    float mean = 0.0f;
    float scale = 0.0f;
    int32_t seed = -100;
    bool has_dtype_attr = false;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, 2.5f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.5f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 5);
    EXPECT_EQ(op_dest.GetAttr("has_dtype_attr", has_dtype_attr), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(has_dtype_attr);
}

// 场景1：负值与小数——mean/scale 原值透传，seed 由 float 截断取整（-2.9 → -2，向 0 截断）
TEST(OnnxRandomNormalLikePluginTest, ParseNegativeValuesAndSeedTruncation)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"mean","type":1,"f":"-1.25"},{"name":"scale","type":1,"f":"3.75"},)"
        R"({"name":"seed","type":1,"f":"-2.9"}]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    float mean = 0.0f;
    float scale = 0.0f;
    int32_t seed = 0;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, -1.25f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 3.75f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, -2);
}

// 场景2：无 "attribute" 键——使用默认值（dtype=-1、mean=0.0、scale=1.0、seed=0、
// has_dtype_attr=false）并返回 SUCCESS
TEST(OnnxRandomNormalLikePluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    int32_t dtype = -100;
    float mean = -1.0f;
    float scale = -1.0f;
    int32_t seed = -100;
    bool has_dtype_attr = true;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, -1);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("seed", seed), ge::GRAPH_SUCCESS);
    EXPECT_EQ(seed, 0);
    EXPECT_EQ(op_dest.GetAttr("has_dtype_attr", has_dtype_attr), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(has_dtype_attr);
}

// 场景2：attribute 数组为空——同"属性全缺"，使用默认值并返回 SUCCESS
TEST(OnnxRandomNormalLikePluginTest, UseDefaultsWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    float scale = -1.0f;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 1.0f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, -1);
}

// 场景4：proto3 省略零值——dtype 属性存在但省略 "i" 字段（dtype=0 的 ONNX 常规序列化形态）
// → 取值 0 而非默认 -1；has_dtype_attr 恒为 true（迁移前命中属性名即置位，与取值无关）
TEST(OnnxRandomNormalLikePluginTest, ParseDtypeZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2}]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    int32_t dtype = -100;
    bool has_dtype_attr = false;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
    EXPECT_EQ(op_dest.GetAttr("has_dtype_attr", has_dtype_attr), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(has_dtype_attr);
}

// 场景4：标量 float 属性存在但省略 "f" 字段（proto3 省略值为 0 的标量）→ 取 0.0，
// **不回落默认值**：scale 缺 "f" 键应为 0.0 而不是默认 1.0；mean 误标为 INT（i=7）
// 时按 attr.f() 语义取 0.0（无 type 校验，不报错）
TEST(OnnxRandomNormalLikePluginTest, FloatAttrWithoutFFieldTakesZero)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"scale","type":1},{"name":"mean","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    float scale = -1.0f;
    float mean = -1.0f;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 0.0f);
    EXPECT_EQ(op_dest.GetAttr("mean", mean), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(mean, 0.0f);
}

// 场景4：无关属性忽略；同名属性出现多次时后者覆盖前者（迁移前循环无 break）
TEST(OnnxRandomNormalLikePluginTest, IgnoreUnknownAttrAndLastDuplicatedWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"alpha","type":1,"f":"9.0"},{"name":"scale","type":1,"f":"0.25"},)"
        R"({"name":"scale","type":1,"f":"4.0"},{"name":"dtype","type":2,"i":10},{"name":"dtype","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    float scale = 0.0f;
    int32_t dtype = -100;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(scale, 4.0f);
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 1);
}

// 场景4：name 取 op_src 自身名称；original_type 与动态注册语义不变
TEST(OnnxRandomNormalLikePluginTest, WriteNameAndOriginalType)
{
    ge::Operator op_src = CreateOperator("rnl_node");
    op_src.SetAttr("attribute", ge::AscendString(R"({"attribute":[{"name":"dtype","type":2,"i":1}]})"));
    ge::Operator op_dest = CreateOperator("random_normal_like");
    std::string name;
    std::string original_type;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "rnl_node");
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::RandomNormalLike");
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写 name/mean/scale/seed/dtype 之前
// （op_dest 上只有 original_type）
TEST(OnnxRandomNormalLikePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"scale","type":1,"f":})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    float scale = -1.0f;
    std::string original_type;
    std::string name;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("scale", scale), ge::GRAPH_SUCCESS);
    EXPECT_NE(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::RandomNormalLike");
}

// 场景4：dtype 超出 INT32 范围（如 2^32+1 不可截断冒充 FLOAT=1）→ FAILED
TEST(OnnxRandomNormalLikePluginTest, ReturnFailedWhenDtypeExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("random_normal_like");
    int32_t dtype = 0;

    EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::FAILED);
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
}

// 场景4：浮点 seed 非有限或超出 INT32 范围 → FAILED
TEST(OnnxRandomNormalLikePluginTest, ReturnFailedWhenSeedNotFiniteOrExceedsInt32Range)
{
    const char* bad_seeds[] = {"NaN", "inf", "-inf", "2147483648.0", "-1e20"};
    for (const char* bad_seed : bad_seeds) {
        SCOPED_TRACE(bad_seed);
        const std::string attrs = std::string(R"({"attribute":[{"name":"seed","type":1,"f":")") + bad_seed + R"("}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("random_normal_like");

        EXPECT_EQ(domi::ParseParamsRandomNormalLike(op_src, op_dest), domi::FAILED);
    }
}
