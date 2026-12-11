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
 * 用例说明：ReduceL1 onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/reduceL1_onnx_plugin.cpp 注册算子 LpNormV2
 * （OriginOpType ai.onnx::8..17::ReduceL1）。期望迁移后的解析函数保持迁移前的函数名与拼写，
 * 签名变为 domi::ParseParamsReduceL1(const ge::Operator&, ge::Operator&)，语义与迁移前一致：
 *   - axes：INTS(7) 属性，逐个累加（同名属性多次出现时**累加**，迁移前 push_back 无 clear）；
 *     缺失 / type 不符 / 空数组 / 缺 "ints" 键 → 空列表；写出为 std::vector<int32_t> 属性 "axes"；
 *   - keepdims：INT(2) 属性，按 (i == 1) 归一为 bool，默认 true；type 不符按缺失处理；
 *     属性存在但缺 "i" 键（proto3 零值省略）→ 0 → false，不落回默认 true；
 *     写出属性键名为 "keepdim"（无 s，与 ReduceMax/ReduceMean 等的 "keep_dims" 不同）；
 *   - noop_with_empty_axes：仅当 INT(2) 且取值 == 1 时打**告警**（不失败），且**从不写出**
 *     该属性（迁移前无 SetAttr）；
 *   - p：与属性无关，固定写 p=1.0（float，ReduceL1 的范数阶数）；
 *   - 迁移前不写 name/original_type、不做 DynamicInputRegister/DynamicOutputRegister；
 *   - 失败分支：非法 attribute JSON、属性项结构非法（"ints" 非数组等）→ FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_reduceL1_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/reduceL1_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axes=[1]、keepdims=1 → axes 列表、keepdim=true、p=1.0
TEST(OnnxReduceL1PluginTest, ParseAxesKeepdimAndP)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"keepdims","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::SUCCESS);

    std::vector<int32_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes.size(), 1U);
    EXPECT_EQ(axes[0], 1);

    bool keepdim = false;
    EXPECT_EQ(op_dest.GetAttr("keepdim", keepdim), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keepdim);

    float p = 0.0f;
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(p, 1.0f);

    // LpNormV2 的属性解析不写 name / original_type（与 ReduceMax 等算子不同）
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", name), ge::GRAPH_FAILED);
}

// 场景1：多元素 axes（含负值原样透传）+ keepdims=0 → keepdim=false
TEST(OnnxReduceL1PluginTest, ParseMultiAxesAndKeepdimFalse)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[0,-1]},{"name":"keepdims","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::SUCCESS);

    std::vector<int32_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes.size(), 2U);
    EXPECT_EQ(axes[0], 0);
    EXPECT_EQ(axes[1], -1);

    bool keepdim = true;
    EXPECT_EQ(op_dest.GetAttr("keepdim", keepdim), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keepdim);
}

// 场景2：属性缺失——attribute 数组为空 / 无 attribute 键 → 空 axes、keepdim 默认 true、p 仍为 1.0
TEST(OnnxReduceL1PluginTest, UseDefaultsWhenAttributesMissing)
{
    ge::Operator op_dest_empty = CreateOperator("reduceL1");
    EXPECT_EQ(domi::ParseParamsReduceL1(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty), domi::SUCCESS);
    std::vector<int32_t> axes_empty = {9};
    EXPECT_EQ(op_dest_empty.GetAttr("axes", axes_empty), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(axes_empty.empty());
    bool keepdim_empty = false;
    EXPECT_EQ(op_dest_empty.GetAttr("keepdim", keepdim_empty), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keepdim_empty);

    ge::Operator op_dest_no_key = CreateOperator("reduceL1");
    EXPECT_EQ(domi::ParseParamsReduceL1(CreateOperator("src"), op_dest_no_key), domi::SUCCESS);
    std::vector<int32_t> axes_no_key = {9};
    EXPECT_EQ(op_dest_no_key.GetAttr("axes", axes_no_key), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(axes_no_key.empty());
    float p = 0.0f;
    EXPECT_EQ(op_dest_no_key.GetAttr("p", p), ge::GRAPH_SUCCESS);
    EXPECT_FLOAT_EQ(p, 1.0f);
}

// 场景4：proto3 省略零值——keepdims 属性存在但缺 "i" 键 → 0 → (0 == 1) 为 false（不落回默认 true）
TEST(OnnxReduceL1PluginTest, ParseKeepdimFalseWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keepdims","type":2}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::SUCCESS);

    bool keepdim = true;
    EXPECT_EQ(op_dest.GetAttr("keepdim", keepdim), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(keepdim);
}

// 场景4：type 与声明不符——axes 误标为 INT(2)（即使带 "ints" 数据键也按缺失处理，type 是唯一判据）
// → 空列表；keepdims 误标为 INTS(7)（即使带 "i" 数值键）→ 按缺失处理，保持默认 true
TEST(OnnxReduceL1PluginTest, IgnoreAttrsWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":2,"ints":[7]},{"name":"keepdims","type":7,"i":0}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::SUCCESS);

    std::vector<int32_t> axes = {9};
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(axes.empty());

    bool keepdim = false;
    EXPECT_EQ(op_dest.GetAttr("keepdim", keepdim), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(keepdim);
}

// 场景4：同名 axes 属性出现多次 → 迁移前逐个累加（后者不覆盖前者）；空 ints 数组不产生元素
TEST(OnnxReduceL1PluginTest, ParseDuplicateAxesAccumulate)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"axes","type":7,"ints":[]},
                         {"name":"axes","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::SUCCESS);

    std::vector<int32_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes.size(), 2U);
    EXPECT_EQ(axes[0], 1);
    EXPECT_EQ(axes[1], 2);
}

// 场景4：opset 8~12 的 noop_with_empty_axes 仅告警不失败，且该属性从不写出
TEST(OnnxReduceL1PluginTest, ParseNoopWithEmptyAxesIsWarnOnlyAndNotWritten)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"noop_with_empty_axes","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::SUCCESS);

    std::vector<int32_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes.size(), 1U);

    int32_t noop = 5;
    EXPECT_EQ(op_dest.GetAttr("noop_with_empty_axes", noop), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支），且不写任何属性
TEST(OnnxReduceL1PluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::FAILED);

    std::vector<int32_t> axes;
    bool keepdim = true;
    float p = 0.0f;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("keepdim", keepdim), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("p", p), ge::GRAPH_FAILED);
}

// 场景3/场景4：属性项结构非法（"ints" 非数组）→ FAILED，不写任何属性
TEST(OnnxReduceL1PluginTest, ReturnFailedWhenIntsFieldIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":5}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::FAILED);

    std::vector<int32_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景4：axes 元素超出 INT32 范围（如 2^32 不可截断为 0）→ FAILED
TEST(OnnxReduceL1PluginTest, ReturnFailedWhenAxisExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest = CreateOperator("reduceL1");

    EXPECT_EQ(domi::ParseParamsReduceL1(op_src, op_dest), domi::FAILED);
    std::vector<int32_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}
