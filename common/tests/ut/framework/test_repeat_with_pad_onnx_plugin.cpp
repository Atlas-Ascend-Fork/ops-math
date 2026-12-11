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
 * 用例说明：RepeatWithPad onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/repeat_with_pad_onnx_plugin.cpp
 * （OriginOpType ai.onnx::8..18::RepeatWithPad，自定义算子）。期望迁移后保持函数名与拼写
 * domi::parseParamsRepeatWithPad(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - capacity：实例默认 0（TBE op 侧为 REQUIRED 属性，插件侧缺失即 0、不报错）；
 *   - axis：实例默认 0（插件迁移前即 0，不采用 TBE op 侧默认 -1；不做 0/1 归一、负值透传）；
 *   - **只按属性名匹配、无 type 校验**（if (attr.name() == "axis") { axis = attr.i(); }）：
 *     非 INT 属性经 attr.i() 取 protobuf 零值 0；proto3 省略零值（"i" 键缺失）同样取 0；
 *   - 两个属性各自独立 if（非 else if），无关属性忽略，同名属性后者覆盖前者（无 break）；
 *   - 成功时**只写 capacity(int) 与 axis(int)**：迁移前未写 name / original_type，
 *     迁移后同样不得新增（本 UT 显式断言这两个键不存在）；
 *   - 迁移后新增失败分支：非法 attribute JSON / "i" 键非数字 → FAILED，且不写任何属性。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_repeat_with_pad_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/repeat_with_pad_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前未写、迁移后也不得新增的两个键
void ExpectNoNameOrOriginalType(const ge::Operator& op_dest)
{
    std::string value;
    EXPECT_EQ(op_dest.GetAttr("name", value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——capacity=16、axis=1（仅写这两个属性，int32）
TEST(OnnxRepeatWithPadPluginTest, ParseCapacityAndAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"capacity","type":2,"i":16},{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = -1;
    int32_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 16);
    EXPECT_EQ(axis, 1);
    ExpectNoNameOrOriginalType(op_dest);
}

// 场景1：负值透传——axis=-1、capacity=-4 均按原值写入（迁移前不做合法性校验）
TEST(OnnxRepeatWithPadPluginTest, ParseNegativeAxisAndCapacity)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"capacity","type":2,"i":-4},{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = 0;
    int32_t axis = 0;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, -4);
    EXPECT_EQ(axis, -1);
}

// 场景2：attribute 数组为空 → capacity=0、axis=0（插件侧默认值，缺失不报错）
TEST(OnnxRepeatWithPadPluginTest, UseDefaultsWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = -1;
    int32_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 0);
    EXPECT_EQ(axis, 0);
}

// 场景2：无 "attribute" 键 → 默认值 0/0 + SUCCESS
TEST(OnnxRepeatWithPadPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = -1;
    int32_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 0);
    EXPECT_EQ(axis, 0);
    ExpectNoNameOrOriginalType(op_dest);
}

// 场景4：proto3 省略零值——capacity 属性在但缺 "i" 键 → 0；axis 同理
TEST(OnnxRepeatWithPadPluginTest, TakeZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"capacity","type":2},{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = -1;
    int32_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 0);
    EXPECT_EQ(axis, 0);
}

// 场景4：type 与声明不符（capacity 误标 FLOAT）→ 迁移前 attr.i() 取零值 0（不回落到别的值）
TEST(OnnxRepeatWithPadPluginTest, TakeZeroWhenCapacityTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"capacity","type":1,"f":"8.0"}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 0);
}

// 场景4：同名属性多次出现 → 后者覆盖前者（迁移前循环无 break）
TEST(OnnxRepeatWithPadPluginTest, LastDuplicateAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"capacity","type":2,"i":4},{"name":"capacity","type":2,"i":8},)"
        R"({"name":"axis","type":2,"i":0},{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = 0;
    int32_t axis = 0;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 8);
    EXPECT_EQ(axis, 1);
}

// 场景4：无关属性忽略（如 repeats/pad_value 为输入而非属性；"axes" 不得被当作 axis）
TEST(OnnxRepeatWithPadPluginTest, IgnoreUnrelatedAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":2,"i":1},{"name":"pad_value","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);

    int32_t capacity = -1;
    int32_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(capacity, 0);
    EXPECT_EQ(axis, 0);
}

// 场景3：非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxRepeatWithPadPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{\"attribute\":");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::FAILED);

    int32_t capacity = -1;
    int32_t axis = -1;
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_FAILED);
}

// 场景4：大 int64 axis / capacity 按 64 位原值保留，不得截断
TEST(OnnxRepeatWithPadPluginTest, PreservesInt64AxisAndCapacityWithoutTruncation)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":4294967296},{"name":"capacity","type":2,"i":4294967298}]})");
    ge::Operator op_dest = CreateOperator("repeatwithpad");

    EXPECT_EQ(domi::parseParamsRepeatWithPad(op_src, op_dest), domi::SUCCESS);
    int64_t axis = 0;
    int64_t capacity = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", axis), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("capacity", capacity), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axis, int64_t{4294967296LL});
    EXPECT_EQ(capacity, int64_t{4294967298LL});
}
