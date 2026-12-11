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
 * 用例说明：PhonySplit onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 common/src/framework/phony_split_onnx_plugin.cpp（注册算子名 "PhonySplit"，
 * OriginOpType ai.onnx::8~18::PhonySplit），期望迁移后的解析函数保持签名
 * domi::ParseParamsPhonySplit(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *
 *   - 初值：split_dim = {0}（int64 列表）、num_split = {node->output_size()} → 迁移后
 *     {op_src.GetOutputsSize()}、keep_output_offset = true（bool）；
 *   - split_dim / num_split（INTS，type=7）：命中且 ints 非空时**先 clear 再整表替换**；
 *     ints 为空数组或 ints 键缺省（proto3 省略空列表）时**不 clear、不追加**，
 *     即保持当前值（初值或前一个同名属性的结果）；
 *   - keep_output_offset（INT，type=2）：**只有显式取到 0 才置 false**（非 0 不做任何修改，
 *     属性缺失保持初值 true）；i 键缺省（GE 省略零值）按 0 → false；
 *   - type 非对应类型（INTS/INT）的属性按缺失处理，不失败；无关属性忽略；
 *   - 恒定写出：split_dim、num_split、keep_output_offset（bool）、original_type
 *     "ai.onnx::12::PhonySplit"（字符串）、DynamicOutputRegister("y", 输出个数)
 *     （注册结果由 UT 以 GetDynamicOutputNum("y") 断言）；
 *   - 本插件**无业务失败分支**：无 "attribute" 键 / 空数组 → SUCCESS + 初值；
 *   - 非法 attribute JSON → FAILED。
 *
 * 输出个数说明：迁移前取 node->output_size()，迁移后取 op_src.GetOutputsSize()；
 * 裸 op_src（未挂载输出）GetOutputsSize() 为 0，故 num_split 缺省时为 {0}；挂载 2 个输出时
 * num_split 初值为 {2} 且 DynamicOutputRegister("y", 2) 生效（均有独立用例断言）；
 * 真实多输出节点语义由 om 端整网行为覆盖（见 om/gen_model_phony_split.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * common/tests/ut/framework/test_phony_split_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/phony_split_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt64ListAttr(const ge::Operator& op, const char* name, const std::vector<int64_t>& expect)
{
    std::vector<int64_t> value;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectOriginalType(const ge::Operator& op)
{
    std::string original_type;
    ASSERT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::12::PhonySplit");
}
} // namespace

// 场景1：正常解析——split_dim=[1,2]、num_split=[3]，keep_output_offset 缺省保持 true
TEST(OnnxPhonySplitPluginTest, ParseSplitDimAndNumSplit)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"split_dim","type":7,"ints":[1,2]},{"name":"num_split","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{1, 2});
    ExpectInt64ListAttr(op_dest, "num_split", std::vector<int64_t>{3});
    ExpectBoolAttr(op_dest, "keep_output_offset", true);
    ExpectOriginalType(op_dest);
}

// 场景2：无 "attribute" 键——NULL 属性下 split_dim 取初值 {0}、num_split 取输出个数
// （裸 op_src 未挂载输出 → 0）、keep_output_offset 为 true
TEST(OnnxPhonySplitPluginTest, UseDefaultValuesWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{0});
    ExpectInt64ListAttr(op_dest, "num_split", std::vector<int64_t>{0});
    ExpectBoolAttr(op_dest, "keep_output_offset", true);
    ExpectOriginalType(op_dest);
}

// 场景2：op_src 挂载 2 个输出——num_split 初值取输出个数 {2}，并按输出个数注册动态输出 "y"
TEST(OnnxPhonySplitPluginTest, NumSplitDefaultsToOutputCount)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicOutputRegister("y", 2); // 已挂载 2 个输出
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{0});
    ExpectInt64ListAttr(op_dest, "num_split", std::vector<int64_t>{2});
    ExpectBoolAttr(op_dest, "keep_output_offset", true);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 2);
}

// 场景2：attribute 为空数组——与无 "attribute" 键同语义（仍写初值并 SUCCESS）
TEST(OnnxPhonySplitPluginTest, UseDefaultValuesWhenAttributeEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{0});
    ExpectInt64ListAttr(op_dest, "num_split", std::vector<int64_t>{0});
    ExpectBoolAttr(op_dest, "keep_output_offset", true);
}

// 场景1：负值列表原值透传（Split 的 num_split 允许 -1 语义由下游解释，插件不做校验）
TEST(OnnxPhonySplitPluginTest, ParseNegativeValues)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"split_dim","type":7,"ints":[-1]},{"name":"num_split","type":7,"ints":[-2,-3]}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{-1});
    ExpectInt64ListAttr(op_dest, "num_split", std::vector<int64_t>{-2, -3});
}

// 场景4：空 ints 列表**不清空**之前的值（迁移前 num==0 时既不 clear 也不追加），两个属性各自独立
TEST(OnnxPhonySplitPluginTest, ParseEmptyIntsKeepsCurrentValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"split_dim","type":7,"ints":[5]},)"
                                               R"({"name":"split_dim","type":7,"ints":[]},)"
                                               R"({"name":"num_split","type":7,"ints":[4]},)"
                                               R"({"name":"num_split","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{5});
    ExpectInt64ListAttr(op_dest, "num_split", std::vector<int64_t>{4});
}

// 场景4：同名 split_dim 非空属性重复——后者整体替换前者（先 clear 再 append）
TEST(OnnxPhonySplitPluginTest, ReplaceOnSecondNonEmptyAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"split_dim","type":7,"ints":[1]},)"
                                               R"({"name":"split_dim","type":7,"ints":[7,8]}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{7, 8});
}

// 场景1：keep_output_offset=0 → false（仅显式 0 生效）
TEST(OnnxPhonySplitPluginTest, ParseKeepOutputOffsetZeroBecomesFalse)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keep_output_offset","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "keep_output_offset", false);
}

// 场景1：keep_output_offset 为非 0 值（2 / -1）→ 保持 true（迁移前不做赋值）
TEST(OnnxPhonySplitPluginTest, ParseKeepOutputOffsetNonZeroStaysTrue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keep_output_offset","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "keep_output_offset", true);
}

// 场景4：keep_output_offset 取 0 值但 GE 省略 i 键 → 按 0 → false（不落回默认 true）
TEST(OnnxPhonySplitPluginTest, ParseKeepOutputOffsetZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"keep_output_offset","type":2}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "keep_output_offset", false);
}

// 场景4：type 不符（split_dim 误标 INT、keep_output_offset 误标 FLOAT）→ 按缺失处理，不失败；
// 无关属性忽略
TEST(OnnxPhonySplitPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"split_dim","type":2,"i":4},)"
                                               R"({"name":"keep_output_offset","type":1,"f":"0.0"},)"
                                               R"({"name":"other","type":7,"ints":[9,9]}]})");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::SUCCESS);
    ExpectInt64ListAttr(op_dest, "split_dim", std::vector<int64_t>{0});
    ExpectBoolAttr(op_dest, "keep_output_offset", true);
}

// 场景3：非法 attribute JSON → FAILED（本插件唯一非 SUCCESS 分支）
TEST(OnnxPhonySplitPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":)");
    ge::Operator op_dest = CreateOperator("phony_split");

    EXPECT_EQ(domi::ParseParamsPhonySplit(op_src, op_dest), domi::FAILED);
    std::vector<int64_t> value;
    EXPECT_EQ(op_dest.GetAttr("split_dim", value), ge::GRAPH_FAILED);
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
}
