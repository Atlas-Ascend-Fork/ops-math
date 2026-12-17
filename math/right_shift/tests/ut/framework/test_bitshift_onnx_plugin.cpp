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
 * 用例说明：BitShift onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/right_shift/framework/bitshift_onnx_plugin.cpp（OriginOpType：
 * ai.onnx::11..18::BitShift，PartitionedCall），期望迁移后保持函数名
 * domi::ParseParamsBitShift(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - direction：仅 name=="direction" 且 type==STRING(3) 的属性被采纳，取 "s" 字段；
 *   - **fail-fast 必选校验**：无 "attribute" 键 / attribute 数组为空 / "attribute" 非数组 /
 *     direction 缺失 / direction 为空串（含 proto3 省略空串 "s" 键）→ 立即 FAILED，不写 name/direction；
 *   - **严格白名单失败分支**：遍历中遇到任何不满足上述条件的属性（属性名不是 direction /
 *     type 不是 STRING / 混入无关属性）→ 立即 FAILED；失败时 name 与 direction 尚未写出，
 *     但 original_type 与动态输入 "x"(2) / 动态输出 "y"(1) 注册已生效（迁移前同样如此）；
 *   - 迁移后新增失败分支：非法 attribute JSON / "s" 键非字符串 → FAILED。
 *   - 成功时写 name（迁移前取 ONNX 节点名 node->name()，迁移后取 op_src 名称）与
 *     original_type="ai.onnx::11::BitShift"。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/right_shift/tests/ut/framework/test_bitshift_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/bitshift_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——direction=RIGHT（属性名 + STRING 类型 + s 字段）
TEST(OnnxBitShiftPluginTest, ParseDirectionRight)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":"RIGHT"}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::SUCCESS);

    std::string direction;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "RIGHT");

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::BitShift");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景1：正常解析——direction=LEFT（合法值原样透传，无枚举校验）
TEST(OnnxBitShiftPluginTest, ParseDirectionLeft)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":"LEFT"}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::SUCCESS);

    std::string direction;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_SUCCESS);
    EXPECT_EQ(direction, "LEFT");
}

// 场景4：proto3 省略空串 "s" 键 → direction 为空 → fail-fast 返回 FAILED，且不写 name/direction
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenDirectionMissingSKey)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：显式空串 direction="" → fail-fast 返回 FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenDirectionIsEmptyString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":""}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景2/3：attribute 数组为空 → direction 缺失 → fail-fast 返回 FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::BitShift");
}

// 场景2/3：无 "attribute" 键 → direction 缺失 → fail-fast 返回 FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：混入无关属性 → 严格白名单失败 → FAILED；name/direction 未写，original_type 已写
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenOtherAttributePresent)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"other","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::BitShift");
}

// 场景3：direction 属性存在但 type 不是 STRING（误标为 INT）→ 白名单不命中 → FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenDirectionTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);
}

// 场景3：direction 合法但后面还跟着无关属性 → 遍历到第二个属性即 FAILED（迁移前逐属性严格校验）
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenDirectionFollowedByOtherAttribute)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":3,"s":"RIGHT"},{"name":"other","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
}

// 场景4："attribute" 键存在但值不是数组（GE 不会产生）→ 视作无属性 → direction 缺失 → FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenNonArrayAttributeValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":5})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景4：重复 direction（即使末项为空串）→ 拒绝重复属性，fail-fast 返回 FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenDuplicateDirectionBecomesEmpty)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":3,"s":"RIGHT"},{"name":"direction","type":3,"s":""}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
}

// 场景4：重复非空 direction（LEFT + RIGHT）→ 拒绝顺序敏感的重复属性，返回 FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenDuplicateDirectionConflict)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"direction","type":3,"s":"LEFT"},{"name":"direction","type":3,"s":"RIGHT"}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);

    std::string direction;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("direction", direction), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支）
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);
}

// 场景3："s" 键非字符串（JSON 结构非法，GE 不会产生）→ FAILED
TEST(OnnxBitShiftPluginTest, ReturnFailedWhenSFieldNotString)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"direction","type":3,"s":5}]})");
    ge::Operator op_dest = CreateOperator("bitshift");

    EXPECT_EQ(domi::ParseParamsBitShift(op_src, op_dest), domi::FAILED);
}
