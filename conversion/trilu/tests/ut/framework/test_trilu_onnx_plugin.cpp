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
 * 用例说明：Trilu onnx 插件 protobuf 解耦迁移与结构化错误码契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsTrilu(const ge::Operator&, ge::Operator&)，
 * 并对齐以下语义：
 *   - upper（INT，type=2，带 type 校验）→ op_dest 属性 upper（int32_t）；
 *   - 默认值 1（`int upper = 1`）：属性缺失 / 无 "attribute" 键 / attribute 数组为空 /
 *     type 与 INT 不符 → 保持 1；
 *   - i 键缺省（proto3 省略零值 0）→ 按 0 处理（不得落回默认值 1）；
 *   - 取值在 INT32 范围内原样透传（如 2、-1），超出 INT32 范围返回 FAILED；
 *   - 输入个数取自 GetMathOnnxInputCount(op_src)，仅支持 1（x）或 2（x、k）个输入；
 *     0 个或 >=3 个输入以 EZ0026 首报并返回 FAILED（不写入输出属性或注册端口）；
 *   - 其余输出属性：name（取自 op_src 名称）、original_type="ai.onnx::14::Trilu"、
 *     动态输入 "x"(input_num) 与动态输出 "y"(1)；
 *   - 非法 attribute JSON → FAILED，且失败发生在写任何属性之前；
 *   - 同名属性出现多次时后者覆盖前者。
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <string>

#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "../../../framework/trilu_onnx_plugin.cpp"

namespace {
constexpr const char* TRILU_OP_TYPE = "trilu";
constexpr const char* TRILU_NODE_NAME = "trilu_node";
constexpr const char* TRILU_GRAPH_NAME = "trilu_graph";

ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// DynamicInputRegister("x", input_num) 计入 GetInputsSize()，默认挂载 1 个合法输入。
ge::Operator CreateSourceOperatorWithInputs(const std::string& attrs, size_t input_num)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    if (input_num > 0) {
        op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    }
    return op_src;
}

ge::Operator CreateSourceOperator(const std::string& attrs) { return CreateSourceOperatorWithInputs(attrs, 1); }

void ExpectNameAndOriginalType(const ge::Operator& op)
{
    std::string name;
    std::string original_type;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::14::Trilu");
}

int32_t GetUpperAttr(const ge::Operator& op)
{
    int32_t upper = -99;
    EXPECT_EQ(op.GetAttr("upper", upper), ge::GRAPH_SUCCESS);
    return upper;
}

// 断言 ParseParamsTrilu 失败、未写入输出属性且 ErrorManager 恰好产生一条指定错误码的首报。
void ExpectParseError(const ge::Operator& op_src, const char* error_code)
{
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();

    ge::Operator op_dest = CreateOperator("trilu");
    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::FAILED);

    const auto reports = errors.GetRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    EXPECT_EQ(reports[0].error_id, error_code);

    int32_t upper = 1;
    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("upper", upper), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetInputsSize(), 0U);
    EXPECT_EQ(op_dest.GetOutputsSize(), 0U);
}
} // namespace

// 场景1：单输入正常解析——upper=1 写入 upper 属性，同时写 name/original_type 与输入输出注册
TEST(OnnxTriluPluginTest, ParseUpperAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 1);
    ExpectNameAndOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：双输入（x 与 k）正常解析——显式 upper=0 正确转写并注册 2 个输入
TEST(OnnxTriluPluginTest, ParseTwoInputsWithUpperZero)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[{"name":"upper","type":2,"i":0}]})", 2);
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 0);
    ExpectNameAndOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：upper=0（下三角）——显式 i=0 原样写入
TEST(OnnxTriluPluginTest, ParseUpperZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 0);
}

// 场景4：负值原样透传（不做 0/1 归一化）
TEST(OnnxTriluPluginTest, ParseNegativeUpperPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), -1);
}

// 场景4：正值（2）原样透传，不归一化为 1
TEST(OnnxTriluPluginTest, ParseUpperTwoPassthrough)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 2);
}

// 场景2：upper 缺失（无 "attribute" 键 / attribute 数组为空）→ 默认值 1 + SUCCESS
TEST(OnnxTriluPluginTest, UseDefaultUpperWhenMissing)
{
    ge::Operator op_dest_empty = CreateOperator("trilu");
    EXPECT_EQ(domi::ParseParamsTrilu(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest_empty), 1);

    ge::Operator op_src_no_key = CreateOperator("src");
    op_src_no_key.DynamicInputRegister("x", 1);
    ge::Operator op_dest_no_key = CreateOperator("trilu");
    EXPECT_EQ(domi::ParseParamsTrilu(op_src_no_key, op_dest_no_key), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest_no_key), 1);
}

// 场景4：proto3 省略零值——upper 属性存在但 i 键缺省 → 取 0（不得落回默认值 1）
TEST(OnnxTriluPluginTest, ParseUpperZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":2}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 0);
}

// 场景4：upper 的 type 不是 INT（误标为 FLOAT，f 以字符串承载）→ 按缺失处理，保持默认值 1
TEST(OnnxTriluPluginTest, IgnoreUpperWithMismatchedFloatType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 1);
}

// 场景1+4：无关属性忽略，同名 upper 出现两次时后者覆盖前者
TEST(OnnxTriluPluginTest, IgnoreUnrelatedAttributesAndLastDuplicateWins)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"other","type":6,"floats":[0.1,0.2]},)"
                                               R"({"name":"upper","type":2,"i":1},{"name":"upper","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(GetUpperAttr(op_dest), 0);
}

// 场景3：0 个输入——非法输入数，以 EZ0026 唯一首报并返回 FAILED
TEST(OnnxTriluPluginTest, ZeroInputsReportsEz0026)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[{"name":"upper","type":2,"i":1}]})", 0);
    ExpectParseError(op_src, "EZ0026");
}

// 场景3：3 个输入——超出 Trilu 支持的 1~2 输入范围，以 EZ0026 唯一首报并返回 FAILED
TEST(OnnxTriluPluginTest, ThreeInputsReportsEz0026)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(R"({"attribute":[{"name":"upper","type":2,"i":1}]})", 3);
    ExpectParseError(op_src, "EZ0026");
}

// 场景3：非法 attribute JSON → FAILED，且失败发生在写 upper/name/original_type 之前
TEST(OnnxTriluPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::FAILED);

    int32_t upper = 1;
    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("upper", upper), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
}

// 场景4：upper 超出 INT32 范围（如 2^32 不可截断为 0）→ FAILED
TEST(OnnxTriluPluginTest, ReturnFailedWhenUpperExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"upper","type":2,"i":4294967296}]})");
    ge::Operator op_dest = CreateOperator("trilu");

    EXPECT_EQ(domi::ParseParamsTrilu(op_src, op_dest), domi::FAILED);
    int32_t upper = 1;
    EXPECT_EQ(op_dest.GetAttr("upper", upper), ge::GRAPH_FAILED);
}

TEST(OnnxTriluPluginTest, ParseOpToGraphSingleInput)
{
    ge::Operator opDest = CreateOperator(TRILU_OP_TYPE);
    opDest.SetAttr("name", ge::AscendString(TRILU_NODE_NAME));
    opDest.SetAttr("upper", 1);
    opDest.DynamicInputRegister("x", 1);
    ge::Graph graph(TRILU_GRAPH_NAME);
    EXPECT_EQ(domi::ParseOpToGraphTrilu(opDest, graph), domi::SUCCESS);
}

TEST(OnnxTriluPluginTest, ParseOpToGraphTwoInputs)
{
    ge::Operator opDest = CreateOperator(TRILU_OP_TYPE);
    opDest.SetAttr("name", ge::AscendString(TRILU_NODE_NAME));
    opDest.SetAttr("upper", 0);
    opDest.DynamicInputRegister("x", 2);
    ge::Graph graph(TRILU_GRAPH_NAME);
    EXPECT_EQ(domi::ParseOpToGraphTrilu(opDest, graph), domi::SUCCESS);
}

TEST(OnnxTriluPluginTest, ParseOpToGraphInvalidInputCount)
{
    ge::Operator opDest = CreateOperator(TRILU_OP_TYPE);
    opDest.SetAttr("name", ge::AscendString(TRILU_NODE_NAME));
    opDest.SetAttr("upper", 1);
    opDest.DynamicInputRegister("x", 3);
    ge::Graph graph(TRILU_GRAPH_NAME);
    EXPECT_EQ(domi::ParseOpToGraphTrilu(opDest, graph), domi::FAILED);
}

TEST(OnnxTriluPluginTest, ParseOpToGraphMissingName)
{
    ge::Operator opDest = CreateOperator(TRILU_OP_TYPE);
    opDest.SetAttr("upper", 1);
    opDest.DynamicInputRegister("x", 1);
    ge::Graph graph(TRILU_GRAPH_NAME);
    EXPECT_EQ(domi::ParseOpToGraphTrilu(opDest, graph), domi::FAILED);
}
