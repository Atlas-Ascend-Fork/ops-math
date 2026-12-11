/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// dtype 缺省时由拆图阶段继承输入类型；显式属性遵循 ONNX 整数编码。
#include <gtest/gtest.h>

#include <string>

#include "../../../src/framework/eyelike_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——dtype=7（INT64）、k=-1 按原值写入
TEST(OnnxEyeLikePluginTest, ParseDtypeAndK)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":7},{"name":"k","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    int32_t k = 0;
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 7);
    EXPECT_EQ(k, -1);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::11::EyeLike");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景4：proto3 省略零值——dtype 属性存在但缺 "i" 键 → 0（不继承输入类型）
TEST(OnnxEyeLikePluginTest, ParseDtypeZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 0);
}

// 场景4：proto3 省略零值——k 属性存在但缺 "i" 键 → 0（与默认值一致）
TEST(OnnxEyeLikePluginTest, ParseKZeroWhenIFieldMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t k = -1;
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(k, 0);
}

// 场景1：正常解析——k=0（显式写出零值 INT 属性）
TEST(OnnxEyeLikePluginTest, ParseExplicitZeroK)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t k = -1;
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(k, 0);
}

// 场景2：attribute 数组为空 → dtype/k 均缺失 → dtype 保持缺省、k=0
TEST(OnnxEyeLikePluginTest, UseDefaultDtypeAndKWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    int32_t k = -1;
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(k, 0);
}

// 场景2：无 "attribute" 键 → 默认值 + SUCCESS
TEST(OnnxEyeLikePluginTest, UseDefaultDtypeAndKWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    int32_t k = -1;
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(k, 0);
}

// 场景4：无关属性一律忽略（迁移前只匹配 dtype/k 两个名字）
TEST(OnnxEyeLikePluginTest, IgnoreUnrelatedAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"other","type":2,"i":5},{"name":"axes","type":7,"ints":[1]}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
}

// 场景4：同名属性出现多次 → 后者覆盖前者（迁移前无 break）
TEST(OnnxEyeLikePluginTest, ParseDuplicateAttributesLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":1},{"name":"dtype","type":2,"i":7},)"
        R"({"name":"k","type":2,"i":1},{"name":"k","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    int32_t k = 0;
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dtype, 7);
    EXPECT_EQ(k, 2);
}

// 场景4：k 的 type 与声明不符（误标为 STRING）→ 迁移前 attr.i() 取零值 → k=0（与默认值一致）
TEST(OnnxEyeLikePluginTest, IgnoreKWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":3,"s":"2"}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t k = -1;
    EXPECT_EQ(op_dest.GetAttr("k", k), ge::GRAPH_SUCCESS);
    EXPECT_EQ(k, 0);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增失败分支），且不写任何属性
TEST(OnnxEyeLikePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::FAILED);

    int32_t dtype = -1;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("dtype", dtype), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3："i" 键非数字（JSON 结构非法，GE 不会产生）→ FAILED
TEST(OnnxEyeLikePluginTest, ReturnFailedWhenIFieldNotNumber)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":"3"}]})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::FAILED);
}

// 场景4："attribute" 键存在但值不是数组（GE 不会产生）→ 视作无属性 → 默认值 + SUCCESS
TEST(OnnxEyeLikePluginTest, IgnoreNonArrayAttributeValue)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{}})");
    ge::Operator op_dest = CreateOperator("eyelike");

    EXPECT_EQ(domi::ParseParamsEyeLike(op_src, op_dest), domi::SUCCESS);

    int32_t dtype = -1;
    EXPECT_NE(op_dest.GetAttr("dtype", dtype), ge::GRAPH_SUCCESS);
}

namespace {
void ExpectEyeLikeOutput(const char* attrs, ge::DataType inputType, ge::DataType expectedType)
{
    auto dest = CreateOperator("eyelike");
    ASSERT_EQ(domi::ParseParamsEyeLike(CreateSourceOperator(attrs), dest), domi::SUCCESS);
    ASSERT_EQ(dest.UpdateInputDesc(0U, ge::TensorDesc(ge::Shape({2, 3}), ge::FORMAT_ND, inputType)), ge::GRAPH_SUCCESS);
    ge::Graph graph("eyelike_test");
    ASSERT_EQ(domi::ParseOpToGraphEyeLike(dest, graph), domi::SUCCESS);
    for (auto& node : graph.GetDirectNode()) {
        ge::AscendString type;
        ASSERT_EQ(node.GetType(type), ge::GRAPH_SUCCESS);
        if (type != ge::AscendString("NetOutput")) {
            continue;
        }
        ASSERT_EQ(node.GetInputsSize(), 1U);
        const auto producer = node.GetInDataNodesAndPortIndexs(0);
        ASSERT_NE(producer.first, nullptr);
        ASSERT_EQ(producer.second, 0);
        ASSERT_EQ(producer.first->GetType(type), ge::GRAPH_SUCCESS);
        ASSERT_EQ(type, ge::AscendString("MatrixDiagV2"));
        ge::TensorDesc output;
        ASSERT_EQ(producer.first->GetOutputDesc(producer.second, output), ge::GRAPH_SUCCESS);
        EXPECT_EQ(output.GetDataType(), expectedType);
        // 对角线和 padding 必须都转换为输出类型，避免仅修正输出描述符而数据类型仍不匹配。
        for (int port : {0, 4}) {
            auto cast = producer.first->GetInDataNodesAndPortIndexs(port).first;
            ASSERT_NE(cast, nullptr);
            int64_t target = -1;
            ASSERT_EQ(cast->GetAttr(ge::AscendString("dst_type"), target), ge::GRAPH_SUCCESS);
            EXPECT_EQ(target, expectedType);
        }
        return;
    }
    FAIL() << "Missing EyeLike output node";
}
} // namespace

TEST(OnnxEyeLikePluginTest, InheritInt32OutputWhenDtypeOmitted)
{
    ExpectEyeLikeOutput("{}", ge::DT_INT32, ge::DT_INT32);
}

TEST(OnnxEyeLikePluginTest, InheritFloat16OutputWhenDtypeOmitted)
{
    ExpectEyeLikeOutput("{}", ge::DT_FLOAT16, ge::DT_FLOAT16);
}

TEST(OnnxEyeLikePluginTest, ExplicitDtypeOverridesInputType)
{
    ExpectEyeLikeOutput(R"({"attribute":[{"name":"dtype","type":2,"i":7}]})", ge::DT_FLOAT16, ge::DT_INT64);
}

TEST(OnnxEyeLikePluginTest, RejectUndefinedInputWhenDtypeOmitted)
{
    auto dest = CreateOperator("eyelike");
    ASSERT_EQ(domi::ParseParamsEyeLike(CreateSourceOperator("{}"), dest), domi::SUCCESS);
    ASSERT_EQ(dest.UpdateInputDesc(0U, ge::TensorDesc(ge::Shape({2, 3}), ge::FORMAT_ND, ge::DT_UNDEFINED)),
              ge::GRAPH_SUCCESS);
    ge::Graph graph("undefined_eyelike");
    EXPECT_EQ(domi::ParseOpToGraphEyeLike(dest, graph), domi::FAILED);
}

TEST(OnnxEyeLikePluginTest, ReturnFailedWhenKExceedsInt32Range)
{
    auto dest = CreateOperator("eyelike");
    EXPECT_EQ(
        domi::ParseParamsEyeLike(CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":4294967296}]})"), dest),
        domi::FAILED);
    int32_t k = -1;
    EXPECT_EQ(dest.GetAttr("k", k), ge::GRAPH_FAILED);
}
