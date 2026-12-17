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
 * 用例说明：TopK onnx 插件 protobuf 解耦迁移的行为契约（同一插件文件注册两个算子）。
 * 插件文件 math/topk/framework/topk_onnx_plugin.cpp，期望两个解析函数保持迁移前函数名与签名
 * domi::ParseParamsTopK / domi::ParseParamsTopKV9(const ge::Operator&, ge::Operator&)：
 *
 * 一、ParseParamsTopK（PartitionedCall，OriginOpType ai.onnx::10~18::TopK；k 是输入不是属性）
 *   - sorted / largest（INT，type=2，默认 true）：static_cast<bool>(attr.i())——
 *     任意非 0 值（含 2 / -1）都为 true，0 为 false；i 键缺省（proto3 省略 0）按 0 → false；
 *     type 非 INT → 忽略、保持默认；
 *   - axis（INT，type=2，默认 -1）：i 键缺省按 0（覆盖默认 -1）；负值原值透传；
 *   - 多个同名属性后者覆盖前者（无 break）；
 *   - 恒定写出 name（op_src 名称，迁移前为 node->name()）、sorted(bool)、dim(int，键名是 dim)、
 *     largest(bool)，恒返回 SUCCESS；
 *   - 非法 attribute JSON → FAILED。
 *
 * 二、ParseParamsTopKV9（PartitionedCall，OriginOpType ai.onnx::8/9::TopK；k 是 INT 属性）
 *   - 头部固定动作：DynamicInputRegister("x", 输入个数)、DynamicOutputRegister("y", 输出个数)
 *     （迁移前 node->input_size()/output_size()，迁移后 GetInputsSize()/GetOutputsSize()；
 *     注册发生在属性解析之前，成功与失败路径均可经 GetDynamicInputNum/GetDynamicOutputNum
 *     观测到，UT 含挂载 2 输入/2 输出的用例）、SetAttr("original_type", "ai.onnx::9::TopK")；
 *   - k（INT，type=2）：初值 -1（int64）；命中即取值，i 键缺省按 0（**不是** -1）；
 *   - axis（INT，type=2）：默认 -1，i 键缺省按 0；k 与 axis 顺序无关；
 *   - **失败分支**：data == -1 → PARAM_INVALID（k 缺失，或 k 显式取值 -1，两者同判据），
 *     失败发生在写 k/dim/name 之前（original_type 已写出）；
 *   - 成功写出：k（校验 INT32 范围后以 int32_t 构造 4 字节 DT_INT32 标量张量，超范围返回 FAILED）、
 *     dim(int64，避免 2^32 等值截断为轴 0)、name(op_src 名称)；
 *   - 非法 attribute JSON → FAILED。
 *   - ParseOpToGraphTopKV9 拆图函数不在本次迁移范围，UT 不覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/topk/tests/ut/framework/test_topk_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>

#include "../../../framework/topk_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, const std::string& name = "src")
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt32Attr(const ge::Operator& op, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectBoolAttr(const ge::Operator& op, const char* name, bool expect)
{
    bool value = !expect;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

// 校验 INT32 范围后按 int32_t 构造 4 字节 DT_INT32 标量张量
void ExpectScalarKAttr(const ge::Operator& op, int32_t expect)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr("k", tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    ASSERT_EQ(tensor.GetSize(), sizeof(int32_t));
    ASSERT_NE(tensor.GetData(), nullptr);
    int32_t actual = 0;
    std::memcpy(&actual, tensor.GetData(), sizeof(int32_t));
    EXPECT_EQ(actual, expect);
}

void ExpectNoAttrInt32(const ge::Operator& op, const char* name)
{
    int32_t value = 0;
    EXPECT_EQ(op.GetAttr(name, value), ge::GRAPH_FAILED);
}
} // namespace

// ===== 一、ParseParamsTopK（opset 10+）=====

// 场景1：正常解析——sorted=1、largest=0、axis=1 全部写入（注意 dim 键名）
TEST(OnnxTopKPluginTest, ParseSortedLargestAndAxis)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"sorted","type":2,"i":1},{"name":"largest","type":2,"i":0},)"
        R"({"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "sorted", true);
    ExpectBoolAttr(op_dest, "largest", false);
    ExpectInt32Attr(op_dest, "dim", 1);
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景4：sorted / largest 取 0 值（GE 省略零值 i 键）→ i 缺省按 0 → false（覆盖默认 true）
TEST(OnnxTopKPluginTest, ParseZeroValuesWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"sorted","type":2},{"name":"largest","type":2}]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "sorted", false);
    ExpectBoolAttr(op_dest, "largest", false);
}

// 场景4：axis=0（GE 省略零值 i 键）→ i 缺省按 0，覆盖默认 -1
TEST(OnnxTopKPluginTest, ParseAxisZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", 0);
}

// 场景2：attribute 为空数组 → 默认 sorted=true / largest=true / dim=-1
TEST(OnnxTopKPluginTest, UseDefaultsWhenAttributeEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "sorted", true);
    ExpectBoolAttr(op_dest, "largest", true);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景2：无 "attribute" 键 → 默认值，SUCCESS
TEST(OnnxTopKPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("topk_node");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "sorted", true);
    ExpectBoolAttr(op_dest, "largest", true);
    ExpectInt32Attr(op_dest, "dim", -1);
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "topk_node");
}

// 场景1：任意非 0 值（2 / -1）都按 static_cast<bool> 为 true
TEST(OnnxTopKPluginTest, ParseNonZeroIntAsTrue)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"sorted","type":2,"i":2},{"name":"largest","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "sorted", true);
    ExpectBoolAttr(op_dest, "largest", true);
}

// 场景4：type 非 INT（误标为 FLOAT/INTS）→ 忽略、保持默认；无关属性忽略
TEST(OnnxTopKPluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"sorted","type":1,"f":"0.0"},)"
                                               R"({"name":"largest","type":7,"ints":[0]},)"
                                               R"({"name":"axis","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectBoolAttr(op_dest, "sorted", true);
    ExpectBoolAttr(op_dest, "largest", true);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景4：同名 axis 属性重复——迁移前无 break，后者覆盖前者
TEST(OnnxTopKPluginTest, LastDuplicateAxisWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":2},{"name":"axis","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景3：非法 attribute JSON → FAILED（TopK 分支）
TEST(OnnxTopKPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("topk");

    EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::FAILED);
    ExpectNoAttrInt32(op_dest, "dim");
}

// ===== 二、ParseParamsTopKV9（opset 8/9，k 是属性）=====

// 场景1：正常解析——k=3、axis=0 → 写 k 张量（DT_INT32/8 字节）、dim=0、name；original_type 恒定
TEST(OnnxTopKPluginTest, ParseKV9KAndAxisAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"k","type":2,"i":3},{"name":"axis","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::SUCCESS);
    ExpectScalarKAttr(op_dest, 3);
    ExpectInt32Attr(op_dest, "dim", 0);
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::9::TopK");
}

// 场景1：k 为非 -1 的负值（-2）——迁移前只按 data == -1 判失败，负值本身合法
TEST(OnnxTopKPluginTest, ParseKV9NegativeKOtherThanMinusOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::SUCCESS);
    ExpectScalarKAttr(op_dest, -2);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景2：axis 缺失 → dim 默认 -1；k=2 有效
TEST(OnnxTopKPluginTest, UseDefaultDimMinusOneWhenAxisMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::SUCCESS);
    ExpectScalarKAttr(op_dest, 2);
    ExpectInt32Attr(op_dest, "dim", -1);
}

// 场景1：头部注册按 op_src 的输入/输出个数——挂载 2 输入 / 2 输出 → "x"==2、"y"==2
TEST(OnnxTopKPluginTest, KV9RegistersCountsFromSourceOperator)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":2}]})");
    op_src.DynamicInputRegister("x", 2); // 已挂载 2 个输入 / 2 个输出
    op_src.DynamicOutputRegister("y", 2);
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 2);
}

// 场景4：k=0（GE 省略零值 i 键）→ i 缺省按 0（不是 -1）→ 不落 PARAM_INVALID，SUCCESS
TEST(OnnxTopKPluginTest, ParseKV9ZeroWhenKWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::SUCCESS);
    ExpectScalarKAttr(op_dest, 0);
}

// 场景3：k 缺失（无 attribute 键 / 空数组）→ PARAM_INVALID；k/dim/name 均未写，
// original_type 已在解析后、失败前写出
TEST(OnnxTopKPluginTest, ReturnParamInvalidWhenKMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::PARAM_INVALID);
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("k", tensor), ge::GRAPH_FAILED);
    ExpectNoAttrInt32(op_dest, "dim");
    std::string original_type;
    ASSERT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::9::TopK");
    // 头部注册在失败前已完成（裸 op_src → 计 0）
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景3：k 显式取值 -1——迁移前 data == -1 判据对"缺失"和"显式 -1"同样成立 → PARAM_INVALID
TEST(OnnxTopKPluginTest, ReturnParamInvalidWhenKMinusOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::PARAM_INVALID);
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("k", tensor), ge::GRAPH_FAILED);
}

// 场景4：k 的 type 非 INT（按缺失处理）→ data 保持 -1 → PARAM_INVALID
TEST(OnnxTopKPluginTest, ReturnParamInvalidWhenKTypeMismatch)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":1,"f":"3.0"}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::PARAM_INVALID);
}

// 场景3：非法 attribute JSON → FAILED（k 分支的独立异常分支）
TEST(OnnxTopKPluginTest, ReturnFailedWhenKV9AttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k",)");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::FAILED);
}

// 场景4：TopK (opset 10+) 与 TopKV9 的大 int64 axis（如 2^32）按 64 位原值保留，不得静默截断为轴 0
TEST(OnnxTopKPluginTest, PreservesInt64AxisWithoutTruncation)
{
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":4294967296}]})");
        ge::Operator op_dest = CreateOperator("topk");
        EXPECT_EQ(domi::ParseParamsTopK(op_src, op_dest), domi::SUCCESS);
        int64_t dim = 0;
        ASSERT_EQ(op_dest.GetAttr("dim", dim), ge::GRAPH_SUCCESS);
        EXPECT_EQ(dim, int64_t{4294967296LL});
    }
    {
        ge::Operator op_src = CreateSourceOperator(
            R"({"attribute":[{"name":"k","type":2,"i":3},{"name":"axis","type":2,"i":4294967296}]})");
        ge::Operator op_dest = CreateOperator("topk_v9");
        EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::SUCCESS);
        int64_t dim = 0;
        ASSERT_EQ(op_dest.GetAttr("dim", dim), ge::GRAPH_SUCCESS);
        EXPECT_EQ(dim, int64_t{4294967296LL});
    }
}

// 场景4：TopKV9 的 k 超出 INT32 范围（如 2^32+1 不可截断为 1）→ FAILED
TEST(OnnxTopKPluginTest, ReturnFailedWhenKV9KExceedsInt32Range)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"k","type":2,"i":4294967297}]})");
    ge::Operator op_dest = CreateOperator("topk_v9");

    EXPECT_EQ(domi::ParseParamsTopKV9(op_src, op_dest), domi::FAILED);
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("k", tensor), ge::GRAPH_FAILED);
}
