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
 * 用例说明：Cast onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsCast(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - 属性 to（INT，取 attr.i()）经 onnx→om dtype 映射后写入 op_dest 属性 dst_type（int32_t）；
 *   - to 缺失（无 attribute 键、attribute 数组为空、或数组中无 to）：返回 FAILED；
 *   - to 取值不在 onnx→om dtype 映射表内（不支持 dtype，含 GE 省略零值 i 字段的 to=0）：
 *     返回 FAILED，不写 dst_type；
 *   - 多个 to 属性时以第一个为准（迁移前 break 语义）；
 *   - 无关属性一律忽略（迁移前循环只认 name=="to"，其余属性不影响解析）；
 *   - 非法 attribute JSON / i 字段类型不匹配：返回 FAILED。
 * 注意：迁移前实现经 GetOmDtypeFromOnnxDtype(-1) 判失败；迁移后若复用
 * math_onnx_plugin_util.h 的同名函数，其"未命中"返回值为 ge::DT_UNDEFINED，
 * 失败判断必须与之对应（判 DT_UNDEFINED 而非 -1），否则不支持 dtype 用例会失败。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/cast/tests/ut/framework/test_cast_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "../../../framework/cast_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——to=10(ONNX FLOAT16) 映射为 om DT_FLOAT16 写入 dst_type
TEST(OnnxCastPluginTest, ParseToFloat16)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"to","type":2,"i":10}]})");
    ge::Operator op_dest = CreateOperator("cast");
    int32_t dst_type = -1;

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, static_cast<int32_t>(ge::DT_FLOAT16));
}

// 场景1：正常解析——to=7(ONNX INT64) 映射为 om DT_INT64
TEST(OnnxCastPluginTest, ParseToInt64)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"to","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("cast");
    int32_t dst_type = -1;

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, static_cast<int32_t>(ge::DT_INT64));
}

// 场景1：正常解析——多个 to 属性时取第一个（迁移前 break 语义）
TEST(OnnxCastPluginTest, FirstToAttributeWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"to","type":2,"i":10},{"name":"to","type":2,"i":7}]})");
    ge::Operator op_dest = CreateOperator("cast");
    int32_t dst_type = -1;

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, static_cast<int32_t>(ge::DT_FLOAT16));
}

// 场景1：无关属性不影响解析——未知/非 to 属性被忽略，to 仍正常生效
TEST(OnnxCastPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"saturate","type":2,"i":1},{"name":"to","type":2,"i":10},)"
        R"({"name":"unknown","type":1,"f":"2.0"}]})");
    ge::Operator op_dest = CreateOperator("cast");
    int32_t dst_type = -1;

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(dst_type, static_cast<int32_t>(ge::DT_FLOAT16));
}

// 场景2/3：to 缺失（attribute 数组为空）——保持迁移前语义，返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenToMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("cast");

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
}

// 场景2/3：无 attribute 键（op_src 未携带属性）——保持迁移前语义，返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("cast");

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
}

// 场景2/3：仅含其他属性、无 to——保持迁移前语义，返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenOnlyOtherAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"not_to","type":2,"i":10}]})");
    ge::Operator op_dest = CreateOperator("cast");

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
}

// 场景4：不支持 dtype（to=20 不在映射表）——保持迁移前语义，返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenDtypeUnsupported)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"to","type":2,"i":20}]})");
    ge::Operator op_dest = CreateOperator("cast");
    int32_t dst_type = -1;

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

// 场景4：GE 会省略零值 INT 属性的 i 字段——to 存在但 i=0，不在映射表，返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenToIsZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"to","type":2}]})");
    ge::Operator op_dest = CreateOperator("cast");
    int32_t dst_type = -1;

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("cast");

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
}

// 场景3：i 字段类型不匹配（非整数）——JSON 解析异常，返回 FAILED
TEST(OnnxCastPluginTest, ReturnFailedWhenToIfieldNotInt)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"to","type":2,"i":"not-int"}]})");
    ge::Operator op_dest = CreateOperator("cast");

    EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
}

// 场景4：to 超出 int32 范围（如 2^32 + 1 窄化后会误变成 DTO_FLOAT=1）——必须返回 FAILED 且不写 dst_type
TEST(OnnxCastPluginTest, ReturnFailedWhenToExceedsInt32Range)
{
    constexpr int64_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t int32Min = std::numeric_limits<int32_t>::min();
    constexpr int64_t values[] = {
        int32Max + 1,
        int32Min - 1,
        (int64_t{1} << 32) + 1,
        -(int64_t{1} << 32) + 1,
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min(),
    };
    for (const int64_t value : values) {
        SCOPED_TRACE(value);
        const auto attrs = nlohmann::json{{"attribute", {{{"name", "to"}, {"type", 2}, {"i", value}}}}};
        ge::Operator op_src = CreateSourceOperator(attrs.dump());
        ge::Operator op_dest = CreateOperator("cast");
        int32_t dst_type = -1;

        EXPECT_EQ(domi::ParseParamsCast(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(op_dest.GetAttr("dst_type", dst_type), ge::GRAPH_FAILED);
    }
}
