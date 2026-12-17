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
 * 用例说明：NPUSignBitsPack onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/sign_bits_pack/framework/npu_sign_bits_pack_onnx_plugin.cpp，
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNpuSignBitsPack(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义（属性从 op_src 的 "attribute" JSON 字符串解析）：
 *
 *   - size（INT，type=2，**必选**，迁移前 REQ_ATTR_NUM=1）→ op_dest 属性 size（int64）：
 *       命中（name=="size" 且 type==INT）即 SetAttr 并计数；i 键缺省（GE 序列化省略值为 0 的
 *       标量）按 0 处理；负值无校验、原值透传；无关属性一律忽略；
 *   - 命中次数必须恰好为 1，否则 FAILED：
 *       size 缺失 / size 的 type 非 INT（按缺失处理）/ size 属性出现 2 次及以上 → FAILED；
 *       **SetAttr 在循环内完成**：重复 size 时属性已写出（取最后命中值）后才返回 FAILED；
 *   - 无 "attribute" 键 / attribute 数组为空 → size 缺失 → FAILED；
 *   - 非法 attribute JSON（语法错误 / i 字段非数值触发 nlohmann 异常）→ FAILED；
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（入参即 ge::Operator），
 *     不在本用例覆盖范围；
 *   - DynamicInputRegister / DynamicOutputRegister 在本插件中不调用；本插件不读取任何输入
 *     （无 GetInputConstData / GetInputDesc）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/sign_bits_pack/tests/ut/framework/test_npu_sign_bits_pack_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "../../../framework/npu_sign_bits_pack_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt64Attr(const ge::Operator& op, const char* name, int64_t expect)
{
    int64_t value = 0;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

// size 属性未写出（解析失败分支：失败发生在 SetAttr 之前）
void ExpectNoSizeAttr(const ge::Operator& op)
{
    int64_t value = 0;
    EXPECT_EQ(op.GetAttr("size", value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——size=4 写入 size 属性（int64）
TEST(OnnxNpuSignBitsPackPluginTest, ParseSizeAttribute)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "size", 4);
}

// 场景4：size=0（GE 会省略零值 INT 属性的 i 字段）——i 键缺省按 0，仍计为命中
TEST(OnnxNpuSignBitsPackPluginTest, ParseSizeZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "size", 0);
}

// 场景1：size 为负值——迁移前无任何合法性校验，原值透传
TEST(OnnxNpuSignBitsPackPluginTest, ParseNegativeSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":-3}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "size", -3);
}

// 场景1：无关属性一律忽略，不影响 size 的命中计数
TEST(OnnxNpuSignBitsPackPluginTest, ParseSizeWithOtherAttributesIgnored)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"other","type":2,"i":9},)"
                                               R"({"name":"size","type":7,"ints":[1,2]},)"
                                               R"({"name":"size","type":2,"i":8}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::SUCCESS);
    ExpectInt64Attr(op_dest, "size", 8);
    int64_t other = 0;
    EXPECT_EQ(op_dest.GetAttr("other", other), ge::GRAPH_FAILED);
}

// 场景3：size 缺失（attribute 为空数组）——迁移前必需属性缺失即 FAILED，且不写 size
TEST(OnnxNpuSignBitsPackPluginTest, ReturnFailedWhenSizeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::FAILED);
    ExpectNoSizeAttr(op_dest);
}

// 场景3：无 "attribute" 键——同缺失，FAILED
TEST(OnnxNpuSignBitsPackPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::FAILED);
    ExpectNoSizeAttr(op_dest);
}

// 场景4：size 的 type 不是 INT（误标为 FLOAT）——迁移前 type 校验不通过按缺失处理，FAILED
TEST(OnnxNpuSignBitsPackPluginTest, ReturnFailedWhenSizeTypeMismatch)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":1,"f":"4.0"}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::FAILED);
    ExpectNoSizeAttr(op_dest);
}

// 场景4：size 属性重复出现——迁移前按"命中计数"判据，计数 2 != 1 → FAILED；
// 但 SetAttr 在循环内，属性已写出（取最后一次命中值 5）
TEST(OnnxNpuSignBitsPackPluginTest, ReturnFailedWhenSizeDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"size","type":2,"i":2},{"name":"size","type":2,"i":5}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::FAILED);
    ExpectInt64Attr(op_dest, "size", 5);
}

// 场景3：非法 attribute JSON——FAILED（解耦后新增分支）
TEST(OnnxNpuSignBitsPackPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::FAILED);
    ExpectNoSizeAttr(op_dest);
}

// 场景4：i 字段是字符串（非法 JSON 形态触发 nlohmann 类型异常）——FAILED
TEST(OnnxNpuSignBitsPackPluginTest, ReturnFailedWhenIFieldIsNotNumber)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":"four"}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_pack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(op_src, op_dest), domi::FAILED);
}

TEST(OnnxNpuSignBitsPackPluginTest, PreservesInt64Size)
{
    constexpr int64_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t sizes[] = {1, int32Max, int32Max + 1, (int64_t{1} << 32) + 1};

    for (const int64_t size : sizes) {
        SCOPED_TRACE(size);
        const auto attrs = nlohmann::json{{"attribute", {{{"name", "size"}, {"type", 2}, {"i", size}}}}};
        ge::Operator source = CreateSourceOperator(attrs.dump());
        ge::Operator op("sign_bits_pack", "SignBitsPack");
        EXPECT_EQ(domi::ParseParamsNpuSignBitsPack(source, op), domi::SUCCESS);
        int64_t parsedSize = 0;
        EXPECT_EQ(op.GetAttr("size", parsedSize), ge::GRAPH_SUCCESS);
        EXPECT_EQ(parsedSize, size);
    }
}
