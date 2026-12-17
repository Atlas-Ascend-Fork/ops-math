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
 * 用例说明：NPUSignBitsUnpack onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/sign_bits_unpack/framework/npu_sign_bits_unpack_onnx_plugin.cpp，
 * 期望迁移后的解析函数保持签名 domi::ParseParamsNpuSignBitsUnpack(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *
 *   - size（INT，type=2）与 dtype（INT，type=2）**均必选**（迁移前 REQ_ATTR_NUM=2）；
 *     命中即按 int64 原值写同名属性（与 SignBitsPack 及下游 op_host/op_graph 64 位读取对齐，
 *     避免大于 INT32_MAX 时静默截断）并计数；i 键缺省（proto3 省略值为 0 的标量）按 0 处理；
 *     负值原值透传、无范围/枚举校验；两分支是 if / else if，一个属性对象只命中一个分支；
 *   - 解析完成后 size 与 dtype 必须各恰好出现 1 次，齐备后才统一写出，否则 FAILED：
 *       只给 size / 只给 dtype / 两者都缺 / type 非 INT（按缺失处理）/ 同名属性重复（含 2 个 size 缺 dtype
 *       或 2 个 dtype 缺 size）→ FAILED 且不写 size/dtype；
 *   - 无 "attribute" 键 / attribute 数组为空 → FAILED；
 *   - 非法 attribute JSON → FAILED；
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（入参即 ge::Operator）；
 *   - DynamicInputRegister / DynamicOutputRegister 本插件不调用；不读取任何输入数据。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/sign_bits_unpack/tests/ut/framework/test_npu_sign_bits_unpack_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>

#include "../../../framework/npu_sign_bits_unpack_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt32Attr(const ge::Operator& op, const char* name, int32_t expect)
{
    int32_t value = 0;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectInt64Attr(const ge::Operator& op, const char* name, int64_t expect)
{
    int64_t value = 0;
    ASSERT_EQ(op.GetAttr(name, value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(value, expect);
}

void ExpectNoAttr(const ge::Operator& op, const char* name)
{
    int64_t value = 0;
    EXPECT_EQ(op.GetAttr(name, value), ge::GRAPH_FAILED);
}
} // namespace

// 场景1：正常解析——size=2 与 dtype=0 全部写入（int32）
TEST(OnnxNpuSignBitsUnpackPluginTest, ParseSizeAndDtype)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"size","type":2,"i":2},{"name":"dtype","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "size", 2);
    ExpectInt32Attr(op_dest, "dtype", 0);
}

// 场景4：两个属性都取 0 值（GE 省略零值 i 键）——均按 0 处理且计为命中，SUCCESS
TEST(OnnxNpuSignBitsUnpackPluginTest, ParseZeroValuesWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2},{"name":"dtype","type":2}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "size", 0);
    ExpectInt32Attr(op_dest, "dtype", 0);
}

// 场景1：负值 / 非枚举 dtype——迁移前不做任何校验，原值透传
TEST(OnnxNpuSignBitsUnpackPluginTest, ParseNegativeSizeAndLargeDtype)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"size","type":2,"i":-1},{"name":"dtype","type":2,"i":9999}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "size", -1);
    ExpectInt32Attr(op_dest, "dtype", 9999);
}

// 场景1：无关属性忽略；顺序颠倒（dtype 在前）不影响结果
TEST(OnnxNpuSignBitsUnpackPluginTest, ParseUnrelatedAttributesIgnored)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":1},{"name":"other","type":3,"s":"x"},)"
        R"({"name":"size","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::SUCCESS);
    ExpectInt32Attr(op_dest, "size", 4);
    ExpectInt32Attr(op_dest, "dtype", 1);
}

// 场景3：只给 size——必需属性 dtype 缺失 → FAILED，且不残留部分属性
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenDtypeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"size","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景3：只给 dtype——size 缺失 → FAILED，且不残留部分属性
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenSizeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"dtype","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景3：无 "attribute" 键——两个必选属性都缺失 → FAILED，不写任何属性
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景4：size 的 type 非 INT（按缺失处理）→ FAILED，且不残留部分属性
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenSizeTypeMismatch)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"size","type":1,"f":"2.0"},{"name":"dtype","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景4：size 重复出现 → FAILED，且不残留属性
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenAttributeDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"size","type":2,"i":1},{"name":"size","type":2,"i":6},)"
        R"({"name":"dtype","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景4：两个 size 且缺少 dtype（防止总计数误凑足 2）→ FAILED
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenOnlyDuplicateSizeGiven)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"size","type":2,"i":1},{"name":"size","type":2,"i":4}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景4：两个 dtype 且缺少 size（防止总计数误凑足 2）→ FAILED
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenOnlyDuplicateDtypeGiven)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"dtype","type":2,"i":0},{"name":"dtype","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景3：非法 attribute JSON → FAILED
TEST(OnnxNpuSignBitsUnpackPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[)");
    ge::Operator op_dest = CreateOperator("sign_bits_unpack");

    EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::FAILED);
    ExpectNoAttr(op_dest, "size");
    ExpectNoAttr(op_dest, "dtype");
}

// 场景4：与 SignBitsPack 对齐，大 int64 size 不得静默截断为 int32
TEST(OnnxNpuSignBitsUnpackPluginTest, PreservesInt64Size)
{
    constexpr int64_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t sizes[] = {
        1,
        int32Max,
        int32Max + 1,
        (int64_t{1} << 32) + 1,
        std::numeric_limits<int64_t>::max(),
        std::numeric_limits<int64_t>::min(),
    };
    for (const int64_t size : sizes) {
        SCOPED_TRACE(size);
        const auto attrs = nlohmann::json{
            {"attribute", {{{"name", "size"}, {"type", 2}, {"i", size}}, {{"name", "dtype"}, {"type", 2}, {"i", 0}}}}};
        ge::Operator op_src = CreateSourceOperator(attrs.dump());
        ge::Operator op_dest = CreateOperator("sign_bits_unpack");

        EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::SUCCESS);
        ExpectInt64Attr(op_dest, "size", size);
        ExpectInt64Attr(op_dest, "dtype", 0);
    }
}

// 场景4：大 int64 dtype 亦按 int64 原值保留，防止 2^32 静默截断为 DT_FLOAT(0)
TEST(OnnxNpuSignBitsUnpackPluginTest, PreservesInt64DtypeWithoutTruncation)
{
    constexpr int64_t dtypes[] = {
        int64_t{1} << 32,
        (int64_t{1} << 32) + 1,
        std::numeric_limits<int64_t>::min(),
    };
    for (const int64_t dtype : dtypes) {
        SCOPED_TRACE(dtype);
        const auto attrs = nlohmann::json{
            {"attribute", {{{"name", "size"}, {"type", 2}, {"i", 4}}, {{"name", "dtype"}, {"type", 2}, {"i", dtype}}}}};
        ge::Operator op_src = CreateSourceOperator(attrs.dump());
        ge::Operator op_dest = CreateOperator("sign_bits_unpack");

        EXPECT_EQ(domi::ParseParamsNpuSignBitsUnpack(op_src, op_dest), domi::SUCCESS);
        ExpectInt64Attr(op_dest, "size", 4);
        ExpectInt64Attr(op_dest, "dtype", dtype);
    }
}
