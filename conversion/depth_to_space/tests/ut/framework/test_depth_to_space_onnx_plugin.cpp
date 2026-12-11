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
 * 用例说明：DepthToSpace onnx 插件 protobuf 解耦迁移的行为契约（对应插件文件
 * conversion/depth_to_space/framework/depth_to_space_onnx_plugin.cpp）。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsDepthToSpace(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义（迁移前函数名同为 ParseParamsDepthToSpace）：
 *   - blocksize（INT，type=2，迁移前有 type 校验）→ op_dest 属性 block_size（int32_t）；
 *     迁移前默认值 0（`int block_size = 0`），属性缺失 / type 不是 INT / i 键缺失（proto3 省略零值）
 *     都按 0 处理；
 *   - 失败分支（与 Flatten 等"缺属性用默认值即成功"的算子不同）：迁移前显式校验
 *     `block_size < 2` 即返回 FAILED——因此 blocksize 缺失、为 0、为 1、为负值都返回 FAILED，
 *     且校验发生在任何 SetAttr 之前，op_dest 上不写入 block_size / mode / data_format 三个属性；
 *   - mode（STRING，type=3）→ op_dest 属性 mode（std::string），默认 "DCR"；迁移前不做合法性校验，
 *     非法值（如 "XYZ"）原样透传；属性存在但 s 键缺失（proto3 省略空串）时取空串并覆盖默认 "DCR"；
 *   - data_format：迁移前硬编码写 "NCHW"（不是 proto 里声明的默认 "NHWC"）；
 *   - 非法 attribute JSON：返回 FAILED。
 * 本 UT 覆盖不到的路径（需在真实 GE 环境覆盖）：
 *   - 解析函数中 ChangeFormatFromOnnx(op_dest, 0, FORMAT_NCHW, true/false) 的失败分支
 *     （op_dest 的输入/输出描述更新失败 → FAILED）：该调用依赖 op_dest 的 GetInputDesc /
 *     UpdateInputDesc / GetOutputDesc / UpdateOutputDesc，与 "attribute" JSON 无关，
 *     本 UT 的 op_dest 注册 1 个输入与 1 个输出；缺端口失败另由 runtime contract UT 覆盖；
 *   - 迁移前的 `dynamic_cast<const NodeProto*>` 空指针分支迁移后已不存在（op_src 直接是 ge::Operator）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/depth_to_space/tests/ut/framework/test_depth_to_space_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/depth_to_space_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// GE updates existing TensorDesc entries; a bare TestOp has no ports.
// Keep the source bare and give destinations the production port counts.
ge::Operator CreateDestinationOperator(const std::string& name)
{
    ge::Operator op = CreateOperator(name);
    op.DynamicInputRegister("x", 1);
    op.DynamicOutputRegister("y", 1);
    return op;
}

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——blocksize=2 与 mode="CRD" 全部转写，data_format 固定 NCHW
TEST(OnnxDepthToSpacePluginTest, ParseBlockSizeAndMode)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"blocksize","type":2,"i":2},{"name":"mode","type":3,"s":"CRD"}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;
    std::string mode;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(block_size, 2);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "CRD");
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
}

// 场景1+2：blocksize=3、mode 属性缺失——block_size 正常转写，mode 用迁移前默认值 "DCR"
TEST(OnnxDepthToSpacePluginTest, ParseBlockSizeWithDefaultMode)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":3}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;
    std::string mode;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(block_size, 3);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "DCR");
}

// 场景4：mode 属性存在但 s 键缺失（proto3 省略空串）——取空串，覆盖默认 "DCR"
// （迁移前 attr.s() 即空串；不能回退为默认值，否则与迁移前语义不一致）
TEST(OnnxDepthToSpacePluginTest, ParseModeWithMissingSKeyKeepsEmptyString)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"blocksize","type":2,"i":2},{"name":"mode","type":3}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    std::string mode = "DCR";

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "");
}

// 场景4：mode 取非法值（既非 DCR 也非 CRD）——迁移前不做枚举校验，原样透传
TEST(OnnxDepthToSpacePluginTest, ParseIllegalModePassthrough)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"blocksize","type":2,"i":2},{"name":"mode","type":3,"s":"XYZ"}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    std::string mode;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "XYZ");
}

// 场景3：blocksize 缺失（只给了 mode）——默认 0 < 2，迁移前的失败分支，返回 FAILED，
// 且三个属性都不写入（校验先于 SetAttr）
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenBlockSizeMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"mode","type":3,"s":"DCR"}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;
    std::string mode;
    std::string data_format;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("data_format", data_format), ge::GRAPH_FAILED);
}

// 场景3：无 attribute 键（属性整体缺失）——blocksize 默认 0，同样返回 FAILED
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_FAILED);
}

// 场景4：blocksize=1（小于支持的最小值 2）——迁移前显式校验失败，返回 FAILED 且不写属性
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenBlockSizeIsOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":1}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;
    std::string mode;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_FAILED);
}

// 场景4：blocksize 为负值——同样落入 block_size < 2 的失败分支
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenBlockSizeNegative)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":-1}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
}

// 场景4：blocksize 属性存在但 i 键缺失（proto3 省略零值）——按 0 处理（不回退、无默认可用），
// 0 < 2 命中失败分支，返回 FAILED
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenBlockSizeZeroWithoutIField)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
}

// 场景4：blocksize 的 type 不是 INT（误标为 FLOAT）——迁移前 type 校验不通过按缺失处理，
// 即使 f=4.0 也不生效（block_size 仍为 0），返回 FAILED
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenBlockSizeTypeMismatched)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"blocksize","type":1,"f":"4.0"},{"name":"mode","type":3,"s":"CRD"}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_FAILED);
}

// 场景4：mode 的 type 不是 STRING（误标为 INT）——按缺失处理，mode 保持默认 "DCR"，
// 不影响 blocksize 解析（返回 SUCCESS）
TEST(OnnxDepthToSpacePluginTest, IgnoreModeWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"blocksize","type":2,"i":2},{"name":"mode","type":2,"i":5}]})");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
    int32_t block_size = 0;
    std::string mode;

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(block_size, 2);
    EXPECT_EQ(op_dest.GetAttr("mode", mode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(mode, "DCR");
}

// 场景3：非法 attribute JSON——返回 FAILED
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateDestinationOperator("depth_to_space");

    EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
}

// 场景4：blocksize 超出 INT32 范围（如 2^32+2 不可窄化冒充为 2）→ FAILED
TEST(OnnxDepthToSpacePluginTest, ReturnFailedWhenBlockSizeExceedsInt32Range)
{
    const char* bad_sizes[] = {"4294967298", "4294967296", "-4294967294"};
    for (const char* bad_size : bad_sizes) {
        SCOPED_TRACE(bad_size);
        const std::string attrs = std::string(R"({"attribute":[{"name":"blocksize","type":2,"i":)") + bad_size +
                                  R"(}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateDestinationOperator("depth_to_space");
        int32_t block_size = 0;

        EXPECT_EQ(domi::ParseParamsDepthToSpace(op_src, op_dest), domi::FAILED);
        EXPECT_EQ(op_dest.GetAttr("block_size", block_size), ge::GRAPH_FAILED);
    }
}
