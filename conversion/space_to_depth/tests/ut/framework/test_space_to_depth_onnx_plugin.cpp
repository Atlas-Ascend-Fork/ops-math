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
 * 用例说明：SpaceToDepth onnx 插件 protobuf 解耦迁移的行为契约。
 * 期望迁移后的解析函数保持签名 domi::ParseParamsSpaceToDepth(const ge::Operator&, ge::Operator&)，
 * 并保持迁移前语义：
 *   - blocksize（INT，type=2，迁移前有 type 校验）→ op_dest 属性 block_size（int32_t）；
 *   - 迁移前默认值 -1（`int blocksize_val = -1`）：属性缺失 / 无 "attribute" 键 /
 *     attribute 数组为空 / type 与 INT 不符 → 保持 -1；
 *   - i 键缺省（proto3 省略零值 0）→ 按 0 处理（不落回 -1 默认值）；
 *   - 显式校验 blocksize_val <= 0 → FAILED：因此 blocksize 缺失（-1）、为 0、为负值、
 *     i 键缺省（0）、type 不符（-1）均返回 FAILED；校验在任何 SetAttr 之前，
 *     失败时 op_dest 不写 block_size / data_format；
 *   - blocksize 为 1 或任意 > 0 的值均通过（迁移前只判 <= 0，不做其它校验）；
 *   - data_format：迁移前硬编码写 "NCHW"，与 blocksize 取值无关；
 *   - 非法 attribute JSON → FAILED（解耦后新增失败分支）；
 *   - 同名属性出现多次时后者覆盖前者（迁移前无 break）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 迁移前 op_src 为空 NodeProto → FAILED 的分支在 protobuf 解耦后不可达（无 Message 入参），
 *     不在本用例覆盖范围；
 *   - ChangeFormatFromOnnx（input/output 描述符改 NCHW）的失败路径依赖 GE 描述符更新结果，
 *     本 UT 注册目标输入/输出端口，缺端口失败另由 runtime contract UT 覆盖；成功路径的语义（data_format 恒为
 * "NCHW"）由正常解析用例断言；
 *   - blocksize 的实际切块效果（输出 shape）由 om 端整网行为覆盖（见 om/gen_model_space_to_depth.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/space_to_depth/tests/ut/framework/test_space_to_depth_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>

#include "../../../framework/space_to_depth_onnx_plugin.cpp"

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

// 失败分支：block_size / data_format 均未写入
void ExpectNoSpaceToDepthAttrs(const ge::Operator& op)
{
    int32_t block_size = 0;
    std::string data_format;
    EXPECT_EQ(op.GetAttr("block_size", block_size), ge::GRAPH_FAILED);
    EXPECT_EQ(op.GetAttr("data_format", data_format), ge::GRAPH_FAILED);
}

// 正常路径：block_size（int32_t）与固定 "NCHW" data_format
void ExpectBlockSizeAndFormat(const ge::Operator& op, int32_t expect_block_size)
{
    int32_t block_size = 0;
    std::string data_format;
    EXPECT_EQ(op.GetAttr("block_size", block_size), ge::GRAPH_SUCCESS);
    EXPECT_EQ(block_size, expect_block_size);
    EXPECT_EQ(op.GetAttr("data_format", data_format), ge::GRAPH_SUCCESS);
    EXPECT_EQ(data_format, "NCHW");
}
} // namespace

// 场景1：正常解析——blocksize=2 转写为 block_size（int32_t）、data_format 恒 NCHW
TEST(OnnxSpaceToDepthPluginTest, ParseBlockSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":2}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::SUCCESS);
    ExpectBlockSizeAndFormat(op_dest, 2);
}

// 场景4：边界——blocksize=1（> 0 即通过，迁移前不做"必须 >1"的校验）
TEST(OnnxSpaceToDepthPluginTest, ParseBlockSizeOne)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":1}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::SUCCESS);
    ExpectBlockSizeAndFormat(op_dest, 1);
}

// 场景1：正常解析——较大 blocksize（8）原样透传
TEST(OnnxSpaceToDepthPluginTest, ParseLargeBlockSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":8}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::SUCCESS);
    ExpectBlockSizeAndFormat(op_dest, 8);
}

// 场景2+3：blocksize 属性缺失（无 "attribute" 键 / attribute 数组为空）→
// 默认 -1 → -1 <= 0 → FAILED，且不写任何属性
TEST(OnnxSpaceToDepthPluginTest, ReturnFailedWhenBlockSizeMissing)
{
    ge::Operator op_dest_empty = CreateDestinationOperator("space_to_depth");
    EXPECT_EQ(domi::ParseParamsSpaceToDepth(CreateSourceOperator(R"({"attribute":[]})"), op_dest_empty), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest_empty);

    ge::Operator op_dest_no_key = CreateDestinationOperator("space_to_depth");
    EXPECT_EQ(domi::ParseParamsSpaceToDepth(CreateOperator("src"), op_dest_no_key), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest_no_key);
}

// 场景3：blocksize 显式为 0 → FAILED（迁移前 <= 0 校验）
TEST(OnnxSpaceToDepthPluginTest, ReturnFailedWhenBlockSizeZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":0}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest);
}

// 场景3：blocksize 为负值 → FAILED
TEST(OnnxSpaceToDepthPluginTest, ReturnFailedWhenBlockSizeNegative)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2,"i":-2}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest);
}

// 场景4：proto3 省略零值——blocksize 属性存在但 i 键缺省 → 按 0 处理（不落回默认 -1），
// 结果为 0 <= 0 → FAILED
TEST(OnnxSpaceToDepthPluginTest, ReturnFailedWhenIFieldMissingTreatedAsZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":2}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest);
}

// 场景4：blocksize 的 type 不是 INT（误标为 FLOAT，f 以字符串承载）→ 迁移前 type 校验
// 不通过按缺失处理，保持默认 -1 → FAILED
TEST(OnnxSpaceToDepthPluginTest, IgnoreBlockSizeWithMismatchedFloatType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":1,"f":"0.25"}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest);
}

// 场景4：blocksize 的 type 是 INTS（数值列表形态）→ 同样 type 不符，按缺失处理 → FAILED
TEST(OnnxSpaceToDepthPluginTest, IgnoreBlockSizeWithIntsType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"blocksize","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest);
}

// 场景1：无关属性（FLOATS 数字形态）忽略，blocksize 正常解析
TEST(OnnxSpaceToDepthPluginTest, IgnoreUnrelatedAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"other","type":6,"floats":[0.1,0.2]},)"
                                               R"({"name":"blocksize","type":2,"i":3}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::SUCCESS);
    ExpectBlockSizeAndFormat(op_dest, 3);
}

// 场景4：同名 blocksize 属性出现两次——后者覆盖前者（迁移前无 break）
TEST(OnnxSpaceToDepthPluginTest, LastBlockSizeWinsWhenDuplicated)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"blocksize","type":2,"i":3},{"name":"blocksize","type":2,"i":4}]})");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::SUCCESS);
    ExpectBlockSizeAndFormat(op_dest, 4);
}

// 场景3：非法 attribute JSON → FAILED，且不写任何属性
TEST(OnnxSpaceToDepthPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

    EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
    ExpectNoSpaceToDepthAttrs(op_dest);
}

// 场景4：blocksize 超出 INT32 范围（如 2^32+2 不可窄化冒充为 2）→ FAILED
TEST(OnnxSpaceToDepthPluginTest, ReturnFailedWhenBlockSizeExceedsInt32Range)
{
    const char* bad_sizes[] = {"4294967298", "4294967297", "-4294967294"};
    for (const char* bad_size : bad_sizes) {
        SCOPED_TRACE(bad_size);
        const std::string attrs = std::string(R"({"attribute":[{"name":"blocksize","type":2,"i":)") + bad_size +
                                  R"(}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateDestinationOperator("space_to_depth");

        EXPECT_EQ(domi::ParseParamsSpaceToDepth(op_src, op_dest), domi::FAILED);
        ExpectNoSpaceToDepthAttrs(op_dest);
    }
}
