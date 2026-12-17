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
 * 用例说明：Mean onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/accumulate_nv2/framework/mean_onnx_plugin.cpp（注册算子名 "PartitionedCall"，
 * OriginOpType：ai.onnx::8..18::Mean，ImplyType::TVM），期望迁移后保持函数名
 * domi::ParseParamsMean(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - 进入函数后先写 SetAttr("original_type", "ai.onnx::9::Mean")（迁移前在节点判空之前，
 *     reinterpret_cast 判空恒不成立）；
 *   - **本插件不读取任何 ONNX 属性**：n_num 迁移前取 node->input_size()（输入个数），
 *     迁移后取 op_src.GetInputsSize()，语义一致；因此非法 attribute JSON 对本算子无影响；
 *   - 成功路径固定写出：name（迁移前取 ONNX 节点名，解耦后取 op_src 名称）、
 *     N（**int32**，迁移前 `int n_num`），并注册动态输入 "x"(n_num) / 动态输出 "y"(1)；
 *   - **无失败分支**：n_num == 0 同样返回 SUCCESS（"input size must greater than 1" 的
 *     校验在 ParseOpToGraphMean 阶段，不在本解析函数内）；
 *   - 不读输入张量数据（无 GetInputConstData / GetInputDesc）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，并以 op_dest.GetDynamicInputNum("x") /
 *     GetDynamicOutputNum("y") 断言注册结果；
 *   - ParseOpToGraphMean（AccumulateNV2 + Muls 图构建，n_num 的均值语义 1/N）不在本用例
 *     覆盖范围内，均值数值语义由 om 端整网行为覆盖（见 om/gen_model_mean.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/accumulate_nv2/tests/ut/framework/test_mean_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/mean_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

// 迁移前输入个数来自 NodeProto::input_size()，解耦后对应 op_src.GetInputsSize()；
// DynamicInputRegister(name, num) 注册的 num 计入 GetInputsSize()，以此构造"已挂载 num 个输入"。
ge::Operator CreateSourceOperatorWithInputs(size_t input_num)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
    return op_src;
}

void ExpectNameAndOriginalType(const ge::Operator& op)
{
    std::string name;
    std::string original_type;
    EXPECT_EQ(op.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
    EXPECT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::9::Mean");
}
} // namespace

// 场景1：正常解析——3 个输入 → N=3（int32），并写 name / original_type
TEST(OnnxMeanPluginTest, ParseInputNumThree)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(3);
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_num = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 3);
    ExpectNameAndOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 3);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：单输入 → N=1（迁移前不做"至少两个输入"的校验）
TEST(OnnxMeanPluginTest, ParseInputNumOne)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(1);
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_num = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 1);
}

// 场景4：0 个输入 → N=0 且返回 SUCCESS（本解析函数无失败分支；迁移前 node->input_size()==0
// 会走到 ParseOpToGraphMean 的 n_num==0 失败分支，与本函数无关）
TEST(OnnxMeanPluginTest, ParseZeroInputsReturnsSuccess)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(0);
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_num = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 0);
    ExpectNameAndOriginalType(op_dest);
}

// 场景2：未挂载任何输入的默认 op_src（GetInputsSize()==0，等价迁移前空 NodeProto）→
// N=0、仍写 name / original_type、SUCCESS
TEST(OnnxMeanPluginTest, ParseDefaultOperatorWithNoInputs)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_num = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 0);
    ExpectNameAndOriginalType(op_dest);
}

// 场景1：多输入（16 个）→ N=16
TEST(OnnxMeanPluginTest, ParseManyInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(16);
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_num = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 16);
}

// 场景3/4：本插件不解析 attribute（属性 JSON 非法也不影响）——输入个数仍取自
// GetInputsSize()，返回 SUCCESS、N 正确
TEST(OnnxMeanPluginTest, IgnoreAttributeJsonWhenCountInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(2);
    op_src.SetAttr("attribute", ge::AscendString("{"));
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_num = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 2);
    ExpectNameAndOriginalType(op_dest);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// GE integer attributes permit cross-integer reads; verify exact values, not nonexistent type isolation.
// The production int declaration is retained from the frozen pre-migration source.
TEST(OnnxMeanPluginTest, IntegerAttributeReadsPreserveInputCount)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(3);
    ge::Operator op_dest = CreateOperator("mean");

    EXPECT_EQ(domi::ParseParamsMean(op_src, op_dest), domi::SUCCESS);

    int32_t n_as_int32 = -1;
    EXPECT_EQ(op_dest.GetAttr("N", n_as_int32), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_as_int32, 3);

    uint32_t n_as_uint32 = 0;
    int64_t n_as_int64 = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_as_uint32), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_as_uint32, 3);
    EXPECT_EQ(op_dest.GetAttr("N", n_as_int64), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_as_int64, 3);
}
