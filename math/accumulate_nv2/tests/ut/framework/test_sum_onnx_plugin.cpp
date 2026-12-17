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
 * 用例说明：Sum onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 math/accumulate_nv2/framework/sum_onnx_plugin.cpp（注册算子名 "AccumulateNV2"，
 * OriginOpType：ai.onnx::8..18::Sum，ImplyType::TVM），期望迁移后保持函数名
 * domi::ParseParamsSum(const ge::Operator&, ge::Operator&) 与迁移前语义：
 *   - input_num 迁移前取 node->input_size()（uint32_t 承接），迁移后取 op_src.GetInputsSize()，
 *     语义一致（"op_src 已挂载的输入个数"）；
 *   - **失败分支**：input_num < 1 → FAILED（"input_num must be 1"，文案保持迁移前原样）；
 *     失败发生在 DynamicInputRegister / SetAttr 之前，op_dest 不被写入任何属性；
 *   - 成功路径：DynamicInputRegister("x", input_num)、SetAttr("N", input_num)（**uint32_t**，
 *     迁移前是 `uint32_t input_num`，不得写成 int/size_t/int64）；
 *   - **本插件不读取任何 ONNX 属性**（不解析 attribute JSON），也不读输入张量数据，
 *     因此非法 attribute JSON 对结果无影响；
 *   - 不写 "name" / "original_type" 属性。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 输入个数来自 op_src.GetInputsSize()（迁移前为 NodeProto::input_size()，语义一致）；
 *     UT 用 DynamicInputRegister("x", n) 挂载 n 个输入，并以 op_dest.GetDynamicInputNum("x")
 *     断言注册结果（失败分支注册个数为 0）；
 *   - Sum 无 ParseOpToGraph 阶段（注册链只到 ImplyType::TVM，直接走 TVM 图执行），
 *     多输入求和的数值语义由 om 端整网行为覆盖（见 om/gen_model_sum.py）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * math/accumulate_nv2/tests/ut/framework/test_sum_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>

#include "../../../framework/sum_onnx_plugin.cpp"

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
} // namespace

// 场景1：正常解析——4 个输入 → N=4（uint32_t）
TEST(OnnxSumPluginTest, ParseFourInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(4);
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::SUCCESS);

    uint32_t n_num = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 4u);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 4);
}

// 场景1：单输入 → N=1（迁移前 input_num < 1 才失败，1 是合法下界）
TEST(OnnxSumPluginTest, ParseSingleInput)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(1);
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::SUCCESS);

    uint32_t n_num = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 1u);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
}

// 场景3：0 个输入 → FAILED（"input_num must be 1"），且不写任何属性
TEST(OnnxSumPluginTest, ReturnFailedWhenNoInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(0);
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::FAILED);

    uint32_t n_num = 99;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败先于动态注册
}

// 场景3：未挂载任何输入的默认 op_src（GetInputsSize()==0，等价迁移前空 NodeProto）→ FAILED
TEST(OnnxSumPluginTest, ReturnFailedWhenDefaultOperatorHasNoInputs)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::FAILED);

    std::string name;
    uint32_t n_num = 99;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败先于动态注册
}

// 场景1：多输入（8 个）→ N=8
TEST(OnnxSumPluginTest, ParseManyInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(8);
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::SUCCESS);

    uint32_t n_num = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 8u);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 8);
}

// GE integer attributes permit cross-integer reads; verify exact values.
// The production uint32_t declaration is retained from the frozen source.
TEST(OnnxSumPluginTest, IntegerAttributeReadsPreserveInputCount)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(4);
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::SUCCESS);

    uint32_t n_as_uint32 = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_as_uint32), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_as_uint32, 4u);

    int32_t n_as_int32 = -1;
    int64_t n_as_int64 = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_as_int32), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_as_int32, 4);
    EXPECT_EQ(op_dest.GetAttr("N", n_as_int64), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_as_int64, 4);
}

// 场景4：本插件不解析 attribute（属性 JSON 非法也不影响）——输入个数仍取自
// GetInputsSize()，返回 SUCCESS、N 正确；也不写 name/original_type
TEST(OnnxSumPluginTest, IgnoreAttributeJsonWhenCountInputs)
{
    ge::Operator op_src = CreateSourceOperatorWithInputs(2);
    op_src.SetAttr("attribute", ge::AscendString("{"));
    ge::Operator op_dest = CreateOperator("sum");

    EXPECT_EQ(domi::ParseParamsSum(op_src, op_dest), domi::SUCCESS);

    uint32_t n_num = 0;
    EXPECT_EQ(op_dest.GetAttr("N", n_num), ge::GRAPH_SUCCESS);
    EXPECT_EQ(n_num, 2u);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);

    std::string name;
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_FAILED);
}
