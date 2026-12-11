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
 * 用例说明：Slice onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 conversion/strided_slice_v2/framework/slice_onnx_plugin.cpp 同文件注册两组 OriginOpType，
 * 期望迁移后保持迁移前的函数名与语义，签名均为 domi::ParseParamsXxx(const ge::Operator&, ge::Operator&)：
 *
 * 一、属性路径 ParseParamSliceCall（ai.onnx::8/9::Slice，starts/ends/axes 是属性）
 *   - starts / ends：迁移前按属性名匹配后逐个 push_back 收窄为 int64 列表，
 *     **不做 type 校验**（非 INTS 属性 ints_size() 为 0，等价于"空列表"）；同名属性出现多次时
 *     **累加**（push_back 无 clear）；负值原样透传；输出到 op_dest 的 begin / end 为
 *     std::vector<int64_t>；
 *   - axes：命中即置 is_have_axes=true 并把当前累加结果 SetAttr("axes", axes)（在循环内写出，
 *     故后续失败时 "axes" 已写出）；axes 缺失时 is_have_axes=false 且不写 "axes" 属性；
 *   - 失败分支：ends 或 starts 为空（缺失 / type 非 INTS / 空数组）→ FAILED；
 *     失败发生在写 name/begin/end/is_have_axes/original_type 之前；
 *   - 成功时写 name（迁移前取 ONNX 节点名 node->name()，迁移后取 op_src 名称）、
 *     original_type="ai.onnx::9::Slice"，并注册动态输入 "x"(1) / 动态输出 "y"(1)
 *     （注册在全部校验通过之后执行：成功用例断言 GetDynamicInputNum("x")==1 /
 *     GetDynamicOutputNum("y")==1，失败用例断言两者为 0）；
 *   - 失败分支：非法 attribute JSON / "ints" 键非数组 → FAILED（迁移后新增，GE 不会产生）。
 *
 * 二、无属性路径 ParseParamSlice（ai.onnx::10..18::Slice，starts/ends/axes 是输入）
 *   - 迁移前不解析任何属性（属性来自输入的语义由 ParseOpToGraph 阶段处理），非空节点恒
 *     返回 SUCCESS 且不写任何属性；迁移后保持：attribute JSON 非法也不影响其结果。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 取值断言限于列表属性（begin/end/axes 以 std::vector<int64_t> 可读）；
 *     ParseOpToGraph 阶段（StridedSliceV2 图构建）不在本 UT 覆盖范围内；
 *   - "同名属性累加"与"axes 在失败前已写出"两条语义为迁移前实现的直接可观测行为，
 *     迁移后必须一致（ParseOpToGraph 依赖 begin/end 列表长度做切片）。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/strided_slice_v2/tests/ut/framework/test_slice_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../framework/slice_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——starts/ends/axes 三者齐全（含多元素与负值，原值透传）
TEST(OnnxSlicePluginTest, ParseStartsEndsAndAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"starts","type":7,"ints":[1,-3]},)"
                                               R"({"name":"ends","type":7,"ints":[3,-1]},)"
                                               R"({"name":"axes","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::SUCCESS);

    std::vector<int64_t> begin;
    std::vector<int64_t> end;
    std::vector<int64_t> axes;
    EXPECT_EQ(op_dest.GetAttr("begin", begin), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("end", end), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(begin, std::vector<int64_t>({1, -3}));
    EXPECT_EQ(end, std::vector<int64_t>({3, -1}));
    EXPECT_EQ(axes, std::vector<int64_t>({1, 2}));

    bool is_have_axes = false;
    EXPECT_EQ(op_dest.GetAttr("is_have_axes", is_have_axes), ge::GRAPH_SUCCESS);
    EXPECT_TRUE(is_have_axes);

    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::9::Slice");

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");

    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
}

// 场景1：axes 缺失——is_have_axes=false 且不写 "axes" 属性（ParseOpToGraph 据此决定是否补 axes 输入）
TEST(OnnxSlicePluginTest, ParseWithoutAxesKeepsFlagFalse)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"starts","type":7,"ints":[0]},)"
                                               R"({"name":"ends","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::SUCCESS);

    bool is_have_axes = true;
    EXPECT_EQ(op_dest.GetAttr("is_have_axes", is_have_axes), ge::GRAPH_SUCCESS);
    EXPECT_FALSE(is_have_axes);

    std::vector<int64_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景3：starts 缺失（仅 ends）→ FAILED；name/begin/end 均未写出
TEST(OnnxSlicePluginTest, ReturnFailedWhenStartsMissing)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"ends","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);

    std::vector<int64_t> begin;
    std::vector<int64_t> end;
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("begin", begin), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("end", end), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    // 注册在全部校验通过之后：失败路径不注册
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0);
}

// 场景4：ends 为空数组（proto3 空 repeated 省略/显式空）→ 按空列表处理 → FAILED
TEST(OnnxSlicePluginTest, ReturnFailedWhenEndsIsEmptyList)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"starts","type":7,"ints":[0]},{"name":"ends","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);
}

// 场景4：starts 为 INT 标量（type 与 INTS 不符）——迁移前 attr.ints_size() 为 0，
// 按空列表处理 → FAILED（本插件迁移前对 ends/starts 不做 type 校验，取值键不存在即取零值）
TEST(OnnxSlicePluginTest, ReturnFailedWhenStartsIsIntScalarNotInts)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"starts","type":2,"i":1},{"name":"ends","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);
}

// 场景4：axes 在循环内即写出——starts 缺失导致失败时，"axes" 属性已生效（迁移前一致）
TEST(OnnxSlicePluginTest, ParseAxesWrittenBeforeLaterFailure)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":7,"ints":[1]},{"name":"ends","type":7,"ints":[2]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);

    std::vector<int64_t> axes;
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, std::vector<int64_t>({1}));
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0); // 失败路径不注册
}

// 场景4：同名属性出现多次——迁移前 push_back 累加（非后者覆盖）
TEST(OnnxSlicePluginTest, ParseDuplicateAttributesAccumulate)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"starts","type":7,"ints":[0]},{"name":"starts","type":7,"ints":[1]},)"
        R"({"name":"ends","type":7,"ints":[2]},{"name":"ends","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::SUCCESS);

    std::vector<int64_t> begin;
    std::vector<int64_t> end;
    EXPECT_EQ(op_dest.GetAttr("begin", begin), ge::GRAPH_SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("end", end), ge::GRAPH_SUCCESS);
    EXPECT_EQ(begin, std::vector<int64_t>({0, 1}));
    EXPECT_EQ(end, std::vector<int64_t>({2, 3}));
}

// 场景2：attribute 数组为空 → starts/ends 均缺失 → FAILED（本算子无"空属性即默认值"语义）
TEST(OnnxSlicePluginTest, ReturnFailedWhenAttributeArrayEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);
}

// 场景3：无 "attribute" 键 → starts/ends 均缺失 → FAILED
TEST(OnnxSlicePluginTest, ReturnFailedWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);
}

// 场景3：非法 attribute JSON → FAILED
TEST(OnnxSlicePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);
}

// 场景4：ints 键非数组（JSON 结构非法，GE 不会产生）→ FAILED
TEST(OnnxSlicePluginTest, ReturnFailedWhenIntsIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"starts","type":7,"ints":1},{"name":"ends","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSliceCall(op_src, op_dest), domi::FAILED);
}

// 场景2/4：opset 10+ 的 ParseParamSlice 不解析任何属性——attribute JSON 非法也返回 SUCCESS 且不写属性
TEST(OnnxSlicePluginTest, Opset10ParseSliceIgnoresAttributes)
{
    ge::Operator op_src = CreateSourceOperator("not-a-json");
    ge::Operator op_dest = CreateOperator("slice");

    EXPECT_EQ(domi::ParseParamSlice(op_src, op_dest), domi::SUCCESS);

    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
    std::vector<int64_t> begin;
    EXPECT_EQ(op_dest.GetAttr("begin", begin), ge::GRAPH_FAILED);
}
