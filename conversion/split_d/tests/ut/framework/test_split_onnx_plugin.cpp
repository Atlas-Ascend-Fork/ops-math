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
 * 用例说明：Split onnx 插件 protobuf 解耦迁移的行为契约。
 * 覆盖对象：conversion/split_d/framework/split_onnx_plugin.cpp（注册为 PartitionedCall，
 * OriginOpType ai.onnx::8..18::Split，解析函数 ParseParamsSplitNew → ParseParamsSplitAttribute），
 * 期望迁移后保持函数名 domi::ParseParamsSplitNew / domi::ParseParamsSplitAttribute
 * （const ge::Operator&, ge::Operator&）与迁移前语义：
 *   - 属性解析**只按属性名匹配、无 type 校验**：
 *       * axis（初值 0）：attr.i()，i 键缺省（proto3 省略零值）取 0，负值原样透传；
 *       * split（初值空表）：attr.ints() 逐个追加，**同名重复出现时追加而非覆盖**
 *         （迁移前循环不清空）；type 不符时 ints 为空、结果不变；
 *       * num_outputs（初值 0）：attr.i()；注意它在迁移前是**独立 if**（不在 else-if 链中）；
 *   - input_size：迁移前 node->input_size() → 迁移后 op_src.GetInputsSize()；
 *   - output_size：迁移前 node->output_size() → 迁移后 op_src.GetOutputsSize()
 *     （见文件头"覆盖范围与限制"对构造方式的说明）；
 *   - 失败判定（在写任何属性**之前**，任一命中即 FAILED，op_dest 不被写入）：
 *       * split 非空且 split_size != output_size → FAILED；
 *       * num_outputs != 0 且 num_outputs != output_size → FAILED；
 *   - 成功写出：split_dim（int）、size_splits（std::vector<int64_t>）、input_size（int）、
 *     num_outputs（int）、num_split（int，= output_size）、name（迁移前 node->name() →
 *     original_type（"ai.onnx::13::Split"）与 DynamicInputRegister("x")/
 *     DynamicOutputRegister("y")（UT 以 GetDynamicInputNum/GetDynamicOutputNum 断言）；
 *   - 迁移后新增失败分支：非法 attribute JSON / i、ints 键类型非法（nlohmann 抛异常）→ FAILED。
 *
 * 覆盖范围与限制（如实说明）：
 *   - **output_size**：取自 op_src.GetOutputsSize()（迁移前为 NodeProto::output_size()）；
 *     UT 用 DynamicOutputRegister("y", n) 在 op_src 上挂载 n 个输出构造 output_size == n，
 *     未挂载输出的裸 op_src 其 GetOutputsSize() 为 0（与迁移前空 NodeProto 一致）；
 *     input_size 同理用 DynamicInputRegister("x", n) 挂载；
 *   - 拆图用例检查 SplitV 的静态长度，以及负轴、越界轴、动态形状的分流。
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失，不在覆盖范围；
 *   - Split 的数值语义（沿 axis 切分张量）不属于插件解析契约，由 om 端整网/数值验证覆盖
 *     （见 om/gen_model_split.py）。
 * 建议放置：conversion/split_d/tests/ut/framework/test_split_onnx_plugin.cpp，
 * include 相对路径写 "../../../framework/split_onnx_plugin.cpp"
 * （与仓内 conversion/<op>/tests/ut/framework 下其它用例的写法一致）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../../framework/split_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& name, const std::string& attrs)
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

ge::Operator CreateSourceOperator(const std::string& attrs) { return CreateSourceOperator("src", attrs); }

// 迁移前失败判定发生在写属性之前：失败时 op_dest 必须完全未被写入。
void ExpectNoAttributes(const ge::Operator& op_dest)
{
    int32_t int_value = 0;
    EXPECT_EQ(op_dest.GetAttr("split_dim", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("input_size", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("num_outputs", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("num_split", int_value), ge::GRAPH_FAILED);
    std::vector<int64_t> vec_value;
    EXPECT_EQ(op_dest.GetAttr("size_splits", vec_value), ge::GRAPH_FAILED);
    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("original_type", str_value), ge::GRAPH_FAILED);
}

struct SplitAttrs {
    int split_dim = 0;
    std::vector<int64_t> size_splits;
    int input_size = 0;
    int num_outputs = 0;
    int num_split = 0;
    std::string name;
};

void ExpectAttrs(const ge::Operator& op_dest, const SplitAttrs& expected)
{
    int32_t int_value = -1;
    EXPECT_EQ(op_dest.GetAttr("split_dim", int_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(int_value, expected.split_dim);
    EXPECT_EQ(op_dest.GetAttr("input_size", int_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(int_value, expected.input_size);
    EXPECT_EQ(op_dest.GetAttr("num_outputs", int_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(int_value, expected.num_outputs);
    EXPECT_EQ(op_dest.GetAttr("num_split", int_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(int_value, expected.num_split);

    std::vector<int64_t> vec_value;
    EXPECT_EQ(op_dest.GetAttr("size_splits", vec_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(vec_value, expected.size_splits);

    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_SUCCESS);
    EXPECT_EQ(str_value, expected.name);
}
} // namespace

// 场景1：无 attribute 键——全部落默认值（axis 0、split 空、num_outputs 0、num_split=output_size=0），
// name 取自 op_src 自身名称
TEST(OnnxSplitPluginTest, UseDefaultsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("split_node");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.name = "split_node";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景1：空属性数组——同上
TEST(OnnxSplitPluginTest, UseDefaultsWhenAttributeListEmpty)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景1：仅给 axis——split_dim 随 axis 取值，其余默认；name 逐次校验
TEST(OnnxSplitPluginTest, ParseAxisOnly)
{
    ge::Operator op_src = CreateSourceOperator("split_1", R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.split_dim = 1;
    expected.name = "split_1";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景1：axis 的三种边界——i 键缺省（proto3 省略零值）→ 0、负值原样透传、正大值原样透传
TEST(OnnxSplitPluginTest, ParseAxisZeroOmittedKeyAndNegative)
{
    // i 键缺省
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2}]})");
        ge::Operator op_dest = CreateOperator("split");
        SplitAttrs expected;
        expected.name = "src";

        EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, expected);
        EXPECT_EQ(expected.split_dim, 0);
    }
    // 负值（ONNX 允许 axis ∈ [-rank, rank)）
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":-1}]})");
        ge::Operator op_dest = CreateOperator("split");
        SplitAttrs expected;
        expected.split_dim = -1;
        expected.name = "src";

        EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, expected);
    }
    // 大值
    {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":3}]})");
        ge::Operator op_dest = CreateOperator("split");
        SplitAttrs expected;
        expected.split_dim = 3;
        expected.name = "src";

        EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, expected);
    }
}

// 场景4（关键差异）：属性解析无 type 校验——axis/split/num_outputs 只要按名字命中就读值
TEST(OnnxSplitPluginTest, AttributeTypeIsNotChecked)
{
    // axis 被误标为 FLOAT(1)，但带 i 键 → 仍按 i 读取
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":1,"f":"2.0","i":7}]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.split_dim = 7;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);

    // split 被误标为 INT(2)、只给 i 不给 ints → ints 为空 → size_splits 空、其余默认
    ge::Operator op_src2 = CreateSourceOperator(R"({"attribute":[{"name":"split","type":2,"i":2}]})");
    ge::Operator op_dest2 = CreateOperator("split");
    SplitAttrs expected2;
    expected2.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src2, op_dest2), domi::SUCCESS);
    ExpectAttrs(op_dest2, expected2);

    // num_outputs 被误标为 STRING(3)、带 i 键 → 仍按 i 读取（独立 if，不在 else-if 链中）
    ge::Operator op_src3 = CreateSourceOperator(R"({"attribute":[{"name":"num_outputs","type":3,"s":"2","i":0}]})");
    ge::Operator op_dest3 = CreateOperator("split");
    SplitAttrs expected3;
    expected3.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src3, op_dest3), domi::SUCCESS);
    ExpectAttrs(op_dest3, expected3);
}

// 场景1：input_size 来自 op_src（迁移前 node->input_size()），随挂载输入个数变化
TEST(OnnxSplitPluginTest, ParseInputSizeFromSourceOp)
{
    const size_t input_num_cases[] = {1, 2, 4};
    for (size_t input_num : input_num_cases) {
        ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":0}]})");
        op_src.DynamicInputRegister("x", static_cast<uint32_t>(input_num));
        ge::Operator op_dest = CreateOperator("split");
        SplitAttrs expected;
        expected.input_size = static_cast<int>(input_num);
        expected.name = "src";

        EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
        ExpectAttrs(op_dest, expected);
    }
}

// 场景2：split 为空且 num_outputs 为 0——两个失败条件均不成立，SUCCESS（显式给零值同样成立）
TEST(OnnxSplitPluginTest, EmptySplitAndZeroNumOutputsAccepted)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"split","type":7,"ints":[]},{"name":"num_outputs","type":2,"i":0}]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
    EXPECT_EQ(op_src.GetOutputsSize(), 0U); // op_src 未挂载输出
}

// 场景1+2：挂载输出个数（DynamicOutputRegister 计入 op_src.GetOutputsSize()）——
// split 元素个数与 output_size 相等 → SUCCESS，num_split 写实际输出个数
TEST(OnnxSplitPluginTest, SucceedWhenSplitSizeEqualsMountedOutputSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"split","type":7,"ints":[2,3]}]})");
    op_src.DynamicOutputRegister("y", 2);
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.size_splits = {2, 3};
    expected.num_split = 2;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景1+2：num_outputs 与挂载的输出个数相等 → SUCCESS（对应失败分支 2 的否定面）
TEST(OnnxSplitPluginTest, SucceedWhenNumOutputsEqualsMountedOutputSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"num_outputs","type":2,"i":3}]})");
    op_src.DynamicOutputRegister("y", 3);
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.num_outputs = 3;
    expected.num_split = 3;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景1：ParseParamsSplitNew 注册动态输入/输出（"x" = 已挂载输入数、"y" = 已挂载输出数）
TEST(OnnxSplitPluginTest, ParseSplitNewRegistersMountedInputOutputCounts)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[]})");
    op_src.DynamicInputRegister("x", 1);
    op_src.DynamicOutputRegister("y", 2);
    ge::Operator op_dest = CreateOperator("split");

    EXPECT_EQ(domi::ParseParamsSplitNew(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 1);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 2);
}

// 场景3（失败分支1）：split 非空且 split_size != output_size → FAILED，且不写任何属性
TEST(OnnxSplitPluginTest, ReturnFailedWhenSplitSizeMismatchesOutputSize)
{
    const char* split_cases[] = {
        R"({"attribute":[{"name":"split","type":7,"ints":[2]}]})",
        R"({"attribute":[{"name":"split","type":7,"ints":[2,3]}]})",
        R"({"attribute":[{"name":"split","type":7,"ints":[1,1,1]}]})",
    };
    for (const char* attrs : split_cases) {
        ge::Operator op_src = CreateSourceOperator(attrs);
        ge::Operator op_dest = CreateOperator("split");

        EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
        ExpectNoAttributes(op_dest);
    }
}

// 场景3（失败分支2）：num_outputs != 0 且 != output_size → FAILED，且不写任何属性
TEST(OnnxSplitPluginTest, ReturnFailedWhenNumOutputsMismatchesOutputSize)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"num_outputs","type":2,"i":3}]})");
    ge::Operator op_dest = CreateOperator("split");

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景4：同名 split 属性重复出现——迁移前循环不清空，逐个**追加**（2 个元素即触发失败判定）
TEST(OnnxSplitPluginTest, DuplicateSplitAttrsAccumulate)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"split","type":7,"ints":[2]},{"name":"split","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("split");

    // 追加后 split_size = 2 != output_size(0) → FAILED；若实现改为"后者覆盖"，size 仍为 1 → 也会失败，
    // 故再补一个"空 + 空"的用例区分：追加写法下仍为空表 → SUCCESS。
    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);

    ge::Operator op_src2 = CreateSourceOperator(
        R"({"attribute":[{"name":"split","type":7,"ints":[1]},{"name":"split","type":7,"ints":[]}]})");
    ge::Operator op_dest2 = CreateOperator("split");
    // 追加语义：size = 1 → FAILED；若"后者覆盖"（空表覆盖），则 SUCCESS——此用例可区分两种实现
    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src2, op_dest2), domi::FAILED);
    ExpectNoAttributes(op_dest2);
}

// 场景4：同名 axis 属性重复——后者覆盖前者（直接赋值，非追加）
TEST(OnnxSplitPluginTest, DuplicateAxisAttrsLastWins)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"axis","type":2,"i":1},{"name":"axis","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.split_dim = 2;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4：未知属性（其它插件的属性名）忽略
TEST(OnnxSplitPluginTest, IgnoreUnknownAttributes)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"equation","type":3,"s":"ij->ji"},{"name":"axis","type":2,"i":1},)"
        R"({"name":"strides","type":7,"ints":[2,2,2,2]}]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.split_dim = 1;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4：attribute 键存在但不是数组——按无属性处理（全部落默认值）
TEST(OnnxSplitPluginTest, AttributeNotArrayFallsBackToDefaults)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":{"name":"axis","type":2,"i":1}})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.name = "src";

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
}

// 场景4：ParseParamsSplitNew——属性解析成功时追加 original_type，其余属性同 ParseParamsSplitAttribute
TEST(OnnxSplitPluginTest, ParseSplitNewSetsOriginalType)
{
    ge::Operator op_src = CreateSourceOperator("split_new", R"({"attribute":[{"name":"axis","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("split");
    SplitAttrs expected;
    expected.split_dim = 1;
    expected.name = "split_new";

    EXPECT_EQ(domi::ParseParamsSplitNew(op_src, op_dest), domi::SUCCESS);
    ExpectAttrs(op_dest, expected);
    std::string original_type;
    EXPECT_EQ(op_dest.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "ai.onnx::13::Split");
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 0);  // op_src 未挂载输入
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 0); // op_src 未挂载输出
}

// 场景4：ParseParamsSplitNew 透传属性解析失败——FAILED 且不写 original_type
TEST(OnnxSplitPluginTest, ParseSplitNewPropagatesAttributeFailure)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"split","type":7,"ints":[2,3]}]})");
    ge::Operator op_dest = CreateOperator("split");

    EXPECT_EQ(domi::ParseParamsSplitNew(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：非法 attribute JSON → FAILED（迁移后新增分支），且不写任何属性
TEST(OnnxSplitPluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("split");

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：i 键值类型非法（字符串而非整数）→ nlohmann 抛异常 → FAILED
TEST(OnnxSplitPluginTest, ReturnFailedWhenIValueNotInt)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axis","type":2,"i":"1"}]})");
    ge::Operator op_dest = CreateOperator("split");

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

// 场景3：ints 键值类型非法（标量而非列表）→ 抛异常 → FAILED
TEST(OnnxSplitPluginTest, ReturnFailedWhenIntsValueNotList)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"split","type":7,"ints":5}]})");
    ge::Operator op_dest = CreateOperator("split");

    EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
    ExpectNoAttributes(op_dest);
}

namespace {
domi::Status BuildSingleInputSplit(const std::vector<int64_t>& shape, int64_t axis, int outputs, ge::Graph& graph)
{
    auto attrs = nlohmann::json{
        {"attribute", {{{"name", "axis"}, {"i", axis}}, {{"name", "num_outputs"}, {"i", outputs}}}}};
    auto src = CreateSourceOperator(attrs.dump());
    src.DynamicInputRegister("x", 1);
    src.DynamicOutputRegister("y", outputs);
    auto dest = CreateOperator("split");
    if (domi::ParseParamsSplitNew(src, dest) != domi::SUCCESS ||
        dest.UpdateInputDesc(0U, ge::TensorDesc(ge::Shape(shape), ge::FORMAT_ND, ge::DT_FLOAT)) != ge::GRAPH_SUCCESS) {
        ADD_FAILURE() << "Unable to prepare Split graph inputs";
        return domi::FAILED;
    }
    return domi::ParseOpToGraphSplitNew(dest, graph);
}

void ExpectSplitOutputs(const ge::Graph& graph, const char* splitType)
{
    for (auto& node : graph.GetDirectNode()) {
        ge::AscendString type;
        ASSERT_EQ(node.GetType(type), ge::GRAPH_SUCCESS);
        if (type != ge::AscendString("NetOutput")) {
            continue;
        }
        ASSERT_EQ(node.GetInputsSize(), 2U);
        for (int port = 0; port < 2; ++port) {
            const auto producer = node.GetInDataNodesAndPortIndexs(port);
            ASSERT_NE(producer.first, nullptr);
            EXPECT_EQ(producer.second, port);
            ASSERT_EQ(producer.first->GetType(type), ge::GRAPH_SUCCESS);
            ASSERT_EQ(type, ge::AscendString(splitType));
            EXPECT_EQ(producer.first->GetOutputsSize(), 2U);
            if (port == 0 && type == ge::AscendString("SplitV")) {
                ge::Tensor sizes;
                ASSERT_EQ(producer.first->GetInputConstData(1, sizes), ge::GRAPH_SUCCESS);
                int64_t values[2] = {};
                ASSERT_EQ(sizes.GetSize(), sizeof(values));
                ASSERT_NE(sizes.GetData(), nullptr);
                std::memcpy(values, sizes.GetData(), sizeof(values));
                EXPECT_EQ(values[0], 3);
                EXPECT_EQ(values[1], 3);
            }
        }
        return;
    }
    FAIL() << "Missing Split graph outputs";
}
} // namespace

TEST(OnnxSplitPluginTest, SplitLastAxisWithNumOutputs)
{
    ge::Graph graph("negative_axis");
    ASSERT_EQ(BuildSingleInputSplit({2, 6}, -1, 2, graph), domi::SUCCESS);
    ExpectSplitOutputs(graph, "SplitV");
}

TEST(OnnxSplitPluginTest, RejectAxisOutsideKnownRank)
{
    for (int axis : {-3, 2}) {
        SCOPED_TRACE(axis);
        ge::Graph graph("invalid_axis");
        EXPECT_EQ(BuildSingleInputSplit({2, 6}, axis, 2, graph), domi::FAILED);
    }
}

TEST(OnnxSplitPluginTest, DeferSizesForUnknownRankOrSplitDimension)
{
    for (const auto& shape : std::vector<std::vector<int64_t>>{{-2}, {}, {2, -1}}) {
        SCOPED_TRACE(::testing::PrintToString(shape));
        ge::Graph graph("dynamic_split");
        ASSERT_EQ(BuildSingleInputSplit(shape, -1, 2, graph), domi::SUCCESS);
        ExpectSplitOutputs(graph, "Split");
    }
}

TEST(OnnxSplitPluginTest, RejectNonpositiveOutputCountBeforeComputingSizes)
{
    ge::Graph graph("no_outputs");
    EXPECT_EQ(BuildSingleInputSplit({2, 6}, -1, 0, graph), domi::FAILED);
}

// 场景4：num_outputs 为 2^32（不可绕过一致性检查）或 2^32+2（不可冒充 2 个输出），以及显式 0 与非零输出冲突 → FAILED
TEST(OnnxSplitPluginTest, ReturnFailedWhenNumOutputsTruncatesOrMismatches)
{
    const char* bad_num_outputs[] = {"4294967296", "4294967298", "0"};
    for (const char* bad_val : bad_num_outputs) {
        SCOPED_TRACE(bad_val);
        const std::string attrs = std::string(R"({"attribute":[{"name":"num_outputs","type":2,"i":)") + bad_val +
                                  R"(}]})";
        ge::Operator op_src = CreateSourceOperator(attrs);
        op_src.DynamicOutputRegister("y", 2);
        ge::Operator op_dest = CreateOperator("split");

        EXPECT_EQ(domi::ParseParamsSplitAttribute(op_src, op_dest), domi::FAILED);
        ExpectNoAttributes(op_dest);
    }
}
