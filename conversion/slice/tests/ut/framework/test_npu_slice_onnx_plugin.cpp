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
 * 用例说明：NPUSlice onnx 插件 protobuf 解耦迁移的行为契约。
 * 插件文件 conversion/slice/framework/npu_slice_onnx_plugin.cpp（注册算子名 "PartitionedCall"，
 * OriginOpType 为 npu::1::NPUSlice 与 ai.onnx::11~18::NPUSlice），期望迁移后的解析函数保持签名
 * domi::ParseParamsSlice(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *
 *   - 头部固定动作（在属性解析之前、失败之前完成）：
 *       DynamicInputRegister("x", 输入个数)（迁移前 node->input_size()，迁移后 op_src.GetInputsSize()）；
 *       DynamicOutputRegister("y", 输出个数)（迁移前 node->output_size()，迁移后 op_src.GetOutputsSize()）；
 *       注册结果由 UT 以 GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言（用
 *       DynamicInputRegister/DynamicOutputRegister 在 op_src 上挂载输入/输出个数构造）；
 *       SetAttr("original_type", "npu::1::NPUSlice")（字符串）；
 *   - offsetss（INTS，type=7，**属性名就是 offsetss 双 s**）与 sizes（INTS，type=7）：
 *       逐元素**累加**（同名属性出现多次时直接 append，没有 clear）；ints 键缺省（proto3 省略
 *       空列表）等价长度 0、不追加元素；负值原值透传（int64 → int 收窄）；
 *       type 非 INTS → 按缺失处理（该属性不产生元素，但**不失败**）；
 *   - 两个属性都不是必选：缺失（含无 "attribute" 键 / 空数组）→ 写空张量并 SUCCESS；
 *   - 成功写出：SetAttr("offsetss", DT_INT32 一维张量)、SetAttr("sizes", DT_INT32 一维张量)
 *     （dims=[元素个数]，FORMAT_ND）、SetAttr("name", op_src 名称)（字符串）；
 *   - 非法 attribute JSON / ints 字段非数组（触发 nlohmann 异常）→ FAILED；
 *   - ParseOpToGraphFn 拆图函数不在本次迁移范围，UT 不覆盖。
 *
 * 覆盖范围与限制（如实说明）：
 *   - "offsetss"/"sizes" 为 DT_INT32 一维张量：UT 校验属性存在性、dtype、字节数、维度与
 *     int32 取值（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据与 desc）；整网效果另由
 *     om 端覆盖（见 om/gen_model_npu_slice.py，观察点在输出切片区间）；
 *   - 输入/输出个数由 UT 通过 op_dest.GetDynamicInputNum("x")/GetDynamicOutputNum("y") 断言。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/slice/tests/ut/framework/test_npu_slice_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "../../../framework/npu_slice_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name.c_str(), "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs, const std::string& name = "src")
{
    ge::Operator op_src = CreateOperator(name);
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

void ExpectInt32TensorAttr(const ge::Operator& op, const char* key, size_t elem_count)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr(key, tensor), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tensor.GetTensorDesc().GetDataType(), ge::DT_INT32);
    EXPECT_EQ(tensor.GetSize(), elem_count * sizeof(int32_t));
}

// 一维 INT32 张量的取值与维度（真实 GE 中 SetAttr/GetAttr 往返保留 Tensor 数据与 desc）
void ExpectInt32TensorValues(const ge::Operator& op, const char* key, const std::vector<int32_t>& expect)
{
    ge::Tensor tensor;
    ASSERT_EQ(op.GetAttr(key, tensor), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tensor.GetSize(), expect.size() * sizeof(int32_t));
    ASSERT_NE(tensor.GetData(), nullptr);
    ASSERT_EQ(tensor.GetTensorDesc().GetShape().GetDimNum(), 1U);
    EXPECT_EQ(tensor.GetTensorDesc().GetShape().GetDim(0), static_cast<int64_t>(expect.size()));
    std::vector<int32_t> actual(expect.size());
    std::memcpy(actual.data(), tensor.GetData(), tensor.GetSize());
    EXPECT_EQ(actual, expect);
}

void ExpectOriginalType(const ge::Operator& op)
{
    std::string original_type;
    ASSERT_EQ(op.GetAttr("original_type", original_type), ge::GRAPH_SUCCESS);
    EXPECT_EQ(original_type, "npu::1::NPUSlice");
}
} // namespace

// 场景1：正常解析——offsetss=[1,2,3]、sizes=[4,5,6] 各写一个 3 元素 INT32 张量；
// 恒定写 original_type 与 name（name 取 op_src 名称）
TEST(OnnxNpuSlicePluginTest, ParseOffsetsAndSizesTensors)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"offsetss","type":7,"ints":[1,2,3]},)"
                                               R"({"name":"sizes","type":7,"ints":[4,5,6]}]})");
    op_src.DynamicInputRegister("x", 2); // 已挂载 2 个输入 / 1 个输出
    op_src.DynamicOutputRegister("y1", 1);
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "offsetss", 3);
    ExpectInt32TensorAttr(op_dest, "sizes", 3);
    ExpectInt32TensorValues(op_dest, "offsetss", {1, 2, 3});
    ExpectInt32TensorValues(op_dest, "sizes", {4, 5, 6});
    EXPECT_EQ(op_dest.GetDynamicInputNum("x"), 2);
    EXPECT_EQ(op_dest.GetDynamicOutputNum("y"), 1);
    ExpectOriginalType(op_dest);
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "src");
}

// 场景2：无 "attribute" 键——两个属性都不是必选，写空张量并 SUCCESS
TEST(OnnxNpuSlicePluginTest, ParseEmptyTensorsWhenNoAttributeKey)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "offsetss", 0);
    ExpectInt32TensorAttr(op_dest, "sizes", 0);
    ExpectOriginalType(op_dest);
}

// 场景4：ints 键缺省（proto3 省略空列表）——按空列表处理，写空张量并 SUCCESS
TEST(OnnxNpuSlicePluginTest, ParseEmptyIntsKeys)
{
    ge::Operator op_src = CreateSourceOperator(
        R"({"attribute":[{"name":"offsetss","type":7},{"name":"sizes","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "offsetss", 0);
    ExpectInt32TensorAttr(op_dest, "sizes", 0);
}

// 场景4：同名属性多次出现——迁移前逐元素 append（无 clear），两段列表拼接；
// 负值（ONNX Slice 允许负偏移）原值透传
TEST(OnnxNpuSlicePluginTest, AccumulateDuplicateAttributes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"offsetss","type":7,"ints":[1,-2]},)"
                                               R"({"name":"offsetss","type":7,"ints":[3]},)"
                                               R"({"name":"sizes","type":7,"ints":[9]}]})");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "offsetss", 3);
    ExpectInt32TensorAttr(op_dest, "sizes", 1);
    ExpectInt32TensorValues(op_dest, "offsetss", {1, -2, 3}); // 两段 append 拼接，负值透传
    ExpectInt32TensorValues(op_dest, "sizes", {9});
}

// 场景4：type 非 INTS——按缺失处理（不产生元素、不失败）；无关属性忽略
TEST(OnnxNpuSlicePluginTest, IgnoreAttributesWithMismatchedType)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"offsetss","type":2,"i":5},)"
                                               R"({"name":"sizes","type":1,"f":"1.0"},)"
                                               R"({"name":"other","type":7,"ints":[1,2,3,4]}]})");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::SUCCESS);
    ExpectInt32TensorAttr(op_dest, "offsetss", 0);
    ExpectInt32TensorAttr(op_dest, "sizes", 0);
}

// 场景1：name 取 op_src 名称（迁移前为 ONNX 节点名 node->name()，解耦后节点名不可达，
// 改用 op_src 自身名称——与仓内其它已迁移插件一致）
TEST(OnnxNpuSlicePluginTest, ParseNameFromSourceOperator)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"offsetss","type":7,"ints":[0]}]})",
                                               "slice_node_1");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::SUCCESS);
    std::string name;
    ASSERT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_SUCCESS);
    EXPECT_EQ(name, "slice_node_1");
    EXPECT_NE(name, "npu_slice");
}

// 场景3：非法 attribute JSON——FAILED（注意 original_type 已在解析前写出，name/张量未写）
TEST(OnnxNpuSlicePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":)");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::FAILED);
    ExpectOriginalType(op_dest);
    ge::Tensor tensor;
    EXPECT_EQ(op_dest.GetAttr("offsetss", tensor), ge::GRAPH_FAILED);
    std::string name;
    EXPECT_EQ(op_dest.GetAttr("name", name), ge::GRAPH_FAILED);
}

// 场景3：ints 字段不是数组（触发 nlohmann 类型异常）——FAILED
TEST(OnnxNpuSlicePluginTest, ReturnFailedWhenIntsIsNotArray)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"offsetss","type":7,"ints":1}]})");
    ge::Operator op_dest = CreateOperator("npu_slice");

    EXPECT_EQ(domi::ParseParamsSlice(op_src, op_dest), domi::FAILED);
}

// 场景4：offsetss / sizes 元素超出 INT32 范围 → FAILED
TEST(OnnxNpuSlicePluginTest, ReturnFailedWhenOffsetsOrSizesExceedInt32Range)
{
    ge::Operator op_src_off = CreateSourceOperator(
        R"({"attribute":[{"name":"offsetss","type":7,"ints":[4294967296]}]})");
    ge::Operator op_dest_off = CreateOperator("npu_slice");
    EXPECT_EQ(domi::ParseParamsSlice(op_src_off, op_dest_off), domi::FAILED);

    ge::Operator op_src_sz = CreateSourceOperator(R"({"attribute":[{"name":"sizes","type":7,"ints":[4294967297]}]})");
    ge::Operator op_dest_sz = CreateOperator("npu_slice");
    EXPECT_EQ(domi::ParseParamsSlice(op_src_sz, op_dest_sz), domi::FAILED);
}
