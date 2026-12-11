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
 * 用例说明：Unsqueeze onnx 插件 protobuf 解耦迁移的行为契约（对应插件文件
 * conversion/unsqueeze/framework/unsequeeze_onnx_plugin.cpp，注意文件名拼写为 unsequeeze；
 * 该文件同时注册 Unsqueeze（opset8~12，axes 为属性）与 UnsqueezeV3（opset13~18，
 * axes 为算子输入）两个算子，均需迁移）。
 * 期望迁移后保持签名 domi::ParseParamsUnsqueeze(const ge::Operator&, ge::Operator&) /
 * domi::ParseParamsUnsqueezeV3(const ge::Operator&, ge::Operator&)，并保持迁移前语义：
 *   - ParseParamsUnsqueeze：axes（INTS，type=7，迁移前有 type 校验）→ op_dest 属性
 *     axes（std::vector<int64_t>；注意属性名是复数 axes，与 Squeeze 的 axis 不同）；
 *     axes 多元素保持原顺序；含 0 照原值保留（proto3 里 repeated 字段的元素 0 不会被省略，
 *     "ints":[0,2] 与 "ints":[] 语义完全不同）；含负数（如 -1）按原值透传，不做合法性校验；
 *   - axes 为空（"ints":[] 空列表 / 省略 ints 键（proto3 空 repeated 被省略）/ attribute
 *     数组里没有 axes / 无 attribute 键 / type 不是 INTS 按缺失处理）→ 迁移前打印
 *     "axes is a required argument" 并返回 PARAM_INVALID（domi::PARAM_INVALID，真实 CANN
 *     中值 50331649 = 0x03000001，注意不是 FAILED），且不向 op_dest 写 axes 属性；
 *   - 非法 attribute JSON → 返回 FAILED，不写 axes 属性；
 *   - ParseParamsUnsqueezeV3：不解析任何属性（opset13+ 的 axes 是算子输入，迁移前后插件
 *     都不解析、由框架按输入连接），返回 SUCCESS 且不写 axes 属性。
 * 覆盖不到的路径：opset13+ 的 axes 作为算子输入的部分（V3 分支只做恒返回 SUCCESS），
 * 插件代码内无法观测，需在 om 侧用 opset11（axes 仍为属性）的模型覆盖。
 * include 相对路径按仓内实际 UT 目录调整（建议放置：
 * conversion/unsqueeze/tests/ut/framework/test_unsqueeze_onnx_plugin.cpp）。
 */

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "../../../framework/unsequeeze_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}
} // namespace

// 场景1：正常解析——axes=[3] 单元素写入 op_dest 属性 axes（int64 列表）
TEST(OnnxUnsqueezePluginTest, ParseSingleElementAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[3]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes = {9, 9};

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{3}));
}

// 场景1：正常解析——axes=[1,2] 多元素列表保持原顺序
TEST(OnnxUnsqueezePluginTest, ParseMultipleAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[1,2]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{1, 2}));
}

// 场景4：proto3 零值——axes=[0]：repeated 字段内的元素 0 必须保留（不能当作"空/缺省"）
TEST(OnnxUnsqueezePluginTest, ParseSingleZeroAxis)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes = {9};

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{0}));
}

// 场景4：proto3 零值——axes=[0,2] 多元素中含 0：0 与 2 都要保留、顺序不变；
// 这与 "ints":[]（空列表）是两个完全不同的输入（后者走 PARAM_INVALID 分支）
TEST(OnnxUnsqueezePluginTest, ParseMultipleAxesContainingZero)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,2]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{0, 2}));
}

// 场景1：axes 含负值——按原值透传（ONNX 允许负轴，迁移前不做合法性校验）
TEST(OnnxUnsqueezePluginTest, ParseNegativeAxes)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[-1]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_SUCCESS);
    EXPECT_EQ(axes, (std::vector<int64_t>{-1}));
}

// 场景3：axes 为空数组 []——迁移前 axes.size()==0 即判失败，返回 PARAM_INVALID（非 FAILED），
// 且不写 axes 属性
TEST(OnnxUnsqueezePluginTest, ParseEmptyAxesListIsParamInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::PARAM_INVALID);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景2：axes 属性存在但省略 ints 键（proto3 空 repeated 字段被省略）——等价于空列表，
// 返回 PARAM_INVALID，且不写 axes 属性
TEST(OnnxUnsqueezePluginTest, ParseMissingIntsKeyIsParamInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::PARAM_INVALID);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景2：attribute 数组里没有 axes 属性（只有其它属性）——axes 为空，返回 PARAM_INVALID
TEST(OnnxUnsqueezePluginTest, ParseMissingAxesIsParamInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"other","type":2,"i":1}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::PARAM_INVALID);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景2：op_src 上没有 "attribute" 键——axes 为空，返回 PARAM_INVALID，不写 axes 属性
TEST(OnnxUnsqueezePluginTest, ParseNoAttributeKeyIsParamInvalid)
{
    ge::Operator op_src = CreateOperator("src");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::PARAM_INVALID);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景4：axes 的 type 不是 INTS——迁移前有显式 type 校验（只有 type==INTS 才取值），
// 校验不通过按缺失处理：axes 为空，返回 PARAM_INVALID。
// 第二段用"type=INT 却带 ints 字段"的畸形组合，专门校验 type 门禁没有被迁移弄丢
// （丢门禁的实现只看 name==axes 就取 ints，会把 [5] 当合法 axes 写出去）
TEST(OnnxUnsqueezePluginTest, IgnoreAxesWithMismatchedTypeIsParamInvalid)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":2,"i":2}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::PARAM_INVALID);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);

    ge::Operator op_src_malformed = CreateSourceOperator(
        R"({"attribute":[{"name":"axes","type":2,"i":2,"ints":[5]}]})");
    ge::Operator op_dest_malformed = CreateOperator("unsqueeze_malformed");
    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src_malformed, op_dest_malformed), domi::PARAM_INVALID);
    EXPECT_EQ(op_dest_malformed.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// 场景3：非法 attribute JSON——返回 FAILED（与"缺 axes"的 PARAM_INVALID 区分）
TEST(OnnxUnsqueezePluginTest, ReturnFailedWhenAttributeJsonInvalid)
{
    ge::Operator op_src = CreateSourceOperator("{");
    ge::Operator op_dest = CreateOperator("unsqueeze");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueeze(op_src, op_dest), domi::FAILED);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);
}

// UnsqueezeV3（同文件注册，opset13+ 的 axes 为算子输入）：不解析属性，恒返回 SUCCESS，
// 不写 axes 属性——属性给不给、给什么值都不影响
TEST(OnnxUnsqueezePluginTest, UnsqueezeV3ParsesNothingAndReturnsSuccess)
{
    ge::Operator op_src = CreateSourceOperator(R"({"attribute":[{"name":"axes","type":7,"ints":[0,2]}]})");
    ge::Operator op_dest = CreateOperator("unsqueeze_v3");
    std::vector<int64_t> axes;

    EXPECT_EQ(domi::ParseParamsUnsqueezeV3(op_src, op_dest), domi::SUCCESS);
    EXPECT_EQ(op_dest.GetAttr("axes", axes), ge::GRAPH_FAILED);

    // 无 attribute 键时同样返回 SUCCESS（V3 不依赖属性）
    ge::Operator op_src_no_attr = CreateOperator("src");
    ge::Operator op_dest_v3 = CreateOperator("unsqueeze_v3_no_attr");
    EXPECT_EQ(domi::ParseParamsUnsqueezeV3(op_src_no_attr, op_dest_v3), domi::SUCCESS);
    EXPECT_EQ(op_dest_v3.GetAttr("axes", axes), ge::GRAPH_FAILED);
}
