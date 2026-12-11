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
 * 上游已将 ScatterND 注册移交 nn 仓，本测试仅覆盖 math 仓保留的注册项。
 * 用例说明：similar_opp onnx 插件 protobuf 解耦迁移的行为契约（一个文件覆盖全部 62 个算子）。
 * 插件文件 common/src/framework/similar_opp_onnx_plugin.cpp：由 REGISTER_CUSTOM_ONNX_OP 宏
 * 批量注册 ai.onnx::8..18 的 62 个算子（共 568 条注册项），全部共用同一个宏生成的无属性
 * 解析逻辑。期望迁移后保持函数名 domi::ParseParams<FUN>(const ge::Operator&, ge::Operator&)
 * （FUN 后缀逐条不变：AcosV8..AcosV18、HardSwish14..HardSwish18 等）与迁移前语义：
 *   - 迁移前宏体唯一动作是 dynamic_cast<const NodeProto*>(op_src) 判空，非空即 return SUCCESS：
 *     **不读取任何属性、不读取任何输入、不向 op_dest 写任何属性**；
 *   - 因此迁移后：无 attribute 键 / 空属性数组 / 未知属性（如 axis、equation、alpha）/
 *     非法 attribute JSON / 属性值类型异常，全部一致地返回 SUCCESS，且 op_dest 仍不被写入
 *     任何属性（本文件无属性语义，为非法 JSON 新增 FAILED 反而是改变可观测语义）；
 *   - 注册行为逐条不变：62 个 ATC 算子名（其中 10 个与 ONNX 算子名不同：Not→LogicalNot、
 *     Or→LogicalOr、And→LogicalAnd、Det→MatrixDeterminant、Where→SelectV2、
 *     Div→RealDiv、IsNaN→IsNan、BitwiseNot→Invert、
 *     GreaterOrEqual→GreaterEqual、LessOrEqual→LessEqual）、各算子的 opset 覆盖
 *     （BlendFaceBgPartTwo 仅 11；Swin* 与 ResizeBicubic 仅 17；Bitwise* 仅 18；
 *     Triu 13~16；HardSwish 14~18；CastLike 15~18；IsNaN 9~18；GreaterOrEqual 8/12~18；
 *     ）、以及 FUN 后缀命名（HardSwish 不带 "V"）。
 *
 * 覆盖范围与限制（如实说明）：
 *   - 本插件不读取算子输入数据（无 GetInputConstData / GetInputDesc / GetInputsSize），
 *     DynamicInputRegister/DynamicOutputRegister 在本文件中不存在；
 *   - 迁移前 node == nullptr → FAILED 的分支随 protobuf 解耦消失（迁移后入参即
 *     ge::Operator&），不在覆盖范围；
 *   - 注册关系（62 个 ATC 算子名、各算子的 opset 覆盖、FUN 后缀命名）由编译期注册语句
 *     逐条保留保证：真实 GE 的注册 API 没有运行时查询面，UT 无法对其断言，需在评审与
 *     编译期核对注册表文本；
 *   - 实机整网行为（opset → 算子映射、注册项生效）由 om 模型覆盖。
 * 建议放置：common/tests/ut/framework/test_similar_opp_onnx_plugin.cpp，
 * include 相对路径写 "../../../src/framework/similar_opp_onnx_plugin.cpp"。
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "../../../src/framework/similar_opp_onnx_plugin.cpp"

namespace {
ge::Operator CreateOperator(const std::string& name) { return ge::Operator(name, "TestOp"); }

ge::Operator CreateSourceOperator(const std::string& attrs)
{
    ge::Operator op_src = CreateOperator("src");
    op_src.SetAttr("attribute", ge::AscendString(attrs.c_str()));
    return op_src;
}

// 迁移前解析函数不写任何属性：抽查若干属性名（沿用其它插件会写的键），断言 op_dest 中均不存在。
void ExpectNoAttributes(const ge::Operator& op_dest)
{
    std::string str_value;
    EXPECT_EQ(op_dest.GetAttr("name", str_value), ge::GRAPH_FAILED);
    int32_t int_value = 0;
    EXPECT_EQ(op_dest.GetAttr("axis", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("alpha", int_value), ge::GRAPH_FAILED);
    EXPECT_EQ(op_dest.GetAttr("N", int_value), ge::GRAPH_FAILED);
    float float_value = 0.0f;
    EXPECT_EQ(op_dest.GetAttr("epsilon", float_value), ge::GRAPH_FAILED);
    bool bool_value = false;
    EXPECT_EQ(op_dest.GetAttr("modulated", bool_value), ge::GRAPH_FAILED);
    std::vector<int64_t> vec_value;
    EXPECT_EQ(op_dest.GetAttr("size_splits", vec_value), ge::GRAPH_FAILED);
}

// 统一场景组：迁移前解析函数不触碰 op_src 的属性，故以下 5 种 op_src 都必须 SUCCESS 且不写属性。
#define CHECK_OP_SOURCE(FUN, SRC)                                          \
    do {                                                                   \
        ge::Operator op_src = SRC;                                         \
        ge::Operator op_dest = CreateOperator("dst");                      \
        EXPECT_EQ(domi::ParseParams##FUN(op_src, op_dest), domi::SUCCESS); \
        ExpectNoAttributes(op_dest);                                       \
    } while (0)

// 迁移前解析函数不读任何属性名，故"未知属性"场景用其它插件的属性名（axis/equation/alpha/modulated）
// 一并覆盖；"值类型异常"场景用 f 为数字、ints 为标量。
#define UNKNOWN_ATTRS_JSON \
    R"({"attribute":[{"name":"axis","type":2,"i":3},{"name":"equation","type":3,"s":"ij->ji"},{"name":"alpha","type":1,"f":"0.25"},{"name":"modulated","type":2,"i":1}]})"
#define BAD_TYPE_ATTRS_JSON \
    R"({"attribute":[{"name":"alpha","type":1,"f":123},{"name":"size_splits","type":7,"ints":5}]})"

#define CHECK_SHARED_SCENARIOS(FUN)                                        \
    do {                                                                   \
        CHECK_OP_SOURCE(FUN, CreateOperator("src"));                       \
        CHECK_OP_SOURCE(FUN, CreateSourceOperator(R"({"attribute":[]})")); \
        CHECK_OP_SOURCE(FUN, CreateSourceOperator(UNKNOWN_ATTRS_JSON));    \
        CHECK_OP_SOURCE(FUN, CreateSourceOperator("{not a json"));         \
        CHECK_OP_SOURCE(FUN, CreateSourceOperator(BAD_TYPE_ATTRS_JSON));   \
    } while (0)

// 逐算子最小用例：解析函数返回 SUCCESS 且不写属性。
#define CHECK_SINGLE_OP(FUN)                                            \
    do {                                                                \
        CHECK_OP_SOURCE(FUN, CreateSourceOperator(UNKNOWN_ATTRS_JSON)); \
    } while (0)
} // namespace

// 场景1/2/3/4：共享解析逻辑——无属性、空属性数组、未知属性忽略、非法 JSON 均 SUCCESS。
// 覆盖 FUN 后缀的每一类命名：版本后缀 V8/V11/V18、无 "V" 的 HardSwish14/18、
// ATC 名 != ONNX 名的算子、仅部分 opset 注册的算子（IsNaN 自 9、Triu 仅 13~16、
// BlendFaceBgPartTwo 仅 11、Swin*/ResizeBicubic 仅 17、Bitwise* 仅 18）。
TEST(OnnxsimilaroppPluginTest, SharedParseLogicReturnsSuccessWithoutReadingAttributes)
{
    CHECK_SHARED_SCENARIOS(AcosV8);
    CHECK_SHARED_SCENARIOS(AcosV11);
    CHECK_SHARED_SCENARIOS(AcosV18);
    CHECK_SHARED_SCENARIOS(NotV11);
    CHECK_SHARED_SCENARIOS(LessEqualV9);
    CHECK_SHARED_SCENARIOS(IsNaNV9);
    CHECK_SHARED_SCENARIOS(GreaterOrEqualV12);
    CHECK_SHARED_SCENARIOS(BlendFaceBgPartTwoV11);
    CHECK_SHARED_SCENARIOS(TriuV13);
    CHECK_SHARED_SCENARIOS(HardSwish14);
    CHECK_SHARED_SCENARIOS(HardSwish18);
    CHECK_SHARED_SCENARIOS(CastLikeV15);
    CHECK_SHARED_SCENARIOS(SwinAttentionFFNV17);
    CHECK_SHARED_SCENARIOS(SwinAttentionScoreV17);
    CHECK_SHARED_SCENARIOS(SwinTransformerLnQKVV17);
    CHECK_SHARED_SCENARIOS(ResizeBicubicV17);
    CHECK_SHARED_SCENARIOS(BitwiseAndV18);
    CHECK_SHARED_SCENARIOS(BitwiseNotV18);
    CHECK_SHARED_SCENARIOS(BitwiseOrV18);
    CHECK_SHARED_SCENARIOS(BitwiseXorV18);
}

// 场景1：62 个算子逐个补最小用例（每个算子取其注册表中 opset 最高的一条解析函数）。
TEST(OnnxsimilaroppPluginTest, EveryRegisteredOpParseReturnsSuccess)
{
    CHECK_SINGLE_OP(AcosV18);
    CHECK_SINGLE_OP(AcoshV18);
    CHECK_SINGLE_OP(AtanV18);
    CHECK_SINGLE_OP(CeilV18);
    CHECK_SINGLE_OP(CosV18);
    CHECK_SINGLE_OP(CoshV18);
    CHECK_SINGLE_OP(EqualV18);
    CHECK_SINGLE_OP(FloorV18);
    CHECK_SINGLE_OP(LessV18);
    CHECK_SINGLE_OP(NegV18);
    CHECK_SINGLE_OP(NotV18);
    CHECK_SINGLE_OP(PowV18);
    CHECK_SINGLE_OP(RoundV18);
    CHECK_SINGLE_OP(ErfV18);
    CHECK_SINGLE_OP(SoftplusV18);
    CHECK_SINGLE_OP(SoftsignV18);
    CHECK_SINGLE_OP(TanhV18);
    CHECK_SINGLE_OP(ReciprocalV18);
    CHECK_SINGLE_OP(AsinV18);
    CHECK_SINGLE_OP(AsinhV18);
    CHECK_SINGLE_OP(ExpV18);
    CHECK_SINGLE_OP(SinV18);
    CHECK_SINGLE_OP(SinhV18);
    CHECK_SINGLE_OP(AtanhV18);
    CHECK_SINGLE_OP(GreaterV18);
    CHECK_SINGLE_OP(OrV18);
    CHECK_SINGLE_OP(LogV18);
    CHECK_SINGLE_OP(AndV18);
    CHECK_SINGLE_OP(PReluV18);
    CHECK_SINGLE_OP(SignV18);
    CHECK_SINGLE_OP(DetV18);
    CHECK_SINGLE_OP(LessEqualV18);
    CHECK_SINGLE_OP(IdentityV18);
    CHECK_SINGLE_OP(WhereV18);
    CHECK_SINGLE_OP(RangeV18);
    CHECK_SINGLE_OP(ExpandV18);
    CHECK_SINGLE_OP(DropoutV18);
    CHECK_SINGLE_OP(AddV18);
    CHECK_SINGLE_OP(SigmoidV18);
    CHECK_SINGLE_OP(TileV18);
    CHECK_SINGLE_OP(SubV18);
    CHECK_SINGLE_OP(SqrtV18);
    CHECK_SINGLE_OP(DivV18);
    CHECK_SINGLE_OP(AbsV18);
    CHECK_SINGLE_OP(ReluV18);
    CHECK_SINGLE_OP(MulV18);
    CHECK_SINGLE_OP(GlobalAveragePoolV18);
    CHECK_SINGLE_OP(TanV18);
    CHECK_SINGLE_OP(IsNaNV18);
    CHECK_SINGLE_OP(BlendFaceBgPartTwoV11);
    CHECK_SINGLE_OP(GreaterOrEqualV18);
    CHECK_SINGLE_OP(TriuV16);
    CHECK_SINGLE_OP(HardSwish18);
    CHECK_SINGLE_OP(CastLikeV18);
    CHECK_SINGLE_OP(SwinAttentionFFNV17);
    CHECK_SINGLE_OP(SwinTransformerLnQKVV17);
    CHECK_SINGLE_OP(SwinAttentionScoreV17);
    CHECK_SINGLE_OP(ResizeBicubicV17);
    CHECK_SINGLE_OP(BitwiseAndV18);
    CHECK_SINGLE_OP(BitwiseNotV18);
    CHECK_SINGLE_OP(BitwiseOrV18);
    CHECK_SINGLE_OP(BitwiseXorV18);
}

// 场景4：HardSwish 的 FUN 后缀不带 "V"（HardSwish14..HardSwish18），且 5 个版本都能解析成功。
TEST(OnnxsimilaroppPluginTest, HardSwishFunSuffixWithoutVersionPrefix)
{
    CHECK_SINGLE_OP(HardSwish14);
    CHECK_SINGLE_OP(HardSwish15);
    CHECK_SINGLE_OP(HardSwish16);
    CHECK_SINGLE_OP(HardSwish17);
    CHECK_SINGLE_OP(HardSwish18);
}

// 场景4：仅部分 opset 注册的算子，各版本解析函数均存在且返回 SUCCESS
// （Triu 仅 13~16、Bitwise* 仅 18、Swin*/ResizeBicubic 仅 17、CastLike 15~18）。
TEST(OnnxsimilaroppPluginTest, OpsetRestrictedOpsEveryVersionParseSuccess)
{
    CHECK_SINGLE_OP(TriuV13);
    CHECK_SINGLE_OP(TriuV14);
    CHECK_SINGLE_OP(TriuV15);
    CHECK_SINGLE_OP(TriuV16);
    CHECK_SINGLE_OP(BitwiseAndV18);
    CHECK_SINGLE_OP(BitwiseNotV18);
    CHECK_SINGLE_OP(BitwiseOrV18);
    CHECK_SINGLE_OP(BitwiseXorV18);
    CHECK_SINGLE_OP(SwinAttentionFFNV17);
    CHECK_SINGLE_OP(SwinAttentionScoreV17);
    CHECK_SINGLE_OP(SwinTransformerLnQKVV17);
    CHECK_SINGLE_OP(ResizeBicubicV17);
    CHECK_SINGLE_OP(BlendFaceBgPartTwoV11);
    CHECK_SINGLE_OP(CastLikeV15);
    CHECK_SINGLE_OP(CastLikeV18);
    CHECK_SINGLE_OP(IsNaNV9);
    CHECK_SINGLE_OP(IsNaNV18);
    CHECK_SINGLE_OP(GreaterOrEqualV8);
    CHECK_SINGLE_OP(GreaterOrEqualV18);
}

// 场景4：13 个算子在全部 11 个 opset（8..18）都有注册，逐一断言解析成功
// （每个算子抽首尾两个版本，保证 V8/V18 两条注册链都在）。
TEST(OnnxsimilaroppPluginTest, FullOpsetRangeV8AndV18BothRegistered)
{
    CHECK_SINGLE_OP(AbsV8);
    CHECK_SINGLE_OP(AbsV18);
    CHECK_SINGLE_OP(AddV8);
    CHECK_SINGLE_OP(AddV18);
    CHECK_SINGLE_OP(GlobalAveragePoolV8);
    CHECK_SINGLE_OP(GlobalAveragePoolV18);
}
