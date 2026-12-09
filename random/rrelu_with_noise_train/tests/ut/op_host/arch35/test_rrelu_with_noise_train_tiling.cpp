/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_rrelu_with_noise_train_tiling.cpp
 * \brief RreluWithNoiseTrain tiling UT
 */

#include <iostream>
#include <gtest/gtest.h>
#include <vector>
#include <map>
#include "err_mgr.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/rrelu_with_noise_train_tiling_arch35.h"

namespace {
// random_common 主流程外层聚合日志均为 OP_LOGE_WITHOUT_REPORT（仅 PLOG），负向路径只应有 1 条根因层首错
void ExpectFormalFirstError(const char* code, const std::map<std::string, std::string>& expectArgs)
{
    auto reports = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    ASSERT_NE(reports[0].error_id.get(), nullptr);
    EXPECT_STREQ(reports[0].error_id.get(), code);
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < reports[0].args_key.size(); ++i) {
        args.emplace(reports[0].args_key[i].get(), reports[0].args_value[i].get());
    }
    EXPECT_EQ(args, expectArgs);
}
void ClearErrorManagerQueue()
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    (void)error_message::GetErrMgrRawErrorMessages();
}
} // namespace

// expectTilingData 为 RandomUnifiedSimtTilingDataStruct 按 int64 逐词内存序列化（共 348 词）：
// [0..9] 公共头部（usedCoreNum/outputSize/seed/offset/ubSize(未填充)/extraInt64Param1/
//       prob|extraFloat32Param1 打包/from/range/fromFp32|toFp32 打包），
// [10] splitBlockCount（enableSplitBlocks=false 恒为 0），[11..330] splitBlocks[64]（每块 {numel, gmOffset, grid,
// totalThreads, kernelOffset}）， [331] probDims(int32+padding)，[332..339] probSizes[8]，[340..347]
// probStrides[8]（本算子不使用，全 0） 本算子 lower/upper 填入 fromFp32/toFp32 槽位（第 9 词低 32 位为 lower 位模式、高
// 32 位为 upper 位模式）； seed/offset 为 INT64 输入张量(各 1 元素), tiling 侧恒置 0(kernel 运行时从 GM 读取), kernel
// 直接读 usedCoreNum/outputSize 单块执行(镜像 torch 单 kernel, 不消费 splitBlocks)， 单 tilingKey=100（dtype
// 变体由构建期 DTYPE_X 承担，fp16/bf16/fp32 期望值一致）。 words[16..335]: splitBlocks[1..63] 全 0（63 块 × 5 词 = 315
// 个 0）
#define BLOCKS_TAIL_315                                                                                                \
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " \
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " \
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " \
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " \
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 " \
    "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
// words[336..352]: probDims/probSizes/probStrides（17 个 0）
#define PROB_TAIL_17 "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "

class RreluWithNoiseTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "RreluWithNoiseTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "RreluWithNoiseTiling TearDown" << std::endl; }
};

// fp32 基础用例: 单 splitBlock, 默认区间
// usedCoreNum=64, block0={300000, 0, 624(封顶), 159744, 0(前缀, 运行时加 realOffset)}
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_fp32)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    uint64_t expectTilingKey = 100;
    // word[9] = 0.125f(0x3E000000) | 0.333333f(0x3EAAAA9F)<<32; word[2]/[3] = 0(seed/offset 桩)
    string expectTilingData = "64 300000 0 0 0 0 0 0 0 4515609177309052928 0 0 0 0 0 0 " BLOCKS_TAIL_315 PROB_TAIL_17;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// fp16: tilingKey 仍为 100, tiling 数据与 fp32 完全一致(DTYPE_X 构建期变体)
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_fp16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT16, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT16, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    uint64_t expectTilingKey = 100;
    string expectTilingData = "64 300000 0 0 0 0 0 0 0 4515609177309052928 0 0 0 0 0 0 " BLOCKS_TAIL_315 PROB_TAIL_17;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// bf16: tilingKey 仍为 100, tiling 数据与 fp32 完全一致
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_bf16)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_BF16, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_BF16, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    uint64_t expectTilingKey = 100;
    string expectTilingData = "64 300000 0 0 0 0 0 0 0 4515609177309052928 0 0 0 0 0 0 " BLOCKS_TAIL_315 PROB_TAIL_17;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 多维 shape + 自定义区间: grid 未触顶(199 < 624)
// word[9] = -0.5f(0xBF000000) | 2.0f(0x40000000)<<32
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_fp32_multidim_custom_range)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{37, 86, 16}, {37, 86, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{37, 86, 16}, {37, 86, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{37, 86, 16}, {37, 86, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(-0.5f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(2.0f))},
        &compileInfo);

    uint64_t expectTilingKey = 100;
    // numel=37*86*16=50912, grid=ceil(50912/256)=199(未封顶), totalThreads=199*256=50944
    string expectTilingData = "64 50912 0 0 0 0 0 0 0 4611686021631836160 0 0 0 0 0 0 " BLOCKS_TAIL_315 PROB_TAIL_17;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 正例: lower > upper 不再拦截(不限制值域), 值原样填入 fromFp32/toFp32
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_lower_greater_than_upper)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.5f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.125f))},
        &compileInfo);

    uint64_t expectTilingKey = 100;
    // word[9] = 0.5f(0x3F000000) | 0.125f(0x3E000000)<<32
    string expectTilingData = "64 300000 0 0 0 0 0 0 0 4467570831408496640 0 0 0 0 0 0 " BLOCKS_TAIL_315 PROB_TAIL_17;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

// 负例: x 为不支持的 dtype(DOUBLE)
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_unsupported_dtype)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_DOUBLE, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_DOUBLE, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_DOUBLE, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 负例: seed 张量 dtype 非 INT64
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_seed_wrong_dtype)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 负例: offset 张量元素数非 1
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_offset_wrong_shape)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 负例: noise shape 与 y shape 不一致
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_noise_shape_mismatch)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{299999}, {299999}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("lower", Ops::Math::AnyValue::CreateFrom<float>(0.125f)),
         gert::TilingContextPara::OpAttr("upper", Ops::Math::AnyValue::CreateFrom<float>(0.333333f))},
        &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    // UniqueProcess 根因层 OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON -> EZ0010 唯一首错；incorrect_shapes 为
    // opbase ToString(gert::Shape) 格式 "[d0, d1]"，三段以 ", " / " and " 拼接
    ExpectFormalFirstError("EZ0010", {{"op_name", "RreluWithNoiseTrain"},
                                      {"param_names", "x, y and noise"},
                                      {"incorrect_shapes", "[300000], [300000] and [299999]"},
                                      {"reason", "The shapes of input x, output y and output noise must be the same"}});
}

// 不提供 lower/upper 属性：子类 UniqueProcess 对 lowerAttr/upperAttr 为空以 OP_CHECK_NULL_WITH_CONTEXT 正式上报
// EZ9999（若 attrs 整体为空则由基类 CheckInputsOutputsAndAttrs 同样上报 EZ9999），两条路径首错均唯一
TEST_F(RreluWithNoiseTiling, rrelu_with_noise_tiling_error_code_missing_attr)
{
    optiling::RandomOperatorCompileInfo compileInfo = {64, 131072};
    gert::TilingContextPara tilingContextPara(
        "RreluWithNoiseTrain",
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND}},
        {{{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{300000}, {300000}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {},
        &compileInfo);

    ClearErrorManagerQueue();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    ExpectFormalFirstError("EZ9999", {});
}
