/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "base/err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_kernel/arch35/neg_struct.h"
#include "atvoss/elewise/elewise_tiling.h"

using namespace std;
using namespace ge;
using namespace NsNeg;

class NegTiling : public testing::Test {
protected:
    void CheckFastTiling(initializer_list<int64_t> x, initializer_list<int64_t> y, ge::DataType dtype, uint32_t layout,
                         uint32_t blocks, const NegFastTilingData& expected, uint32_t cores = 64)
    {
        Ops::Base::ElewiseCompileInfo compileInfo{};
        gert::TilingContextPara para("Neg", {{{x, x}, dtype, ge::FORMAT_ND}}, {{{y, y}, dtype, ge::FORMAT_ND}},
                                     &compileInfo);
        auto bundle = BuildTilingContext(para);
        map<string, string> version = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
        map<string, string> soc = {
            {"ai_core_cnt", to_string(cores)}, {"vector_core_cnt", to_string(cores)}, {"core_type_list", "AICore"}};
        bundle.platformInfo->SetPlatformRes("version", version);
        bundle.platformInfo->SetPlatformRes("SoCInfo", soc);
        bundle.platformInfo->SetCoreNumByCoreType("AICore");
        ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
        auto* context = bundle.context;
        const uint32_t type = dtype == ge::DT_FLOAT ? NEG_MODE_FP32 : NEG_MODE_BF16;
        EXPECT_EQ(context->GetTilingKey(), GET_TPL_TILING_KEY(NEG_FAST_SCHEDULE, type, layout));
        EXPECT_EQ(context->GetBlockDim(), blocks);
        ASSERT_EQ(context->GetWorkspaceNum(), 1U);
        EXPECT_EQ(context->GetWorkspaceSizes(1)[0], 0U);
        const auto* data = context->GetTilingData<NegFastTilingData>();
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(data->count, expected.count);
        EXPECT_EQ(data->perCore, expected.perCore);
        EXPECT_EQ(data->width, expected.width);
        EXPECT_EQ(data->pitch, expected.pitch);
    }
};

TEST_F(NegTiling, neg_test_tiling_float16_input)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Neg",
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(NEG_BASE_SCHEDULE, NEG_MODE_FP16, NEG_TILED);
    string expectTilingData = "64 140737488355329 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(NegTiling, neg_test_tiling_float_input)
{
    CheckFastTiling({8, 8}, {8, 8}, ge::DT_FLOAT, NEG_FIXED + 3, 1, {64, 64, 0, 0});
}

TEST_F(NegTiling, neg_test_tiling_float_ascend350_fallback)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    auto bundle = BuildTilingContext(para);
    map<string, string> version = {{"Short_SoC_version", "Ascend350"}, {"NpuArch", "3510"}};
    bundle.platformInfo->SetPlatformRes("version", version);
    ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), GET_TPL_TILING_KEY(NEG_BASE_SCHEDULE, NEG_MODE_FP32, NEG_TILED));
    const auto* raw = bundle.context->GetRawTilingData();
    ASSERT_NE(raw, nullptr);
    ASSERT_EQ(raw->GetDataSize(), 2 * sizeof(int64_t));
    const auto* data = reinterpret_cast<const int64_t*>(raw->GetData());
    EXPECT_EQ(data[0], 64);
    EXPECT_EQ(data[1], 70368744177665);
}

TEST_F(NegTiling, neg_test_tiling_bf16_split_tail)
{
    CheckFastTiling({4097}, {4097}, ge::DT_BF16, NEG_SPLIT, 2, {4097, 2176, 0, 0});
}

TEST_F(NegTiling, neg_test_tiling_stride_two)
{
    CheckFastTiling({513}, {257, 1}, ge::DT_FLOAT, NEG_STRIDE_TWO, 1, {257, 320, 1, 2});
    CheckFastTiling({4095}, {2048, 1}, ge::DT_FLOAT, NEG_FIXED_LAST, 2, {2048, 1024, 1, 2});
}

TEST_F(NegTiling, neg_test_tiling_padded_rows)
{
    CheckFastTiling({112}, {5, 16}, ge::DT_BF16, NEG_ROW_BLOCK, 1, {5, 5, 16, 24});
}

TEST_F(NegTiling, neg_test_tiling_transposed_rows)
{
    CheckFastTiling({2040}, {2, 64, 8}, ge::DT_FLOAT, NEG_TRANSPOSE, 64, {64, 2, 8, 0});
}

TEST_F(NegTiling, neg_test_tiling_invalid_row_span)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{113}, {113}}, ge::DT_BF16, ge::FORMAT_ND}},
                                 {{{{5, 16}, {5, 16}}, ge::DT_BF16, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(NegTiling, neg_test_tiling_INT32_input)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Neg",
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(NEG_BASE_SCHEDULE, NEG_MODE_INT32, NEG_TILED);
    string expectTilingData = "64 70368744177665 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(NegTiling, neg_test_tiling_int8_input)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Neg",
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_INT8, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(NEG_BASE_SCHEDULE, NEG_MODE_INT8, NEG_TILED);
    string expectTilingData = "64 281474976710657 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(NegTiling, neg_test_tiling_int64_input)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Neg",
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_INT64, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    const uint64_t expectTilingKey = GET_TPL_TILING_KEY(NEG_BASE_SCHEDULE, NEG_MODE_INT64, NEG_TILED);
    string expectTilingData = "64 35184372088833 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(NegTiling, neg_test_tiling_invalid_shape)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Neg",
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8}, {8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(NegTiling, neg_test_tiling_invalid_dtype)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara tilingContextPara("Neg",
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{8, 8}, {8, 8}}, ge::DT_COMPLEX32, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(NegTiling, combined_offsets_must_fit_the_storage)
{
    EXPECT_TRUE(FitsStorage(128, 12, 4, 112));
    EXPECT_FALSE(FitsStorage(128, 13, 4, 112));
    EXPECT_TRUE(FitsStorage(2048, 5, 3, 2040));
    EXPECT_FALSE(FitsStorage(2048, 6, 3, 2040));
    EXPECT_FALSE(FitsStorage(128, 124, 4, 1));
    EXPECT_FALSE(FitsStorage(128, -1, 2, 1));
    EXPECT_FALSE(FitsStorage(128, 1, -1, 1));
    EXPECT_FALSE(FitsStorage(INT64_MAX, INT64_MAX, 1, 1));
}

TEST_F(NegTiling, dense_multi_tile_uses_fast_data)
{
    CheckFastTiling({16385}, {16385}, ge::DT_FLOAT, NEG_DENSE_TILES, 1, {16385, 16448, 0, 0}, 1);
}

TEST_F(NegTiling, full_width_rows_and_transpose)
{
    CheckFastTiling({49152}, {2, 16384}, ge::DT_BF16, NEG_ROW_BLOCK, 2, {2, 1, 16384, 32768});
    CheckFastTiling({57344}, {2, 2, 8192}, ge::DT_FLOAT, NEG_TRANSPOSE, 2, {2, 2, 8192, 0});
}

TEST_F(NegTiling, single_head_uses_padded_rows_across_three_tiles)
{
    CheckFastTiling({40960}, {3, 8192}, ge::DT_FLOAT, NEG_ROWS, 1, {24576, 24576, 8192, 16384}, 1);
}

TEST_F(NegTiling, invalid_row_widths)
{
    auto reject = [](int64_t span, initializer_list<int64_t> shape) {
        Ops::Base::ElewiseCompileInfo compileInfo{};
        gert::TilingContextPara para("Neg", {{{{span}, {span}}, ge::DT_BF16, ge::FORMAT_ND}},
                                     {{{shape, shape}, ge::DT_BF16, ge::FORMAT_ND}}, &compileInfo);
        ExecuteTestCase(para, ge::GRAPH_FAILED);
    };
    reject(1, {2, 0});
    reject(120000, {2, 40000});
    reject(1, {2, 2, 0});
    reject(280000, {2, 2, 40000});
    reject(57344, {1, 4, 8192});
}

TEST_F(NegTiling, invalid_platform_or_workspace)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);
    auto bundle = BuildTilingContext(para, false);
    EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
    para.coreNum_ = 0;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
    para.coreNum_ = 64;
    para.ubSize_ = 0;
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(NegTiling, mismatched_dtype)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{64}, {64}}, ge::DT_BF16, ge::FORMAT_ND}}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(NegTiling, insufficient_ub_for_stride_two)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{513}, {513}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{257, 1}, {257, 1}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo, 64,
                                 NEG_BUFFER_COUNT * NEG_TILE_BYTES * NEG_PAIR_STRIDE);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(NegTiling, base_tiling_reports_insufficient_ub_once)
{
    // The host UT executable does not load the nnopbase error registry.
    constexpr char executionError[] = R"json({"error_info_list":[
        {"errClass":"Nnopbase Errors","errTitle":"Execution_Error","ErrCode":"EZ1008",
         "ErrMessage":"Failed to execute operator %s. Reason: %s.","Arglist":"opName, reason",
         "suggestion":{"Possible Cause":"N/A","Solution":"Check the tiling function."}}
    ]})json";
    ASSERT_EQ(error_message::RegisterFormatErrorMessage(executionError, sizeof(executionError) - 1), 0);
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                 {{{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, &compileInfo, 64, NEG_UB_ALIGN_BYTES);
    auto bundle = BuildTilingContext(para);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
    const auto reports = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    const auto& report = reports.front();
    EXPECT_STREQ(report.error_id.get(), "EZ1008");
    ASSERT_EQ(report.args_key.size(), 2U);
    ASSERT_EQ(report.args_value.size(), 2U);
    map<string, string> args;
    for (size_t i = 0; i < report.args_key.size(); ++i) {
        ASSERT_NE(report.args_key[i], nullptr);
        ASSERT_NE(report.args_value[i], nullptr);
        args.emplace(report.args_key[i].get(), report.args_value[i].get());
    }
    EXPECT_EQ(args["opName"], "Neg");
    EXPECT_EQ(args["reason"], "RunBaseTiling DoTiling precheck failed, rc=" + to_string(ge::GRAPH_FAILED) +
                                  ", outputDtype=DT_FLOAT16, UB bytes=32, required=1024");
}

TEST_F(NegTiling, base_tiling_accepts_one_vector_per_buffer)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    constexpr uint32_t minBytes = 4 * NEG_VECTOR_BYTES;
    gert::TilingContextPara para("Neg", {{{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                 {{{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, &compileInfo, 64, minBytes);
    auto bundle = BuildTilingContext(para);
    ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
    const auto* data = bundle.context->GetTilingData<Ops::Base::EleBaseTilingData16B>();
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->ubFormer, NEG_VECTOR_BYTES / sizeof(uint16_t));
}

TEST_F(NegTiling, base_tiling_does_not_repeat_lower_layer_error)
{
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::INTERNAL_MODE), 0);
    Ops::Base::ElewiseCompileInfo compileInfo{};
    gert::TilingContextPara para("Neg", {{{{0}, {0}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                 {{{{0}, {0}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, &compileInfo);
    auto bundle = BuildTilingContext(para);
    (void)error_message::GetErrMgrRawErrorMessages();
    EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
    const auto reports = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(reports.size(), 1U);
    ASSERT_NE(reports.front().error_message, nullptr);
    EXPECT_NE(string(reports.front().error_message.get()).find("dim can not be 0"), string::npos);
}

TEST_F(NegTiling, launch_setter_failures_stop_both_schedules)
{
    Ops::Base::ElewiseCompileInfo compileInfo{};
    for (const auto dtype : {ge::DT_FLOAT, ge::DT_FLOAT16}) {
        gert::TilingContextPara para("Neg", {{{{64}, {64}}, dtype, ge::FORMAT_ND}},
                                     {{{{64}, {64}}, dtype, ge::FORMAT_ND}}, &compileInfo);
        for (const auto index : {gert::TilingContext::kOutputTilingKey, gert::TilingContext::kOutputSimdNumBlocks}) {
            auto bundle = BuildTilingContext(para);
            ASSERT_NE(bundle.context, nullptr);
            auto* raw = reinterpret_cast<gert::KernelContext*>(bundle.context)->GetContext();
            auto& slot = raw->values[raw->input_size + index];
            auto* saved = slot;
            ASSERT_NE(saved, nullptr);
            slot = nullptr;
            const auto status = RunTiling(bundle, para);
            slot = saved;
            EXPECT_EQ(status, ge::GRAPH_FAILED);
        }
    }
}
