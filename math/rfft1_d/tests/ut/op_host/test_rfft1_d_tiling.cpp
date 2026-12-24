/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

#include "../../../op_host/rfft1_d_tiling.h"
using namespace std;
using namespace ge;

namespace {
constexpr int64_t RFFT1D_TEST_DIM_16 = 16;
constexpr int64_t RFFT1D_TEST_DIM_64 = 64;
constexpr int64_t RFFT1D_TEST_N_8 = 8;
constexpr int64_t RFFT1D_TEST_N_1024 = 1024;
constexpr int64_t RFFT1D_TEST_N_200000 = 200000;
constexpr int64_t RFFT1D_TEST_N_524288 = 524288;
constexpr int64_t RFFT1D_TEST_FREQ_513 = 513;
constexpr int64_t RFFT1D_TEST_FREQ_5 = 5;
constexpr int64_t RFFT1D_TEST_FREQ_100001 = 100001;
constexpr int64_t RFFT1D_TEST_FREQ_262145 = 262145;
constexpr int64_t RFFT1D_COMPLEX_DIM = 2;
} // namespace

namespace {
constexpr uint32_t RFFT1D_CORE_NUM = 48;
constexpr uint64_t RFFT1D_UB_SIZE = 196608;
constexpr uint32_t RFFT1D_PARSE_CORE_NUM = 48;
constexpr uint64_t RFFT1D_PARSE_UB_SIZE = 262144;
} // namespace

class Rfft1DTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "Rfft1DTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "Rfft1DTiling TearDown" << std::endl; }
};

struct Rfft1DCompileInfo {
    uint32_t coreNum = 0;
    uint64_t ubSizePlatForm = 0;
    bool isAscend310P = false;
};

TEST_F(Rfft1DTiling, ascend910B1_test_tiling__001)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara tilingContextPara(
        "Rfft1D",
        {
            {{{RFFT1D_TEST_DIM_16, RFFT1D_TEST_DIM_64, RFFT1D_TEST_N_1024},
              {RFFT1D_TEST_DIM_16, RFFT1D_TEST_DIM_64, RFFT1D_TEST_N_1024}},
             ge::DT_FLOAT,
             ge::FORMAT_ND},
        },
        {
            {{{RFFT1D_TEST_DIM_16, RFFT1D_TEST_DIM_64, RFFT1D_TEST_FREQ_513, RFFT1D_COMPLEX_DIM},
              {RFFT1D_TEST_DIM_16, RFFT1D_TEST_DIM_64, RFFT1D_TEST_FREQ_513, RFFT1D_COMPLEX_DIM}},
             ge::DT_FLOAT,
             ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(RFFT1D_TEST_N_1024)),
            gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(1)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "4294968320 274877908992 4294967328 274877906945 4398046513152 137438953504 "
                              "2203318288640 68719477762 66383014526976 1593192348709248 4296451072 4402342535168 "
                              "4613555085123584 70368744177664 17408 4398046511104 0 4096 ";
    std::vector<size_t> expectWorkspaces = {2164260864};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(Rfft1DTiling, scalar_input_success)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara para(
        "Rfft1D", {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {{{{1, 1}, {1, 1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(RFFT1D_TEST_N_8)),
         gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(1))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(para, tilingInfo));
}

TEST_F(Rfft1DTiling, large_n_factors_bluestein_success)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara para(
        "Rfft1D", {{{{1, RFFT1D_TEST_N_200000}, {1, RFFT1D_TEST_N_200000}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{1, RFFT1D_TEST_FREQ_100001, RFFT1D_COMPLEX_DIM}, {1, RFFT1D_TEST_FREQ_100001, RFFT1D_COMPLEX_DIM}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(RFFT1D_TEST_N_200000)),
         gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(1))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(para, tilingInfo));
}

TEST_F(Rfft1DTiling, special_length_524288_success)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara para(
        "Rfft1D", {{{{1, RFFT1D_TEST_N_524288}, {1, RFFT1D_TEST_N_524288}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{1, RFFT1D_TEST_FREQ_262145, RFFT1D_COMPLEX_DIM}, {1, RFFT1D_TEST_FREQ_262145, RFFT1D_COMPLEX_DIM}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(RFFT1D_TEST_N_524288)),
         gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(1))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(para, tilingInfo));
}

TEST_F(Rfft1DTiling, invalid_dtype_tiling_failed)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara para(
        "Rfft1D", {{{{RFFT1D_TEST_N_8}, {RFFT1D_TEST_N_8}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{{{RFFT1D_TEST_FREQ_5, RFFT1D_COMPLEX_DIM}, {RFFT1D_TEST_FREQ_5, RFFT1D_COMPLEX_DIM}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(RFFT1D_TEST_N_8)),
         gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(1))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(Rfft1DTiling, invalid_norm_tiling_failed)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara para(
        "Rfft1D", {{{{RFFT1D_TEST_N_8}, {RFFT1D_TEST_N_8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{RFFT1D_TEST_FREQ_5, RFFT1D_COMPLEX_DIM}, {RFFT1D_TEST_FREQ_5, RFFT1D_COMPLEX_DIM}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(RFFT1D_TEST_N_8)),
         gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(0))},
        &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(Rfft1DTiling, invalid_length_tiling_failed)
{
    Rfft1DCompileInfo compileInfo = {RFFT1D_CORE_NUM, RFFT1D_UB_SIZE, true};
    gert::TilingContextPara para("Rfft1D", {{{{RFFT1D_TEST_N_8}, {RFFT1D_TEST_N_8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                 {{{{RFFT1D_TEST_FREQ_5, RFFT1D_COMPLEX_DIM}, {RFFT1D_TEST_FREQ_5, RFFT1D_COMPLEX_DIM}},
                                   ge::DT_FLOAT,
                                   ge::FORMAT_ND}},
                                 {gert::TilingContextPara::OpAttr("n", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
                                  gert::TilingContextPara::OpAttr("norm", Ops::Math::AnyValue::CreateFrom<int64_t>(1))},
                                 &compileInfo);
    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(para, tilingInfo));
}

TEST_F(Rfft1DTiling, tiling_parse_prepare)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    const auto* opImpl = spaceRegistry->GetOpImpl("Rfft1D");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_NE(opImpl->compile_info_creator, nullptr);
    ASSERT_NE(opImpl->compile_info_deleter, nullptr);
    std::unique_ptr<void, decltype(opImpl->compile_info_deleter)> compileInfo(opImpl->compile_info_creator(),
                                                                              opImpl->compile_info_deleter);
    ASSERT_NE(compileInfo.get(), nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", std::to_string(RFFT1D_PARSE_CORE_NUM)},
                                                   {"core_type_list", "AICore"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", std::to_string(RFFT1D_PARSE_UB_SIZE)}};
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);

    gert::OpTilingParseContextBuilder builder;
    builder.OpType("Rfft1D").OpName("Rfft1D");
    builder.IONum(1, 1);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.CompiledInfo(compileInfo.get());
    builder.CompiledJson("{}");
    builder.PlatformInfo(static_cast<const void*>(&platformInfo));
    auto contextHolder = builder.Build();
    ASSERT_NE(contextHolder.GetContext(), nullptr);
    EXPECT_EQ(InvokeTilingParse(opImpl, contextHolder.GetContext()), ge::GRAPH_SUCCESS);
}
