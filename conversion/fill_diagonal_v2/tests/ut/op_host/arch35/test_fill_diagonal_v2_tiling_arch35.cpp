/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include "../../../../op_host/fill_diagonal_v2_tiling.h"

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"

using namespace std;
using namespace gert;
using namespace optiling;

namespace {
constexpr int64_t FILL_DIAGONAL_CORE_NUM = 48;
constexpr uint64_t FILL_DIAGONAL_UB_SIZE = 196608;
constexpr uint64_t FILL_DIAGONAL_SYS_WORKSPACE_SIZE = 16777216;
constexpr int64_t FILL_DIAGONAL_TEST_SIDE = 16;
constexpr int64_t FILL_DIAGONAL_RECT_ROWS = 8;
constexpr int64_t FILL_DIAGONAL_RECT_COLS = 3;
constexpr int64_t FILL_DIAGONAL_RANK_EXCEED_DIM = 2;
constexpr const char* FILL_DIAGONAL_PARSE_CORE_NUM = "48";
constexpr const char* FILL_DIAGONAL_PARSE_UB_SIZE = "262144";
constexpr uint32_t FILL_DIAGONAL_INPUT_NUM = 2;
constexpr uint32_t FILL_DIAGONAL_OUTPUT_NUM = 1;
} // namespace

class FillDiagonalV2TilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "FillDiagonalV2 TilingArch35 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "FillDiagonalV2 TilingArch35 TearDown" << std::endl; }
};

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_float)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "256 17 256 196608 32 32 ";
    std::vector<size_t> expectWorkspaces = {FILL_DIAGONAL_SYS_WORKSPACE_SIZE};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_float_cube)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {
            {{{16, 16, 16}, {16, 16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "4096 273 4096 196608 85 101 ";
    std::vector<size_t> expectWorkspaces = {FILL_DIAGONAL_SYS_WORKSPACE_SIZE};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_float16)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND}, {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "256 17 256 196608 64 64 ";
    std::vector<size_t> expectWorkspaces = {FILL_DIAGONAL_SYS_WORKSPACE_SIZE};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_small_shape_less_than_cache_line)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{3, 3, 3, 3}, {3, 3, 3, 3}}, ge::DT_INT16, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT16, ge::FORMAT_ND}},
        {
            {{{3, 3, 3, 3}, {3, 3, 3, 3}}, ge::DT_INT16, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0U, "81 40 81 196608 81 81 ",
                    {FILL_DIAGONAL_SYS_WORKSPACE_SIZE});
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 1U);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_small_shape_two_cache_lines)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2", {{{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND}},
        {
            {{{8, 8}, {8, 8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0U, "64 9 64 196608 32 32 ",
                    {FILL_DIAGONAL_SYS_WORKSPACE_SIZE});
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 2U);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_rank1_abnormal)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2", {{{{5}, {5}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{5}, {5}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {
            {{{5}, {5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_dims_not_equal_abnormal)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{2, 2, 3}, {2, 2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{2, 2, 3}, {2, 2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {
            {{{2, 2, 3}, {2, 2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_invalid_dtype_uint16_rejected)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{16, 16}, {16, 16}}, ge::DT_UINT16, ge::FORMAT_ND}, {{{16, 16}, {16, 16}}, ge::DT_UINT16, ge::FORMAT_ND}},
        {
            {{{16, 16}, {16, 16}}, ge::DT_UINT16, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_dtype_mismatch_rejected)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};

    gert::TilingContextPara tilingContextPara(
        "FillDiagonalV2",
        {{{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{16, 16}, {16, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {
            {{{16, 16}, {16, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

static void RunFillDiagonalV2DtypeCase(ge::DataType dtype, int64_t n, bool wrap = false)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};
    gert::TilingContextPara para(
        "FillDiagonalV2", {{{{n, n}, {n, n}}, dtype, ge::FORMAT_ND}, {{{n, n}, {n, n}}, dtype, ge::FORMAT_ND}},
        {{{{n, n}, {n, n}}, dtype, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(wrap))}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 0);
    EXPECT_GT(tilingInfo.blockNum, 0U);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_all_dtypes)
{
    RunFillDiagonalV2DtypeCase(ge::DT_INT8, FILL_DIAGONAL_TEST_SIDE);
    RunFillDiagonalV2DtypeCase(ge::DT_UINT8, FILL_DIAGONAL_TEST_SIDE);
    RunFillDiagonalV2DtypeCase(ge::DT_BOOL, FILL_DIAGONAL_TEST_SIDE);
    RunFillDiagonalV2DtypeCase(ge::DT_BF16, FILL_DIAGONAL_TEST_SIDE);
    RunFillDiagonalV2DtypeCase(ge::DT_INT64, FILL_DIAGONAL_TEST_SIDE);
    RunFillDiagonalV2DtypeCase(ge::DT_DOUBLE, FILL_DIAGONAL_TEST_SIDE);
    RunFillDiagonalV2DtypeCase(ge::DT_FLOAT, FILL_DIAGONAL_TEST_SIDE, true);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_rect_wrap_variants)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};
    for (bool wrap : {false, true}) {
        gert::TilingContextPara para(
            "FillDiagonalV2",
            {{{{FILL_DIAGONAL_RECT_ROWS, FILL_DIAGONAL_RECT_COLS}, {FILL_DIAGONAL_RECT_ROWS, FILL_DIAGONAL_RECT_COLS}},
              ge::DT_FLOAT,
              ge::FORMAT_ND},
             {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {{{{FILL_DIAGONAL_RECT_ROWS, FILL_DIAGONAL_RECT_COLS}, {FILL_DIAGONAL_RECT_ROWS, FILL_DIAGONAL_RECT_COLS}},
              ge::DT_FLOAT,
              ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(wrap))}, &compileInfo);
        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(para, tilingInfo));
        EXPECT_EQ(tilingInfo.tilingKey, 0);
    }
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_rank_exceeds_max)
{
    optiling::FillDiagonalV2CompileInfo compileInfo = {FILL_DIAGONAL_CORE_NUM, FILL_DIAGONAL_UB_SIZE,
                                                       FILL_DIAGONAL_SYS_WORKSPACE_SIZE};
    gert::TilingContextPara para(
        "FillDiagonalV2",
        {{{{FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM},
           {FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM}},
          ge::DT_FLOAT,
          ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM},
           {FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM,
            FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM, FILL_DIAGONAL_RANK_EXCEED_DIM}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("wrap", Ops::Math::AnyValue::CreateFrom<bool>(false))}, &compileInfo);
    ExecuteTestCase(para, ge::GRAPH_FAILED);
}

TEST_F(FillDiagonalV2TilingArch35, test_fill_diagonal_v2_tiling_parse_prepare)
{
    auto spaceRegistry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(spaceRegistry, nullptr);
    const auto* opImpl = spaceRegistry->GetOpImpl("FillDiagonalV2");
    ASSERT_NE(opImpl, nullptr);
    ASSERT_NE(opImpl->tiling_parse, nullptr);
    ASSERT_NE(opImpl->compile_info_creator, nullptr);
    ASSERT_NE(opImpl->compile_info_deleter, nullptr);
    std::unique_ptr<void, decltype(opImpl->compile_info_deleter)> compileInfo(opImpl->compile_info_creator(),
                                                                              opImpl->compile_info_deleter);
    ASSERT_NE(compileInfo.get(), nullptr);

    fe::PlatFormInfos platformInfo;
    ASSERT_TRUE(platformInfo.Init());
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", FILL_DIAGONAL_PARSE_CORE_NUM},
                                                   {"core_type_list", "AICore"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfos);
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", FILL_DIAGONAL_PARSE_UB_SIZE}};
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);

    gert::OpTilingParseContextBuilder builder;
    builder.OpType("FillDiagonalV2").OpName("FillDiagonalV2");
    builder.IONum(FILL_DIAGONAL_INPUT_NUM, FILL_DIAGONAL_OUTPUT_NUM);
    builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.InputTensorDesc(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
    builder.CompiledInfo(compileInfo.get());
    builder.CompiledJson("{}");
    builder.PlatformInfo(static_cast<const void*>(&platformInfo));
    auto contextHolder = builder.Build();
    ASSERT_NE(contextHolder.GetContext(), nullptr);
    EXPECT_EQ(InvokeTilingParse(opImpl, contextHolder.GetContext()), ge::GRAPH_SUCCESS);
}
