/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_n_regbase.h
 * \brief
 */

/*!
 * \file test_add_n_tiling.cpp
 * \brief
 */
#include "../../../../op_host/arch35/add_n_tiling_arch35.h"
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
namespace {
constexpr uint64_t CORE_NUM = 64;
constexpr uint64_t UB_SIZE = 253952;
constexpr uint64_t SYS_WORKSPACE = 16ULL * 1024ULL * 1024ULL;
constexpr uint64_t KEY_FULL_LOAD = 101;
constexpr uint64_t KEY_OPT = 102;
constexpr uint64_t KEY_NSPLIT = 103;
// ElewiseTiling: one row of the N-split workspace is align32(M * sizeof(T)).
constexpr int64_t ALIGN_BYTES = 32;

// Raw tiling data, one int64_t per field in the order of AddNTilingData.
struct AddNRawTilingData {
    int64_t dim0;
    int64_t blockFormer;
    int64_t blockNum;
    int64_t ubFormer;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
    int64_t elemNum;
    int64_t sizeN;
    int64_t firstN;
    int64_t loopN;
};

// first group of the baseline: firstN inputs, then loopN groups of 8
void ExpectTilingData(const TilingInfo& info, int64_t dim0, int64_t blockFormer, int64_t blockNum, int64_t sizeN,
                      int64_t firstN, int64_t loopN)
{
    // The tiling data must describe the shape unchanged: the N-split kernel
    // reads dim0, blockFormer and blockNum like the base kernel and derives
    // its units from firstN and loopN.
    ASSERT_NE(info.tilingData, nullptr);
    ASSERT_GE(info.tilingDataSize, sizeof(AddNRawTilingData));
    const auto* data = reinterpret_cast<const AddNRawTilingData*>(info.tilingData.get());
    EXPECT_EQ(data->dim0, dim0);
    EXPECT_EQ(data->blockFormer, blockFormer);
    EXPECT_EQ(data->blockNum, blockNum);
    EXPECT_EQ(data->sizeN, sizeN);
    EXPECT_EQ(data->firstN, firstN);
    EXPECT_EQ(data->loopN, loopN);
}

void ExpectNSplit(const TilingInfo& info, int64_t blockDim, int64_t userWorkspaceBytes)
{
    EXPECT_EQ(static_cast<uint64_t>(info.tilingKey), KEY_NSPLIT);
    // min(coreNum, M tiles x groups)
    EXPECT_EQ(info.blockNum, static_cast<size_t>(blockDim));
    ASSERT_EQ(info.workspaceSizes.size(), 1);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<size_t>(SYS_WORKSPACE + userWorkspaceBytes));
}

void ExpectNoWorkspace(const TilingInfo& info, uint64_t key, int64_t blockDim)
{
    EXPECT_EQ(static_cast<uint64_t>(info.tilingKey), key);
    EXPECT_EQ(info.blockNum, static_cast<size_t>(blockDim));
    ASSERT_EQ(info.workspaceSizes.size(), 1);
    EXPECT_EQ(info.workspaceSizes[0], 0);
}
} // namespace

class AddNTiling : public ::testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddNTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AddNTiling TearDown" << std::endl; }

    // Tiling context of AddN with n 1-D inputs of m elements and the
    // attribute N = attrN.
    template <int64_t m>
    static gert::TilingContextPara MakePara(int64_t n, ge::DataType dtype, int64_t attrN, uint64_t sysWorkspace,
                                            optiling::AddNCompileInfo& compileInfo)
    {
        compileInfo = {CORE_NUM, UB_SIZE, sysWorkspace};
        vector<gert::TilingContextPara::TensorDescription> inputs;
        for (int64_t i = 0; i < n; ++i) {
            inputs.push_back({{{m}, {m}}, dtype, ge::FORMAT_ND});
        }
        return gert::TilingContextPara(
            "AddN", inputs,
            {
                {{{m}, {m}}, dtype, ge::FORMAT_ND},
            },
            {
                gert::TilingContextPara::OpAttr("N", Ops::Math::AnyValue::CreateFrom<int64_t>(attrN)),
            },
            {static_cast<uint32_t>(n)}, {1}, &compileInfo, CORE_NUM, UB_SIZE);
    }

    template <int64_t m>
    static bool Run(int64_t n, ge::DataType dtype, int64_t attrN, uint64_t sysWorkspace, TilingInfo& info)
    {
        optiling::AddNCompileInfo compileInfo;
        return ExecuteTiling(MakePara<m>(n, dtype, attrN, sysWorkspace, compileInfo), info);
    }

    // Schedule mode the tiling asks the runtime for.
    template <int64_t m>
    static uint32_t RunScheduleMode(int64_t n, ge::DataType dtype, int64_t attrN, uint64_t sysWorkspace)
    {
        optiling::AddNCompileInfo compileInfo;
        auto para = MakePara<m>(n, dtype, attrN, sysWorkspace, compileInfo);
        auto bundle = BuildTilingContext(para);
        if (RunTiling(bundle, para) != ge::GRAPH_SUCCESS) {
            return std::numeric_limits<uint32_t>::max();
        }
        return bundle.context->GetScheduleMode();
    }
};

TEST_F(AddNTiling, add_n_tiling)
{
    optiling::AddNCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara("AddN",
                                              {
                                                  {{{1, 1024, 6912}, {1, 1024, 6912}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1, 1024, 6912}, {1, 1024, 6912}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              &compileInfo);
    uint64_t expectTilingKey = 7;
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, expectTilingKey, expectWorkspaces);
}

// The attribute N must equal the number of inputs.
TEST_F(AddNTiling, nsplit_attr_mismatch_failed)
{
    TilingInfo info;
    EXPECT_FALSE(Run<256>(300, ge::DT_FLOAT, 325, SYS_WORKSPACE, info));
}

// fp32 N=325 M=256: one M tile, 41 groups (firstN 5 + 40 x 8).  Every core of
// the base kernel would issue 326 copies; the N-split kernel gives one group
// per core and takes the system workspace plus one align32 row per group.
// Its SyncAll() needs every block resident at once: batch schedule mode.
TEST_F(AddNTiling, nsplit_single_tile_fp32)
{
    TilingInfo info;
    ASSERT_TRUE(Run<256>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE, info));
    ExpectNSplit(info, 41, 41 * 1024);
    ExpectTilingData(info, 256, 512, 1, 325, 5, 40);
    EXPECT_EQ(RunScheduleMode<256>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE), 1U);
}

// With the system workspace reported as 0 the workspace is the rows only.
TEST_F(AddNTiling, nsplit_single_tile_no_sys_workspace)
{
    TilingInfo info;
    ASSERT_TRUE(Run<256>(325, ge::DT_FLOAT, 325, 0, info));
    ASSERT_EQ(info.workspaceSizes.size(), 1);
    EXPECT_EQ(info.workspaceSizes[0], 41 * 1024);
    EXPECT_EQ(info.blockNum, 41);
}

// fp32 N=325 M=4096: 4 M tiles x 41 groups = 164 units on 64 cores.
TEST_F(AddNTiling, nsplit_four_tiles_fp32)
{
    TilingInfo info;
    ASSERT_TRUE(Run<4096>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE, info));
    ExpectNSplit(info, 64, 41 * 16384);
    ExpectTilingData(info, 4096, 1024, 4, 325, 5, 40);
    EXPECT_EQ(RunScheduleMode<4096>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE), 1U);
}

// fp32 N=325 M=16384: 16 M tiles, the largest M split that is admitted.
TEST_F(AddNTiling, nsplit_sixteen_tiles_fp32)
{
    TilingInfo info;
    ASSERT_TRUE(Run<16384>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE, info));
    ExpectNSplit(info, 64, 41 * 65536);
    ExpectTilingData(info, 16384, 1024, 16, 325, 5, 40);
}

// 17 M tiles: beyond the admission, the opt kernel keeps the shape and the
// default schedule mode (no SyncAll).
TEST_F(AddNTiling, seventeen_tiles_stay_opt)
{
    TilingInfo info;
    ASSERT_TRUE(Run<17000>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE, info));
    ExpectNoWorkspace(info, KEY_OPT, 17);
    ExpectTilingData(info, 17000, 1024, 17, 325, 5, 40);
    EXPECT_EQ(RunScheduleMode<17000>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE), 0U);
}

// Fewer than 8 groups (7 here) with a small total: the full-load kernel
// comes first.
TEST_F(AddNTiling, few_groups_full_load)
{
    TilingInfo info;
    ASSERT_TRUE(Run<256>(57, ge::DT_FLOAT, 57, SYS_WORKSPACE, info));
    ExpectNoWorkspace(info, KEY_FULL_LOAD, 1);
    ExpectTilingData(info, 256, 512, 1, 57, 9, 6);
}

// Fewer than 8 groups (7 here) with a total above the full-load limit: the
// opt kernel keeps the shape.
TEST_F(AddNTiling, few_groups_stay_opt)
{
    TilingInfo info;
    ASSERT_TRUE(Run<1024>(57, ge::DT_FLOAT, 57, SYS_WORKSPACE, info));
    ExpectNoWorkspace(info, KEY_OPT, 1);
    ExpectTilingData(info, 1024, 1024, 1, 57, 9, 6);
}

// N=58 is the first N with 8 groups (firstN 2 + 7 x 8); N=64 and N=65 are
// the other end of the first group (firstN 8 and 9).
TEST_F(AddNTiling, nsplit_min_groups)
{
    for (int64_t n = 58; n <= 65; ++n) {
        TilingInfo info;
        ASSERT_TRUE(Run<1024>(n, ge::DT_FLOAT, n, SYS_WORKSPACE, info)) << "N=" << n;
        const int64_t r = n % 8;
        const int64_t firstN = (r <= 1) ? r + 8 : r;
        ExpectNSplit(info, 8, 8 * 4096);
        ExpectTilingData(info, 1024, 1024, 1, n, firstN, 7);
    }
}

// 75 groups on 64 cores: a core processes several groups.
TEST_F(AddNTiling, nsplit_more_groups_than_cores)
{
    TilingInfo info;
    ASSERT_TRUE(Run<256>(600, ge::DT_FLOAT, 600, SYS_WORKSPACE, info));
    ExpectNSplit(info, 64, 75 * 1024);
    ExpectTilingData(info, 256, 512, 1, 600, 8, 74);
}

// 4095 groups is the largest group count the reduce copies admit
// (DataCopyParams.blockCount limit); M = 64 keeps the workspace at 1MB.
TEST_F(AddNTiling, nsplit_max_groups)
{
    TilingInfo info;
    ASSERT_TRUE(Run<64>(32760, ge::DT_FLOAT, 32760, SYS_WORKSPACE, info));
    ExpectNSplit(info, 64, 4095 * 256);
    ExpectTilingData(info, 64, 512, 1, 32760, 8, 4094);
}

// 4096 groups are beyond that limit: the opt kernel keeps the shape, even
// though the workspace (4096 x 256B) would still fit.
TEST_F(AddNTiling, nsplit_too_many_groups_stay_opt)
{
    TilingInfo info;
    ASSERT_TRUE(Run<64>(32768, ge::DT_FLOAT, 32768, SYS_WORKSPACE, info));
    ExpectNoWorkspace(info, KEY_OPT, 1);
    ExpectTilingData(info, 64, 512, 1, 32768, 8, 4095);
}

// 2B: one M tile up to 2048 elements.
TEST_F(AddNTiling, nsplit_single_tile_bf16)
{
    TilingInfo info;
    ASSERT_TRUE(Run<512>(325, ge::DT_BF16, 325, SYS_WORKSPACE, info));
    ExpectNSplit(info, 41, 41 * 1024);
    ExpectTilingData(info, 512, 512, 1, 325, 5, 40);
}

// 8B: one M tile up to 512 elements, so 2048 elements give 4 tiles.
TEST_F(AddNTiling, nsplit_four_tiles_int64)
{
    TilingInfo info;
    ASSERT_TRUE(Run<2048>(325, ge::DT_INT64, 325, SYS_WORKSPACE, info));
    ExpectNSplit(info, 64, 41 * 16384);
    ExpectTilingData(info, 2048, 512, 4, 325, 5, 40);
}

// An unaligned M: the rows are align32(M * sizeof(T)).
TEST_F(AddNTiling, nsplit_unaligned_m)
{
    TilingInfo info;
    ASSERT_TRUE(Run<1000>(325, ge::DT_FLOAT, 325, SYS_WORKSPACE, info));
    ExpectNSplit(info, 41, 41 * ((1000 * 4 + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES));
    ExpectTilingData(info, 1000, 1024, 1, 325, 5, 40);
}
