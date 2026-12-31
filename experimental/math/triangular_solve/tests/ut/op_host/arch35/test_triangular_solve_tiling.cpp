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
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/triangular_solve_panel_tiling.h"
#include "../../../../op_kernel/triangular_solve_tiling_data.h"
#include "../../../../op_kernel/triangular_solve_tiling_key.h"

namespace {
using Ops::Math::AnyValue;
using namespace NsTriangularSolve;
using Tensor = gert::TilingContextPara::TensorDescription;
using Dims = std::initializer_list<int64_t>;
constexpr uint32_t TEST_CORES = 56;
constexpr uint64_t TEST_L2_BYTES = 32ULL * 1024 * 1024;

class TriangularSolveTiling : public testing::Test {
protected:
    gert::TilingContextPara MakeSolve(Dims a, Dims b, Dims x, Dims m, ge::DataType dtype = ge::DT_FLOAT,
                                      bool upper = false, bool unit = true)
    {
        return gert::TilingContextPara("TriangularSolve",
                                       {Tensor({a, a}, dtype, ge::FORMAT_ND), Tensor({b, b}, dtype, ge::FORMAT_ND)},
                                       {Tensor({x, x}, dtype, ge::FORMAT_ND), Tensor({m, m}, dtype, ge::FORMAT_ND)},
                                       {{"upper", AnyValue::CreateFrom<bool>(upper)},
                                        {"transpose", AnyValue::CreateFrom<bool>(false)},
                                        {"unitriangular", AnyValue::CreateFrom<bool>(unit)}},
                                       &info_, TEST_CORES);
    }

    void Check(const gert::TilingContextPara& para, uint64_t expectedKey = 0, uint32_t blocks = 1,
               uint64_t cacheBytes = TEST_L2_BYTES, uint32_t cores = TEST_CORES)
    {
        auto bundle = BuildTilingContext(para);
        std::map<std::string, std::string> soc = {{"ai_core_cnt", std::to_string(cores)},
                                                  {"vector_core_cnt", std::to_string(cores)},
                                                  {"core_type_list", "AICore"},
                                                  {"l2_size", std::to_string(cacheBytes)}};
        bundle.platformInfo->SetPlatformRes("SoCInfo", soc);
        bundle.platformInfo->SetCoreNumByCoreType("AICore");
        const auto status = RunTiling(bundle, para);
        if (expectedKey == 0) {
            EXPECT_EQ(status, ge::GRAPH_FAILED);
            return;
        }
        ASSERT_EQ(status, ge::GRAPH_SUCCESS);
        EXPECT_EQ(bundle.context->GetTilingKey(), GET_TPL_TILING_KEY(expectedKey));
        EXPECT_EQ(bundle.context->GetBlockDim(), blocks);
        ASSERT_EQ(bundle.context->GetWorkspaceNum(), 1U);
        EXPECT_EQ(bundle.context->GetWorkspaceSizes(1)[0], 0U);
    }

    optiling::TriangularSolveCompileInfo info_{};
};

TEST_F(TriangularSolveTiling, PanelLimitsAndStreamFallback)
{
    constexpr int64_t maxWidth = INT32_MAX / sizeof(float);
    Check(MakeSolve({512, 512}, {512, 128}, {512, 128}, {512, 512}, ge::DT_BF16), KEY_PANEL, 2);
    Check(MakeSolve({513, 513}, {513, 128}, {513, 128}, {513, 513}, ge::DT_BF16));
    Check(MakeSolve({513, 513}, {513, 128}, {513, 128}, {513, 513}), KEY_STREAM, 2);
    Check(MakeSolve({1, 1}, {1, maxWidth}, {1, maxWidth}, {1}, ge::DT_BF16), KEY_PANEL, TEST_CORES);
    Check(MakeSolve({1, 1}, {1, maxWidth + 1}, {1, maxWidth + 1}, {1}, ge::DT_BF16));
}

TEST_F(TriangularSolveTiling, PlatformCoreAndCacheLimits)
{
    constexpr uint32_t limitedCores = 53;
    constexpr int64_t matrixBytes = 64 * 64 * sizeof(float);
    for (uint64_t cache : {TEST_L2_BYTES, TEST_L2_BYTES / 2}) {
        const int64_t limit = cache / matrixBytes;
        for (int64_t batches : {limit, limit + 1}) {
            const auto para = MakeSolve({batches, 64, 64}, {batches, 64, 128}, {batches, 64, 128}, {batches, 64, 64});
            Check(para, KEY_RESIDENT, batches == limit ? TEST_CORES : limitedCores, cache);
            Check(para, KEY_RESIDENT, 16, cache, 16);
        }
    }
    Check(MakeSolve({3, 3}, {3, 4}, {3, 4}, {1}), 0, 1, TEST_L2_BYTES, 0);
}

TEST_F(TriangularSolveTiling, RejectInvalidRanksAndMatrices)
{
    Check(MakeSolve({3, 3}, {3, 4}, {3, 4}, {1}, ge::DT_FLOAT16));
    Check(MakeSolve({3}, {3, 4}, {3, 4}, {3, 3}));
    Check(MakeSolve({3, 3}, {3}, {3, 4}, {3, 3}));
    Check(MakeSolve({3, 3}, {3, 4}, {1, 1, 1, 1, 1, 1, 1, 3, 4}, {1}));
    Check(MakeSolve({2, 3, 3}, {3, 4}, {3, 4}, {1}));
    Check(MakeSolve({3, 2}, {3, 4}, {3, 4}, {3, 3}));
    Check(MakeSolve({2, 2}, {3, 4}, {3, 4}, {2, 2}));
    Check(MakeSolve({3, 3}, {3, 4}, {2, 4}, {3, 3}));
    Check(MakeSolve({3, 3}, {3, 4}, {3, 5}, {3, 3}));
    Check(MakeSolve({3, 3}, {3, 4}, {3, 4}, {3, 4}));
    Check(MakeSolve({3, 3}, {3, 4}, {3, 4}, {2}));
    Check(MakeSolve({3, 3}, {3, -1}, {3, -1}, {1}));
}

TEST_F(TriangularSolveTiling, BatchBroadcastAndPlaceholder)
{
    Check(MakeSolve({2, 3, 3}, {3, 3, 4}, {3, 3, 4}, {3, 3, 3}));
    Check(MakeSolve({1, 3, 3}, {1, 3, 4}, {2, 3, 4}, {2, 3, 3}));
    Check(MakeSolve({2, 3, 3}, {3, 4}, {2, 3, 4}, {1, 3, 3}));
    Check(MakeSolve({2, 1, 3, 3}, {3, 3, 4}, {2, 3, 3, 4}, {2, 3, 3, 3}), KEY_PANEL, 6);
    Check(MakeSolve({32, 32}, {32, 40}, {32, 40}, {1}, ge::DT_BF16), KEY_SINGLE_WAVE);
    Check(MakeSolve({0, 3, 3}, {3, 4}, {0, 3, 4}, {1}), KEY_STREAM);
}

TEST_F(TriangularSolveTiling, RejectOffsetAndTaskOverflow)
{
    constexpr int64_t large = 1LL << 32;
    {
        SCOPED_TRACE("zero-width matrix overflow");
        Check(MakeSolve({large, large}, {large, 0}, {large, 0}, {large, large}));
    }
    {
        SCOPED_TRACE("matrix overflow");
        Check(MakeSolve({large, large}, {large, 1}, {large, 1}, {1}));
    }
    {
        SCOPED_TRACE("batch overflow");
        Check(MakeSolve({large, 1, 2, 2}, {1, large, 2, 1}, {large, large, 2, 1}, {1}));
    }
    {
        SCOPED_TRACE("rhs overflow");
        Check(MakeSolve({large, 1, 1}, {1, large}, {large, 1, large}, {1}));
    }
    {
        SCOPED_TRACE("wide rhs overflow");
        Check(MakeSolve({large, 1, 1}, {1, large * VECTOR_LANES}, {large, 1, large * VECTOR_LANES}, {1}));
    }
}

TEST_F(TriangularSolveTiling, ZeroWidthStillPlansMatrixCopy)
{
    auto para = MakeSolve({3, 3}, {3, 0}, {3, 0}, {3, 3}, ge::DT_FLOAT, false, false);
    auto bundle = BuildTilingContext(para);
    std::map<std::string, std::string> soc = {{"ai_core_cnt", std::to_string(TEST_CORES)},
                                              {"vector_core_cnt", std::to_string(TEST_CORES)},
                                              {"core_type_list", "AICore"},
                                              {"l2_size", std::to_string(TEST_L2_BYTES)}};
    bundle.platformInfo->SetPlatformRes("SoCInfo", soc);
    bundle.platformInfo->SetCoreNumByCoreType("AICore");
    ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
    ASSERT_EQ(bundle.context->GetTilingKey(), GET_TPL_TILING_KEY(KEY_STREAM));
    const auto* data = bundle.context->GetTilingData<TriangularSolveTilingData>();
    ASSERT_NE(data, nullptr);
    EXPECT_EQ(data->tasks, 0);
    EXPECT_NE(data->flags & FLAG_COPY, 0);
}

TEST_F(TriangularSolveTiling, ZeroWidthBroadcastedMatrixCopyPlan)
{
    Check(MakeSolve({1, 3, 3}, {3, 0}, {1, 3, 0}, {1, 3, 3}), KEY_STREAM);
}

TEST_F(TriangularSolveTiling, Packed32DispatchCoversBothDirectionsAndTypes)
{
    for (const auto dtype : {ge::DT_FLOAT, ge::DT_BF16}) {
        for (const bool upper : {false, true}) {
            Check(MakeSolve({32, 32}, {32, 32}, {32, 32}, {32, 32}, dtype, upper, false), KEY_SQUARE32);
        }
    }
}

TEST_F(TriangularSolveTiling, DenseAndPairedSchedules)
{
    Check(MakeSolve({16, 16, 16}, {16, 16, 16}, {16, 16, 16}, {16, 16, 16}), KEY_UNIT_PAIR, 8);
    Check(MakeSolve({32, 32}, {32, 32}, {32, 32}, {32, 32}), KEY_UNIT_SQUARE32);
    Check(MakeSolve({32, 32}, {32, 64}, {32, 64}, {32, 32}, ge::DT_FLOAT, true, false), KEY_UPPER_HALF);
    Check(MakeSolve({64, 64}, {64, 64}, {64, 64}, {64, 64}), KEY_UNIT_SQUARE64);
    Check(MakeSolve({32, 64, 64}, {32, 64, 128}, {32, 64, 128}, {32, 64, 64}, ge::DT_FLOAT, false, false),
          KEY_LOWER_FULL_WAVE, 32);
}
} // namespace
