/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include "err_mgr.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "conversion/slice_last_dim/op_kernel/arch35/slice_last_dim_tiling_data.h"
#include "conversion/slice_last_dim/op_kernel/arch35/slice_last_dim_tiling_key.h"

namespace {
// Documented upper bound (2^40) of the NdDma loopSrcStride field. Independently defined here rather
// than imported from the tiling implementation, so the boundary tests below stay non-co-sourced.
constexpr int64_t kMaxStride = static_cast<int64_t>(1) << 40;

// Runs the real tiling callback and decodes SliceLastDimTilingData on success.
bool RunTiling(const gert::TilingContextPara& para, TilingInfo& tilingInfo, SliceLastDimTilingData& td)
{
    if (!ExecuteTiling(para, tilingInfo)) {
        return false;
    }
    if (tilingInfo.tilingData == nullptr || tilingInfo.tilingDataSize < sizeof(SliceLastDimTilingData)) {
        return false;
    }
    std::memcpy(&td, tilingInfo.tilingData.get(), sizeof(td));
    return true;
}
} // namespace

class SliceLastDimTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SliceLastDimTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SliceLastDimTiling TearDown" << std::endl; }
};

TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_basic)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 8}, {4, 8}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GT(tilingInfo.blockNum, 0);
}

TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_with_stride)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 3, 100}, {2, 3, 100}};
    gert::StorageShape outShape = {{2, 3, 50}, {2, 3, 50}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(2)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// A zero non-last dim (outerSize == 0) must return a legal minimal tiling (totalCount == 0 /
// blockDim == 1) instead of a 0/0 division in the tiling search.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_degenerate_outer_zero_first)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{0, 6}, {0, 6}};
    gert::StorageShape outShape = {{0, 6}, {0, 6}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT8, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT8, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(6)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(tilingInfo.blockNum, 1);
    ASSERT_EQ(td.outerSize, 0);
    ASSERT_EQ(td.lastDimIn, 6);
    ASSERT_EQ(td.lastDimOut, 6);
    ASSERT_EQ(td.totalCount, 0);
    ASSERT_EQ(td.ubFactor, 1);
}

// A zero dim in the middle yields the same degenerate-output contract.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_degenerate_outer_zero_mid)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 0, 5}, {2, 0, 5}};
    gert::StorageShape outShape = {{2, 0, 5}, {2, 0, 5}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT32, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(5)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(tilingInfo.blockNum, 1);
    ASSERT_EQ(td.outerSize, 0);
    ASSERT_EQ(td.lastDimIn, 5);
    ASSERT_EQ(td.lastDimOut, 5);
    ASSERT_EQ(td.totalCount, 0);
    ASSERT_EQ(td.ubFactor, 1);
}

// An empty slice (end <= start, lastDimOut == 0) returns the same minimal legal tiling; the early
// exit also makes tiling O(1) regardless of outerSize.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_empty_slice_early_exit)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 0}, {4, 0}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(tilingInfo.blockNum, 1);
    ASSERT_EQ(td.outerSize, 4);
    ASSERT_EQ(td.lastDimOut, 0);
    ASSERT_EQ(td.totalCount, 0);
    ASSERT_EQ(td.ubFactor, 1);
}

// Opposite-sign int64 extremes must clamp into [0, lastDimIn] (start -> lastDimIn, end -> 0) and
// produce the empty-output tiling without overflow.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_extreme_clamp)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 10}, {2, 10}};
    gert::StorageShape outShape = {{2, 0}, {2, 0}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(INT64_MAX)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(INT64_MIN)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.start, 10);
    ASSERT_EQ(td.lastDimIn, 10);
    ASSERT_EQ(td.lastDimOut, 0);
    ASSERT_EQ(td.totalCount, 0);
    ASSERT_EQ(tilingInfo.blockNum, 1);
}

// Negative indices within [-lastDimIn, 0) normalize by adding lastDimIn.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_negative_indices_in_range)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 2}, {4, 2}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(-4)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(-2)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.start, 12);
    ASSERT_EQ(td.lastDimOut, 2);
    ASSERT_GT(td.totalCount, 0);
}

// Out-of-range negatives clamp to [0, lastDimIn] on both ends.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_negative_indices_out_of_range)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 8}, {4, 8}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(-100)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(100)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(2)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.start, 0);
    ASSERT_EQ(td.lastDimOut, 8);
    ASSERT_EQ(td.stride, 2);
    ASSERT_GT(td.totalCount, 0);
}

// Stride upper bound — a non-degenerate output with stride >= 2^40 must be rejected (NdDma
// loopSrcStride documented range [0, 2^40)).
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_stride_upper_bound_reject)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 10}, {2, 10}};
    gert::StorageShape outShape = {{2, 1}, {2, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(10)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(kMaxStride)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Boundary — stride == 2^40 - 1 (largest documented value) must stay allowed.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_stride_upper_bound_max_allowed)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 10}, {2, 10}};
    gert::StorageShape outShape = {{2, 1}, {2, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(10)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(kMaxStride - 1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.lastDimOut, 1);
    ASSERT_EQ(td.stride, kMaxStride - 1);
    ASSERT_GT(td.totalCount, 0);
}

// An empty output (end <= start) with a huge stride is legal: stride is not transferred for a
// degenerate output, so it must be accepted (not rejected by the stride upper-bound check).
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_stride_oversize_empty_inert)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 10}, {2, 10}};
    gert::StorageShape outShape = {{2, 0}, {2, 0}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(10)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(kMaxStride)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(tilingInfo.blockNum, 1);
    ASSERT_EQ(td.lastDimOut, 0);
    ASSERT_EQ(td.totalCount, 0);
    ASSERT_EQ(td.stride, kMaxStride);
}

// Dtype whitelist — DT_BOOL must be rejected at the tiling entry.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_dtype_bool_reject)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 8}, {4, 8}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_BOOL, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_BOOL, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::PROCESS_MODE), 0);
    error_message::GetErrMgrRawErrorMessages();
    ASSERT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0020");
    ASSERT_EQ(errors[0].args_key.size(), errors[0].args_value.size());
    ASSERT_EQ(errors[0].args_key.size(), 4U);
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < errors[0].args_key.size(); ++i) {
        ASSERT_NE(errors[0].args_key[i], nullptr);
        ASSERT_NE(errors[0].args_value[i], nullptr);
        args[errors[0].args_key[i].get()] = errors[0].args_value[i].get();
    }
    EXPECT_EQ(args["op_name"], "SliceLastDim");
    EXPECT_EQ(args["param_name"], "x");
    EXPECT_EQ(args["incorrect_dtype"], "DT_BOOL");
    EXPECT_EQ(args["reason"], "The dtype of x must be within the range [DT_INT8, DT_INT16, DT_INT32, DT_INT64, "
                              "DT_FLOAT16, DT_FLOAT].");
}

// BF16 support has been removed and must be rejected at the tiling entry.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_dtype_bf16_reject)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 8}, {4, 8}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_BF16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_BF16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Dtype whitelist — DT_COMPLEX128 must be rejected (a byte size > 0 is not enough).
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_dtype_complex128_reject)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 8}, {4, 8}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_COMPLEX128, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_COMPLEX128, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_EQ(error_message::ErrMgrInit(error_message::ErrorMessageMode::PROCESS_MODE), 0);
    error_message::GetErrMgrRawErrorMessages();
    ASSERT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    ASSERT_EQ(errors.size(), 1U);
    ASSERT_NE(errors[0].error_id, nullptr);
    EXPECT_EQ(std::string(errors[0].error_id.get()), "EZ0020");
    ASSERT_EQ(errors[0].args_key.size(), errors[0].args_value.size());
    ASSERT_EQ(errors[0].args_key.size(), 4U);
    std::map<std::string, std::string> args;
    for (size_t i = 0; i < errors[0].args_key.size(); ++i) {
        ASSERT_NE(errors[0].args_key[i], nullptr);
        ASSERT_NE(errors[0].args_value[i], nullptr);
        args[errors[0].args_key[i].get()] = errors[0].args_value[i].get();
    }
    EXPECT_EQ(args["op_name"], "SliceLastDim");
    EXPECT_EQ(args["param_name"], "x");
    EXPECT_EQ(args["incorrect_dtype"], "DT_COMPLEX128");
    EXPECT_EQ(args["reason"], "The dtype of x must be within the range [DT_INT8, DT_INT16, DT_INT32, DT_INT64, "
                              "DT_FLOAT16, DT_FLOAT].");
}

// Optional-stride contract — a missing stride attribute defaults to 1 and tiling succeeds.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_stride_attr_absent)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 16}, {4, 16}};
    gert::StorageShape outShape = {{4, 8}, {4, 8}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(8)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.stride, 1);
    ASSERT_EQ(td.lastDimOut, 8);
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// Contiguous fast path — lastDimIn == lastDimOut with stride=1 selects the entire row,
// so the data is contiguous in GM. The tiling should use the memcpy mode with a large
// ubFactor (no 32-byte UB padding) and a small totalCount.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_memcpy_full_row)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{100, 16}, {100, 16}};
    gert::StorageShape outShape = {{100, 16}, {100, 16}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(16)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.lastDimIn, 16);
    ASSERT_EQ(td.lastDimOut, 16);
    ASSERT_GT(td.totalCount, 0);
    ASSERT_GT(td.ubFactor, 0);
    // Memcpy mode: ubFactor should be much larger than the padded path (which would be
    // limited by alignedW_=32 bytes per row). With bufferSize=120KB and lastDimOut*sizeof=32B,
    // ubFactor can reach 3840, but it may be capped by core utilization.
    ASSERT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_MEMCPY, 0)));
    ASSERT_GT(td.ubFactor, 1);
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// Degenerate contiguous case (L0_071-like): lastDimIn=1, lastDimOut=1, stride>1.
// The data is trivially contiguous (only 1 element per row, stride is irrelevant).
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_memcpy_degenerate)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{100, 1}, {100, 1}};
    gert::StorageShape outShape = {{100, 1}, {100, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(15)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.lastDimIn, 1);
    ASSERT_EQ(td.lastDimOut, 1);
    ASSERT_EQ(td.start, 0);
    ASSERT_EQ(td.stride, 15);
    ASSERT_GT(td.totalCount, 0);
    ASSERT_GT(td.ubFactor, 0);
    // Memcpy mode: ubFactor = bufferSize / sizeof(T) = 120KB / 2 = 61440 (capped by core util).
    ASSERT_EQ(tilingInfo.tilingKey, static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_MEMCPY, 0)));
    ASSERT_GT(td.ubFactor, 1);
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// READ_FULL_ROW fast path: stride=1, lastDimOut=1 and the output row is smaller than a
// cache line. Rows are read contiguously and the selected element is extracted with a
// vector Gather, so tiling must select CopyMode=3.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_read_full_row)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{100000, 5}, {100000, 5}};
    gert::StorageShape outShape = {{100000, 1}, {100000, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT8, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT8, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(3)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.lastDimIn, 5);
    ASSERT_EQ(td.lastDimOut, 1);
    ASSERT_EQ(td.start, 3);
    ASSERT_EQ(tilingInfo.tilingKey,
              static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW, 0)));
    ASSERT_GT(td.ubFactor, 1);
    ASSERT_GT(td.totalCount, 0);
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// The b8 Gather uses a 16-bit byte-offset window, so a single int8 row wider than 64 KiB
// cannot be gathered and tiling must fall back to the axis-split path.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_read_full_row_wide_int8_row_fallback)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{8, 70000}, {8, 70000}};
    gert::StorageShape outShape = {{8, 1}, {8, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT8, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT8, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_GT(td.outerSize, 0);
    ASSERT_EQ(td.lastDimOut, 1);
    ASSERT_NE(tilingInfo.tilingKey,
              static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW, 0)));
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// A row larger than one buffer must not use the contiguous memcpy fast path; the axis-split
// search streams the last dim in blocks that fit instead of overflowing the ping-pong buffer.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_memcpy_row_over_buffer_fallback)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{2, 65536}, {2, 65536}};
    gert::StorageShape outShape = {{2, 65536}, {2, 65536}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(65536)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.lastDimIn, 65536);
    ASSERT_EQ(td.lastDimOut, 65536);
    ASSERT_NE(tilingInfo.tilingKey, static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_MEMCPY, 0)));
    ASSERT_GT(tilingInfo.blockNum, 0);
}

// 64-bit mode3 must reserve the vector-Gather workspace inside the real 248 KiB UB
// (253952 B). With ubSize=253952 the data buffer shrinks to 120832 B so that
// 2*buffer + 1024*(4+8) == 253952 exactly.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_read_full_row_int64_ub_budget)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{100000, 2}, {100000, 2}};
    gert::StorageShape outShape = {{100000, 1}, {100000, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT64, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT64, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo, 64, 253952);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(tilingInfo.tilingKey,
              static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW, 0)));
    // The gather workspace (1024 offsets + 1024 int64 outputs) must fit the budget.
    constexpr uint64_t kGatherReserve = static_cast<uint64_t>(SLICE_LAST_DIM_GATHER_SUB_ROWS) *
                                        (sizeof(uint32_t) + sizeof(int64_t));
    ASSERT_LE(static_cast<uint64_t>(td.bufferSize) * 2U + kGatherReserve, 253952ULL);
    ASSERT_EQ(static_cast<uint64_t>(td.bufferSize) * 2U, 253952ULL - kGatherReserve);
    ASSERT_GT(td.ubFactor, 0);
}

// Read-full-row is only a win while the whole row fits half a cache line (128B on
// this platform); the strided path already fetches a sector per row. Rows of 128B
// stay on the fast path, 256B rows must fall back to the axis-split search.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_read_full_row_width_gate)
{
    SliceLastDimCompileInfo compileInfo;
    {
        gert::StorageShape inShape = {{8, 128}, {8, 128}};
        gert::StorageShape outShape = {{8, 1}, {8, 1}};
        gert::TilingContextPara para("SliceLastDim", {{inShape, ge::DT_INT8, ge::FORMAT_ND}},
                                     {{outShape, ge::DT_INT8, ge::FORMAT_ND}},
                                     {
                                         {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(127)},
                                         {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(128)},
                                         {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                     },
                                     &compileInfo);
        TilingInfo tilingInfo;
        SliceLastDimTilingData td;
        ASSERT_TRUE(RunTiling(para, tilingInfo, td));
        ASSERT_EQ(tilingInfo.tilingKey,
                  static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW, 0)));
    }
    {
        gert::StorageShape inShape = {{8, 256}, {8, 256}};
        gert::StorageShape outShape = {{8, 1}, {8, 1}};
        gert::TilingContextPara para("SliceLastDim", {{inShape, ge::DT_INT8, ge::FORMAT_ND}},
                                     {{outShape, ge::DT_INT8, ge::FORMAT_ND}},
                                     {
                                         {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                         {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                         {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                     },
                                     &compileInfo);
        TilingInfo tilingInfo;
        SliceLastDimTilingData td;
        ASSERT_TRUE(RunTiling(para, tilingInfo, td));
        ASSERT_NE(tilingInfo.tilingKey,
                  static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW, 0)));
    }
}

// A 16-bit row larger than one gather buffer must fall back to the axis-split search.
TEST_F(SliceLastDimTilingTest, slice_last_dim_tiling_read_full_row_over_buffer_fallback)
{
    SliceLastDimCompileInfo compileInfo;
    gert::StorageShape inShape = {{4, 65000}, {4, 65000}};
    gert::StorageShape outShape = {{4, 1}, {4, 1}};
    gert::TilingContextPara tilingContextPara("SliceLastDim", {{inShape, ge::DT_INT16, ge::FORMAT_ND}},
                                              {{outShape, ge::DT_INT16, ge::FORMAT_ND}},
                                              {
                                                  {"start", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                                  {"end", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                                  {"stride", Ops::Math::AnyValue::CreateFrom<int64_t>(1)},
                                              },
                                              &compileInfo);
    TilingInfo tilingInfo;
    SliceLastDimTilingData td;
    ASSERT_TRUE(RunTiling(tilingContextPara, tilingInfo, td));
    ASSERT_EQ(td.lastDimOut, 1);
    ASSERT_NE(tilingInfo.tilingKey,
              static_cast<int64_t>(GET_TPL_TILING_KEY(SLICE_LAST_DIM_COPY_MODE_READ_FULL_ROW, 0)));
    ASSERT_GT(tilingInfo.blockNum, 0);
}
