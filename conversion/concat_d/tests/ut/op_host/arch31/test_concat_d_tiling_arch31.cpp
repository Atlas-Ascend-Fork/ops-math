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
 * \file test_concat_d_tiling_arch31.cpp
 * \brief ConcatD arch31 (KirinX90/Kirin9030) tiling UT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch31/concat_d_plan.h"
#include "../../../../op_kernel/arch31/concat_d_tiling_data.h"

namespace {
constexpr uint64_t CONCAT_D_WORKSPACE_SIZE = 32U;

struct ConcatDArch31DummyCompileInfo {};

gert::TilingContextPara MakeConcatDPara(ConcatDArch31DummyCompileInfo& compileInfo, ge::DataType dtype,
                                        std::initializer_list<std::initializer_list<int64_t>> inputShapes,
                                        std::initializer_list<int64_t> outputShape, int64_t axis, int64_t count,
                                        uint64_t ubSize = 262144)
{
    std::vector<gert::TilingContextPara::TensorDescription> inputs;
    for (const auto& shape : inputShapes) {
        inputs.emplace_back(gert::StorageShape(shape, shape), dtype, ge::FORMAT_ND);
    }
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {
        gert::TilingContextPara::TensorDescription(gert::StorageShape(outputShape, outputShape), dtype, ge::FORMAT_ND)};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"concat_dim", Ops::Math::AnyValue::CreateFrom<int64_t>(axis)},
        {"N", Ops::Math::AnyValue::CreateFrom<int64_t>(count)},
    };
    return gert::TilingContextPara("ConcatD", inputs, outputs, attrs, {static_cast<uint32_t>(inputs.size())}, {1},
                                   &compileInfo, 64, ubSize);
}

template <typename T>
T DecodeTilingData(const TilingInfo& info)
{
    T data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(T));
    return data;
}
} // namespace

class ConcatDTilingArch31Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ConcatDTilingArch31Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "ConcatDTilingArch31Test TearDown" << std::endl; }
};

TEST_F(ConcatDTilingArch31Test, concat_d_fp16_axis1_compact_scatter)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT16, {{4, 8}, {4, 8}, {4, 8}}, {4, 24}, 1, 3);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(CONCAT_D_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(concat_d_arch31::ConcatDTilingDataPod));
    const auto td = DecodeTilingData<concat_d_arch31::ConcatDTilingDataPod>(info);
    EXPECT_EQ(td.version, concat_d_arch31::TILING_VERSION);
    EXPECT_EQ(td.flags, concat_d_arch31::FLAG_COMPACT_SCATTER);
    EXPECT_EQ(td.tensorNum, 3U);
    EXPECT_EQ(td.tileBytes, 27136U);
    EXPECT_EQ(td.outerCount, 4U);
    EXPECT_EQ(td.outputRowBytes, 48U);
    EXPECT_EQ(td.inputRowBytes[0], 16U);
    EXPECT_EQ(td.inputRowBytes[1], 16U);
    EXPECT_EQ(td.inputRowBytes[2], 16U);
    EXPECT_EQ(td.inputRowBytes[3], 0U);
}

TEST_F(ConcatDTilingArch31Test, concat_d_fp32_axis1_non_compact)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}, {4, 4}}, {4, 12}, 1, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(CONCAT_D_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(concat_d_arch31::ConcatDTilingDataPod));
    const auto td = DecodeTilingData<concat_d_arch31::ConcatDTilingDataPod>(info);
    EXPECT_EQ(td.version, concat_d_arch31::TILING_VERSION);
    EXPECT_EQ(td.flags, 0U);
    EXPECT_EQ(td.tensorNum, 2U);
    EXPECT_EQ(td.tileBytes, 49152U);
    EXPECT_EQ(td.outerCount, 4U);
    EXPECT_EQ(td.outputRowBytes, 48U);
    EXPECT_EQ(td.inputRowBytes[0], 32U);
    EXPECT_EQ(td.inputRowBytes[1], 16U);
}

TEST_F(ConcatDTilingArch31Test, concat_d_fp16_small_ub_non_compact)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT16, {{4, 8}, {4, 8}}, {4, 16}, 1, 2, 65536);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(CONCAT_D_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(concat_d_arch31::ConcatDTilingDataPod));
    const auto td = DecodeTilingData<concat_d_arch31::ConcatDTilingDataPod>(info);
    EXPECT_EQ(td.version, concat_d_arch31::TILING_VERSION);
    EXPECT_EQ(td.flags, 0U);
    EXPECT_EQ(td.tensorNum, 2U);
    // usableUb=64K, queueUb=64K-16K=48K, tileBytes=(48K/2) aligned to 32B = 24576.
    EXPECT_EQ(td.tileBytes, 24576U);
    EXPECT_EQ(td.outerCount, 4U);
    EXPECT_EQ(td.outputRowBytes, 32U);
    EXPECT_EQ(td.inputRowBytes[0], 16U);
    EXPECT_EQ(td.inputRowBytes[1], 16U);
}

TEST_F(ConcatDTilingArch31Test, concat_d_negative_axis)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{2, 4}, {2, 6}}, {2, 10}, -1, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.tilingDataSize, sizeof(concat_d_arch31::ConcatDTilingDataPod));
    const auto td = DecodeTilingData<concat_d_arch31::ConcatDTilingDataPod>(info);
    EXPECT_EQ(td.version, concat_d_arch31::TILING_VERSION);
    EXPECT_EQ(td.flags, 0U);
    EXPECT_EQ(td.tensorNum, 2U);
    EXPECT_EQ(td.outerCount, 2U);
    EXPECT_EQ(td.outputRowBytes, 40U);
    EXPECT_EQ(td.inputRowBytes[0], 16U);
    EXPECT_EQ(td.inputRowBytes[1], 24U);
}

TEST_F(ConcatDTilingArch31Test, concat_d_single_input_axis0)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}}, {4, 8}, 0, 1);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(CONCAT_D_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(concat_d_arch31::ConcatDTilingDataPod));
    const auto td = DecodeTilingData<concat_d_arch31::ConcatDTilingDataPod>(info);
    EXPECT_EQ(td.version, concat_d_arch31::TILING_VERSION);
    EXPECT_EQ(td.flags, 0U);
    EXPECT_EQ(td.tensorNum, 1U);
    EXPECT_EQ(td.outerCount, 1U);
    EXPECT_EQ(td.outputRowBytes, 128U);
    EXPECT_EQ(td.inputRowBytes[0], 128U);
}

TEST_F(ConcatDTilingArch31Test, concat_d_int64_supported)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_INT64, {{2, 3}, {2, 5}}, {2, 8}, 1, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, 0);
    ASSERT_EQ(info.tilingDataSize, sizeof(concat_d_arch31::ConcatDTilingDataPod));
    const auto td = DecodeTilingData<concat_d_arch31::ConcatDTilingDataPod>(info);
    EXPECT_EQ(td.flags, 0U);
    EXPECT_EQ(td.tensorNum, 2U);
    EXPECT_EQ(td.outerCount, 2U);
    EXPECT_EQ(td.outputRowBytes, 64U);
    EXPECT_EQ(td.inputRowBytes[0], 24U);
    EXPECT_EQ(td.inputRowBytes[1], 40U);
}

TEST_F(ConcatDTilingArch31Test, concat_d_count_mismatch_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}, {4, 4}}, {4, 12}, 1, 3);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_count_zero_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}}, {4, 8}, 1, 0);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_axis_out_of_range_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}}, {4, 8}, 2, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_non_axis_shape_mismatch_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}, {5, 8}}, {4, 16}, 1, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_rank_mismatch_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}, {4}}, {4, 8}, 1, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_output_shape_mismatch_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{4, 8}, {4, 4}}, {4, 16}, 1, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_rank_over_8_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_FLOAT, {{2, 2, 2, 2, 2, 2, 2, 2, 2}}, {2, 2, 2, 2, 2, 2, 2, 2, 2},
                                0, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(ConcatDTilingArch31Test, concat_d_unsupported_dtype_fail)
{
    ConcatDArch31DummyCompileInfo compileInfo;
    auto para = MakeConcatDPara(compileInfo, ge::DT_STRING, {{4, 8}}, {4, 8}, 1, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
