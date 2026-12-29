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
 * \file test_cast_tiling_arch31.cpp
 * \brief Cast arch31 (KirinX90/Kirin9030) tiling UT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <iostream>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch31/cast_tiling_arch31.h"

namespace {
constexpr int64_t CAST_WORKSPACE_SIZE = 16LL * 1024LL * 1024LL;
constexpr uint64_t DEFAULT_CORE_NUM = 64;
constexpr uint64_t DEFAULT_UB_SIZE = 262144;
constexpr int64_t UNSUPPORTED_ACL_DTYPE = 100;

// CastTilingData consists of 12 sequential int64_t fields; decode raw bytes via a POD mirror.
struct CastTilingDataPod {
    int64_t blockNum;
    int64_t ubFormer;
    int64_t blockFormer;
    int64_t ubLoopOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubTailOfTailBlock;
    int64_t regCopyInStep;
    int64_t regCopyOutStep;
    int64_t ubFormerRegLoop;
    int64_t ubTailOfFormerRegLoop;
    int64_t ubTailOfTailRegLoop;
};

template <typename T>
T DecodeTilingData(const TilingInfo& info)
{
    T data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(T));
    return data;
}
} // namespace

class CastTilingArch31Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CastTilingArch31Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "CastTilingArch31Test TearDown" << std::endl; }
};

TEST_F(CastTilingArch31Test, cast_half_to_float_4096)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_FLOAT);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{4096}, {4096}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, {{{{4096}, {4096}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.blockNum, 2U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], CAST_WORKSPACE_SIZE);
    ASSERT_GE(info.tilingDataSize, sizeof(CastTilingDataPod));
    const auto td = DecodeTilingData<CastTilingDataPod>(info);
    EXPECT_EQ(td.blockNum, 2);
    EXPECT_EQ(td.ubFormer, 21760);
    EXPECT_EQ(td.blockFormer, 2048);
    EXPECT_EQ(td.ubLoopOfFormerBlock, 1);
    EXPECT_EQ(td.ubLoopOfTailBlock, 1);
    EXPECT_EQ(td.ubTailOfFormerBlock, 2048);
    EXPECT_EQ(td.ubTailOfTailBlock, 2048);
}

TEST_F(CastTilingArch31Test, cast_float_to_int32)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_INT32);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {{{{64}, {64}}, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_GE(info.tilingDataSize, sizeof(CastTilingDataPod));
    const auto td = DecodeTilingData<CastTilingDataPod>(info);
    EXPECT_EQ(td.blockNum, 1);
    EXPECT_EQ(td.ubFormer, 16320);
    EXPECT_EQ(td.blockFormer, 64);
    EXPECT_EQ(td.ubTailOfFormerBlock, 64);
}

TEST_F(CastTilingArch31Test, cast_int32_to_int8_two_cast)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_INT8);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{128}, {128}}, ge::DT_INT32, ge::FORMAT_ND}}, {{{{128}, {128}}, ge::DT_INT8, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_GE(info.tilingDataSize, sizeof(CastTilingDataPod));
    const auto td = DecodeTilingData<CastTilingDataPod>(info);
    EXPECT_EQ(td.ubFormer, 18688);
    EXPECT_GT(td.ubFormer, 0);
}

TEST_F(CastTilingArch31Test, cast_uint8_to_int32)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_INT32);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{256}, {256}}, ge::DT_UINT8, ge::FORMAT_ND}}, {{{{256}, {256}}, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], CAST_WORKSPACE_SIZE);
}

TEST_F(CastTilingArch31Test, cast_int16_to_uint8)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_UINT8);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{1024}, {1024}}, ge::DT_INT16, ge::FORMAT_ND}}, {{{{1024}, {1024}}, ge::DT_UINT8, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, 0U);
    EXPECT_EQ(info.blockNum, 1U);
}

TEST_F(CastTilingArch31Test, cast_int32_to_int4_last_dim_odd_fail)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_INT4);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{1, 63}, {1, 63}}, ge::DT_INT32, ge::FORMAT_ND}}, {{{{1, 63}, {1, 63}}, ge::DT_INT4, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
}

TEST_F(CastTilingArch31Test, cast_dst_type_mismatch_y_fail)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_INT32); // y is FLOAT
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
}

TEST_F(CastTilingArch31Test, cast_invalid_dst_type_fail)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = UNSUPPORTED_ACL_DTYPE; // unsupported acl dtype value
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
}

TEST_F(CastTilingArch31Test, cast_unsupported_conversion_half_to_bf16_fail)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_BF16);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{64}, {64}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, {{{{64}, {64}}, ge::DT_BF16, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
}

TEST_F(CastTilingArch31Test, cast_shape_mismatch_fail)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_FLOAT);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{8, 8}, {8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, {{{{64}, {64}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
}

TEST_F(CastTilingArch31Test, cast_empty_tensor_fail)
{
    optiling::CastCompileInfo compileInfo = {DEFAULT_CORE_NUM, DEFAULT_UB_SIZE};
    int64_t dstType = static_cast<int64_t>(ge::DT_FLOAT);
    gert::TilingContextPara tilingContextPara(
        "Cast", {{{{0, 8}, {0, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND}}, {{{{0, 8}, {0, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("dst_type", Ops::Math::AnyValue::CreateFrom<int64_t>(dstType))}, &compileInfo);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
}
