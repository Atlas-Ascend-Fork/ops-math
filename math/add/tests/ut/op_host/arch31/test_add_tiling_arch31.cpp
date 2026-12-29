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
 * \file test_add_tiling_arch31.cpp
 * \brief Add arch31 (KirinX90/Kirin9030) tiling UT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <iostream>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../../../op_host/arch31/add_tiling_arch31.h"

namespace {
// POD mirror of the common prefix of BroadcastBaseTilingData (first 11 fields).
struct BroadcastBasePrefixPod {
    int32_t scheMode;
    int32_t shapeLen;
    int32_t ubSplitAxis;
    int32_t ubFormer;
    int32_t ubTail;
    int64_t ubOuter;
    int64_t blockFormer;
    int64_t blockTail;
    int64_t dimProductBeforeUbInner;
    int64_t elemNum;
    int64_t blockNum;
};

struct BroadcastOneDimAdvancePod {
    int64_t dimLen;
    int32_t tileNum;
    int16_t blockNum;
    int16_t scalarFlag;
};

// schMode declaration list: 101,102,103,104,109,201,202,999 -> tilingKey is index 0..7.
constexpr uint64_t KEY_202 = 6;

template <typename T>
T DecodeTilingData(const TilingInfo& info)
{
    T data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(T));
    return data;
}
} // namespace

class AddTilingArch31Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AddTilingArch31Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "AddTilingArch31Test TearDown" << std::endl; }

    static void RunSameShapeSuccess(ge::DataType dtype, int64_t expectTileNum, uint64_t expectTilingKey = KEY_202)
    {
        optiling::AddCompileInfo compileInfo = {64, 253952};
        gert::TilingContextPara tilingContextPara(
            "Add", {{{{8, 8}, {8, 8}}, dtype, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, dtype, ge::FORMAT_ND}},
            {{{{8, 8}, {8, 8}}, dtype, ge::FORMAT_ND}}, &compileInfo);

        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
        EXPECT_EQ(info.tilingKey, expectTilingKey);
        ASSERT_EQ(info.workspaceSizes.size(), 1U);
        EXPECT_EQ(info.workspaceSizes[0], 0);
        EXPECT_EQ(info.blockNum, 1U);
        ASSERT_GE(info.tilingDataSize, sizeof(BroadcastOneDimAdvancePod));
        const auto td = DecodeTilingData<BroadcastOneDimAdvancePod>(info);
        EXPECT_EQ(td.dimLen, 64);
        EXPECT_EQ(td.tileNum, expectTileNum);
        EXPECT_EQ(td.blockNum, 1);
        EXPECT_EQ(td.scalarFlag, 0);
    }

    static void RunFailure(ge::DataType in0, ge::DataType in1, ge::DataType out)
    {
        optiling::AddCompileInfo compileInfo = {64, 253952};
        gert::TilingContextPara tilingContextPara(
            "Add", {{{{8, 8}, {8, 8}}, in0, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, in1, ge::FORMAT_ND}},
            {{{{8, 8}, {8, 8}}, out, ge::FORMAT_ND}}, &compileInfo);

        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
    }
};

TEST_F(AddTilingArch31Test, add_float16_same_shape) { RunSameShapeSuccess(ge::DT_FLOAT16, 256); }

TEST_F(AddTilingArch31Test, add_float_same_shape) { RunSameShapeSuccess(ge::DT_FLOAT, 128); }

TEST_F(AddTilingArch31Test, add_uint8_same_shape) { RunSameShapeSuccess(ge::DT_UINT8, 512); }

TEST_F(AddTilingArch31Test, add_int8_same_shape) { RunSameShapeSuccess(ge::DT_INT8, 512); }

TEST_F(AddTilingArch31Test, add_int32_same_shape) { RunSameShapeSuccess(ge::DT_INT32, 128); }

TEST_F(AddTilingArch31Test, add_mixed_float16_float_out_float)
{
    optiling::AddCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "Add", {{{{8, 8}, {8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, KEY_202);
    EXPECT_EQ(info.blockNum, 1U);
}

TEST_F(AddTilingArch31Test, add_mixed_float_float16_out_float)
{
    optiling::AddCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "Add", {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, KEY_202);
    EXPECT_EQ(info.blockNum, 1U);
}

TEST_F(AddTilingArch31Test, add_mixed_bf16_float_out_float)
{
    optiling::AddCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "Add", {{{{8, 8}, {8, 8}}, ge::DT_BF16, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, KEY_202);
}

TEST_F(AddTilingArch31Test, add_mixed_float_bf16_out_float)
{
    optiling::AddCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara(
        "Add", {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, ge::DT_BF16, ge::FORMAT_ND}},
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_EQ(info.tilingKey, KEY_202);
}

TEST_F(AddTilingArch31Test, add_broadcast_3d)
{
    optiling::AddCompileInfo compileInfo = {64, 253952};
    gert::TilingContextPara tilingContextPara("Add",
                                              {{{{2, 1, 12}, {2, 1, 12}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                               {{{2, 5, 12}, {2, 5, 12}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{2, 5, 12}, {2, 5, 12}}, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_TRUE(info.tilingKey <= KEY_202) << "tilingKey=" << info.tilingKey;
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
    EXPECT_GT(info.blockNum, 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(BroadcastBasePrefixPod));
    const auto td = DecodeTilingData<BroadcastBasePrefixPod>(info);
    EXPECT_EQ(td.elemNum, 8192);
    EXPECT_GT(td.ubFormer, 0);
    EXPECT_EQ(static_cast<size_t>(td.blockNum), info.blockNum);
}

TEST_F(AddTilingArch31Test, add_bf16_bf16_unsupported_fail) { RunFailure(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16); }

TEST_F(AddTilingArch31Test, add_int64_unsupported_fail) { RunFailure(ge::DT_INT64, ge::DT_INT64, ge::DT_INT64); }

TEST_F(AddTilingArch31Test, add_double_unsupported_fail) { RunFailure(ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE); }

TEST_F(AddTilingArch31Test, add_mixed_output_not_float_fail)
{
    RunFailure(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT16);
}

TEST_F(AddTilingArch31Test, add_mixed_float16_bf16_unsupported_fail)
{
    RunFailure(ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT);
}

TEST_F(AddTilingArch31Test, add_dtype_mismatch_fail) { RunFailure(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16); }
