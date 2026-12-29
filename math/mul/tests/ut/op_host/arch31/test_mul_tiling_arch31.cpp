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
 * \file test_mul_tiling_arch31.cpp
 * \brief Mul arch31 (KirinX90/Kirin9030) tiling UT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <iostream>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "atvoss/broadcast/broadcast_tiling.h"
#include "../../../../op_host/arch31/mul_tiling_arch31.h"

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

// POD mirror of BroadcastOneDimTilingDataAdvance.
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

class MulTilingArch31Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MulTilingArch31Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "MulTilingArch31Test TearDown" << std::endl; }

    static void RunSameShapeSuccess(ge::DataType dtype, uint64_t expectTilingKey, int64_t expectTileNum)
    {
        Ops::Base::BroadcastCompileInfo compileInfo;
        compileInfo.coreNum = 64;
        compileInfo.ubSize = 253952;
        gert::TilingContextPara tilingContextPara(
            "Mul", {{{{8, 8}, {8, 8}}, dtype, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, dtype, ge::FORMAT_ND}},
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
        Ops::Base::BroadcastCompileInfo compileInfo;
        compileInfo.coreNum = 64;
        compileInfo.ubSize = 253952;
        gert::TilingContextPara tilingContextPara(
            "Mul", {{{{8, 8}, {8, 8}}, in0, ge::FORMAT_ND}, {{{8, 8}, {8, 8}}, in1, ge::FORMAT_ND}},
            {{{{8, 8}, {8, 8}}, out, ge::FORMAT_ND}}, &compileInfo);

        TilingInfo info;
        EXPECT_FALSE(ExecuteTiling(tilingContextPara, info));
    }
};

TEST_F(MulTilingArch31Test, mul_float_same_shape_one_dim_advance)
{
    // 64 elements, float: tileNum = 512 / 4 = 128
    RunSameShapeSuccess(ge::DT_FLOAT, KEY_202, 128);
}

TEST_F(MulTilingArch31Test, mul_float16_same_shape_one_dim_advance)
{
    // 64 elements, half: tileNum = 512 / 2 = 256
    RunSameShapeSuccess(ge::DT_FLOAT16, KEY_202, 256);
}

TEST_F(MulTilingArch31Test, mul_int8_same_shape_one_dim_advance) { RunSameShapeSuccess(ge::DT_INT8, KEY_202, 512); }

TEST_F(MulTilingArch31Test, mul_uint8_same_shape_one_dim_advance) { RunSameShapeSuccess(ge::DT_UINT8, KEY_202, 512); }

TEST_F(MulTilingArch31Test, mul_int32_same_shape_one_dim_advance) { RunSameShapeSuccess(ge::DT_INT32, KEY_202, 128); }

TEST_F(MulTilingArch31Test, mul_broadcast_3d)
{
    Ops::Base::BroadcastCompileInfo compileInfo;
    compileInfo.coreNum = 64;
    compileInfo.ubSize = 253952;
    gert::TilingContextPara tilingContextPara("Mul",
                                              {{{{2, 1, 12}, {2, 1, 12}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {{{2, 5, 12}, {2, 5, 12}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {{{{2, 5, 12}, {2, 5, 12}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              &compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    EXPECT_TRUE(info.tilingKey <= KEY_202) << "tilingKey=" << info.tilingKey;
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], 0);
    EXPECT_GT(info.blockNum, 0U);
    ASSERT_GE(info.tilingDataSize, sizeof(BroadcastBasePrefixPod));
    const auto td = DecodeTilingData<BroadcastBasePrefixPod>(info);
    EXPECT_EQ(td.elemNum, 5376);
    EXPECT_GT(td.ubFormer, 0);
    EXPECT_GT(td.blockNum, 0);
    EXPECT_EQ(static_cast<size_t>(td.blockNum), info.blockNum);
}

TEST_F(MulTilingArch31Test, mul_bfloat16_unsupported_fail) { RunFailure(ge::DT_BF16, ge::DT_BF16, ge::DT_BF16); }

TEST_F(MulTilingArch31Test, mul_int64_unsupported_fail) { RunFailure(ge::DT_INT64, ge::DT_INT64, ge::DT_INT64); }

TEST_F(MulTilingArch31Test, mul_double_unsupported_fail) { RunFailure(ge::DT_DOUBLE, ge::DT_DOUBLE, ge::DT_DOUBLE); }

TEST_F(MulTilingArch31Test, mul_mixed_dtype_unsupported_fail)
{
    RunFailure(ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_FLOAT);
}

TEST_F(MulTilingArch31Test, mul_dtype_mismatch_output_unsupported_fail)
{
    RunFailure(ge::DT_FLOAT, ge::DT_FLOAT, ge::DT_FLOAT16);
}
