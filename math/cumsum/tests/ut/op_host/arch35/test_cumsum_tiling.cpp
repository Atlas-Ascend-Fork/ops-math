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
#include "../../../../op_host/arch35/cumsum_tiling.h"

using namespace std;
using namespace ge;

class CumsumTiling : public testing::Test {
protected:
    static void SetUpTestCase() {}

    static void TearDownTestCase() {}
};

TEST_F(CumsumTiling, Cumsum_test_tiling_001)
{
    optiling::CumsumCompileInfo compileInfo = {64, 253952, 0, 0, 1, 1, 0, 8, 0, 262144};
    int32_t axis = 0;

    gert::TilingContextPara tilingContextPara(
        "Cumsum",
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
        },
        {
            {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo);
    uint64_t expectTilingKey = 1001;
    string expectTilingData =
        "1 2 1 4294967297 1090715534753793 35184372088832 0 0 0 0 4294967297 1 0 0 0 0 0 0 0 0 0 0 0 0 1 0 1 1 0 2 1 0 "
        "1 "
        "0 0 1 1 0 0 1 2 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
        "0 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 "
        "0 "
        "0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CumsumTiling, Cumsum_test_tiling_uint8_workspace)
{
    optiling::CumsumCompileInfo compileInfo = {64, 253952, 0, 0, 1, 1, 0, 32, 256, 256};
    int32_t axis = 0;

    gert::TilingContextPara tilingContextPara(
        "Cumsum",
        {
            {{{2}, {2}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
        },
        {
            {{{2}, {2}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 11001, std::vector<size_t>{0});
}

TEST_F(CumsumTiling, Cumsum_test_tiling_integer_empty_tensor)
{
    optiling::CumsumCompileInfo compileInfo = {56, 253952, 0, 0, 1, 1, 0, 32, 256, 256};
    const std::vector<int32_t> axes = {0, 3, 5};
    const std::vector<ge::DataType> dtypes = {ge::DT_INT32, ge::DT_INT64, ge::DT_UINT8};

    for (ge::DataType dtype : dtypes) {
        for (int32_t axis : axes) {
            SCOPED_TRACE("dtype=" + std::to_string(static_cast<int32_t>(dtype)) + ", axis=" + std::to_string(axis));
            gert::TilingContextPara tilingContextPara(
                "Cumsum",
                {
                    {{{1, 2, 3, 0, 4, 5}, {1, 2, 3, 0, 4, 5}}, dtype, ge::FORMAT_ND},
                    {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
                },
                {
                    {{{1, 2, 3, 0, 4, 5}, {1, 2, 3, 0, 4, 5}}, dtype, ge::FORMAT_ND},
                },
                {
                    gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
                    gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
                },
                &compileInfo);

            TilingInfo tilingInfo;
            ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
            EXPECT_EQ(tilingInfo.tilingKey, 11003);
            EXPECT_EQ(tilingInfo.blockNum, 1);
            ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
            EXPECT_EQ(tilingInfo.workspaceSizes[0], 0U);
        }
    }
}

struct UbParaUnitView {
    int32_t ubCount;
    int32_t ubFactor;
    int32_t ubTailFactor;
};

struct CumsumUbParaView {
    UbParaUnitView mainCoreUbPara;
    int32_t reserved0;
    UbParaUnitView tailCoreUbPara;
};

struct CumsumBlockParaView {
    int32_t blockCount;
    int32_t reserved0;
    int64_t blockFactor;
    int64_t blockTailFactor;
};

struct CumsumFoldParaView {
    int32_t foldCount;
    int32_t reserved0;
    int64_t foldLen;
    int32_t sklanskyIter;
};

struct CumsumIterGroupTilingView {
    int64_t iterGroupBlockFactor;
    int32_t iterGroupMainBlockCount;
    int32_t iterGroupTailBlockCount;
    int32_t iterGroupMainCoreUbFactorCount;
    int32_t iterGroupMainCoreUbFactor;
    int32_t iterGroupMainCoreUbTailFactor;
    int32_t iterGroupTailCoreUbFactorCount;
    int32_t iterGroupTailCoreUbFactor;
    int32_t iterGroupTailCoreUbTailFactor;
};

struct CumsumSklanskyItersTilingView {
    int32_t iterGroupCount;
    int32_t iterGroupAddCount;
    int32_t iterGroupAddOffset;
    int32_t iterGroupStartOffset;
    int64_t reserved0;
    CumsumIterGroupTilingView mainIterGroupMainNTiling;
    CumsumIterGroupTilingView tailIterGroupMainNTiling;
    CumsumIterGroupTilingView mainIterGroupTailNTiling;
    CumsumIterGroupTilingView tailIterGroupTailNTiling;
};

struct CumsumSklanskyTilingDataView {
    int64_t lenM;
    int64_t lenR;
    int64_t lenN;
    int32_t exclusive;
    int32_t reverse;
    int32_t realCoreNum;
    int32_t xBufSize;
    int32_t xUnfoldBufSize;
    int32_t ubSklanskyBufSize;
    int32_t addFactorRepeatTimesMain;
    int32_t addFactorRepeatTimesTail;
    int32_t coreGroupCount;
    int32_t coreGroupCoreNum;
    int32_t sklanskyItersCount;
    int32_t addFactorBufferSize;
    int32_t addDataBufferSize;
    int32_t addFactorOffsetBufferSize;
    int32_t nBorrow;
    int32_t rBorrow;
    int32_t mBorrow;
    CumsumFoldParaView mainCoreMainUbFoldPara;
    CumsumFoldParaView mainCoreTailUbFoldPara;
    CumsumFoldParaView tailCoreMainUbFoldPara;
    CumsumFoldParaView tailCoreTailUbFoldPara;
    CumsumBlockParaView mBlockPara;
    CumsumBlockParaView rBlockPara;
    CumsumBlockParaView nBlockPara;
    CumsumUbParaView mUbPara;
    int32_t reserved1;
    CumsumUbParaView rUbPara;
    int32_t reserved2;
    CumsumUbParaView nUbPara;
    int32_t reserved3;
    CumsumSklanskyItersTilingView sklanskyItersTiling0;
    CumsumSklanskyItersTilingView sklanskyItersTiling1;
    CumsumSklanskyItersTilingView sklanskyItersTiling2;
    CumsumSklanskyItersTilingView sklanskyItersTiling3;
    CumsumSklanskyItersTilingView sklanskyItersTiling4;
    CumsumSklanskyItersTilingView sklanskyItersTiling5;
};

TEST_F(CumsumTiling, Cumsum_test_tiling_align_n_overflow_int32)
{
    struct AlignNOverflowCase {
        ge::DataType dtype;
        int64_t lenN;
        int32_t expectNUbFactor;
    };
    const std::vector<AlignNOverflowCase> cases = {
        {ge::DT_FLOAT16, 357913936LL, 42320},
        {ge::DT_FLOAT16, 357913941LL, 42320},
        {ge::DT_BF16, 357913941LL, 42320},
        {ge::DT_FLOAT, 536870912LL, 63488},
    };

    for (const auto& testCase : cases) {
        SCOPED_TRACE("dtype=" + std::to_string(static_cast<int32_t>(testCase.dtype)) +
                     ", lenN=" + std::to_string(testCase.lenN));
        optiling::CumsumCompileInfo compileInfo = {64, 253952, 0, 0, 0, 0, 0, 32, 256, 256};
        int32_t axis = 1;

        gert::TilingContextPara tilingContextPara(
            "Cumsum",
            {
                {{{64, 1, testCase.lenN}, {64, 1, testCase.lenN}}, testCase.dtype, ge::FORMAT_ND},
                {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis},
            },
            {
                {{{64, 1, testCase.lenN}, {64, 1, testCase.lenN}}, testCase.dtype, ge::FORMAT_ND},
            },
            {
                gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
                gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            },
            &compileInfo);

        TilingInfo tilingInfo;
        ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
        EXPECT_EQ(tilingInfo.tilingKey, 1001);
        EXPECT_EQ(tilingInfo.blockNum, 64U);
        ASSERT_EQ(tilingInfo.tilingDataSize, sizeof(CumsumSklanskyTilingDataView));
        const auto* tilingData = reinterpret_cast<const CumsumSklanskyTilingDataView*>(tilingInfo.tilingData.get());
        EXPECT_EQ(tilingData->lenN, testCase.lenN);
        EXPECT_EQ(tilingData->realCoreNum, 64);
        const auto& nUbPara = tilingData->nUbPara.tailCoreUbPara;
        EXPECT_GT(nUbPara.ubCount, 1);
        EXPECT_EQ(nUbPara.ubFactor, testCase.expectNUbFactor);
        EXPECT_EQ(static_cast<int64_t>(nUbPara.ubCount - 1) * nUbPara.ubFactor + nUbPara.ubTailFactor, testCase.lenN);
    }
}
