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
 * \file test_transpose_tiling_arch31.cpp
 * \brief Transpose arch31 (KirinX90/Kirin9030) tiling UT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch31/transpose_tiling_arch31.h"

namespace {
constexpr uint64_t TRANSPOSE_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL;

// POD mirror of serialized KirinTransposeOpTilingData.
struct TransposeOpTilingPod {
    uint64_t totalElements;
    uint64_t blocksPerCore;
    uint64_t extraBlockCoreCount;
    uint64_t tailElements;
    uint32_t usedCoreCount;
    uint32_t ubTileElements;
    uint8_t reducedRank;
    uint8_t elementBytes;
    uint16_t reserved;
    uint64_t outShape[8];
    uint64_t srcStride[8];
    uint64_t outStride[8];
};

struct CoreSplitPod {
    uint64_t alignBlockFactor;
    uint64_t blockFactor;
    uint64_t blockCount;
    uint64_t alignBlockTailFactor;
    uint64_t blockTailFactor;
};

struct UbSplitPod {
    uint64_t mainCoreUbAlignFactor;
    uint64_t mainCoreUbFactor;
    uint64_t mainCoreUbCount;
    uint64_t mainCoreTailUbAlignFactor;
    uint64_t mainCoreTailUbFactor;
    uint64_t tailCoreUbAlignFactor;
    uint64_t tailCoreUbFactor;
    uint64_t tailCoreUbCount;
    uint64_t tailCoreTailUbAlignFactor;
    uint64_t tailCoreTailUbFactor;
};

// POD mirror of KirinTransposeVConvTilingData.transposeVConvTiling.
struct TransposeVConvOpTilingPod {
    uint64_t availableUbSize;
    uint64_t usedCoreNum;
    uint64_t mainCoreLoopCount;
    uint64_t tailCoreLoopCount;
    uint64_t rLen;
    uint64_t cLen;
    uint64_t rAlignBlock;
    uint64_t cAlignBlock;
    uint64_t rAlignBlockElem;
    uint64_t cAlignBlockElem;
    bool isRSplit;
    bool isRCSplit;
    CoreSplitPod rSplitPara;
    CoreSplitPod cSplitPara;
    UbSplitPod rUbSplitPara;
    UbSplitPod cUbSplitPara;
};

struct VConv021UbSplitPod {
    uint64_t ubAlignFactor;
    uint64_t ubFactor;
    uint64_t ubCount;
    uint64_t ubTailAlignFactor;
    uint64_t ubTailFactor;
};

// POD mirror of KirinTranspose021VConvTilingData.transpose021VConvOpTiling.
struct Transpose021OpTilingPod {
    uint64_t availableUbSize;
    uint64_t usedCoreNum;
    uint64_t nLen;
    uint64_t hLen;
    uint64_t wLen;
    uint64_t hAlignBlockElem;
    uint64_t wAlignBlockElem;
    uint64_t nPerCore;
    uint64_t nTailCore;
    uint64_t ubLoopCount;
    uint8_t elementBytes;
    bool useRConv;
    bool useHSplit;
    bool useTwoDimensionalSplit;
    uint64_t hPerCore;
    uint64_t hTailCore;
    VConv021UbSplitPod rUbSplitPara;
    VConv021UbSplitPod cUbSplitPara;
};

// POD mirror of KirinTransposeStridedDataCopyTilingData.transposeStridedDataCopyOpTiling.
struct TransposeStridedOpTilingPod {
    uint64_t mLen;
    uint64_t nLen;
    uint64_t wLen;
    uint64_t bLen;
    uint64_t wBytes;
    uint64_t mTile;
    uint8_t elementBytes;
    uint64_t batchStride;
};

template <typename T>
gert::TilingContextPara MakeTransposePara(optiling::TransposeCompilerInfo& compileInfo, ge::DataType inputDtype,
                                          std::initializer_list<int64_t> inputShape,
                                          std::initializer_list<int64_t> outputShape, ge::DataType permDtype,
                                          T* permData, int64_t permSize)
{
    gert::StorageShape xShape(inputShape, inputShape);
    gert::StorageShape yShape(outputShape, outputShape);
    gert::StorageShape permShape({permSize}, {permSize});
    gert::TilingContextPara::TensorDescription xDesc(xShape, inputDtype, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription permDesc(permShape, permDtype, ge::FORMAT_ND, true, permData);
    gert::TilingContextPara::TensorDescription yDesc(yShape, inputDtype, ge::FORMAT_ND);
    return gert::TilingContextPara("Transpose", {xDesc, permDesc}, {yDesc}, &compileInfo);
}

template <typename T>
T DecodeTilingData(const TilingInfo& info)
{
    T data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(T));
    return data;
}
} // namespace

class TransposeTilingArch31Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "TransposeTilingArch31Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "TransposeTilingArch31Test TearDown" << std::endl; }
};

TEST_F(TransposeTilingArch31Test, transpose_tensor_move_1d)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[1] = {0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {8}, {8}, ge::DT_INT64, permValue, 1);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::TENSOR_MOVE));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], TRANSPOSE_WORKSPACE_SIZE);
    ASSERT_EQ(info.tilingDataSize, sizeof(TransposeOpTilingPod));
    const auto td = DecodeTilingData<TransposeOpTilingPod>(info);
    EXPECT_EQ(td.totalElements, 8U);
    EXPECT_EQ(td.blocksPerCore, 1U);
    EXPECT_EQ(td.extraBlockCoreCount, 0U);
    EXPECT_EQ(td.tailElements, 0U);
    EXPECT_EQ(td.usedCoreCount, 1U);
    EXPECT_EQ(td.ubTileElements, 16384U);
    EXPECT_EQ(td.reducedRank, 1U);
    EXPECT_EQ(td.elementBytes, 4U);
    EXPECT_EQ(td.outShape[0], 8U);
    EXPECT_EQ(td.srcStride[0], 1U);
    EXPECT_EQ(td.outStride[0], 1U);
}

TEST_F(TransposeTilingArch31Test, transpose_generic_datacopy_2d)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {3, 4}, {4, 3}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::GENERIC_DATACOPY));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], TRANSPOSE_WORKSPACE_SIZE);
    ASSERT_EQ(info.tilingDataSize, sizeof(TransposeOpTilingPod));
    const auto td = DecodeTilingData<TransposeOpTilingPod>(info);
    EXPECT_EQ(td.totalElements, 12U);
    EXPECT_EQ(td.blocksPerCore, 1U);
    EXPECT_EQ(td.extraBlockCoreCount, 0U);
    EXPECT_EQ(td.tailElements, 4U);
    EXPECT_EQ(td.usedCoreCount, 1U);
    EXPECT_EQ(td.ubTileElements, 16384U);
    EXPECT_EQ(td.reducedRank, 2U);
    EXPECT_EQ(td.elementBytes, 4U);
    EXPECT_EQ(td.outShape[0], 4U);
    EXPECT_EQ(td.outShape[1], 3U);
    EXPECT_EQ(td.srcStride[0], 1U);
    EXPECT_EQ(td.srcStride[1], 4U);
    EXPECT_EQ(td.outStride[0], 3U);
    EXPECT_EQ(td.outStride[1], 1U);
}

TEST_F(TransposeTilingArch31Test, transpose_generic_datacopy_int32_perm)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int32_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT16, {8, 16}, {16, 8}, ge::DT_INT32, permValue, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    // FP16 2D transpose hits the VConv strategy (int32 perm should be parsed correctly as well).
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::VCONV_TRANSPOSE));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.tilingDataSize, sizeof(TransposeVConvOpTilingPod));
    const auto td = DecodeTilingData<TransposeVConvOpTilingPod>(info);
    EXPECT_EQ(td.rLen, 8U);
    EXPECT_EQ(td.cLen, 16U);
    EXPECT_EQ(td.usedCoreNum, info.blockNum);
}

TEST_F(TransposeTilingArch31Test, transpose_vconv_b16_2d)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT16, {8, 16}, {16, 8}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::VCONV_TRANSPOSE));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], TRANSPOSE_WORKSPACE_SIZE);
    ASSERT_EQ(info.tilingDataSize, sizeof(TransposeVConvOpTilingPod));
    const auto td = DecodeTilingData<TransposeVConvOpTilingPod>(info);
    EXPECT_EQ(td.availableUbSize, 65536U);
    EXPECT_EQ(td.usedCoreNum, 1U);
    EXPECT_EQ(td.mainCoreLoopCount, 1U);
    EXPECT_EQ(td.tailCoreLoopCount, 1U);
    EXPECT_EQ(td.rLen, 8U);
    EXPECT_EQ(td.cLen, 16U);
    EXPECT_EQ(td.rAlignBlock, 1U);
    EXPECT_EQ(td.cAlignBlock, 1U);
    EXPECT_EQ(td.rAlignBlockElem, 16U);
    EXPECT_EQ(td.cAlignBlockElem, 16U);
    EXPECT_TRUE(td.isRSplit);
    EXPECT_FALSE(td.isRCSplit);
}

TEST_F(TransposeTilingArch31Test, transpose_vconv_021_3d)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[3] = {0, 2, 1};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT16, {67, 23, 23}, {67, 23, 23}, ge::DT_INT64, permValue, 3);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::VCONV_021_TRANSPOSE));
    EXPECT_GT(info.blockNum, 0U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], TRANSPOSE_WORKSPACE_SIZE);
    ASSERT_EQ(info.tilingDataSize, sizeof(Transpose021OpTilingPod));
    const auto td = DecodeTilingData<Transpose021OpTilingPod>(info);
    EXPECT_EQ(td.availableUbSize, 65536U);
    EXPECT_EQ(td.usedCoreNum, info.blockNum);
    EXPECT_EQ(td.nLen, 67U);
    EXPECT_EQ(td.hLen, 23U);
    EXPECT_EQ(td.wLen, 23U);
    EXPECT_EQ(td.hAlignBlockElem, 32U);
    EXPECT_EQ(td.wAlignBlockElem, 32U);
    EXPECT_EQ(td.elementBytes, 2U);
    EXPECT_TRUE(td.useRConv);
    EXPECT_FALSE(td.useTwoDimensionalSplit);
}

TEST_F(TransposeTilingArch31Test, transpose_vconv_021_2d_single_core)
{
    optiling::TransposeCompilerInfo compileInfo = {1, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {16, 16}, {16, 16}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::VCONV_021_TRANSPOSE));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.tilingDataSize, sizeof(Transpose021OpTilingPod));
    const auto td = DecodeTilingData<Transpose021OpTilingPod>(info);
    EXPECT_EQ(td.availableUbSize, 130944U);
    EXPECT_EQ(td.usedCoreNum, 1U);
    EXPECT_EQ(td.nLen, 1U);
    EXPECT_EQ(td.hLen, 16U);
    EXPECT_EQ(td.wLen, 16U);
    EXPECT_EQ(td.elementBytes, 4U);
    EXPECT_TRUE(td.useTwoDimensionalSplit);
}

TEST_F(TransposeTilingArch31Test, transpose_strided_datacopy_int64)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[3] = {1, 0, 2};
    auto para = MakeTransposePara(compileInfo, ge::DT_INT64, {4, 2, 16}, {2, 4, 16}, ge::DT_INT64, permValue, 3);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, static_cast<uint64_t>(optiling::KirinTransposeKey::STRIDED_DATACOPY_TRANSPOSE));
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], TRANSPOSE_WORKSPACE_SIZE);
    ASSERT_EQ(info.tilingDataSize, sizeof(TransposeStridedOpTilingPod));
    const auto td = DecodeTilingData<TransposeStridedOpTilingPod>(info);
    EXPECT_EQ(td.mLen, 4U);
    EXPECT_EQ(td.nLen, 2U);
    EXPECT_EQ(td.wLen, 16U);
    EXPECT_EQ(td.bLen, 1U);
    EXPECT_EQ(td.wBytes, 128U);
    EXPECT_EQ(td.mTile, 4U);
    EXPECT_EQ(td.elementBytes, 8U);
    EXPECT_EQ(td.batchStride, 128U);
}

TEST_F(TransposeTilingArch31Test, transpose_int64_non_strided_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_INT64, {2, 16}, {16, 2}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_perm_float_dtype_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    float permValue[2] = {1.0f, 0.0f};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {2, 3}, {3, 2}, ge::DT_FLOAT, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_perm_length_mismatch_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[3] = {0, 1, 2};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {2, 3}, {2, 3}, ge::DT_INT64, permValue, 3);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_perm_out_of_range_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {0, 2};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {2, 3}, {2, 3}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_perm_duplicate_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {0, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {2, 3}, {2, 2}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_output_shape_mismatch_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {2, 3}, {3, 4}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_negative_dim_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {0, 4}, {4, 0}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_rank_over_8_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {2, 2, 2, 2, 2, 2, 2, 2, 2}, {2, 2, 2, 2, 2, 2, 2, 2, 2},
                                  ge::DT_INT64, permValue, 9);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_invalid_dtype_size_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 262144};
    int64_t permValue[2] = {1, 0};
    auto para = MakeTransposePara(compileInfo, ge::DT_COMPLEX128, {2, 3}, {3, 2}, ge::DT_INT64, permValue, 2);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(TransposeTilingArch31Test, transpose_invalid_ub_size_fail)
{
    optiling::TransposeCompilerInfo compileInfo = {64, 0};
    int64_t permValue[1] = {0};
    auto para = MakeTransposePara(compileInfo, ge::DT_FLOAT, {8}, {8}, ge::DT_INT64, permValue, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
