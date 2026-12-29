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
 * \file test_strided_slice_tiling_arch31.cpp
 * \brief StridedSlice arch31 (KirinX90/Kirin9030) tiling UT
 */

#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <vector>

#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch31/strided_slice_tiling_arch31.h"

namespace {
constexpr uint64_t STRIDED_SLICE_WORKSPACE_SIZE = 16UL * 1024UL * 1024UL;

// TilingData POD mirrors. CANN aligns each field to its natural alignment but keeps
// nested struct sizes unpadded, so fields are laid out explicitly.
struct StridedSliceBasePod {
    int64_t blkFactor;
    int64_t blkTailFactor;
    int64_t ubInLoopSteps;
    int64_t ubOutLoopSteps;
    int32_t ubSize;
    int32_t ubFactor;
    int32_t ubTailFactor;
    int32_t ubTailTailFactor;
    int16_t realCoreNum;
    int16_t inputDims;
    int16_t blkIndex;
    int16_t ubIndex;
    int64_t outputShape[8];
    int64_t begin[8];
    int64_t strides[8];
    int64_t inputSteps[8];
    int64_t rowsOffsetSteps[8];
};
static_assert(sizeof(StridedSliceBasePod) == 376U, "StridedSliceBasePod layout changed");

#pragma pack(push, 1)
struct StridedSliceMoveAlignPod {
    uint16_t blockCount;
    uint8_t pad0[2];
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
    uint16_t loop1Size;
    uint16_t loop2Size;
    uint32_t loop1SrcStride;
    uint16_t loop1DstStride;
    uint8_t pad1[2];
    uint32_t loop2SrcStride;
    uint16_t loop2DstStride;
    uint8_t pad2[6];
};
#pragma pack(pop)
static_assert(sizeof(StridedSliceMoveAlignPod) == 40U, "StridedSliceMoveAlignPod layout changed");

struct StridedSliceShortMoveAlignPod {
    uint16_t blockCount;
    uint32_t blockLen;
    uint32_t srcStride;
    uint32_t dstStride;
};
static_assert(sizeof(StridedSliceShortMoveAlignPod) == 16U, "StridedSliceShortMoveAlignPod layout changed");

// Mirrors StridedSliceMATilingData (key 100): base + moveAlign.
struct StridedSliceMAPod {
    StridedSliceBasePod base;
    StridedSliceMoveAlignPod moveAlign;
};

// Mirrors StridedSliceMAUB2UBTilingData / StridedSliceMAGatherTilingData (keys 300/301).
struct StridedSliceMAGatherPod {
    StridedSliceBasePod base;
    StridedSliceMoveAlignPod moveAlign;
    int32_t ubSizeInput;
};

// Mirrors StridedSliceMALast2DimTilingData (key 150).
struct StridedSliceMALast2DimPod {
    int64_t blkFactor;
    int64_t blkTailFactor;
    int64_t ubInLoopSteps;
    int64_t ubOutLoopSteps;
    int32_t ubSize;
    int32_t ubFactor;
    int32_t ubTailFactor;
    int32_t ubTailTailFactor;
    int16_t realCoreNum;
    uint8_t pad0[6];
    StridedSliceShortMoveAlignPod moveAlign;
    int64_t outputShape[2];
    int64_t begin[2];
    int64_t strides[2];
    int64_t inputSteps[2];
};
static_assert(sizeof(StridedSliceMALast2DimPod) == 136U, "StridedSliceMALast2DimPod layout changed");

// Mirrors StridedSliceSIMTTilingData (keys 200/201).
struct StridedSliceSIMTPod {
    uint16_t isEmptyTensor;
    int16_t inputDims;
    int64_t begin[8];
    int64_t strides[8];
    int64_t outputShapeProd[8];
    int64_t inputShapeProd[8];
};
static_assert(sizeof(StridedSliceSIMTPod) == 264U, "StridedSliceSIMTPod layout changed");

template <typename T>
gert::TilingContextPara MakeStridedSlicePara(optiling::StridedSliceCompileInfo& compileInfo,
                                             std::initializer_list<int64_t> xShape,
                                             std::initializer_list<int64_t> yShape, ge::DataType xDtype, T* beginData,
                                             T* endData, T* stridesData, int64_t indexLen,
                                             ge::DataType indexDtype = ge::DT_INT64, int64_t beginMask = 0,
                                             int64_t endMask = 0, int64_t ellipsisMask = 0, int64_t newAxisMask = 0,
                                             int64_t shrinkAxisMask = 0)
{
    gert::StorageShape xStorage(xShape, xShape);
    gert::StorageShape yStorage(yShape, yShape);
    gert::StorageShape idxShape({indexLen}, {indexLen});
    gert::TilingContextPara::TensorDescription xDesc(xStorage, xDtype, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription beginDesc(idxShape, indexDtype, ge::FORMAT_ND, true, beginData);
    gert::TilingContextPara::TensorDescription endDesc(idxShape, indexDtype, ge::FORMAT_ND, true, endData);
    gert::TilingContextPara::TensorDescription stridesDesc(idxShape, indexDtype, ge::FORMAT_ND, true, stridesData);
    gert::TilingContextPara::TensorDescription yDesc(yStorage, xDtype, ge::FORMAT_ND);
    std::vector<gert::TilingContextPara::OpAttr> attrs = {
        {"begin_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(beginMask)},
        {"end_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(endMask)},
        {"ellipsis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(ellipsisMask)},
        {"new_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(newAxisMask)},
        {"shrink_axis_mask", Ops::Math::AnyValue::CreateFrom<int64_t>(shrinkAxisMask)},
    };
    return gert::TilingContextPara("StridedSlice", {xDesc, beginDesc, endDesc, stridesDesc}, {yDesc}, attrs,
                                   &compileInfo);
}

optiling::StridedSliceCompileInfo MakeValidCompileInfo()
{
    optiling::StridedSliceCompileInfo info;
    info.numBlocks = 64;
    info.ubSize = 262144;
    info.coreNum = 64;
    info.cacheLineSize = 64;
    info.isAscendc = true;
    return info;
}

template <typename T>
T DecodeTilingData(const TilingInfo& info)
{
    T data{};
    std::memcpy(&data, info.tilingData.get(), sizeof(T));
    return data;
}
} // namespace

class StridedSliceTilingArch31Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StridedSliceTilingArch31Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "StridedSliceTilingArch31Test TearDown" << std::endl; }
};

TEST_F(StridedSliceTilingArch31Test, strided_slice_1d_full_key101)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[1] = {0};
    int64_t endValue[1] = {16};
    int64_t strideValue[1] = {1};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN_LAST_DIM);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(StridedSliceBasePod));
    const auto td = DecodeTilingData<StridedSliceBasePod>(info);
    EXPECT_EQ(td.ubSize, 262144);
    EXPECT_EQ(td.ubIndex, 0);
    EXPECT_EQ(td.ubFactor, 16);
    EXPECT_EQ(td.ubTailFactor, 0);
    EXPECT_EQ(td.ubTailTailFactor, 0);
    EXPECT_EQ(td.realCoreNum, 1);
    EXPECT_EQ(td.inputDims, 1);
    EXPECT_EQ(td.blkIndex, 0);
    EXPECT_EQ(td.blkFactor, 16);
    EXPECT_EQ(td.blkTailFactor, 0);
    EXPECT_EQ(td.outputShape[0], 16);
    EXPECT_EQ(td.begin[0], 0);
    EXPECT_EQ(td.strides[0], 1);
    EXPECT_EQ(td.inputSteps[0], 16);
    EXPECT_EQ(td.rowsOffsetSteps[0], 1);
    EXPECT_EQ(td.ubInLoopSteps, 16);
    EXPECT_EQ(td.ubOutLoopSteps, 16);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_1d_full_int32_indices_key101)
{
    auto compileInfo = MakeValidCompileInfo();
    int32_t beginValue[1] = {0};
    int32_t endValue[1] = {16};
    int32_t strideValue[1] = {1};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1,
                                     ge::DT_INT32);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN_LAST_DIM);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.tilingDataSize, sizeof(StridedSliceBasePod));
    const auto td = DecodeTilingData<StridedSliceBasePod>(info);
    EXPECT_EQ(td.realCoreNum, 1);
    EXPECT_EQ(td.outputShape[0], 16);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_2d_ub_split_first_dim_key150)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[2] = {0, 0};
    int64_t endValue[2] = {64, 32};
    int64_t strideValue[2] = {1, 1};
    auto para = MakeStridedSlicePara(compileInfo, {64, 64}, {64, 32}, ge::DT_FLOAT, beginValue, endValue, strideValue,
                                     2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN_TWO_DIM);
    EXPECT_EQ(info.blockNum, 8U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(StridedSliceMALast2DimPod));
    const auto td = DecodeTilingData<StridedSliceMALast2DimPod>(info);
    EXPECT_EQ(td.ubSize, 262144);
    EXPECT_EQ(td.blkFactor, 8);
    EXPECT_EQ(td.blkTailFactor, 0);
    EXPECT_EQ(td.ubFactor, 8);
    EXPECT_EQ(td.ubTailFactor, 0);
    EXPECT_EQ(td.ubTailTailFactor, 0);
    EXPECT_EQ(td.realCoreNum, 8);
    EXPECT_EQ(td.moveAlign.blockCount, 8U);
    EXPECT_EQ(td.moveAlign.blockLen, 128U);
    EXPECT_EQ(td.moveAlign.srcStride, 256U);
    EXPECT_EQ(td.moveAlign.dstStride, 0U);
    EXPECT_EQ(td.outputShape[0], 64);
    EXPECT_EQ(td.outputShape[1], 32);
    EXPECT_EQ(td.begin[0], 0);
    EXPECT_EQ(td.begin[1], 0);
    EXPECT_EQ(td.strides[0], 1);
    EXPECT_EQ(td.strides[1], 1);
    EXPECT_EQ(td.inputSteps[0], 4096);
    EXPECT_EQ(td.inputSteps[1], 64);
    EXPECT_EQ(td.ubInLoopSteps, 512);
    EXPECT_EQ(td.ubOutLoopSteps, 256);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_3d_partial_key100)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[3] = {0, 0, 0};
    int64_t endValue[3] = {2, 4, 8};
    int64_t strideValue[3] = {1, 1, 1};
    auto para = MakeStridedSlicePara(compileInfo, {4, 8, 16}, {2, 4, 8}, ge::DT_FLOAT, beginValue, endValue,
                                     strideValue, 3);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    EXPECT_EQ(info.tilingDataSize, sizeof(StridedSliceMAPod));
    const auto td = DecodeTilingData<StridedSliceMAPod>(info);
    EXPECT_EQ(td.base.ubSize, 262144);
    EXPECT_EQ(td.base.ubIndex, 1);
    EXPECT_EQ(td.base.ubFactor, 4);
    EXPECT_EQ(td.base.ubTailFactor, 0);
    EXPECT_EQ(td.base.ubTailTailFactor, 0);
    EXPECT_EQ(td.base.realCoreNum, 1);
    EXPECT_EQ(td.base.inputDims, 3);
    EXPECT_EQ(td.base.blkIndex, 0);
    EXPECT_EQ(td.base.blkFactor, 2);
    EXPECT_EQ(td.base.blkTailFactor, 0);
    EXPECT_EQ(td.base.outputShape[0], 2);
    EXPECT_EQ(td.base.outputShape[1], 4);
    EXPECT_EQ(td.base.outputShape[2], 8);
    EXPECT_EQ(td.base.begin[0], 0);
    EXPECT_EQ(td.base.begin[1], 0);
    EXPECT_EQ(td.base.begin[2], 0);
    EXPECT_EQ(td.base.strides[0], 1);
    EXPECT_EQ(td.base.strides[1], 1);
    EXPECT_EQ(td.base.strides[2], 1);
    EXPECT_EQ(td.base.inputSteps[0], 512);
    EXPECT_EQ(td.base.inputSteps[1], 128);
    EXPECT_EQ(td.base.inputSteps[2], 16);
    EXPECT_EQ(td.base.rowsOffsetSteps[0], 8);
    EXPECT_EQ(td.base.rowsOffsetSteps[1], 4);
    EXPECT_EQ(td.base.rowsOffsetSteps[2], 1);
    EXPECT_EQ(td.base.ubInLoopSteps, 64);
    EXPECT_EQ(td.base.ubOutLoopSteps, 32);
    EXPECT_EQ(td.moveAlign.blockCount, 4U);
    EXPECT_EQ(td.moveAlign.blockLen, 32U);
    EXPECT_EQ(td.moveAlign.srcStride, 64U);
    EXPECT_EQ(td.moveAlign.dstStride, 0U);
    EXPECT_EQ(td.moveAlign.loop1Size, 1U);
    EXPECT_EQ(td.moveAlign.loop2Size, 1U);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_1d_stride2_key300)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[1] = {0};
    int64_t endValue[1] = {63};
    int64_t strideValue[1] = {2};
    auto para = MakeStridedSlicePara(compileInfo, {63}, {32}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN_GATHER);
    EXPECT_EQ(info.blockNum, 1U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    EXPECT_EQ(info.tilingDataSize, 424U);
    const auto td = DecodeTilingData<StridedSliceMAGatherPod>(info);
    EXPECT_EQ(td.base.ubSize, 4096);
    EXPECT_EQ(td.base.ubIndex, 0);
    EXPECT_EQ(td.base.ubFactor, 32);
    EXPECT_EQ(td.base.ubTailFactor, 0);
    EXPECT_EQ(td.base.ubTailTailFactor, 0);
    EXPECT_EQ(td.base.realCoreNum, 1);
    EXPECT_EQ(td.base.inputDims, 1);
    EXPECT_EQ(td.base.blkIndex, 0);
    EXPECT_EQ(td.base.blkFactor, 32);
    EXPECT_EQ(td.base.blkTailFactor, 0);
    EXPECT_EQ(td.base.outputShape[0], 32);
    EXPECT_EQ(td.base.begin[0], 0);
    EXPECT_EQ(td.base.strides[0], 2);
    EXPECT_EQ(td.base.inputSteps[0], 63);
    EXPECT_EQ(td.base.rowsOffsetSteps[0], 1);
    EXPECT_EQ(td.base.ubInLoopSteps, 64);
    EXPECT_EQ(td.base.ubOutLoopSteps, 32);
    EXPECT_EQ(td.moveAlign.blockCount, 1U);
    EXPECT_EQ(td.moveAlign.blockLen, 252U);
    EXPECT_EQ(td.moveAlign.srcStride, 0U);
    EXPECT_EQ(td.moveAlign.dstStride, 0U);
    EXPECT_EQ(td.ubSizeInput, 8192);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_negative_stride_small_key300)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[1] = {8};
    int64_t endValue[1] = {0};
    int64_t strideValue[1] = {-1};
    auto para = MakeStridedSlicePara(compileInfo, {10}, {8}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN_GATHER);
    EXPECT_GT(info.blockNum, 0U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    EXPECT_EQ(info.tilingDataSize, 424U);
    const auto td = DecodeTilingData<StridedSliceMAGatherPod>(info);
    EXPECT_EQ(td.base.inputDims, 1);
    EXPECT_EQ(td.base.strides[0], -1);
    EXPECT_EQ(td.base.outputShape[0], 8);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_negative_first_axis_key301)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[2] = {31, 0};
    int64_t endValue[2] = {-33, 32};
    int64_t strideValue[2] = {-1, 1};
    auto para = MakeStridedSlicePara(compileInfo, {32, 32}, {32, 32}, ge::DT_FLOAT, beginValue, endValue, strideValue,
                                     2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_MOVE_ALIGN_UB2UB);
    EXPECT_EQ(info.blockNum, 4U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(StridedSliceMAGatherPod));
    const auto td = DecodeTilingData<StridedSliceMAGatherPod>(info);
    EXPECT_EQ(td.base.ubSize, 63488);
    EXPECT_EQ(td.base.ubIndex, 0);
    EXPECT_EQ(td.base.ubFactor, 8);
    EXPECT_EQ(td.base.ubTailFactor, 0);
    EXPECT_EQ(td.base.ubTailTailFactor, 0);
    EXPECT_EQ(td.base.realCoreNum, 4);
    EXPECT_EQ(td.base.inputDims, 2);
    EXPECT_EQ(td.base.blkIndex, 0);
    EXPECT_EQ(td.base.blkFactor, 8);
    EXPECT_EQ(td.base.blkTailFactor, 0);
    EXPECT_EQ(td.base.outputShape[0], 32);
    EXPECT_EQ(td.base.outputShape[1], 32);
    EXPECT_EQ(td.base.begin[0], 31);
    EXPECT_EQ(td.base.begin[1], 0);
    EXPECT_EQ(td.base.strides[0], -1);
    EXPECT_EQ(td.base.strides[1], 1);
    EXPECT_EQ(td.base.inputSteps[0], 1024);
    EXPECT_EQ(td.base.inputSteps[1], 32);
    EXPECT_EQ(td.base.rowsOffsetSteps[0], 32);
    EXPECT_EQ(td.base.rowsOffsetSteps[1], 1);
    EXPECT_EQ(td.base.ubInLoopSteps, -256);
    EXPECT_EQ(td.base.ubOutLoopSteps, 256);
    EXPECT_EQ(td.moveAlign.blockCount, 8U);
    EXPECT_EQ(td.moveAlign.blockLen, 128U);
    EXPECT_EQ(td.moveAlign.srcStride, 128U);
    EXPECT_EQ(td.moveAlign.dstStride, 128U);
    EXPECT_EQ(td.ubSizeInput, 63488);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_empty_tensor_key200)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[2] = {0, 0};
    int64_t endValue[2] = {0, 16};
    int64_t strideValue[2] = {1, 1};
    auto para = MakeStridedSlicePara(compileInfo, {0, 16}, {0, 16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 2);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(para, info));
    EXPECT_EQ(info.tilingKey, optiling::STRIDED_SLICE_KEY_SIMT);
    EXPECT_EQ(info.blockNum, 64U);
    ASSERT_EQ(info.workspaceSizes.size(), 1U);
    EXPECT_EQ(info.workspaceSizes[0], static_cast<int64_t>(STRIDED_SLICE_WORKSPACE_SIZE));
    ASSERT_EQ(info.tilingDataSize, sizeof(StridedSliceSIMTPod));
    const auto td = DecodeTilingData<StridedSliceSIMTPod>(info);
    EXPECT_EQ(td.isEmptyTensor, 1U);
    EXPECT_EQ(td.strides[0], 1);
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_zero_stride_fail)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[1] = {0};
    int64_t endValue[1] = {10};
    int64_t strideValue[1] = {0};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_invalid_index_dtype_fail)
{
    auto compileInfo = MakeValidCompileInfo();
    float beginValue[1] = {0.0f};
    float endValue[1] = {10.0f};
    float strideValue[1] = {1.0f};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1,
                                     ge::DT_FLOAT);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_rank_over_8_fail)
{
    auto compileInfo = MakeValidCompileInfo();
    int64_t beginValue[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int64_t endValue[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    int64_t strideValue[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
    auto para = MakeStridedSlicePara(compileInfo, {2, 2, 2, 2, 2, 2, 2, 2, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 1},
                                     ge::DT_FLOAT, beginValue, endValue, strideValue, 9);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_invalid_core_num_fail)
{
    auto compileInfo = MakeValidCompileInfo();
    compileInfo.coreNum = 0;
    int64_t beginValue[1] = {0};
    int64_t endValue[1] = {16};
    int64_t strideValue[1] = {1};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_invalid_ub_size_fail)
{
    auto compileInfo = MakeValidCompileInfo();
    compileInfo.ubSize = 0;
    int64_t beginValue[1] = {0};
    int64_t endValue[1] = {16};
    int64_t strideValue[1] = {1};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}

TEST_F(StridedSliceTilingArch31Test, strided_slice_invalid_cache_line_fail)
{
    auto compileInfo = MakeValidCompileInfo();
    compileInfo.cacheLineSize = 0;
    int64_t beginValue[1] = {0};
    int64_t endValue[1] = {16};
    int64_t strideValue[1] = {1};
    auto para = MakeStridedSlicePara(compileInfo, {16}, {16}, ge::DT_FLOAT, beginValue, endValue, strideValue, 1);

    TilingInfo info;
    EXPECT_FALSE(ExecuteTiling(para, info));
}
