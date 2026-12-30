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
 * \file test_pow_tiling_arch35.cpp
 * \brief
 */

#include "../../../../op_host/arch35/pow_tiling_arch35.h"
#include <initializer_list>
#include <limits>
#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "graph/error_codes.h"
#include "platform/platform_info.h"
#include "securec.h"

using namespace std;

namespace {
// GetPowerTmpBufferFactorSize reads the runtime platform on its first call, including negative tiling tests.
class ScopedRuntimePlatform {
public:
    ScopedRuntimePlatform() = default;
    ScopedRuntimePlatform(const ScopedRuntimePlatform&) = delete;
    ScopedRuntimePlatform& operator=(const ScopedRuntimePlatform&) = delete;

    void Install(fe::PlatFormInfos& platform)
    {
        auto& manager = fe::PlatformInfoManager::Instance();
        ASSERT_EQ(manager.GetRuntimePlatformInfosByDevice(DEVICE_ID, savedPlatform_, true), ge::GRAPH_SUCCESS);
        restore_ = true;
        ASSERT_EQ(manager.UpdateRuntimePlatformInfosByDevice(DEVICE_ID, platform), ge::GRAPH_SUCCESS);
    }

    ~ScopedRuntimePlatform()
    {
        if (restore_) {
            auto& manager = fe::PlatformInfoManager::Instance();
            EXPECT_EQ(manager.UpdateRuntimePlatformInfosByDevice(DEVICE_ID, savedPlatform_), ge::GRAPH_SUCCESS);
        }
    }

private:
    static constexpr uint32_t DEVICE_ID = 0;
    fe::PlatFormInfos savedPlatform_;
    bool restore_ = false;
};
} // namespace

class PowTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "PowTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "PowTilingTest TearDown" << std::endl; }

    // Scalar fields precede the dimension arrays in the serialized PowTensorTensorTilingData.
    struct TilingHeader {
        int64_t blockFormer;
        int64_t ubFormer;
        int64_t ubOuter;
        int64_t ubTail;
        int64_t blockTail;
        int64_t shapeLen;
        int64_t ubSplitAxis;
    };

    void CheckTensorTiling(const gert::StorageShape& base, const gert::StorageShape& exponent,
                           const gert::StorageShape& output, ge::DataType dtype, int64_t rows, int64_t cols)
    {
        constexpr uint64_t coreNum = 64;
        constexpr uint64_t ubSize = 245760;
        constexpr int64_t vectorLength = 256;
        constexpr int64_t blockSize = 32;
        optiling::PowCompileInfo compileInfo{coreNum, ubSize, true, vectorLength, blockSize};
        gert::TilingContextPara params("Pow", {{base, dtype, ge::FORMAT_ND}, {exponent, dtype, ge::FORMAT_ND}},
                                       {{output, dtype, ge::FORMAT_ND}}, &compileInfo, compileInfo.coreNum,
                                       compileInfo.ubSize);
        auto bundle = BuildTilingContext(params);
        ASSERT_NE(bundle.context, nullptr);
        ASSERT_NE(bundle.platformInfo, nullptr);
        ScopedRuntimePlatform platform;
        ASSERT_NO_FATAL_FAILURE(platform.Install(*bundle.platformInfo));
        ASSERT_EQ(RunTiling(bundle, params), ge::GRAPH_SUCCESS);
        auto* raw = bundle.context->GetRawTilingData();
        ASSERT_NE(raw, nullptr);
        ASSERT_NE(raw->GetData(), nullptr);
        optiling::PowTensorTensorTilingData data(raw->GetData());
        ASSERT_EQ(raw->GetDataSize(), data.GetDataSize());
        TilingHeader header{};
        ASSERT_GE(raw->GetDataSize(), sizeof(header));
        ASSERT_EQ(memcpy_s(&header, sizeof(header), raw->GetData(), sizeof(header)), EOK);
        constexpr int64_t broadcastRank = 2;
        ASSERT_EQ(header.shapeLen, cols > 1 ? broadcastRank : 1);
        ASSERT_EQ(header.ubSplitAxis, 0);
        ASSERT_GT(header.ubFormer, 0);
        ASSERT_GT(header.blockFormer, 0);
        const int64_t tiles = (rows - 1) / header.ubFormer + 1;
        EXPECT_EQ(header.ubOuter, tiles);
        EXPECT_EQ(header.ubTail, (rows - 1) % header.ubFormer + 1);
        EXPECT_EQ(header.blockTail, (tiles - 1) % header.blockFormer + 1);
        EXPECT_EQ(bundle.context->GetSimdNumBlocks(), (tiles - 1) / header.blockFormer + 1);
        EXPECT_EQ(data.get_outputDims()[0], rows);
        if (cols > 1) {
            EXPECT_EQ(data.get_outputDims()[1], cols);
            EXPECT_EQ(data.get_input0Dims()[0], rows);
            EXPECT_EQ(data.get_input0Dims()[1], 1);
            EXPECT_EQ(data.get_input1Dims()[0], 1);
            EXPECT_EQ(data.get_input1Dims()[1], cols);
        }
    }
};
/*
TEST_F(PowTilingTest, test0_tiling)
{
    optiling::PowCompileInfo compileInfo = {64, 253952, false, 0, 0};

    int8_t x1 = 1;
    int8_t x2 = 1;

    gert::TilingContextPara tilingContextPara(
        "Pow",
        {
            {{{1}, {1}}, ge::DT_INT8, ge::FORMAT_NCHW, true, &x1},
            {{{1}, {1}}, ge::DT_INT8, ge::FORMAT_NCHW, true, &x2},
        },
        {
            {{{1}, {1}}, ge::DT_INT8, ge::FORMAT_NCHW},
        },
        &compileInfo);

    uint64_t expectTilingKey = 5001;
    string expectTilingData =
        " ";
    std::vector<size_t> expectWorkspaces = {0};

    // ExecuteTestCaseForEle(tilingContextPara, ge::GRAPH_SUCCESS, false, 0, true, expectTilingData, expectWorkspaces);
}
*/

TEST(PowErrorCodeTiling, zero_ub_returns_failure)
{
    constexpr int64_t rows = 2;
    constexpr int64_t cols = 4;
    constexpr uint64_t coreNum = 64;
    constexpr uint64_t ubSize = 0;
    constexpr int64_t vectorLength = 256;
    constexpr int64_t blockSize = 32;
    gert::StorageShape shape({rows, cols}, {rows, cols});
    optiling::PowCompileInfo compileInfo{coreNum, ubSize, true, vectorLength, blockSize};
    gert::TilingContextPara params("Pow", {{shape, ge::DT_FLOAT, ge::FORMAT_ND}, {shape, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{shape, ge::DT_FLOAT, ge::FORMAT_ND}}, &compileInfo, coreNum, ubSize);
    auto bundle = BuildTilingContext(params);
    ASSERT_NE(bundle.context, nullptr);
    ASSERT_NE(bundle.platformInfo, nullptr);
    ScopedRuntimePlatform platform;
    ASSERT_NO_FATAL_FAILURE(platform.Install(*bundle.platformInfo));
    EXPECT_EQ(RunTiling(bundle, params), ge::GRAPH_FAILED);
}

TEST_F(PowTilingTest, preserves_large_tensor_dimensions)
{
    constexpr int64_t int32Max = std::numeric_limits<int32_t>::max();
    constexpr int64_t side = 1LL << 16;
    constexpr int64_t uint32Range = side * side;
    constexpr int64_t split = 2;
    constexpr int64_t factor = 641; // 2^32 + 1 = 641 * 6700417
    const std::initializer_list<int64_t> shapes[] = {
        {int32Max - 1},
        {int32Max},
        {int32Max + 1},
        {split, (int32Max - 1) / split},
        {(int32Max + 1) / side, side},
        {uint32Range - 1},
        {uint32Range},
        {uint32Range + 1},
        {side - 1, side + 1},
        {side, side},
        {factor, (uint32Range + 1) / factor},
    };
    for (const auto& dims : shapes) {
        const gert::StorageShape shape(dims, dims);
        const int64_t elements = shape.GetOriginShape().GetShapeSize();
        for (auto dtype : {ge::DT_FLOAT, ge::DT_INT32}) {
            SCOPED_TRACE(testing::Message()
                         << "dtype=" << dtype << " elements=" << elements << " rank=" << dims.size());
            CheckTensorTiling(shape, shape, shape, dtype, elements, 1);
        }
    }
}

TEST_F(PowTilingTest, same_element_count_different_broadcast_axes)
{
    constexpr int64_t elements = 65536;
    constexpr int64_t narrowWidth = 32;
    constexpr int64_t wideWidth = 512;
    for (const auto cols : {narrowWidth, wideWidth}) {
        const int64_t rows = elements / cols;
        SCOPED_TRACE(testing::Message() << "rows=" << rows << " cols=" << cols);
        const gert::StorageShape base({rows, 1}, {rows, 1});
        const gert::StorageShape exponent({1, cols}, {1, cols});
        const gert::StorageShape output({rows, cols}, {rows, cols});
        CheckTensorTiling(base, exponent, output, ge::DT_FLOAT, rows, cols);
    }
}
