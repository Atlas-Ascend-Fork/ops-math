/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// 无SIMT平台(ascend5162)pad_v3 tiling 分支覆盖:
// 混合符号pad(含裁剪)、超过5维的 mirror/circular、空tensor 三类场景由 NoSimtCutLastDimFallback
// 统一下发到切尾轴向量化 kernel，tilingKey = 3x000 + (dimNum - ubAxis) * 10 且 ubAxis 恒为 dimNum - 1；
// 同时锁定这些场景依赖的 host 校验前提(circular/reflect 的 pad 上界、edge 空tensor)。
// 共享 harness 的 SoC 固化在编译期 BUILD_SOC_VERSION，故用探针判定当前构建平台:
// 无SIMT平台断言上述精确期望，SIMT平台只断言走 SIMT 分支族(2xxxx)，两种构建下用例均有效。

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/pad_v3_tiling_arch35.h"

using namespace std;
using namespace ge;
using namespace optiling;

namespace {
// NoSimtCutLastDimFallback 基础 key + CaculateTilingParams 的 (dimNum - ubAxis) * 10，ubAxis = dimNum - 1
constexpr uint64_t KEY_CONSTANT_CUT_LAST = 30010;
constexpr uint64_t KEY_REFLECT_CUT_LAST = 31010;
constexpr uint64_t KEY_SYMMETRIC_CUT_LAST = 32010;
constexpr uint64_t KEY_EDGE_CUT_LAST = 33010;
constexpr uint64_t KEY_CIRCULAR_CUT_LAST = 34010;
// SIMT 分支族: CONSTANT/REFLECT/SYMMETRIC/EDGE/CIRCULAR_SIMT(_BIG_SIZE)_BRANCH
constexpr uint64_t SIMT_KEY_BEGIN = 20000;
constexpr uint64_t SIMT_KEY_END = 30000;

class PadV3NoSimtTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "PadV3NoSimtTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "PadV3NoSimtTilingTest TearDown" << std::endl; }
};

gert::TilingContextPara::OpAttr ModeAttr(const std::string& mode)
{
    return gert::TilingContextPara::OpAttr("mode", Ops::Math::AnyValue::CreateFrom<std::string>(mode));
}

gert::TilingContextPara::OpAttr ContiguousAttr(bool contiguous)
{
    return gert::TilingContextPara::OpAttr("paddings_contiguous", Ops::Math::AnyValue::CreateFrom<bool>(contiguous));
}

// 当前构建平台是否支持 SIMT: constant 模式小 shape 全正 pad 在 SIMT 平台下发 CONSTANT_SIMT_BRANCH(20000)，
// 在无 SIMT 平台回退切尾轴分支(30010)，据此判定，避免用例期望值依赖编译期 BUILD_SOC_VERSION
bool IsSimtPlatform()
{
    static const bool isSimt = []() -> bool {
        PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};
        gert::StorageShape xShape = {{2, 3, 4}, {2, 3, 4}};
        gert::StorageShape padShape = {{6}, {6}};
        gert::StorageShape constantShape = {{1}, {1}};
        int64_t padValue[6] = {0, 0, 3, 0, 0, 4};
        int64_t constantValue = 0;
        gert::StorageShape yShape = {{2, 3, 11}, {2, 3, 11}};
        gert::TilingContextPara para("PadV3",
                                     {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                      {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                      {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                     {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                     {ModeAttr("constant"), ContiguousAttr(false)}, &compileInfo);
        TilingInfo tilingInfo;
        if (!ExecuteTiling(para, tilingInfo)) {
            return false;
        }
        return tilingInfo.tilingKey >= SIMT_KEY_BEGIN && tilingInfo.tilingKey < SIMT_KEY_END;
    }();
    return isSimt;
}

// SIMT 平台: 仅断言落在 SIMT 分支族，切尾轴相关字段与 SIMT tilingData 语义不同，不做断言
void ExpectSimtBranch(const TilingInfo& tilingInfo)
{
    EXPECT_GE(tilingInfo.tilingKey, static_cast<int64_t>(SIMT_KEY_BEGIN));
    EXPECT_LT(tilingInfo.tilingKey, static_cast<int64_t>(SIMT_KEY_END));
}

// 无SIMT平台: 断言走到切尾轴回退分支，且 ubAxis = dimNum - 1、切分与任务数合法
void ExpectCutLastDimFallback(const TilingInfo& tilingInfo, uint64_t expectKey, uint8_t expectDimNum)
{
    if (IsSimtPlatform()) {
        ExpectSimtBranch(tilingInfo);
        return;
    }
    EXPECT_EQ(tilingInfo.tilingKey, expectKey);
    const auto* tilingData = reinterpret_cast<const PadACTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->dimNum, expectDimNum);
    EXPECT_EQ(tilingData->ubAxis, expectDimNum - 1);
    EXPECT_GT(tilingData->ubFactor, 0U);
    EXPECT_GT(tilingData->ubTotalCount, 0U);
    EXPECT_GT(tilingData->ubPerCount, 0U);
    EXPECT_GT(tilingData->outTileSize, 0U);
}
} // namespace

// Test scenario: 无SIMT平台 constant 模式 1 维混合符号pad(左补右裁)，期望切尾轴回退分支 30010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_constant_mixed_pad_1d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{100}, {100}};
    gert::StorageShape padShape = {{2}, {2}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[2] = {3, -2};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{101}, {101}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("constant"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_CONSTANT_CUT_LAST, 1);
}

// Test scenario: 无SIMT平台 edge 模式 3 维混合符号pad，期望切尾轴回退分支 33010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_edge_mixed_pad_3d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape padShape = {{6}, {6}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[6] = {1, -2, 3, -1, 1, -1};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{8, 15, 34}, {8, 15, 34}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("edge"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_EDGE_CUT_LAST, 3);
}

// Test scenario: 无SIMT平台 reflect 模式 3 维混合符号pad，期望切尾轴回退分支 31010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_reflect_mixed_pad_3d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape padShape = {{6}, {6}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[6] = {-2, 1, 3, 1, -3, 2}; // reflect 要求 |pad| <= inShape - 1
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{7, 14, 37}, {7, 14, 37}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("reflect"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_REFLECT_CUT_LAST, 3);
}

// Test scenario: 无SIMT平台 symmetric 模式 3 维混合符号pad，期望切尾轴回退分支 32010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_symmetric_mixed_pad_3d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape padShape = {{6}, {6}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[6] = {2, -1, 8, -2, 1, -8}; // symmetric 要求 |pad| <= inShape
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{8, 16, 32}, {8, 16, 32}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("symmetric"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_SYMMETRIC_CUT_LAST, 3);
}

// Test scenario: 无SIMT平台 circular 模式 3 维混合符号pad，期望切尾轴回退分支 34010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_circular_mixed_pad_3d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{8, 16, 32}, {8, 16, 32}};
    gert::StorageShape padShape = {{6}, {6}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[6] = {-2, 1, 4, 2, -1, -4}; // circular 要求 |pad| <= inShape
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{8, 16, 32}, {8, 16, 32}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("circular"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_CIRCULAR_CUT_LAST, 3);
}

// Test scenario: 无SIMT平台 circular 模式 6 维混合符号pad(超过5维)，期望仍走切尾轴回退分支 34010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_circular_mixed_pad_6d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{4, 4, 4, 4, 4, 64}, {4, 4, 4, 4, 4, 64}};
    gert::StorageShape padShape = {{12}, {12}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[12] = {1, -1, 1, -1, 1, 2, -1, 1, -1, 1, -1, -2};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{4, 4, 4, 4, 4, 64}, {4, 4, 4, 4, 4, 64}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("circular"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_CIRCULAR_CUT_LAST, 6);
}

// Test scenario: 无SIMT平台 reflect 模式 8 维混合符号pad，期望仍走切尾轴回退分支 31010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_reflect_mixed_pad_8d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{4, 4, 4, 4, 4, 4, 4, 64}, {4, 4, 4, 4, 4, 4, 4, 64}};
    gert::StorageShape padShape = {{16}, {16}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[16] = {1, -1, 1, -1, 1, -1, 1, 2, -1, 1, -1, 1, -1, 1, -1, -2};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{4, 4, 4, 4, 4, 4, 4, 64}, {4, 4, 4, 4, 4, 4, 4, 64}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("reflect"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_REFLECT_CUT_LAST, 8);
}

// Test scenario: 无SIMT平台 circular 模式 6 维全正pad(原 CheckNoSimtDimLimit 拦截场景)，期望 34010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_circular_positive_pad_6d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{4, 4, 4, 4, 4, 8}, {4, 4, 4, 4, 4, 8}};
    gert::StorageShape padShape = {{12}, {12}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[12] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{6, 6, 6, 6, 6, 10}, {6, 6, 6, 6, 6, 10}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("circular"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_CIRCULAR_CUT_LAST, 6);
}

// Test scenario: 无SIMT平台 reflect 模式 8 维全正pad(原 CheckNoSimtDimLimit 拦截场景)，期望 31010
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_reflect_positive_pad_8d)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{4, 4, 4, 4, 4, 4, 4, 8}, {4, 4, 4, 4, 4, 4, 4, 8}};
    gert::StorageShape padShape = {{16}, {16}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{6, 6, 6, 6, 6, 6, 6, 10}, {6, 6, 6, 6, 6, 6, 6, 10}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("reflect"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    ExpectCutLastDimFallback(tilingInfo, KEY_REFLECT_CUT_LAST, 8);
}

// Test scenario: circular 模式 rightPad 超过 inShape(需多轮回绕，而 kernel 每个输入元素只产生 1 个回绕副本)，
// host 侧 CheckCircularParam 必须拦截为 GRAPH_FAILED，该前提是切尾轴 kernel 正确性的依赖
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_circular_pad_exceed_inshape_failed)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{5}, {5}};
    gert::StorageShape padShape = {{2}, {2}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[2] = {-2, 8};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{11}, {11}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("circular"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test scenario: reflect 模式 rightPad 等于 inShape(超过 inShape - 1)，host 侧 CheckReflectParam 必须拦截，
// 该前提是切尾轴 kernel 每元素只产生 1 个镜像副本的依赖
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_reflect_pad_equal_inshape_failed)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{5}, {5}};
    gert::StorageShape padShape = {{2}, {2}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[2] = {-1, 5};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{9}, {9}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("reflect"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    EXPECT_FALSE(ExecuteTiling(tilingContextPara, tilingInfo));
}

// Test scenario: 无SIMT平台 edge 模式空tensor(某维为0且该维pad为0)，坍缩后 outShape[0] = 0 ->
// ubTotalCount = 0，kernel 在循环前直接返回，不会带着 inShape[i] == 0 进入下标钳位
TEST_F(PadV3NoSimtTilingTest, pad_v3_tiling_nosimt_edge_empty_tensor)
{
    PadV3CompileInfo compileInfo = {0, 0, 0, 0, 0, false, "constant", 0, 0, 0, false, "ascend950"};

    gert::StorageShape xShape = {{0, 4}, {0, 4}};
    gert::StorageShape padShape = {{4}, {4}};
    gert::StorageShape constantShape = {{1}, {1}};
    int64_t padValue[4] = {0, 1, 0, -1};
    int64_t constantValue = 0;
    gert::StorageShape yShape = {{0, 4}, {0, 4}};

    gert::TilingContextPara tilingContextPara("PadV3",
                                              {{xShape, ge::DT_FLOAT16, ge::FORMAT_ND},
                                               {padShape, ge::DT_INT64, ge::FORMAT_ND, true, padValue},
                                               {constantShape, ge::DT_FLOAT16, ge::FORMAT_ND, true, &constantValue}},
                                              {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              {ModeAttr("edge"), ContiguousAttr(false)}, &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    if (IsSimtPlatform()) {
        ExpectSimtBranch(tilingInfo);
        return;
    }
    EXPECT_EQ(tilingInfo.tilingKey, KEY_EDGE_CUT_LAST);
    const auto* tilingData = reinterpret_cast<const PadACTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(tilingData, nullptr);
    EXPECT_EQ(tilingData->dimNum, 1);
    EXPECT_EQ(tilingData->inShape[0], 0U);
    EXPECT_EQ(tilingData->outShape[0], 0U);
    EXPECT_EQ(tilingData->ubTotalCount, 0U);
    EXPECT_EQ(tilingData->ubPerCount, 1U);
    EXPECT_GT(tilingInfo.blockNum, 0U);
}
