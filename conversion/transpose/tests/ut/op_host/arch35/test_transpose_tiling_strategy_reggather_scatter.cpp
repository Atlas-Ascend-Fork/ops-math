/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_transpose_tiling_strategy_reggather_scatter.cpp
 * \brief REGGATHER_SCATTER(10016) 策略 UT：1B/8B/2B/4B 支持、几何/UB/索引/切分边界与 TilingData 容量
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include "test_transpose_tiling_strategy_common.h"
#include "../../../../op_host/arch35/transpose_tiling_strategy_reggather_scatter.h"

using namespace transpose_strategy_ut;

namespace {
using Transpose::TransposeRegGatherScatterTilingData;

optiling::TransposePlatformInfo MakePlatformWithUb(int64_t ubSize)
{
    auto platform = MakePlatformInfo();
    platform.ubSize = ubSize;
    return platform;
}

optiling::TransposePlatformInfo MakePlatformNoSimt()
{
    return MakePlatformInfo(static_cast<int64_t>(Ops::Base::DAV_3510), false);
}

optiling::TransposePlatformInfo MakePlatformWithUbNoSimt(int64_t ubSize)
{
    auto platform = MakePlatformNoSimt();
    platform.ubSize = ubSize;
    return platform;
}

gert::TilingContextPara MakeDummyParaWithTilingDataSize(optiling::TransposeCompilerInfo& compileInfo,
                                                        uint64_t tilingDataSize)
{
    static int64_t permValue[1] = {0};
    gert::TilingContextPara::TensorDescription inputDesc({{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription permDesc({{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &permValue);
    gert::TilingContextPara::TensorDescription outDesc({{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND);
    return gert::TilingContextPara("Transpose", {inputDesc, permDesc}, {outDesc}, &compileInfo, 48, 253952,
                                   tilingDataSize);
}

struct RunResult {
    bool support = false;
    TilingStatus status = TilingStatus::FALLBACK;
    uint64_t key = 0;
    TransposeRegGatherScatterTilingData tilingData{};
    bool hasTd = false;
};

RunResult RunDirect(gert::TilingContextPara& para, const ShapeInfo& shapeInfo,
                    const optiling::TransposePlatformInfo& platform = MakePlatformInfo(), bool related = false)
{
    RunResult result;
    auto bundle = BuildTilingContext(para);
    optiling::TransposeRegGatherScatterStrategy strategy(bundle.context, platform, MakeOpParam(shapeInfo, related));
    result.support = strategy.IsSupport();
    if (!result.support) {
        return result;
    }
    result.status = strategy.Execute();
    if (result.status == TilingStatus::SUCCESS) {
        result.key = bundle.context->GetTilingKey();
        const auto* data = GetTilingData<TransposeRegGatherScatterTilingData>(bundle.context);
        if (data != nullptr) {
            result.tilingData = *data;
            result.hasTd = true;
        }
    }
    return result;
}

// 绕过 IsSupport 门控直调 Execute，用于覆盖 IsTooSmall 中的防御性守卫分支。
RunResult RunExecuteDirect(gert::TilingContextPara& para, const ShapeInfo& shapeInfo,
                           const optiling::TransposePlatformInfo& platform = MakePlatformInfo(), bool related = false)
{
    RunResult result;
    auto bundle = BuildTilingContext(para);
    optiling::TransposeRegGatherScatterStrategy strategy(bundle.context, platform, MakeOpParam(shapeInfo, related));
    result.status = strategy.Execute();
    if (result.status == TilingStatus::SUCCESS) {
        result.key = bundle.context->GetTilingKey();
        const auto* data = GetTilingData<TransposeRegGatherScatterTilingData>(bundle.context);
        if (data != nullptr) {
            result.tilingData = *data;
            result.hasTd = true;
        }
    }
    return result;
}

int64_t CeilAlign(int64_t value, int64_t align) { return (value + align - 1) / align * align; }
int64_t CeilDiv(int64_t value, int64_t divisor) { return (value + divisor - 1) / divisor; }

int64_t Gcd(int64_t lhs, int64_t rhs)
{
    while (rhs != 0) {
        int64_t remainder = lhs % rhs;
        lhs = rhs;
        rhs = remainder;
    }
    return lhs;
}

int64_t UbSizeForUsableBytes(int64_t usableBytes)
{
    const int64_t indexBufBytes = static_cast<int64_t>(Transpose::TP_REGGATHER_SCATTER_INDEX_BUF_VREG_NUM) * VREG_SIZE;
    const int64_t dataBufNum = static_cast<int64_t>(Transpose::TP_REGGATHER_SCATTER_DATA_BUF_NUM);
    return (usableBytes + VREG_SIZE) * dataBufNum + indexBufBytes;
}

void CheckTilingInvariants(const RunResult& result, const ShapeInfo& shapeInfo, int64_t dsize, int64_t ubSize = kUbSize,
                           int64_t coreNum = kCoreNum)
{
    ASSERT_TRUE(result.hasTd);
    const auto& tilingData = result.tilingData;
    EXPECT_EQ(result.key, static_cast<uint64_t>(TK_REGGATHER_SCATTER));
    const int8_t sAxis = tilingData.xInnerAxisStart;
    const int8_t cutAxis = tilingData.cutAxis;
    const bool cutS = (cutAxis == sAxis);
    const int64_t padAxes = 8 - shapeInfo.dim;
    const int64_t innerAxisDim = 8 - sAxis;
    EXPECT_GE(innerAxisDim, 2);
    EXPECT_LE(innerAxisDim, 4);
    if (cutS) {
        EXPECT_EQ(cutAxis, sAxis);
    } else {
        EXPECT_GE(cutAxis, static_cast<int8_t>(padAxes));
        EXPECT_LE(cutAxis, static_cast<int8_t>(sAxis - 1));
    }
    // 8 轴空间展开：外侧补 1/0，其余轴 shape 与 perm 须与输入一致
    for (int64_t i = 0; i < 8; ++i) {
        if (i < padAxes) {
            EXPECT_EQ(tilingData.xShape[i], 1U);
            EXPECT_EQ(tilingData.perm[i], 0);
        } else {
            const int64_t srcAxis = i - padAxes;
            EXPECT_EQ(tilingData.xShape[i], static_cast<uint64_t>(shapeInfo.reducedInShape[srcAxis]));
            EXPECT_EQ(tilingData.perm[i], static_cast<uint8_t>(padAxes + shapeInfo.reducedPerm[srcAxis]));
        }
    }
    int64_t innerBlockSize = 1;
    for (int64_t a = sAxis + 1; a < 8; ++a) {
        innerBlockSize *= static_cast<int64_t>(tilingData.xShape[a]);
    }
    const int64_t sAxisLen = static_cast<int64_t>(tilingData.xShape[sAxis]);
    const int64_t splitFactor = tilingData.sInnerFactor;
    EXPECT_GE(splitFactor, 2);
    EXPECT_LE(splitFactor, 255);
    EXPECT_EQ(sAxisLen % splitFactor, 0);
    EXPECT_LE(sAxisLen / splitFactor, 65535);
    if (cutS) {
        EXPECT_EQ(cutAxis, sAxis);
        EXPECT_GT(tilingData.cutFactor, 0U);
        EXPECT_LE(tilingData.cutFactor, static_cast<uint32_t>(sAxisLen));
        EXPECT_EQ(tilingData.cutFactor % static_cast<uint32_t>(splitFactor), 0U);
        EXPECT_EQ((sAxisLen % static_cast<int64_t>(tilingData.cutFactor)) % splitFactor, 0);
    }
    const int64_t subBytes = splitFactor * innerBlockSize * dsize;
    EXPECT_GE(subBytes, 192);
    EXPECT_LE(subBytes, 256);
    EXPECT_EQ(subBytes % 32, 0);

    // beforeProd / afterProd 与 sPad 对齐公式（perm 为 输出位置->输入轴，用逆映射）
    int64_t permX2Y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int64_t i = 0; i < 8; ++i) {
        permX2Y[tilingData.perm[i]] = i;
    }
    const int64_t sOutPos = permX2Y[sAxis];
    int64_t afterProd = 1;
    int64_t beforeProd = 1;
    for (int64_t a = sAxis + 1; a < 8; ++a) {
        if (permX2Y[a] > sOutPos) {
            afterProd *= static_cast<int64_t>(tilingData.xShape[a]);
        } else if (permX2Y[a] < sOutPos) {
            beforeProd *= static_cast<int64_t>(tilingData.xShape[a]);
        }
    }
    EXPECT_EQ(beforeProd * afterProd, innerBlockSize);
    const int64_t sPad = tilingData.sMainPad;
    const int64_t mainSpan = cutS ? static_cast<int64_t>(tilingData.cutFactor) : sAxisLen;
    if (beforeProd > 1) {
        const int64_t segBytesPerS = afterProd * dsize;
        const int64_t gcdValue = Gcd(segBytesPerS, 32);
        const int64_t padStep = 32 / gcdValue;
        EXPECT_EQ((mainSpan + sPad) % padStep, 0);
        EXPECT_EQ(((mainSpan + sPad) * segBytesPerS) % 32, 0);
        // padStep 对应的 block 步长为 segBytesPerS/gcd：为奇数时补 pad 后段跨度为奇数个 block；
        // 为偶数时（如 afterProd*dsize 为 64 的倍数）段跨度恒为偶数个 block。
        const int64_t blockStep = segBytesPerS / gcdValue;
        EXPECT_EQ((((mainSpan + sPad) * segBytesPerS) / 32) % 2, blockStep % 2);
    } else {
        EXPECT_EQ(sPad, 0);
    }
    const int64_t groupBytes = CeilAlign((mainSpan + sPad) * innerBlockSize * dsize, 32);
    const int64_t usableBytes = (ubSize - 1024) / 4 - 256;
    EXPECT_LE(groupBytes, usableBytes);
    if (dsize <= static_cast<int64_t>(sizeof(int16_t))) {
        EXPECT_LE(groupBytes / dsize, 65535);
    }
    const int64_t cutAxisLen = static_cast<int64_t>(tilingData.xShape[cutAxis]);
    int64_t batchProd = 1;
    for (int64_t a = 0; a < cutAxis; ++a) {
        batchProd *= static_cast<int64_t>(tilingData.xShape[a]);
    }
    int64_t outerGroupCnt = 1;
    for (int64_t a = cutAxis + 1; a < sAxis; ++a) {
        outerGroupCnt *= static_cast<int64_t>(tilingData.xShape[a]);
    }
    if (cutS) {
        EXPECT_EQ(outerGroupCnt, 1);
        EXPECT_EQ(tilingData.totalTileCnt,
                  static_cast<uint64_t>(batchProd * CeilDiv(sAxisLen, static_cast<int64_t>(tilingData.cutFactor))));
    } else {
        const int64_t innerEles = outerGroupCnt * sAxisLen * innerBlockSize;
        const int64_t groupsMax = usableBytes / groupBytes;
        const int64_t maxCutFactor = std::min(groupsMax / outerGroupCnt,
                                              std::min(cutAxisLen, static_cast<int64_t>(65535) / outerGroupCnt));
        EXPECT_GE(maxCutFactor, 1);
        const int64_t minTileElems = std::max<int64_t>(256, CeilDiv(512, dsize));
        const int64_t minGroups = std::max<int64_t>(CeilDiv(minTileElems, innerEles), 1);
        EXPECT_GE(tilingData.cutFactor, 1U);
        EXPECT_LE(tilingData.cutFactor, static_cast<uint32_t>(maxCutFactor));
        if (minGroups <= maxCutFactor) {
            EXPECT_GE(tilingData.cutFactor, static_cast<uint32_t>(minGroups));
            EXPECT_GE(static_cast<int64_t>(tilingData.cutFactor) * innerEles, minTileElems);
        } else {
            EXPECT_EQ(tilingData.cutFactor, static_cast<uint32_t>(maxCutFactor));
        }
        EXPECT_LE(outerGroupCnt * static_cast<int64_t>(tilingData.cutFactor), 65535);
        EXPECT_LE(outerGroupCnt * static_cast<int64_t>(tilingData.cutFactor) * groupBytes, usableBytes);
        EXPECT_EQ(tilingData.totalTileCnt,
                  static_cast<uint64_t>(batchProd * CeilDiv(cutAxisLen, static_cast<int64_t>(tilingData.cutFactor))));
    }
    EXPECT_GT(tilingData.totalTileCnt, 0U);
    EXPECT_GT(tilingData.mainCoreTileCnt, 0U);
    const int64_t totalTileCnt = static_cast<int64_t>(tilingData.totalTileCnt);
    const int64_t expectedMainCoreTileCnt = std::max(CeilDiv(totalTileCnt, std::min(totalTileCnt, coreNum)),
                                                     static_cast<int64_t>(1));
    EXPECT_EQ(tilingData.mainCoreTileCnt, static_cast<uint64_t>(expectedMainCoreTileCnt));
}
} // namespace

TEST(TransposeRegGatherScatterStrategy, supports_1b_8b_and_2b_4b)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 1B
    {
        ShapeInfo shapeInfo = MakeShape({7, 32, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 4U);
        EXPECT_EQ(result.tilingData.sMainPad, 0U);
        EXPECT_EQ(result.tilingData.xInnerAxisStart, 6);
        EXPECT_EQ(result.tilingData.cutAxis, 5);
        EXPECT_EQ(result.tilingData.xShape[6], 32U);
        EXPECT_EQ(result.tilingData.xShape[7], 64U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 8B（无 pad / 有 pad）
    {
        ShapeInfo shapeInfo = MakeShape({1280, 36, 8}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 4U);
        EXPECT_EQ(result.tilingData.sMainPad, 0U);
        CheckTilingInvariants(result, shapeInfo, 8);
    }
    {
        ShapeInfo shapeInfo = MakeShape({1280, 32, 8}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 4U);
        EXPECT_EQ(result.tilingData.sMainPad, 4U);
        CheckTilingInvariants(result, shapeInfo, 8);
    }
    // 2B/4B 既有行为回归（大 shape 过让位阈值）
    {
        ShapeInfo shapeInfo = MakeShape({1024, 16, 64}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 2U);
        EXPECT_EQ(result.tilingData.sMainPad, 0U);
        CheckTilingInvariants(result, shapeInfo, 2);
    }
    {
        ShapeInfo shapeInfo = MakeShape({4096, 16, 32}, {0, 2, 1}, 4);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 2U);
        EXPECT_EQ(result.tilingData.sMainPad, 8U);
        CheckTilingInvariants(result, shapeInfo, 4);
    }
}

TEST(TransposeRegGatherScatterStrategy, gate_conditions)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 不支持 dsize / related / DAV_5102 / DAV_5162
    EXPECT_FALSE(RunDirect(para, MakeShape({7, 32, 64}, {0, 2, 1}, 16)).support);
    EXPECT_FALSE(RunDirect(para, MakeShape({7, 32, 64}, {0, 2, 1}, 1), MakePlatformInfo(), true).support);
    EXPECT_FALSE(RunDirect(para, MakeShape({7, 32, 64}, {0, 2, 1}, 1),
                           MakePlatformInfo(static_cast<int64_t>(Ops::Base::DAV_5102)))
                     .support);
    EXPECT_FALSE(RunDirect(para, MakeShape({7, 32, 64}, {0, 2, 1}, 1),
                           MakePlatformInfo(static_cast<int64_t>(Ops::Base::DAV_5162)))
                     .support);
    // 小 shape 让位在 DoExecute 按阈值表判定：IsSupport 仍为 true，Execute 返回 FALLBACK
    {
        auto result = RunDirect(para, MakeShape({7, 16, 64}, {0, 2, 1}, 2)); // d2 B=128 -> <64KiB 让位
        EXPECT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    {
        auto result = RunDirect(para, MakeShape({7, 16, 32}, {0, 2, 1}, 4)); // d4 B=128 -> <224KiB 让位
        EXPECT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    {
        auto result = RunDirect(para, MakeShape({5, 36, 8}, {0, 2, 1}, 8)); // d8 B=64 -> <384KiB 让位
        EXPECT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // 1B B=64 阈值 1KiB：14KiB 放行
    {
        auto result = RunDirect(para, MakeShape({7, 32, 64}, {0, 2, 1}, 1));
        EXPECT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::SUCCESS);
    }
}

TEST(TransposeRegGatherScatterStrategy, simt_small_shape_yield_routing)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // dim3(10011) d1 B=8：阈值 96KiB
    EXPECT_EQ(RunDirect(para, MakeShape({126, 96, 8}, {0, 2, 1}, 1)).status, TilingStatus::FALLBACK); // 94.5KiB
    EXPECT_EQ(RunDirect(para, MakeShape({132, 96, 8}, {0, 2, 1}, 1)).status, TilingStatus::SUCCESS);  // 99KiB
    // dim3(10011) d2 B=16：阈值 320KiB
    EXPECT_EQ(RunDirect(para, MakeShape({212, 96, 8}, {0, 2, 1}, 2)).status, TilingStatus::FALLBACK); // 318KiB
    EXPECT_EQ(RunDirect(para, MakeShape({220, 96, 8}, {0, 2, 1}, 2)).status, TilingStatus::SUCCESS);  // 330KiB
    // dim3(10011) d2 B=32：阈值 168KiB（3KiB/A）
    EXPECT_EQ(RunDirect(para, MakeShape({55, 96, 16}, {0, 2, 1}, 2)).status, TilingStatus::FALLBACK); // 165KiB
    EXPECT_EQ(RunDirect(para, MakeShape({56, 96, 16}, {0, 2, 1}, 2)).status, TilingStatus::SUCCESS);  // 168KiB
    // dim3(10011) d2 B=64：阈值 72KiB（6KiB/A）
    EXPECT_EQ(RunDirect(para, MakeShape({11, 96, 32}, {0, 2, 1}, 2)).status, TilingStatus::FALLBACK); // 66KiB
    EXPECT_EQ(RunDirect(para, MakeShape({12, 96, 32}, {0, 2, 1}, 2)).status, TilingStatus::SUCCESS);  // 72KiB
    // dim3(10011) d4 B=32：阈值 688KiB（3KiB/A）
    EXPECT_EQ(RunDirect(para, MakeShape({229, 96, 8}, {0, 2, 1}, 4)).status, TilingStatus::FALLBACK); // 687KiB
    EXPECT_EQ(RunDirect(para, MakeShape({230, 96, 8}, {0, 2, 1}, 4)).status, TilingStatus::SUCCESS);  // 690KiB
    // dim3(10011) d8 B=32：阈值 1024KiB（3KiB/A）
    EXPECT_EQ(RunDirect(para, MakeShape({341, 96, 4}, {0, 2, 1}, 8)).status, TilingStatus::FALLBACK); // 1023KiB
    EXPECT_EQ(RunDirect(para, MakeShape({342, 96, 4}, {0, 2, 1}, 8)).status, TilingStatus::SUCCESS);  // 1026KiB
    // dim4(10001) d1 B=128：阈值 384KiB（大内轴块触发 SIMT 占优）
    EXPECT_EQ(RunDirect(para, MakeShape({5, 96, 8, 16}, {0, 3, 2, 1}, 1)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({40, 96, 8, 16}, {0, 3, 2, 1}, 1)).status, TilingStatus::SUCCESS);
    // dim4(10001) d8 B=16：阈值 1536KiB（6KiB/A）
    EXPECT_EQ(RunDirect(para, MakeShape({4, 255, 96, 2}, {1, 0, 3, 2}, 8)).status, TilingStatus::FALLBACK); // 1530KiB
    EXPECT_EQ(RunDirect(para, MakeShape({4, 256, 96, 2}, {1, 0, 3, 2}, 8)).status, TilingStatus::SUCCESS);  // 1536KiB
    // dim4(10001) d8 B=32：阈值 384KiB（3KiB/A）
    EXPECT_EQ(RunDirect(para, MakeShape({127, 96, 2, 2}, {0, 3, 2, 1}, 8)).status, TilingStatus::FALLBACK); // 381KiB
    EXPECT_EQ(RunDirect(para, MakeShape({128, 96, 2, 2}, {0, 3, 2, 1}, 8)).status, TilingStatus::SUCCESS);  // 384KiB
    // dim4(10001) d4 B=128 阈值 128KiB；492KiB 放行
    EXPECT_EQ(RunDirect(para, MakeShape({41, 96, 4, 8}, {0, 3, 2, 1}, 4)).status, TilingStatus::SUCCESS);

    // 原 0 表项刷新后的极小 shape 阈值边界（cut 轴 A=2 / 最小合法体积）
    // dim3(10011) d1 B=32：阈值 1KiB（768B 让位，1152B 放行）
    EXPECT_EQ(RunDirect(para, MakeShape({2, 12, 32}, {0, 2, 1}, 1)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({3, 12, 32}, {0, 2, 1}, 1)).status, TilingStatus::SUCCESS);
    // dim3(10011) d1 B=48：阈值 1KiB（768B 让位，1152B 放行）
    EXPECT_EQ(RunDirect(para, MakeShape({2, 8, 48}, {0, 2, 1}, 1)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({3, 8, 48}, {0, 2, 1}, 1)).status, TilingStatus::SUCCESS);
    // dim4(10001) d1 B=8：阈值 1KiB（768B 让位，1152B 放行）
    EXPECT_EQ(RunDirect(para, MakeShape({2, 48, 2, 4}, {0, 3, 2, 1}, 1)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({3, 48, 2, 4}, {0, 3, 2, 1}, 1)).status, TilingStatus::SUCCESS);
    // dim4(10001) d1 B=24/32：阈值 1KiB（768B 让位，1024B 放行）
    EXPECT_EQ(RunDirect(para, MakeShape({2, 16, 2, 12}, {0, 3, 2, 1}, 1)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({2, 16, 2, 16}, {0, 3, 2, 1}, 1)).status, TilingStatus::SUCCESS);
    // dim4(10001) d1 B=48/64：阈值 1KiB（768B 让位，1024B 放行）
    EXPECT_EQ(RunDirect(para, MakeShape({2, 8, 2, 24}, {0, 3, 2, 1}, 1)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({2, 8, 2, 32}, {0, 3, 2, 1}, 1)).status, TilingStatus::SUCCESS);
    // dim4(10001) d2 B=32/64/128：阈值 32KiB（A*512B 边界）
    EXPECT_EQ(RunDirect(para, MakeShape({63, 16, 2, 8}, {0, 3, 2, 1}, 2)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({64, 16, 2, 8}, {0, 3, 2, 1}, 2)).status, TilingStatus::SUCCESS);
    EXPECT_EQ(RunDirect(para, MakeShape({63, 8, 2, 16}, {0, 3, 2, 1}, 2)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({64, 8, 2, 16}, {0, 3, 2, 1}, 2)).status, TilingStatus::SUCCESS);
    EXPECT_EQ(RunDirect(para, MakeShape({63, 4, 2, 32}, {0, 3, 2, 1}, 2)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({64, 4, 2, 32}, {0, 3, 2, 1}, 2)).status, TilingStatus::SUCCESS);
    // dim4(10001) d4 B=128：阈值 128KiB（130560B 让位，131072B 放行）
    EXPECT_EQ(RunDirect(para, MakeShape({255, 4, 2, 16}, {0, 3, 2, 1}, 4)).status, TilingStatus::FALLBACK);
    EXPECT_EQ(RunDirect(para, MakeShape({256, 4, 2, 16}, {0, 3, 2, 1}, 4)).status, TilingStatus::SUCCESS);
}

TEST(TransposeRegGatherScatterStrategy, fallback_cases)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 2D 全转置：dim == m 无外侧切分轴，改走切 s 轴
    {
        ShapeInfo shapeInfo = MakeShape({64, 64}, {1, 0}, 1);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutAxis, result.tilingData.xInnerAxisStart);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 8B：x*8=256 导致 kMax<2，无合法 k
    {
        ShapeInfo shapeInfo = MakeShape({7, 16, 32}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // 1B：整 s 轴 groupBytes 超 uint16 索引上限时自动切 s 轴，使单 tile 组字节回到 u16 范围内
    {
        ShapeInfo shapeInfo = MakeShape({7, 1200, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformWithUb(1 << 20));
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutAxis, result.tilingData.xInnerAxisStart);
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
}

TEST(TransposeRegGatherScatterStrategy, core_split_56_vs_64)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform56 = MakePlatformInfo();
    platform56.coreNum = 56;
    auto platform64 = MakePlatformInfo();
    platform64.coreNum = 64;

    // 该形状切分依赖核数：56 核与 64 核产生不同切分参数，但都应满足模板不变量
    ShapeInfo dep = MakeShape({1024, 16, 64}, {0, 2, 1}, 2);
    auto r56 = RunDirect(para, dep, platform56);
    auto r64 = RunDirect(para, dep, platform64);
    ASSERT_TRUE(r56.support);
    ASSERT_TRUE(r64.support);
    ASSERT_EQ(r56.status, TilingStatus::SUCCESS);
    ASSERT_EQ(r64.status, TilingStatus::SUCCESS);
    EXPECT_NE(r56.tilingData.cutFactor, r64.tilingData.cutFactor);
    CheckTilingInvariants(r56, dep, 2, kUbSize, 56);
    CheckTilingInvariants(r64, dep, 2, kUbSize, 64);

    // 与核数无关的极小 tile 形状：两种核数下切分参数一致
    ShapeInfo indep = MakeShape({257, 48, 8}, {0, 2, 1}, 1);
    auto i56 = RunDirect(para, indep, platform56);
    auto i64 = RunDirect(para, indep, platform64);
    ASSERT_EQ(i56.status, TilingStatus::SUCCESS);
    ASSERT_EQ(i64.status, TilingStatus::SUCCESS);
    EXPECT_EQ(i56.tilingData.cutFactor, i64.tilingData.cutFactor);
    EXPECT_EQ(i56.tilingData.totalTileCnt, i64.tilingData.totalTileCnt);
    EXPECT_EQ(i56.tilingData.mainCoreTileCnt, i64.tilingData.mainCoreTileCnt);
}

TEST(TransposeRegGatherScatterStrategy, after_prod_variants)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    const std::vector<std::pair<std::vector<int64_t>, std::vector<int64_t>>> shapes = {
        {{7, 24, 2, 32}, {0, 3, 1, 2}},
        {{100, 36, 2, 4}, {0, 3, 1, 2}},
    };
    const std::vector<int64_t> dtypes = {1, 8};
    for (size_t i = 0; i < shapes.size(); ++i) {
        ShapeInfo shapeInfo = MakeShape(shapes[i].first, shapes[i].second, dtypes[i]);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        CheckTilingInvariants(result, shapeInfo, dtypes[i]);
        int64_t permX2Y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t j = 0; j < 8; ++j) {
            permX2Y[result.tilingData.perm[j]] = j;
        }
        const int64_t sOutPos = permX2Y[result.tilingData.xInnerAxisStart];
        int64_t afterProd = 1;
        for (int64_t a = result.tilingData.xInnerAxisStart + 1; a < 8; ++a) {
            if (permX2Y[a] > sOutPos) {
                afterProd *= static_cast<int64_t>(result.tilingData.xShape[a]);
            }
        }
        EXPECT_EQ(afterProd, 2);
    }
}

TEST(TransposeRegGatherScatterStrategy, next_wave_split_for_single_batch)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform56 = MakePlatformInfo();
    platform56.coreNum = 56;

    // batchProd=1：均分停在 main=2 时尝试 main+1 波，每核最大行数不增加
    {
        ShapeInfo shapeInfo = MakeShape({6945, 36, 2}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutFactor, 42U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 166U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 3U);
        CheckTilingInvariants(result, shapeInfo, 8, kUbSize, 56);
    }
    {
        ShapeInfo shapeInfo = MakeShape({601, 33, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutFactor, 4U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 151U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 3U);
        CheckTilingInvariants(result, shapeInfo, 1, kUbSize, 56);
    }
}

TEST(TransposeRegGatherScatterStrategy, multi_batch_floor_wave_gate)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform56 = MakePlatformInfo();
    platform56.coreNum = 56;

    // batchProd>1：floor(coreNum/batchProd) 候选使轮数降为 1，且每核行数下降 → 采用
    {
        ShapeInfo shapeInfo = MakeShape({3, 2, 57, 6, 2, 2, 2}, {2, 1, 0, 4, 3, 6, 5}, 8);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutFactor, 7U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 54U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 1U);
        // 7D m=4：外层轴 3×2 提供 batchProd=6，切分轴 57 尾块为 1
        EXPECT_EQ(result.tilingData.xInnerAxisStart, 4);
        EXPECT_EQ(result.tilingData.cutAxis, 3);
        EXPECT_EQ(result.tilingData.sInnerFactor, 3U);
        EXPECT_EQ(result.tilingData.xShape[1], 3U);
        EXPECT_EQ(result.tilingData.xShape[2], 2U);
        EXPECT_EQ(result.tilingData.xShape[3], 57U);
        EXPECT_EQ(static_cast<int64_t>(result.tilingData.xShape[3]) % result.tilingData.cutFactor, 1);
        CheckTilingInvariants(result, shapeInfo, 8, kUbSize, 56);
    }
    // 切分轴可整除（无尾块）时即使每核行数 +1 也采用
    {
        ShapeInfo shapeInfo = MakeShape({2, 5, 105, 12, 8}, {2, 1, 0, 4, 3}, 4);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutFactor, 21U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 50U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 4, kUbSize, 56);
    }
    // 每核行数上升且不可整除 → 保留原切分
    {
        ShapeInfo shapeInfo = MakeShape({2, 5, 103, 12, 8}, {2, 1, 0, 4, 3}, 4);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutFactor, 10U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 110U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 2U);
        CheckTilingInvariants(result, shapeInfo, 4, kUbSize, 56);
    }
}

TEST(TransposeRegGatherScatterStrategy, gate_dim_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // dim < 2：1 维不支持
    EXPECT_FALSE(RunDirect(para, MakeShape({64}, {0}, 1)).support);
    // dim > 8：9 维不支持（策略 ShapeInfo 仅能安全承载 <=8 轴，手工构造）
    {
        ShapeInfo dim9;
        dim9.dim = 9;
        dim9.eleLenInBytes = 1;
        dim9.totalVolumeActual = 1;
        EXPECT_FALSE(RunDirect(para, dim9).support);
    }
    // dim == 8 为支持上限：可正常产出切分
    {
        ShapeInfo shapeInfo = MakeShape({2, 2, 2, 2, 2, 2, 32, 64}, {0, 1, 2, 3, 4, 5, 7, 6}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 4U);
        EXPECT_EQ(result.tilingData.xInnerAxisStart, 6);
        EXPECT_EQ(result.tilingData.cutAxis, 5);
        EXPECT_EQ(result.tilingData.cutFactor, 2U);
        EXPECT_EQ(result.tilingData.xShape[5], 2U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 32U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
}

TEST(TransposeRegGatherScatterStrategy, simt_not_supported_skips_small_shape_yield)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 平台不支持 SIMT 时没有轻量小 shape 路径可让位，IsTooSmall 直接放行
    ShapeInfo shapeInfo = MakeShape({7, 16, 64}, {0, 2, 1}, 2);
    auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
    ASSERT_TRUE(result.support);
    ASSERT_EQ(result.status, TilingStatus::SUCCESS);
    EXPECT_EQ(result.tilingData.sInnerFactor, 2U);
    EXPECT_EQ(result.tilingData.sMainPad, 0U);
    CheckTilingInvariants(result, shapeInfo, 2);
}

TEST(TransposeRegGatherScatterStrategy, is_too_small_guard_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 防御守卫：派生体积为 0 时 IsTooSmall 不拒绝（避免除 0 / 空张量误判），后续切分仍可成立
    {
        ShapeInfo shapeInfo = MakeShape({7, 32, 64}, {0, 2, 1}, 1);
        shapeInfo.totalVolumeActual = 0;
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 防御守卫：IsSupport 已拦截非法 dsize；绕过门控直调 Execute 时 IsTooSmall 的
    // dsizeIdx 越界分支应放行（不查表、不越界访问阈值表）
    {
        ShapeInfo shapeInfo = MakeShape({7, 4, 32}, {0, 2, 1}, 3);
        auto result = RunExecuteDirect(para, shapeInfo);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        ASSERT_TRUE(result.hasTd);
        EXPECT_EQ(result.tilingData.sInnerFactor, 2U);
        EXPECT_EQ(result.tilingData.sMainPad, 28U);
        CheckTilingInvariants(result, shapeInfo, 3);
    }
}

TEST(TransposeRegGatherScatterStrategy, inner_block_and_factor_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 末轴自身 x*dsize > 1 VReg：DeriveInnerBlock 立即拒绝
    {
        ShapeInfo shapeInfo = MakeShape({7, 32, 512}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // s*x*dsize == 1 VReg（非 >）不满足 s 轴切子块条件：mFound 始终为 0
    {
        ShapeInfo shapeInfo = MakeShape({4, 8, 8}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // 候选 k 扫描触及子块下限 [0.75 VReg, 1 VReg] 下界前仍无合法 k → break
    {
        ShapeInfo shapeInfo = MakeShape({2, 40, 8}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // k 候选超过 uint8_t 上限（256）：不可无损下发，拒绝
    {
        ShapeInfo shapeInfo = MakeShape({2, 512, 1}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // s/k 超过 uint16_t 上限（k=224 时 s/k=65537）：Kernel 侧无法用 u16 表示子块行数
    {
        const int64_t bigS = 224LL * 65537LL;
        ShapeInfo shapeInfo = MakeShape({2, bigS, 1}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
}

TEST(TransposeRegGatherScatterStrategy, spad_and_last_dims_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform = MakePlatformNoSimt();

    // beforeProd == 1（内轴块 x=1）：无需 s 轴 pad，直接跳过 pad 计算
    {
        ShapeInfo shapeInfo = MakeShape({256, 448, 1}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 224U);
        EXPECT_EQ(result.tilingData.sMainPad, 0U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 末 m 维集合不封闭 / 轴越界 / 重复轴 / s 轴不参与转置 → CheckLastDims 拒绝
    const std::vector<std::vector<int64_t>> badPerms = {
        {2, 1, 0}, // 末 m 维映射到外侧轴
        {0, 2, 2}, // 末 m 维出现重复轴
        {0, 1, 2}, // s 轴保持原位，未参与转置
    };
    for (const auto& perm : badPerms) {
        ShapeInfo shapeInfo = MakeShape({7, 32, 64}, perm, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
}

TEST(TransposeRegGatherScatterStrategy, ub_capacity_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 整 s 轴放不进 UB：切 s 轴后主/尾块均可放进单槽（1B 与 2B 各一例）
    {
        ShapeInfo shapeInfo = MakeShape({7, 1200, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutAxis, result.tilingData.xInnerAxisStart);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    {
        ShapeInfo shapeInfo = MakeShape({7, 1200, 64}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutAxis, result.tilingData.xInnerAxisStart);
        CheckTilingInvariants(result, shapeInfo, 2);
    }
    // UB 容量精确边界：groupBytes == usableBytes 放行，少 1 字节即拒绝
    {
        ShapeInfo shapeInfo = MakeShape({7, 32, 64}, {0, 2, 1}, 1);
        constexpr int64_t GROUP_BYTES = 32 * 64; // s=32、x=64、sPad=0、dsize=1
        const int64_t ubPass = 4 * (GROUP_BYTES + 256) + 1024;
        const int64_t ubFail = ubPass - 4; // usableBytes = GROUP_BYTES - 1
        auto passResult = RunDirect(para, shapeInfo, MakePlatformWithUbNoSimt(ubPass));
        ASSERT_TRUE(passResult.support);
        ASSERT_EQ(passResult.status, TilingStatus::SUCCESS);
        EXPECT_EQ(passResult.tilingData.cutAxis, static_cast<int8_t>(passResult.tilingData.xInnerAxisStart - 1));
        CheckTilingInvariants(passResult, shapeInfo, 1, ubPass);
        auto failResult = RunDirect(para, shapeInfo, MakePlatformWithUbNoSimt(ubFail));
        ASSERT_TRUE(failResult.support);
        EXPECT_EQ(failResult.status, TilingStatus::FALLBACK);
    }
}

TEST(TransposeRegGatherScatterStrategy, index_64k_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    // 大 UB 让 groupBytes 仅受 u16 索引上限约束（绕过 UB 容量上限）
    auto platform = MakePlatformWithUbNoSimt(1 << 20);

    // groupBytes = 65472 <= 65535：放行
    {
        ShapeInfo shapeInfo = MakeShape({2, 32736, 2}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 96U);
        EXPECT_EQ(result.tilingData.sMainPad, 0U);
        EXPECT_EQ(result.tilingData.cutFactor, 1U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 2U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 1U);
        EXPECT_EQ(result.tilingData.cutAxis, static_cast<int8_t>(result.tilingData.xInnerAxisStart - 1));
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
    // 整 s 轴 groupBytes = 65536 > 65535：自动切 s 轴，把单组字节压回 u16 索引范围
    {
        ShapeInfo shapeInfo = MakeShape({2, 32768, 2}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 128U);
        EXPECT_EQ(td.sMainPad, 32U);
        // cutFactor 向上对齐到 k=128 的 1408 后收敛为单波（batchProd=2、24 tile/batch -> 48 tile）
        EXPECT_EQ(td.cutFactor, 1408U);
        EXPECT_EQ(td.totalTileCnt, 48U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
    // 2B 索引（元素单位 = groupBytes/2）在 UB 足够时不因 >65535 触发切 s 轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 16448, 2}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutAxis, static_cast<int8_t>(result.tilingData.xInnerAxisStart - 1));
        EXPECT_EQ(result.tilingData.sInnerFactor, 64U);
        EXPECT_EQ(result.tilingData.sMainPad, 16U);
        CheckTilingInvariants(result, shapeInfo, 2, 1 << 20);
    }
    // 1B Scatter 索引超 64K：full-s groupBytes=160128 > 65535，UB 足够时也必须切 s 轴压回 u16 范围
    {
        ShapeInfo shapeInfo = MakeShape({2, 40000, 4}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 4, 32);
        EXPECT_LE(groupBytes, 65535);
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
    // 2B Scatter 索引超 64K：full-s groupBytes=160064，索引元素数 80032 > 65535，UB 足够时也必须切 s 轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 40000, 2}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 2 * 2, 32);
        EXPECT_LE(groupBytes / 2, 65535);
        CheckTilingInvariants(result, shapeInfo, 2, 1 << 20);
    }
    // 不切 s 轴（cutAxis = sAxis - 1）时 full-s 索引超 64K：准入满足（dim > m），
    // 实际应切 s 轴并下调 cutFactor，使单组 scatter 索引回到 u16 范围
    {
        ShapeInfo shapeInfo = MakeShape({2, 1024, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_LT(td.cutFactor, td.xShape[td.xInnerAxisStart]);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 64, 32);
        EXPECT_LE(groupBytes, 65535);
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
    {
        ShapeInfo shapeInfo = MakeShape({2, 1024, 64}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_LT(td.cutFactor, td.xShape[td.xInnerAxisStart]);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 64 * 2, 32);
        EXPECT_LE(groupBytes / 2, 65535);
        CheckTilingInvariants(result, shapeInfo, 2, 1 << 20);
    }
    // 2D 全转置（dim == m，无外侧切分轴）：不切 s 轴时索引超 64K，应切 s 轴并下调 cutFactor
    {
        ShapeInfo shapeInfo = MakeShape({1024, 64}, {1, 0}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_LT(td.cutFactor, td.xShape[td.xInnerAxisStart]);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 64, 32);
        EXPECT_LE(groupBytes, 65535);
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
    {
        ShapeInfo shapeInfo = MakeShape({1024, 64}, {1, 0}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_LT(td.cutFactor, td.xShape[td.xInnerAxisStart]);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 64 * 2, 32);
        EXPECT_LE(groupBytes / 2, 65535);
        CheckTilingInvariants(result, shapeInfo, 2, 1 << 20);
    }
    // 1B：补 pad 前 full-s groupBytes=65280 <= 65535，补 pad 后 67584 > 65535，必须切 s 轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 1020, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 64, 32);
        EXPECT_LE(groupBytes, 65535);
        EXPECT_GT(td.sMainPad, 0U);
        CheckTilingInvariants(result, shapeInfo, 1, 1 << 20);
    }
    // 2B：补 pad 前 groupBytes=130816 <= 131070，补 pad 后 133120 > 131070（元素数超 u16），必须切 s 轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 1022, 64}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        const int64_t groupBytes = CeilAlign((static_cast<int64_t>(td.cutFactor) + td.sMainPad) * 64 * 2, 32);
        EXPECT_LE(groupBytes / 2, 65535);
        EXPECT_GT(td.sMainPad, 0U);
        CheckTilingInvariants(result, shapeInfo, 2, 1 << 20);
    }
}

TEST(TransposeRegGatherScatterStrategy, tiling_data_capacity_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    const uint64_t tdSize = static_cast<uint64_t>(sizeof(TransposeRegGatherScatterTilingData));
    ShapeInfo shapeInfo = MakeShape({7, 32, 64}, {0, 2, 1}, 1);

    // 容量恰好等于结构体大小：回填成功
    {
        auto para = MakeDummyParaWithTilingDataSize(compileInfo, tdSize);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_TRUE(result.hasTd);
        EXPECT_EQ(result.key, static_cast<uint64_t>(TK_REGGATHER_SCATTER));
    }
    // 容量比结构体少 1 字节：GetTilingData 返回空指针，Execute 返回 FAILURE
    {
        auto para = MakeDummyParaWithTilingDataSize(compileInfo, tdSize - 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FAILURE);
        EXPECT_FALSE(result.hasTd);
    }
}

TEST(TransposeRegGatherScatterStrategy, batch_parallel_and_next_wave_boundaries)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // batchProd > coreNum（64 > 48）：原最内轴切分 main=2；新策略选择更外侧轴（cutAxis=4）
    // 使 main=1，total=32，按 (main 更小, used 更大, total 更小) 择优后切分更优
    {
        ShapeInfo shapeInfo = MakeShape({8, 8, 4, 32, 64}, {0, 1, 2, 4, 3}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.cutAxis, 4);
        EXPECT_EQ(result.tilingData.cutFactor, 2U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 32U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // UB 仅允许 1 个 group（maxCutFactor=1），minGroups=4 > maxCutFactor：
    // mainCoreTileCnt=2 触发 main+1 波尝试，nextCutFactor 超过 maxCutFactor 后放弃
    {
        ShapeInfo shapeInfo = MakeShape({50, 8, 8}, {0, 2, 1}, 8);
        auto platform = MakePlatformWithUbNoSimt(6048);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 4U);
        EXPECT_EQ(result.tilingData.sMainPad, 4U);
        EXPECT_EQ(result.tilingData.cutFactor, 1U);
        EXPECT_EQ(result.tilingData.totalTileCnt, 50U);
        EXPECT_EQ(result.tilingData.mainCoreTileCnt, 2U);
    }
}

TEST(TransposeRegGatherScatterStrategy, cut_s_axis_wave_balancing)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform56 = MakePlatformInfo();
    platform56.coreNum = 56;

    // 切 s 轴走统一波次均衡：batchProd=16、s=2040、k=4，多 batch floor 均分使
    // totalTileCnt=48、mainCoreTileCnt=1（单波）、cutFactor=680（k 整数倍且 <= maxSpan=980）
    {
        ShapeInfo shapeInfo = MakeShape({16, 2040, 8}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 4U);
        EXPECT_EQ(td.cutFactor, 680U);
        EXPECT_EQ(td.cutFactor % td.sInnerFactor, 0U);
        EXPECT_EQ(td.sMainPad, 4U);
        EXPECT_EQ(td.totalTileCnt, 48U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        EXPECT_EQ(td.totalTileCnt, td.mainCoreTileCnt * 48U);
        // tail = 0：s=2040 被 cutFactor=680 整除，仅主块路径
        EXPECT_EQ(static_cast<int64_t>(td.xShape[td.xInnerAxisStart]) % static_cast<int64_t>(td.cutFactor), 0);
        CheckTilingInvariants(result, shapeInfo, 8, kUbSize, 56);
    }
    // 切 s 轴且有 pad 且主/尾块不等长：s=2012 时 cutFactor=288、sPad=4、tail=284（k=4 整数倍）
    // totalTileCnt=112、mainCoreTileCnt=2，活跃核数 = ceil(112/2)=56
    {
        ShapeInfo shapeInfo = MakeShape({16, 2012, 8}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 4U);
        EXPECT_EQ(td.cutFactor, 288U);
        EXPECT_EQ(td.sMainPad, 4U);
        const int64_t sAxisLen = static_cast<int64_t>(td.xShape[td.xInnerAxisStart]);
        EXPECT_EQ(sAxisLen % static_cast<int64_t>(td.cutFactor), 284);
        EXPECT_EQ((sAxisLen % static_cast<int64_t>(td.cutFactor)) % td.sInnerFactor, 0);
        EXPECT_EQ(td.totalTileCnt, 112U);
        EXPECT_EQ(td.mainCoreTileCnt, 2U);
        EXPECT_EQ(CeilDiv(static_cast<int64_t>(td.totalTileCnt), static_cast<int64_t>(td.mainCoreTileCnt)), 56);
        CheckTilingInvariants(result, shapeInfo, 8, kUbSize, 56);
    }
    // 切 s 轴无 pad 且向上对齐到单波：s=20000、k=32、batchProd=2，cutFactor=736（k 整数倍）、
    // sPad=0、totalTileCnt=56、mainCoreTileCnt=1（56 核各 1 tile）
    {
        ShapeInfo shapeInfo = MakeShape({2, 20000, 8}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 32U);
        EXPECT_EQ(td.cutFactor, 736U);
        EXPECT_EQ(td.cutFactor % td.sInnerFactor, 0U);
        EXPECT_EQ(td.sMainPad, 0U);
        EXPECT_EQ(td.totalTileCnt, 56U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        EXPECT_EQ(CeilDiv(static_cast<int64_t>(td.totalTileCnt), static_cast<int64_t>(td.mainCoreTileCnt)), 56);
        CheckTilingInvariants(result, shapeInfo, 1, kUbSize, 56);
    }
    // 切 s 轴 TryMultiBatchFloorSplit 非整除分支：batchProd=48、coreNum=56，floor 均分使
    // 轮数下降且每核最大行数减少（不要求切分轴整除），采用 cutFactor=1952（k=8 整数倍）
    {
        ShapeInfo shapeInfo = MakeShape({48, 3000, 32}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform56);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 8U);
        EXPECT_EQ(td.cutFactor, 1952U);
        EXPECT_EQ(td.sMainPad, 0U);
        EXPECT_EQ(td.totalTileCnt, 96U);
        EXPECT_EQ(td.mainCoreTileCnt, 2U);
        EXPECT_NE(static_cast<int64_t>(td.xShape[td.xInnerAxisStart]) % static_cast<int64_t>(td.cutFactor), 0);
        CheckTilingInvariants(result, shapeInfo, 1, kUbSize, 56);
    }
}

TEST(TransposeRegGatherScatterStrategy, cut_s_axis_with_tail_span_differs_from_main)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 1B：s 轴=20000 整轴超出 UB，切 s 轴后主块/尾块均为 k=32 整数倍且主尾不等
    {
        ShapeInfo shapeInfo = MakeShape({2, 20000, 8}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_LE(td.cutFactor, td.xShape[td.xInnerAxisStart]);
        const int64_t sAxisLen = static_cast<int64_t>(td.xShape[td.xInnerAxisStart]);
        const int64_t tail = sAxisLen % static_cast<int64_t>(td.cutFactor);
        EXPECT_GT(tail, 0);
        EXPECT_NE(tail, static_cast<int64_t>(td.cutFactor));
        EXPECT_EQ(tail % td.sInnerFactor, 0);
        EXPECT_EQ(td.cutFactor % td.sInnerFactor, 0U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 8B：s 轴=4000 整轴超出 UB，切 s 轴后主块/尾块均为 k=4 整数倍且主尾不等
    {
        ShapeInfo shapeInfo = MakeShape({16, 4000, 8}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_LE(td.cutFactor, td.xShape[td.xInnerAxisStart]);
        const int64_t sAxisLen = static_cast<int64_t>(td.xShape[td.xInnerAxisStart]);
        const int64_t tail = sAxisLen % static_cast<int64_t>(td.cutFactor);
        EXPECT_GT(tail, 0);
        EXPECT_NE(tail, static_cast<int64_t>(td.cutFactor));
        EXPECT_EQ(tail % td.sInnerFactor, 0);
        EXPECT_EQ(td.cutFactor % td.sInnerFactor, 0U);
        CheckTilingInvariants(result, shapeInfo, 8);
    }
}

TEST(TransposeRegGatherScatterStrategy, geometry_multi_inner_axis_and_outer_tail)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform = MakePlatformNoSimt();

    // m=2、4D 多外层轴（2×103）：batchProd=2>1，切分轴尾块 103%5=3
    {
        ShapeInfo shapeInfo = MakeShape({2, 103, 32, 16}, {1, 0, 3, 2}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 6);
        EXPECT_EQ(td.cutAxis, 5);
        EXPECT_EQ(td.xShape[4], 2U);
        EXPECT_EQ(td.xShape[5], 103U);
        EXPECT_EQ(td.xShape[6], 32U);
        EXPECT_EQ(td.xShape[7], 16U);
        EXPECT_EQ(td.sInnerFactor, 16U);
        EXPECT_EQ(td.cutFactor, 5U);
        EXPECT_EQ(td.sMainPad, 0U);
        EXPECT_EQ(td.xShape[5] % td.cutFactor, 3U);
        EXPECT_EQ(td.totalTileCnt, 42U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // m=3、4D 内轴块（末 2 维 2×32）
    {
        ShapeInfo shapeInfo = MakeShape({2, 24, 2, 32}, {0, 3, 1, 2}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 5);
        EXPECT_EQ(td.cutAxis, 4);
        EXPECT_EQ(td.xShape[4], 2U);
        EXPECT_EQ(td.xShape[5], 24U);
        EXPECT_EQ(td.xShape[6], 2U);
        EXPECT_EQ(td.xShape[7], 32U);
        EXPECT_EQ(td.sInnerFactor, 4U);
        EXPECT_EQ(td.sMainPad, 24U);
        EXPECT_EQ(td.cutFactor, 1U);
        EXPECT_EQ(td.totalTileCnt, 2U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // m=4、5D 内轴块（末 3 维 3×4×4），外侧补 1 轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 8, 3, 4, 4}, {0, 2, 1, 3, 4}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 4);
        EXPECT_EQ(td.cutAxis, 3);
        EXPECT_EQ(td.xShape[0], 1U);
        EXPECT_EQ(td.xShape[1], 1U);
        EXPECT_EQ(td.xShape[2], 1U);
        EXPECT_EQ(td.xShape[3], 2U);
        EXPECT_EQ(td.xShape[4], 8U);
        EXPECT_EQ(td.xShape[5], 3U);
        EXPECT_EQ(td.xShape[6], 4U);
        EXPECT_EQ(td.xShape[7], 4U);
        EXPECT_EQ(td.sInnerFactor, 4U);
        EXPECT_EQ(td.sMainPad, 2U);
        EXPECT_EQ(td.cutFactor, 2U);
        EXPECT_EQ(td.totalTileCnt, 1U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
}

TEST(TransposeRegGatherScatterStrategy, cut_s_axis_pad_span_decrement_and_fallback)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    ShapeInfo shapeInfo = MakeShape({2, 24, 8}, {0, 2, 1}, 2);

    // 切 s 轴 UB 精确边界：主块 s=12、k=12、pad=4 时 groupBytes=256 == usableBytes，放行
    {
        constexpr int64_t USABLE_GROUP_BYTES = 256; // (12 + 4) * x(8) * dsize(2)
        const int64_t ubSize = UbSizeForUsableBytes(USABLE_GROUP_BYTES);
        auto result = RunDirect(para, shapeInfo, MakePlatformWithUbNoSimt(ubSize));
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 12U);
        EXPECT_EQ(td.cutFactor, 12U);
        EXPECT_EQ(td.sMainPad, 4U);
        EXPECT_EQ(td.totalTileCnt, 4U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 2, ubSize);
    }
    // 少 1 字节：整 s 轴超限后切 s 轴，主块 s=12 仍超 1B 预算且无更小 k 对齐跨度 → 回退
    {
        constexpr int64_t USABLE_GROUP_BYTES = 255;
        const int64_t ubSize = UbSizeForUsableBytes(USABLE_GROUP_BYTES);
        auto result = RunDirect(para, shapeInfo, MakePlatformWithUbNoSimt(ubSize));
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // pad 周期导致初始 maxSpan=24 不可行，PlanCutSAxis 按 k=12 递减到 12：
    // minGroups=36 > maxCutFactor=12，最终 cutFactor 被夹到 12（若未递减则为 24）
    {
        constexpr int64_t USABLE_GROUP_BYTES = 500;
        const int64_t ubSize = UbSizeForUsableBytes(USABLE_GROUP_BYTES);
        auto result = RunDirect(para, shapeInfo, MakePlatformWithUbNoSimt(ubSize));
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 12U);
        EXPECT_EQ(td.cutFactor, 12U);
        EXPECT_EQ(td.sMainPad, 4U);
        EXPECT_EQ(td.totalTileCnt, 4U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 2, ubSize);
    }
    // usableBytes <= 0：PlanCutSAxis 前置守卫直接拒绝
    {
        constexpr int64_t USABLE_GROUP_BYTES = 0;
        const int64_t ubSize = UbSizeForUsableBytes(USABLE_GROUP_BYTES);
        auto result = RunDirect(para, shapeInfo, MakePlatformWithUbNoSimt(ubSize));
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
}

TEST(TransposeRegGatherScatterStrategy, cut_s_axis_applywave_and_nextwave)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform = MakePlatformNoSimt();

    // batchProd=1 切 s 轴：向上对齐 cutFactor 到 k 的整数倍后收敛为单波
    // s=512、k=2，cutFactor=12、sMainPad=4、totalTileCnt=43、mainCoreTileCnt=1（tail=512%12=8 为 k 整数倍）
    {
        ShapeInfo shapeInfo = MakeShape({1, 512, 64}, {0, 2, 1}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 2U);
        EXPECT_EQ(td.cutFactor, 12U);
        EXPECT_EQ(td.sMainPad, 4U);
        EXPECT_EQ(td.totalTileCnt, 43U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        EXPECT_EQ((static_cast<int64_t>(td.xShape[td.xInnerAxisStart]) % static_cast<int64_t>(td.cutFactor)) %
                      static_cast<int64_t>(td.sInnerFactor),
                  0);
        CheckTilingInvariants(result, shapeInfo, 2);
    }
    // 切 s 轴为主：向上对齐 cutFactor=96（k=16 整数倍）收敛为单波，sPad=0
    {
        ShapeInfo shapeInfo = MakeShape({1, 4000, 16}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.cutAxis, td.xInnerAxisStart);
        EXPECT_EQ(td.sInnerFactor, 16U);
        EXPECT_EQ(td.cutFactor, 96U);
        EXPECT_EQ(td.sMainPad, 0U);
        EXPECT_EQ(td.totalTileCnt, 42U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
}

TEST(TransposeRegGatherScatterStrategy, pad_layout_after_prod_and_dsize_variants)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform = MakePlatformNoSimt();

    // afterProd=2、dsize=1：s=24 不整除 padStep=16，先补 8 使对齐，再因偶数 block 补 16 → pad=24
    {
        ShapeInfo shapeInfo = MakeShape({2, 24, 2, 8}, {0, 3, 1, 2}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 5);
        EXPECT_EQ(td.sInnerFactor, 12U);
        EXPECT_EQ(td.sMainPad, 24U);
        EXPECT_EQ(td.cutFactor, 2U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // afterProd=4、dsize=4：padStep=2、s=4 对齐后段跨度为偶数 block，再补 2 → pad=2
    {
        ShapeInfo shapeInfo = MakeShape({2, 4, 4, 6}, {0, 3, 1, 2}, 4);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 5);
        EXPECT_EQ(td.sInnerFactor, 2U);
        EXPECT_EQ(td.sMainPad, 2U);
        EXPECT_EQ(td.cutFactor, 2U);
        CheckTilingInvariants(result, shapeInfo, 4);
    }
    // afterProd=4、dsize=2：padStep=4、s=24 对齐（pad=0），但初始段跨度为 6 个偶数 block，补 padStep=4 → pad=4
    {
        ShapeInfo shapeInfo = MakeShape({2, 24, 4, 2}, {0, 3, 1, 2}, 2);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 5);
        EXPECT_EQ(td.sInnerFactor, 12U);
        EXPECT_EQ(td.sMainPad, 4U);
        EXPECT_EQ(td.cutFactor, 2U);
        CheckTilingInvariants(result, shapeInfo, 2);
    }
    // afterProd=8、dsize=8：段跨度本身为 64B（偶数个 UB block），padStep=1 补 1 → pad=1
    {
        ShapeInfo shapeInfo = MakeShape({2, 4, 8, 2}, {0, 3, 1, 2}, 8);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 5);
        EXPECT_EQ(td.sInnerFactor, 2U);
        EXPECT_EQ(td.sMainPad, 1U);
        EXPECT_EQ(td.cutFactor, 2U);
        CheckTilingInvariants(result, shapeInfo, 8);
    }
}

TEST(TransposeRegGatherScatterStrategy, inner_factor_subblock_window_edges)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform = MakePlatformNoSimt();

    // 子块上限 256B：x=64、dsize=1 → k=4，k*x*dsize=256
    {
        ShapeInfo shapeInfo = MakeShape({7, 32, 64}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 4U);
        EXPECT_EQ(result.tilingData.sMainPad, 0U);
        const int64_t subBytes = static_cast<int64_t>(result.tilingData.sInnerFactor) * result.tilingData.xShape[7] * 1;
        EXPECT_EQ(subBytes, 256);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 子块下限 192B：x=8、dsize=1、s=48，候选 k 逐个因 s%k==0/对齐被跳过，最终 k=24
    {
        ShapeInfo shapeInfo = MakeShape({2, 48, 8}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 24U);
        EXPECT_EQ(result.tilingData.sMainPad, 48U);
        const int64_t subBytes = static_cast<int64_t>(result.tilingData.sInnerFactor) * result.tilingData.xShape[7];
        EXPECT_EQ(subBytes, 192);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 窗口中间值 224B：x=16、dsize=1、s=28，k=14 满足 224%B32==0 且整除 s
    {
        ShapeInfo shapeInfo = MakeShape({2, 28, 16}, {0, 2, 1}, 1);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        EXPECT_EQ(result.tilingData.sInnerFactor, 14U);
        EXPECT_EQ(result.tilingData.sMainPad, 4U);
        const int64_t subBytes = static_cast<int64_t>(result.tilingData.sInnerFactor) * result.tilingData.xShape[7];
        EXPECT_EQ(subBytes, 224);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // kMax = vReg / (x*dsize) = 1 < 2：子块行数下限不满足，DeriveInnerFactor 拒绝
    {
        ShapeInfo shapeInfo = MakeShape({7, 16, 32}, {0, 2, 1}, 8);
        auto result = RunDirect(para, shapeInfo, platform);
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
}

TEST(TransposeRegGatherScatterStrategy, non_cut_s_axis_outer_selection_outer_axis_cnt_2)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 无 pad + 切分轴尾块：dim4/m2，候选 c=4 相对基线 c=5 把 main 从 5 降到 1
    // cutAxis=4 => outerAxisCnt=2、outerGroupCnt=xShape[5]=2、cutFactor=5、tail=3
    {
        ShapeInfo shapeInfo = MakeShape({203, 2, 32, 64}, {1, 0, 3, 2}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 6);
        EXPECT_EQ(td.cutAxis, 4);
        EXPECT_EQ(td.xInnerAxisStart - td.cutAxis, 2);
        EXPECT_EQ(td.xShape[5], 2U);
        EXPECT_EQ(td.xShape[4], 203U);
        EXPECT_EQ(td.sInnerFactor, 4U);
        EXPECT_EQ(td.sMainPad, 0U);
        EXPECT_EQ(td.cutFactor, 5U);
        EXPECT_EQ(203 % static_cast<int64_t>(td.cutFactor), 3);
        EXPECT_EQ(td.totalTileCnt, 41U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 带 pad + 切分轴尾块组合：s=24 需要 sPad=8，仍选 cutAxis=4、outerGroupCnt=2
    {
        ShapeInfo shapeInfo = MakeShape({203, 2, 24, 64}, {1, 0, 3, 2}, 1);
        auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 6);
        EXPECT_EQ(td.cutAxis, 4);
        EXPECT_EQ(td.sInnerFactor, 4U);
        EXPECT_EQ(td.sMainPad, 8U);
        EXPECT_EQ(td.cutFactor, 5U);
        EXPECT_GT(static_cast<int64_t>(td.xShape[4]) % static_cast<int64_t>(td.cutFactor), 0);
        EXPECT_EQ(td.totalTileCnt, 41U);
        EXPECT_EQ(td.mainCoreTileCnt, 1U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
}

TEST(TransposeRegGatherScatterStrategy, non_cut_s_axis_manual_loop_outer_axis_cnt_3)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // dim5/m2、pad3、sAxis=6、cutAxis=3 => outerAxisCnt=3（触发 Kernel 手动循环），
    // outerGroupCnt=xShape[4]*xShape[5]=12；UB 收缩 maxCutFactor=floor(groupsMax/12)=2
    ShapeInfo shapeInfo = MakeShape({91, 6, 2, 48, 8}, {2, 1, 0, 4, 3}, 4);
    auto result = RunDirect(para, shapeInfo, MakePlatformNoSimt());
    ASSERT_TRUE(result.support);
    ASSERT_EQ(result.status, TilingStatus::SUCCESS);
    const auto& td = result.tilingData;
    EXPECT_EQ(td.xInnerAxisStart, 6);
    EXPECT_EQ(td.cutAxis, 3);
    EXPECT_EQ(td.xInnerAxisStart - td.cutAxis, 3);
    EXPECT_EQ(td.xShape[4], 6U);
    EXPECT_EQ(td.xShape[5], 2U);
    EXPECT_EQ(td.sInnerFactor, 8U);
    EXPECT_EQ(td.sMainPad, 8U);
    const int64_t outerGroupCnt = 6 * 2;
    const int64_t groupBytes = CeilAlign((48 + static_cast<int64_t>(td.sMainPad)) * 8 * 4, 32);
    const int64_t usableBytes = (kUbSize - 1024) / 4 - 256;
    const int64_t groupsMax = usableBytes / groupBytes;
    EXPECT_EQ(groupsMax / outerGroupCnt, 2);
    EXPECT_EQ(td.cutFactor, 2U);
    EXPECT_LE(outerGroupCnt * static_cast<int64_t>(td.cutFactor), 65535);
    EXPECT_LE(outerGroupCnt * static_cast<int64_t>(td.cutFactor) * groupBytes, usableBytes);
    EXPECT_EQ(91 % static_cast<int64_t>(td.cutFactor), 1);
    EXPECT_EQ(td.totalTileCnt, 46U);
    EXPECT_EQ(td.mainCoreTileCnt, 1U);
    CheckTilingInvariants(result, shapeInfo, 4);
}

TEST(TransposeRegGatherScatterStrategy, non_cut_s_axis_outer_group_u16_max_factor_shrink)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);
    auto platform = MakePlatformWithUbNoSimt(1 << 27);

    // 超大 UB 下 groupsMax=87380 > u16 上限：外层候选 c=4 的 maxCutFactor 被
    // floor(65535/outerGroupCnt=2)=32767 收缩（UB 口径为 floor(87380/2)=43690），
    // 初始 cutFactor 被夹到 32767，随后波次修正得到最终 29762（若未受 u16 约束会更大）
    ShapeInfo shapeInfo = MakeShape({10000000, 2, 384, 1}, {1, 0, 3, 2}, 1);
    auto result = RunDirect(para, shapeInfo, platform);
    ASSERT_TRUE(result.support);
    ASSERT_EQ(result.status, TilingStatus::SUCCESS);
    const auto& td = result.tilingData;
    EXPECT_EQ(td.xInnerAxisStart, 6);
    EXPECT_EQ(td.cutAxis, 4);
    EXPECT_EQ(td.sInnerFactor, 192U);
    EXPECT_EQ(td.sMainPad, 0U);
    const int64_t usableBytes = ((1 << 27) - 1024) / 4 - 256;
    const int64_t groupsMax = usableBytes / 384;
    EXPECT_EQ(groupsMax / 2, 43690);
    EXPECT_EQ(65535 / 2, 32767);
    EXPECT_LE(static_cast<int64_t>(td.cutFactor), 32767);
    EXPECT_LE(2 * static_cast<int64_t>(td.cutFactor), 65535);
    EXPECT_EQ(td.cutFactor, 29762U);
    EXPECT_EQ(td.totalTileCnt, 336U);
    EXPECT_EQ(td.mainCoreTileCnt, 7U);
    CheckTilingInvariants(result, shapeInfo, 1, 1 << 27);
}

TEST(TransposeRegGatherScatterStrategy, small_inner_axes_high_dim_and_max_inner_axis_fallback)
{
    auto compileInfo = MakeCompilerInfo();
    auto para = MakeDummyPara(compileInfo);

    // 高维小轴 m=4：8D，末 3 维 2×2×8（x=32，s=16）均很小，命中 10016 且切 s 外侧邻轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 2, 2, 2, 16, 2, 2, 8}, {0, 1, 2, 3, 5, 4, 7, 6}, 1);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 4); // m=4，s=16
        EXPECT_EQ(td.cutAxis, 3);         // s 轴外侧邻轴
        EXPECT_EQ(td.xShape[4], 16U);
        EXPECT_EQ(td.xShape[5], 2U);
        EXPECT_EQ(td.xShape[6], 2U);
        EXPECT_EQ(td.xShape[7], 8U);
        EXPECT_EQ(td.sInnerFactor, 8U); // k=8，sub=8*32*1=256B
        EXPECT_EQ(td.sMainPad, 2U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 高维小轴 m=3：7D，末 2 维 2×8（x=16，s=32）均很小，命中 10016 且切 s 外侧邻轴
    {
        ShapeInfo shapeInfo = MakeShape({2, 2, 2, 2, 32, 2, 8}, {0, 1, 2, 3, 6, 4, 5}, 1);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        ASSERT_EQ(result.status, TilingStatus::SUCCESS);
        const auto& td = result.tilingData;
        EXPECT_EQ(td.xInnerAxisStart, 5); // m=3，s=32
        EXPECT_EQ(td.cutAxis, 4);         // s 轴外侧邻轴
        EXPECT_EQ(td.xShape[5], 32U);
        EXPECT_EQ(td.xShape[6], 2U);
        EXPECT_EQ(td.xShape[7], 8U);
        EXPECT_EQ(td.sInnerFactor, 16U); // k=16，sub=16*16*1=256B
        EXPECT_EQ(td.sMainPad, 16U);
        CheckTilingInvariants(result, shapeInfo, 1);
    }
    // 概念上需要 m=5（超出 MAX_INNER_AXIS_CNT=4）：6D 形状 {2,8,2,2,2,2} dsize=8
    // 内轴块扫描至 m=4 时仍未越过 1 VReg，模板扫描上限内无合法 m，必须 FALLBACK 且不越界
    {
        ShapeInfo shapeInfo = MakeShape({2, 8, 2, 2, 2, 2}, {0, 3, 5, 2, 4, 1}, 8);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
    // 概念上需要 m=8（全 2 轴 dsize=2）：8D 形状 {2,2,2,2,2,2,2,2}，应 FALLBACK 且不越界
    {
        ShapeInfo shapeInfo = MakeShape({2, 2, 2, 2, 2, 2, 2, 2}, {7, 6, 5, 4, 3, 2, 1, 0}, 2);
        auto result = RunDirect(para, shapeInfo);
        ASSERT_TRUE(result.support);
        EXPECT_EQ(result.status, TilingStatus::FALLBACK);
    }
}
