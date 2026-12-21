/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file test_dynamic_stitch_tiling.cpp
 * \brief dynamic_stitch tiling ut test
 */

#include "../../../../op_host/arch35/dynamic_stitch_tiling_arch35.h"
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class DynamicStitchTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DynamicStitchTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "DynamicStitchTilingTest TearDown" << std::endl; }
};

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_tiling_test_1)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{24, 4, 128}, {24, 4, 128}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{24, 4, 128, 62}, {24, 4, 128, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100, 62}, {100, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    uint64_t expectTilingKey = 100008;
    std::vector<size_t> expectWorkspaces = {16826768};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_tiling_test_multi_dim_slice)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "DynamicStitch",
        {
            {{{24, 4, 128}, {24, 4, 128}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{24, 4, 128, 62, 31}, {24, 4, 128, 62, 31}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{100, 62, 31}, {100, 62, 31}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    uint64_t expectTilingKey = 200008;
    std::vector<size_t> expectWorkspaces = {16826768};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_tiling_test_for_zero_slice)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{24, 4, 128}, {24, 4, 128}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{24, 4, 128}, {24, 4, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100}, {100}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    uint64_t expectTilingKey = 100004;
    std::vector<size_t> expectWorkspaces = {16826768};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_tiling_test_for_large_slice)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara(
        "DynamicStitch",
        {
            {{{24, 4, 128}, {24, 4, 128}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{24, 4, 128, 131072}, {24, 4, 128, 131072}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{100, 131072}, {100, 131072}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    uint64_t expectTilingKey = 200008;
    std::vector<size_t> expectWorkspaces = {16826768};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_indices_total_at_limit)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // Exact Arch35 safe upper bound: INT32_MAX - 2048 + 1 = 2147481600
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{2147481600}, {2147481600}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2147481600, 62}, {2147481600, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100, 62}, {100, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    uint64_t expectTilingKey = 100008;
    std::vector<size_t> expectWorkspaces = {8606704016ULL};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_indices_single_over_limit)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // Single indices tensor exceeding INT32_MAX - 2048 + 1 (2147481601)
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{2147481601}, {2147481601}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2147481601, 62}, {2147481601, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100, 62}, {100, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_indices_multi_group_at_limit)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // Two indices tensors whose cumulative numel equals 2147481600
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{1073740800}, {1073740800}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1073740800}, {1073740800}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1073740800, 62}, {1073740800, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1073740800, 62}, {1073740800, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100, 62}, {100, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(2)}}, {2, 2}, {1},
                                              &compileInfo);
    uint64_t expectTilingKey = 100008;
    std::vector<size_t> expectWorkspaces = {8606704016ULL};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, EMPTY_EXPECT_TILING_DATA, expectWorkspaces);
}

TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_indices_multi_group_over_limit)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // Each tensor is below INT32_MAX, but cumulative numel is 2147481601 (> 2147481600)
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{1073740800}, {1073740800}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1073740801}, {1073740801}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{1073740800, 62}, {1073740800, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1073740801, 62}, {1073740801, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{100, 62}, {100, 62}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(2)}}, {2, 2}, {1},
                                              &compileInfo);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

namespace {
// 重建每个核负责的索引条目序列，校验 [0, totalTensorSum) 区间被连续、不重不漏地覆盖
bool CheckCoreIndexPartition(const DynamicStitchTilingData* td, int64_t coreNum)
{
    if (td->usedCoreNum != coreNum) {
        return false;
    }
    std::vector<int32_t> covered;
    covered.reserve(static_cast<size_t>(td->totalTensorSum));
    for (int64_t core = 0; core < coreNum; core++) {
        int64_t startTensor = td->tensorStartList[core];
        int64_t endTensor = td->tensorEndList[core];
        if (startTensor > endTensor || endTensor >= td->totalTensorCnt) {
            return false;
        }
        for (int64_t tensorIndex = startTensor; tensorIndex <= endTensor; tensorIndex++) {
            int64_t tensorCnt = td->tensorCumsumList[tensorIndex + 1] - td->tensorCumsumList[tensorIndex];
            int64_t begin = (tensorIndex == startTensor) ? td->tensorStartOffsetList[core] : 0;
            int64_t end = (tensorIndex == endTensor) ? td->tensorEndOffsetList[core] : tensorCnt - 1;
            for (int64_t pos = begin; pos <= end; pos++) {
                covered.push_back(static_cast<int32_t>(td->tensorCumsumList[tensorIndex] + pos));
            }
        }
    }
    if (static_cast<int64_t>(covered.size()) != td->totalTensorSum) {
        return false;
    }
    for (size_t i = 0; i < covered.size(); i++) {
        if (covered[i] != static_cast<int32_t>(i)) {
            return false;
        }
    }
    return true;
}

gert::TilingContextPara MakeSingleGroupSlicePara(int64_t sliceElemCnt, ge::DataType dtype,
                                                 optiling::DynamicStitchCompileInfo* compileInfo)
{
    return gert::TilingContextPara("DynamicStitch",
                                   {
                                       {{{16}, {16}}, ge::DT_INT32, ge::FORMAT_ND},
                                       {{{16, sliceElemCnt}, {16, sliceElemCnt}}, dtype, ge::FORMAT_ND},
                                   },
                                   {
                                       {{{32, sliceElemCnt}, {32, sliceElemCnt}}, dtype, ge::FORMAT_ND},
                                   },
                                   {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, compileInfo);
}

// 在用例内显式指定平台架构，覆盖 DAV_9201/DAV_9202 的 SIMT B128 提升路径及非增强架构对照
void ExpectSliceTilingForPlatform(const gert::TilingContextPara& tilingContextPara, const std::string& npuArch,
                                  const std::string& socVersion, uint64_t expectTilingKey, int64_t expectSliceType,
                                  int64_t expectSliceSize)
{
    auto bundle = BuildTilingContext(tilingContextPara);
    std::map<std::string, std::string> socVersions = {{"NpuArch", npuArch}, {"Short_SoC_version", socVersion}};
    bundle.platformInfo->SetPlatformRes("version", socVersions);
    ASSERT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_SUCCESS) << "arch=" << npuArch;
    EXPECT_EQ(bundle.context->GetTilingKey(), expectTilingKey) << "arch=" << npuArch;
    auto* rawTilingData = bundle.context->GetRawTilingData();
    ASSERT_NE(rawTilingData, nullptr);
    ASSERT_GE(rawTilingData->GetDataSize(), sizeof(DynamicStitchTilingData));
    auto* td = reinterpret_cast<const DynamicStitchTilingData*>(rawTilingData->GetData());
    EXPECT_EQ(td->sliceType, expectSliceType) << "arch=" << npuArch;
    EXPECT_EQ(td->sliceSize, expectSliceSize) << "arch=" << npuArch;
}
} // namespace

// 分核按“商+余数”分配：100 条索引 / 64 核，旧逻辑 blockFactor=2 只会用 50 核
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_multi_core_balance)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{20}, {20}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{20}, {20}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{20}, {20}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{20}, {20}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{20}, {20}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{20, 2}, {20, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{20, 2}, {20, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{20, 2}, {20, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{20, 2}, {20, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{20, 2}, {20, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{40, 2}, {40, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(5)}},
                                              std::vector<uint32_t>{5, 5}, std::vector<uint32_t>{1}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 100008u);
    auto* td = reinterpret_cast<const DynamicStitchTilingData*>(tilingInfo.tilingData.get());
    constexpr int64_t EXPECT_CORE_NUM = 64;
    constexpr int64_t TOTAL_TENSOR_SUM = 100;
    constexpr int64_t REM_CORE_NUM = TOTAL_TENSOR_SUM % EXPECT_CORE_NUM;
    EXPECT_EQ(td->totalTensorSum, TOTAL_TENSOR_SUM);
    EXPECT_EQ(td->usedCoreNum, EXPECT_CORE_NUM);
    EXPECT_EQ(td->blockFactor, TOTAL_TENSOR_SUM / EXPECT_CORE_NUM + 1);
    EXPECT_EQ(td->tailBlockFactor, TOTAL_TENSOR_SUM / EXPECT_CORE_NUM);
    EXPECT_TRUE(CheckCoreIndexPartition(td, EXPECT_CORE_NUM));
    // 前 REM_CORE_NUM 个核多处理 1 条索引，其余核处理商条
    for (int64_t core = 0; core < EXPECT_CORE_NUM; core++) {
        int64_t expectCnt = core < REM_CORE_NUM ? td->blockFactor : td->tailBlockFactor;
        int64_t cnt = 0;
        for (int64_t tensorIndex = td->tensorStartList[core]; tensorIndex <= td->tensorEndList[core]; tensorIndex++) {
            int64_t tensorCnt = td->tensorCumsumList[tensorIndex + 1] - td->tensorCumsumList[tensorIndex];
            int64_t begin = (tensorIndex == td->tensorStartList[core]) ? td->tensorStartOffsetList[core] : 0;
            int64_t end = (tensorIndex == td->tensorEndList[core]) ? td->tensorEndOffsetList[core] : tensorCnt - 1;
            cnt += end - begin + 1;
        }
        EXPECT_EQ(cnt, expectCnt) << "core " << core;
    }
    EXPECT_EQ(tilingInfo.blockNum, static_cast<uint64_t>(EXPECT_CORE_NUM));
}

// SIMT B128 提升正例与非增强架构对照：DAV_9201/DAV_9202 满足 16B 整除且未达 SIMD 阈值时提升为 100016，
// DAV_3510 保持 100008 不提升
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_simt_b128_promote_enhance_arch)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // 最小 16B 切片（4 * float = 16B -> B128: sliceSize = 1；非增强架构 B64: sliceSize = 2）
    auto slice16BPara = MakeSingleGroupSlicePara(4, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice16BPara, "9201", "Ascend960DT", 100016u, 16, 1);
    ExpectSliceTilingForPlatform(slice16BPara, "9202", "Ascend960PR", 100016u, 16, 1);
    ExpectSliceTilingForPlatform(slice16BPara, "3510", "Ascend950", 100008u, 8, 2);

    // SIMT 临界最大 16B 对齐切片（508 * float = 2032B，原 8B 计数 254 < 256 -> B128: sliceSize = 127）
    auto slice2032BPara = MakeSingleGroupSlicePara(508, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice2032BPara, "9201", "Ascend960DT", 100016u, 16, 127);
    ExpectSliceTilingForPlatform(slice2032BPara, "9202", "Ascend960PR", 100016u, 16, 127);
    ExpectSliceTilingForPlatform(slice2032BPara, "3510", "Ascend950", 100008u, 8, 254);

    // 非 float 类型换算（32 * fp16 = 64B -> B128: sliceSize = 4；非增强架构 B64: sliceSize = 8）
    auto sliceFp1664BPara = MakeSingleGroupSlicePara(32, ge::DT_FLOAT16, &compileInfo);
    ExpectSliceTilingForPlatform(sliceFp1664BPara, "9201", "Ascend960DT", 100016u, 16, 4);
    ExpectSliceTilingForPlatform(sliceFp1664BPara, "9202", "Ascend960PR", 100016u, 16, 4);
    ExpectSliceTilingForPlatform(sliceFp1664BPara, "3510", "Ascend950", 100008u, 8, 8);
}

// SIMT B128 提升反例：增强架构下 sliceLen % 16 != 0 时不得提升，保持原宽度及 sliceSize
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_simt_b128_no_promote_unaligned)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // 8B / 24B / 2040B（原 8B 计数 255 < 256）：8B 整除但 16B 不整除 -> 保持 100008
    auto slice8BPara = MakeSingleGroupSlicePara(2, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice8BPara, "9201", "Ascend960DT", 100008u, 8, 1);
    ExpectSliceTilingForPlatform(slice8BPara, "9202", "Ascend960PR", 100008u, 8, 1);

    auto slice24BPara = MakeSingleGroupSlicePara(6, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice24BPara, "9201", "Ascend960DT", 100008u, 8, 3);
    ExpectSliceTilingForPlatform(slice24BPara, "9202", "Ascend960PR", 100008u, 8, 3);

    auto slice2040BPara = MakeSingleGroupSlicePara(510, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice2040BPara, "9201", "Ascend960DT", 100008u, 8, 255);
    ExpectSliceTilingForPlatform(slice2040BPara, "9202", "Ascend960PR", 100008u, 8, 255);

    // 12B / 18B / 17B：4B/2B/1B 对齐切片同样不提升
    auto slice12BPara = MakeSingleGroupSlicePara(3, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice12BPara, "9201", "Ascend960DT", 100004u, 4, 3);
    ExpectSliceTilingForPlatform(slice12BPara, "9202", "Ascend960PR", 100004u, 4, 3);

    auto slice18BPara = MakeSingleGroupSlicePara(9, ge::DT_FLOAT16, &compileInfo);
    ExpectSliceTilingForPlatform(slice18BPara, "9201", "Ascend960DT", 100002u, 2, 9);
    ExpectSliceTilingForPlatform(slice18BPara, "9202", "Ascend960PR", 100002u, 2, 9);

    auto slice17BPara = MakeSingleGroupSlicePara(17, ge::DT_INT8, &compileInfo);
    ExpectSliceTilingForPlatform(slice17BPara, "9201", "Ascend960DT", 100001u, 1, 17);
    ExpectSliceTilingForPlatform(slice17BPara, "9202", "Ascend960PR", 100001u, 1, 17);
}

// SIMT/SIMD 路由阈值边界：先按原宽度判定 IsBigSliceSize()（>=256），再决定是否提升 B128
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_simt_b128_simd_boundary)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    // 512 * float = 2048B：虽被 16 整除，但原 8B 计数恰为 256（MIN_SMID_SLICE_VALUE），必须走 SIMD 200008
    auto slice2048BPara = MakeSingleGroupSlicePara(512, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice2048BPara, "9201", "Ascend960DT", 200008u, 8, 256);
    ExpectSliceTilingForPlatform(slice2048BPara, "9202", "Ascend960PR", 200008u, 8, 256);
    ExpectSliceTilingForPlatform(slice2048BPara, "3510", "Ascend950", 200008u, 8, 256);

    // 516 * float = 2064B：原 8B 计数 258 >= 256，保持 SIMD 200008
    auto slice2064BPara = MakeSingleGroupSlicePara(516, ge::DT_FLOAT, &compileInfo);
    ExpectSliceTilingForPlatform(slice2064BPara, "9201", "Ascend960DT", 200008u, 8, 258);
    ExpectSliceTilingForPlatform(slice2064BPara, "9202", "Ascend960PR", 200008u, 8, 258);
}

// DynamicStitch_geir_044: N=1, indices=(0,), x=(0,), y=(0,)
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_zero_size_geir_044)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 100001u);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], static_cast<size_t>(16 * 1024 * 1024));
    auto* td = reinterpret_cast<const DynamicStitchTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->maxIndex, -1);
    EXPECT_EQ(td->totalTensorSum, 0);
    EXPECT_EQ(td->sliceSize, 0);
    EXPECT_EQ(td->clrBlockNum, 0);
    EXPECT_EQ(td->usedCoreNum, 0);
    EXPECT_EQ(td->writeBackBlockNum, 0);
}

// DynamicStitch_geir_045: N=2, indices=(0,1)x2, x=(0,1,4)x2, y=(0,4)
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_zero_size_geir_045)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{0, 1}, {0, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0, 1}, {0, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0, 1, 4}, {0, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{0, 1, 4}, {0, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{0, 4}, {0, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(2)}},
                                              std::vector<uint32_t>{2, 2}, std::vector<uint32_t>{1}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 100001u);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1u);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], static_cast<size_t>(16 * 1024 * 1024));
    auto* td = reinterpret_cast<const DynamicStitchTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->maxIndex, -1);
    EXPECT_EQ(td->totalTensorSum, 0);
    EXPECT_EQ(td->sliceSize, 0);
    EXPECT_EQ(td->clrBlockNum, 0);
    EXPECT_EQ(td->usedCoreNum, 0);
    EXPECT_EQ(td->writeBackBlockNum, 0);
}

// Zero slice dim: N=1, indices=(3,), x=(3,0), y=(5,0)
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_zero_slice_dim)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{3}, {3}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{3, 0}, {3, 0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{5, 0}, {5, 0}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.tilingKey, 100001u);
    EXPECT_EQ(tilingInfo.blockNum, 1u);
    auto* td = reinterpret_cast<const DynamicStitchTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->sliceSize, 0);
    EXPECT_EQ(td->clrBlockNum, 0);
    EXPECT_EQ(td->usedCoreNum, 0);
    EXPECT_EQ(td->writeBackBlockNum, 0);
}

// Mixed empty and non-empty tensors (leading, middle, and trailing empty tensors)
TEST_F(DynamicStitchTilingTest, DynamicStitchTiling_mixed_empty_and_non_empty_tensors)
{
    optiling::DynamicStitchCompileInfo compileInfo = {64, 245760};
    gert::TilingContextPara tilingContextPara("DynamicStitch",
                                              {
                                                  {{{0, 1}, {0, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{3, 1}, {3, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0, 1}, {0, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{2, 1}, {2, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0, 1}, {0, 1}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{0, 1, 4}, {0, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{3, 1, 4}, {3, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{0, 1, 4}, {0, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{2, 1, 4}, {2, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{0, 1, 4}, {0, 1, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {
                                                  {{{10, 4}, {10, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                              },
                                              {{"N", Ops::Math::AnyValue::CreateFrom<int64_t>(5)}},
                                              std::vector<uint32_t>{5, 5}, std::vector<uint32_t>{1}, &compileInfo);
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    auto* td = reinterpret_cast<const DynamicStitchTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(td->totalTensorSum, 5);
    EXPECT_EQ(td->usedCoreNum, 5);
    EXPECT_TRUE(CheckCoreIndexPartition(td, 5));
}
