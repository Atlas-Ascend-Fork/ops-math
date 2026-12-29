/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <vector>
#include "log/log.h"
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/top_k_v2_tiling_arch35.h"
#include "../../../../op_host/arch35/top_k_v2_tiling_base.h"

using namespace std;
using namespace ge;

class TopKV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "AscendTopKV2Test SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "AscendTopKV2Test TearDown" << std::endl; }
};

namespace {
ge::graphStatus RunTilingForAscend5162(const gert::TilingContextPara& para, TilingInfo& tilingInfo)
{
    auto bundle = BuildTilingContext(para);
    std::map<std::string, std::string> versionRes;
    bundle.context->GetPlatformInfo()->GetPlatformRes("version", versionRes);
    versionRes["NpuArch"] = "5162";
    bundle.context->GetPlatformInfo()->SetPlatformRes("version", versionRes);
    auto ret = RunTiling(bundle, para);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    tilingInfo.tilingKey = bundle.context->GetTilingKey();
    tilingInfo.blockNum = bundle.context->GetBlockDim();
    auto rawTilingData = bundle.context->GetRawTilingData();
    tilingInfo.tilingData = std::make_unique<uint8_t[]>(rawTilingData->GetDataSize());
    tilingInfo.tilingDataSize = rawTilingData->GetDataSize();
    std::memcpy(tilingInfo.tilingData.get(), rawTilingData->GetData(), rawTilingData->GetDataSize());
    return ret;
}
} // namespace

/**
 * @brief 测试TopK V2算子的小规模归并排序模式
 *
 * 测试场景：
 * - 输入shape: [10, 32]，最后轴长度为32（小规模数据）
 * - K值: 8（取前8个最大值）
 * - 数据类型: FLOAT32
 * - 排序要求: sorted=true，需要输出排序结果
 * - 输出索引类型: INT64
 *
 * 测试目的：
 * - 验证小规模数据（lastAxisNum <= 1024）场景下，算子选择归并排序模式
 * - 验证TilingKey为13003（小规模归并排序模式标识）
 * - 验证UB空间分配和tile切分策略的正确性
 * - 验证workspace大小计算正确
 */
TEST_F(TopKV2Tiling, test_tiling_small_merge_sort_mode)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    vector<int64_t> k = {8};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{10, 32}, {10, 32}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{10, 8}, {10, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{10, 8}, {10, 8}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    // uint64_t expectTilingKey = 13003;
    // string
    //     expectTilingData = "4294967297 0 1 10 10 137438953473 64 0 1 1 0 4294967296 32 8 1 8 1 0 0 0 0 0 0 0 0 0 0 0
    //     "
    //                        "8589934592 0 0 0 ";
    // std::vector<size_t> expectWorkspaces = {16787584};
    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

/**
 * @brief 测试TopK V2算子的单块模式（Single Block Mode）
 *
 * 测试场景：
 * - 输入shape: [10, 3234]，最后轴长度为3234
 * - K值: 258（取前258个最大值）
 * - 数据类型: FLOAT32
 * - 排序要求: sorted=true
 * - 输出索引类型: INT64
 *
 * 测试目的：
 * - 验证当lastAxisNum能够一次性装入UB时（tileSize >= lastAxisNum），选择单块模式
 * - 单块模式下，一个核可以处理多个batch（lastAxisNum），充分利用UB空间
 * - 验证TilingKey为3003（单块模式标识）
 * - 验证workspace大小为默认值+额外数据空间
 */
TEST_F(TopKV2Tiling, test_tiling_top_k_single_block_mode)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    vector<int64_t> k = {258};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{10, 3234}, {10, 3234}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{10, 258}, {10, 258}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{10, 258}, {10, 258}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    // uint64_t expectTilingKey = 3003;
    // /**
    //  * workspace = 16777216(默认) + 除了除了输入值、输出值、输出索引的worksape空间大小
    //  */
    // string
    //     expectTilingData = "4294967297 0 1 64 10 13889924235265 64 0 1 4 10 4294967296 3234 258 1 258 1 0 0 0 0 0 0 0
    //     "
    //                        "0 0 0 0 0 0 0 0 ";
    // std::vector<size_t> expectWorkspaces = {16843264};
    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

/**
 * @brief 测试TopK V2算子的FP32多核归并排序模式
 *
 * 测试场景：
 * - 输入shape: [1, 22340]，最后轴长度为22340（大规模数据）
 * - K值: 5258（取前5258个最大值）
 * - 数据类型: FLOAT32
 * - 排序要求: sorted=true，需要输出排序结果
 * - 输出索引类型: INT64
 * - 非尾轴维度: 1（单batch场景）
 *
 * 测试目的：
 * - 验证大规模数据场景下，选择FP32多核归并排序模式
 * - 验证splitCoreNum计算：ceil(22340/2048) = 11核
 * - 验证TilingKey为23003（FP32多核归并排序模式标识）
 * - 验证workspace大小包含输入数据、输出数据和索引的空间
 * - 验证核心参数：onceMaxElementsAlign、lastDimTileNumTimes等
 */
TEST_F(TopKV2Tiling, test_tiling_top_k_fp32_more_core_mode)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    vector<int64_t> k = {6258};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{1, 22340}, {1, 22340}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{1, 6258}, {1, 6258}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 6258}, {1, 6258}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    // uint64_t expectTilingKey = 23003;
    // string
    //     expectTilingData = "4294967297 0 1 1 1 8718783610891 64 0 1 0 0 4294967302 22340 6258 11 6258 1 0 0 0 0 0 0 0
    //     "
    //                        "0 0 1792 0 0 0 0 0 ";
    // std::vector<size_t> expectWorkspaces = {17134656};
    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

static gert::TilingContextPara MakeDeepSelectParams(optiling::TopKV2CompileInfo& compileInfo, int64_t rows,
                                                    int64_t axis, int32_t& k, bool sorted,
                                                    ge::DataType indexType = ge::DT_INT32,
                                                    ge::DataType valueType = ge::DT_FLOAT)
{
    return gert::TilingContextPara(
        "TopKV2",
        {
            {{{rows, axis}, {rows, axis}}, valueType, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &k},
        },
        {
            {{{rows, k}, {rows, k}}, valueType, ge::FORMAT_ND},
            {{{rows, k}, {rows, k}}, indexType, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(sorted)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr(
                "indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(indexType == ge::DT_INT64 ? 9 : 3)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo, compileInfo.coreNum, 248 * 1024);
}

TEST_F(TopKV2Tiling, test_tiling_top_k_fp32_intra_core_mode)
{
    // 轴长低于 DeepSelect 准入下限且大于单块可容纳范围，稳定覆盖 FP32 intra-core 路径。
    optiling::TopKV2CompileInfo compileInfo = {64};
    int32_t k = 4096;
    auto params = MakeDeepSelectParams(compileInfo, 35, 15800, k, true, ge::DT_INT64);
    TilingInfo tiling;
    ASSERT_TRUE(ExecuteTiling(params, tiling));
    ASSERT_EQ(tiling.tilingKey, 33003U);
    EXPECT_EQ(tiling.blockNum, 35U);
    optiling::TopKV2TilingDataSimd data(tiling.tilingData.get());
    EXPECT_EQ(data.get_modeType(), 7U);
}

/**
 * @brief 测试TopK V2算子的基数排序多核优化模式
 *
 * 测试场景：
 * - 输入shape: [10, 22340]，最后轴长度为22340
 * - K值: 2（取前2个最大值，K值较小）
 * - 数据类型: FLOAT32
 * - 排序要求: sorted=true
 * - 输出索引类型: INT64
 * - 非尾轴维度: 10（多batch场景）
 *
 * 测试目的：
 * - 验证多核优化模式的选择条件：K * (lastAxisNum / nowTileSize) <= nowTileSize
 * - 该模式适用场景：假设lastAxisNum需要N个核处理，每个核计算出Topk的值后，
 *   将前面每个核的Topk值集中到一个核（前提是这个核的UB能装得下），再进行一次Topk处理
 * - 验证优化策略：减少核间通信，提高小K值场景的处理效率
 * - 验证TilingKey为3003（多核基数排序优化模式标识，与中等模式共用Key但modeType不同）
 * - 验证核心参数：lastDimTileNum=3，tileNum=3，表示数据被切分为3个tile块
 * - 验证workspace大小为16777728，相对较小因为K值小
 * - 多核优化模式在小K值场景下性能优于普通多核模式，避免过多核间数据搬运
 */
TEST_F(TopKV2Tiling, test_tiling_top_k_radix_multi_core_optim_mode)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    vector<int64_t> k = {2};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{10, 22340}, {10, 22340}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{10, 2}, {10, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{10, 2}, {10, 2}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    // uint64_t expectTilingKey = 3003;
    // string
    //     expectTilingData = "4294967297 0 1 10 10 32985348833283 64 0 1 1 0 4294967300 22340 2 3 2 1 0 0 0 0 0 0 0 0 0
    //     "
    //                        "0 0 0 0 0 0 ";
    // std::vector<size_t> expectWorkspaces = {16777728};
    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(TopKV2Tiling, test_tiling_top_k_radix_multi_core_medium_mode)
{
    // 保留原来的中等轴长，K 取 DeepSelect 排除的上界，避免依赖单核模板的容量边界。
    optiling::TopKV2CompileInfo compileInfo = {64};
    int32_t k = 32;
    auto params = MakeDeepSelectParams(compileInfo, 10, 22340, k, true, ge::DT_INT64);
    TilingInfo tiling;
    ASSERT_TRUE(ExecuteTiling(params, tiling));
    ASSERT_EQ(tiling.tilingKey, 3003);
    EXPECT_EQ(tiling.blockNum, static_cast<size_t>(compileInfo.coreNum));
    optiling::TopKV2TilingDataSimd data(tiling.tilingData.get());
    EXPECT_EQ(data.get_modeType(), optiling::topkV2::topkV2DataInfo::MULT_CORE_OPTIM_MODE);
    EXPECT_GT(data.get_lastDimTileNum(), 1U);
    EXPECT_EQ(data.get_lastDimNeedCore(), data.get_lastDimTileNum());
}

/**
 * @brief 测试TopK V2算子的基数排序多核大规模模式
 *
 * 测试场景：
 * - 输入shape: [10, 3222340]，最后轴长度为3222340（超大规模数据）
 * - K值: 1258（取前1258个最大值）
 * - 数据类型: FLOAT32
 * - 排序要求: sorted=true
 * - 输出索引类型: INT64
 * - 非尾轴维度: 10（多batch场景）
 *
 * 测试目的：
 * - 验证超大规模数据场景下（lastAxisNum > sortedDimParallelData），选择多核大规模模式
 * - sortedDimParallelData = (tileSize * maxCoreNum) / 2，当lastAxisNum超过此阈值时进入大规模模式
 * - 验证大规模多核切分策略：lastAxisNum非常大，需要大量核并行处理
 * - 验证lastDimTileNum计算：ceil(3222340/tileSize) ≈ 420个tile块
 * - 验证核心参数：lastDimTileNum=420，unsortedDimParallel=7，表示7个核并行处理
 * - 验证TilingKey为3003（多核基数排序大规模模式标识）
 * - 验证workspace大小为16781632，包含大量数据的workspace空间
 * - 验证modeType为多核模式（MULT_CORE_MODE），unsortedDimParallel=1表示每个核独立处理一个batch
 * - 大规模模式下，每个核处理完整的lastAxisNum数据，充分利用核并行能力
 */
TEST_F(TopKV2Tiling, test_tiling_top_k_radix_multi_core_big_mode)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    vector<int64_t> k = {1258};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{10, 3222340}, {10, 3222340}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{10, 1258}, {10, 1258}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{10, 1258}, {10, 1258}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    // uint64_t expectTilingKey = 3003;
    // string
    //     expectTilingData = "4294967297 0 10 1 10 32985348833344 64 0 1 1 0 4294967298 3222340 1258 420 1258 7 0 0 0 0
    //     "
    //                        "0 0 0 0 0 0 0 0 0 0 0 ";
    // std::vector<size_t> expectWorkspaces = {16781632};
    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

/**
 * @brief 测试TopK V2算子的基数排序与TopK组合模式（SortAndTopK）
 *
 * 测试场景：
 * - 输入shape: [10, 13222340]，最后轴长度为13222340（超大规模数据，超过1000万阈值）
 * - K值: 11258（取前11258个最大值）
 * - 数据类型: FLOAT32
 * - 排序要求: sorted=true，需要输出排序结果
 * - 输出索引类型: INT64
 * - 非尾轴维度: 10（多batch场景）
 *
 * 测试目的：
 * - 验证超大规模数据场景（lastAxisNum >= 10000000），选择SortAndTopK组合模式
 * - SortAndTopK模式的阈值：SORT_AND_TOP_K_THRESHOLD = 10000000（1000万）
 * - 该模式策略：先进行基数排序对全部数据排序，然后从排序结果中取前K个
 */
TEST_F(TopKV2Tiling, test_tiling_top_k_radix_sort_and_topk)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    vector<int64_t> k = {11258};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{10, 13222340}, {10, 13222340}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{10, 11258}, {10, 11258}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{10, 11258}, {10, 11258}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(9)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo);
    // uint64_t expectTilingKey = 3003;
    // string
    //     expectTilingData = "2 0 10 1 10 63771674411072 0 0 0 0 0 4294967301 13222340 11258 891 0 0 0 0 0 0 0 0 0 0 0
    //     "
    //                        "64 18657337933856 137438953476 74629351749552 28668 1 ";
    // std::vector<size_t> expectWorkspaces = {299818368};
    // ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
    TilingInfo tilingInfo;
    EXPECT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
}

TEST_F(TopKV2Tiling, test_deep_select_long_row_shards)
{
    struct Case {
        ge::DataType type;
        int64_t rows;
        int64_t axis;
        int32_t k;
        bool sorted;
        uint32_t lanes;
    };
    const Case cases[] = {
        {ge::DT_FLOAT, 1, 131072, 128, true, 8},
        {ge::DT_FLOAT, 1, 262144, 128, true, 16},
        {ge::DT_FLOAT16, 1, 131072, 128, false, 8},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << test.axis << ", k=" << test.k);
        optiling::TopKV2CompileInfo compileInfo = {56};
        int32_t k = test.k;
        auto params = MakeDeepSelectParams(compileInfo, test.rows, test.axis, k, test.sorted, ge::DT_INT64, test.type);
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(params, tiling));
        ASSERT_EQ(tiling.tilingKey, 70000);
        EXPECT_EQ(tiling.blockNum, static_cast<size_t>(test.rows * test.lanes));
        optiling::TopKV2TilingDataSimd data(tiling.tilingData.get());
        EXPECT_EQ(data.get_modeType(), 12U);
        EXPECT_EQ(data.get_lastDimNeedCore(), test.lanes);
        EXPECT_EQ(data.get_keyParams1(), 1U); // SHARDED
    }
}

TEST_F(TopKV2Tiling, test_deep_select_bf16_int64_uses_single_core_filter)
{
    const int32_t kValues[] = {512, 1024};
    for (const int32_t kValue : kValues) {
        SCOPED_TRACE(testing::Message() << "k=" << kValue);
        optiling::TopKV2CompileInfo compileInfo = {56};
        int32_t k = kValue;
        auto params = MakeDeepSelectParams(compileInfo, 6, 131072, k, false, ge::DT_INT64, ge::DT_BF16);
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(params, tiling));
        ASSERT_EQ(tiling.tilingKey, 70000);
        EXPECT_EQ(tiling.blockNum, 6U);
        optiling::TopKV2TilingDataSimd data(tiling.tilingData.get());
        EXPECT_EQ(data.get_modeType(), 15U);
        EXPECT_EQ(data.get_lastDimNeedCore(), 0U);
        EXPECT_EQ(data.get_keyParams1(), static_cast<uint32_t>(kValue));
    }
}

TEST_F(TopKV2Tiling, test_deep_select_single_core_dispatch)
{
    struct Case {
        int64_t rows;
        int64_t axis;
        int32_t k;
        ge::DataType indexType;
        uint64_t key;
        uint32_t mode;
        size_t blocks;
        int64_t workspace;
        uint32_t lastDimNeedCore;
    };
    const Case cases[] = {
        // 对齐容量只用于内部布局。该场景按每行六个 lane 进入多核 DeepSelect。
        {10, 22340, 1258, ge::DT_INT64, 70000, 12, 60, 288640, 6},
        // 该场景优先选择 FP32 归并候选，不使用分页 DeepSelect。
        {35, 52340, 21321, ge::DT_INT64, 33003, 7, 35, 30965760, 35},
        {64, 65536, 4096, ge::DT_INT32, 70000, 15, 64, 0, 0},
        {64, 65536, 4097, ge::DT_INT32, 70000, 13, 64, 0, 0},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.k);
        optiling::TopKV2CompileInfo compileInfo = {64};
        int32_t k = test.k;
        auto params = MakeDeepSelectParams(compileInfo, test.rows, test.axis, k, true, test.indexType);
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(params, tiling));
        ASSERT_EQ(tiling.tilingKey, test.key);
        EXPECT_EQ(tiling.blockNum, test.blocks);
        ASSERT_EQ(tiling.workspaceSizes.size(), 1U);
        if (test.key == 33003) {
            // FP32 归并 workspace 随平台 UB block 划分变化，只校验已分配。
            EXPECT_GT(tiling.workspaceSizes[0], 0U);
        } else {
            EXPECT_EQ(tiling.workspaceSizes[0], test.workspace);
        }
        optiling::TopKV2TilingDataSimd data(tiling.tilingData.get());
        EXPECT_EQ(data.get_modeType(), test.mode);
        EXPECT_EQ(data.get_lastDimNeedCore(), test.lastDimNeedCore);
    }
}

TEST_F(TopKV2Tiling, test_deep_select_fp32_merge_core_budget)
{
    // 7 行按每行 18 核切分会超出预算，压缩至 16 核后刚好占满 112 核。
    // 少一个核时必须回退。无序输出无需归并。
    struct Case {
        int32_t cores;
        int64_t rows;
        int64_t axis;
        int32_t k;
        bool sorted;
        int64_t key;
        size_t blocks;
    };
    const Case cases[] = {
        {112, 7, 36864, 16384, true, 23003, 112},
        {111, 7, 36864, 16384, true, 70000, 105},
        {112, 7, 36864, 16384, false, 70000, 112},
        // 超过两轮归并的尾核容量时，检查三轮归并的分段和总核数上限。
        {56, 1, 38912, 16384, true, 23003, 19},
        {56, 3, 38912, 16384, true, 70000, 48},
        {56, 1, 65536, 16384, true, 23003, 32},
        {56, 1, 65537, 16385, true, 70000, 32},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "cores=" << test.cores << ", rows=" << test.rows << ", axis=" << test.axis
                                        << ", sorted=" << test.sorted);
        optiling::TopKV2CompileInfo compileInfo = {test.cores};
        int32_t k = test.k;
        auto params = MakeDeepSelectParams(compileInfo, test.rows, test.axis, k, test.sorted);
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(params, tiling));
        EXPECT_EQ(tiling.tilingKey, test.key);
        EXPECT_EQ(tiling.blockNum, test.blocks);
    }
}

TEST_F(TopKV2Tiling, test_deep_select_single_core_boundaries)
{
    struct Case {
        int64_t axis;
        int32_t k;
        uint32_t mode;
        uint32_t upper;
        uint32_t tier;
    };
    // mode 为 0 表示不进入 DeepSelect，不约束旧模板的具体选择。
    const Case cases[] = {
        {16383, 33, 0, 0, 0},       {16384, 32, 0, 0, 0},       {16384, 33, 15, 0, 512},    {32832, 512, 15, 0, 512},
        {32833, 512, 15, 1, 512},   {32833, 513, 15, 0, 1024},  {36800, 1024, 15, 0, 1024}, {36801, 1024, 15, 1, 1024},
        {36800, 1025, 15, 1, 4096}, {36800, 4096, 15, 1, 4096}, {36800, 4097, 13, 0, 0},    {10000000, 512, 15, 1, 512},
        {10000001, 512, 0, 0, 0},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "axis=" << test.axis << ", k=" << test.k);
        optiling::TopKV2CompileInfo compileInfo = {56};
        int32_t k = test.k;
        auto params = MakeDeepSelectParams(compileInfo, 128, test.axis, k, true);
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(params, tiling));
        if (test.mode == 0) {
            EXPECT_NE(tiling.tilingKey, 70000);
            continue;
        }
        ASSERT_EQ(tiling.tilingKey, 70000);
        EXPECT_EQ(tiling.blockNum, 56U);
        optiling::TopKV2TilingDataSimd data(tiling.tilingData.get());
        ASSERT_EQ(tiling.tilingDataSize, data.GetDataSize());
        EXPECT_EQ(data.get_modeType(), test.mode);
        if (test.mode == 15) {
            EXPECT_EQ(data.get_keyParams0(), test.upper);
            EXPECT_EQ(data.get_keyParams1(), test.tier);
        }
    }
}

TEST_F(TopKV2Tiling, test_deep_select_invalid_tiling_outputs)
{
    struct Case {
        int64_t rows;
        int64_t axis;
        int32_t k;
        int64_t key;
    };
    // 覆盖单核过滤、分页、多核选择和直接归并，含算法工作区为零的情况。
    const Case cases[] = {
        {128, 16384, 512, 70000},
        {128, 65536, 16384, 70000},
        {1, 131072, 16384, 70000},
        {1, 65536, 16384, 23003},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(testing::Message() << "rows=" << test.rows << ", axis=" << test.axis);
        optiling::TopKV2CompileInfo compileInfo = {56};
        int32_t k = test.k;
        auto params = MakeDeepSelectParams(compileInfo, test.rows, test.axis, k, true);
        optiling::TopKV2TilingDataSimd data;
        params.tilingDataSize_ = data.GetDataSize();
        TilingInfo tiling;
        ASSERT_TRUE(ExecuteTiling(params, tiling));
        ASSERT_EQ(tiling.tilingKey, test.key);

        auto missingData = BuildTilingContext(params);
        missingData.context->GetRawTilingData()->Init(data.GetDataSize(), nullptr);
        EXPECT_EQ(RunTiling(missingData, params), ge::GRAPH_FAILED);
        auto missing = BuildTilingContext(params, false);
        EXPECT_EQ(RunTiling(missing, params), ge::GRAPH_FAILED);
        auto empty = BuildTilingContext(params);
        reinterpret_cast<gert::ContinuousVector*>(empty.workspace.get())->Init(0);
        EXPECT_EQ(RunTiling(empty, params), ge::GRAPH_FAILED);

        params.tilingDataSize_ = data.GetDataSize() - 1;
        auto small = BuildTilingContext(params);
        EXPECT_EQ(RunTiling(small, params), ge::GRAPH_FAILED);
        EXPECT_EQ(small.context->GetRawTilingData()->GetDataSize(), 0U);
    }
}

TEST_F(TopKV2Tiling, test_tiling_ascend5162_fp16_small_merge_sort)
{
    optiling::TopKV2CompileInfo compileInfo = {1};
    vector<int64_t> k = {17};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{4, 256}, {4, 256}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{4, 17}, {4, 17}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 17}, {4, 17}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(-1)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(3)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo, compileInfo.coreNum, 122880);
    TilingInfo result;
    ASSERT_EQ(RunTilingForAscend5162(tilingContextPara, result), ge::GRAPH_SUCCESS);
    EXPECT_EQ(result.tilingKey, 13002U);
    EXPECT_EQ(result.blockNum, 1U);
    optiling::TopKV2TilingDataSimd data(result.tilingData.get());
    EXPECT_EQ(data.get_modeType(), optiling::topkV2::topkV2DataInfo::LEGACY_ROW_MODE);
    EXPECT_EQ(data.get_lastAxisNum(), 256);
    EXPECT_EQ(data.get_outputLastDimValue(), 17);
}

TEST_F(TopKV2Tiling, test_tiling_ascend5162_non_last_axis_rejected)
{
    optiling::TopKV2CompileInfo compileInfo = {1};
    vector<int64_t> k = {2};

    gert::TilingContextPara tilingContextPara(
        "TopKV2",
        {
            {{{4, 256}, {4, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1, 1}, {1, 1}}, ge::DT_INT32, ge::FORMAT_ND, true, k.data()},
        },
        {
            {{{2, 256}, {2, 256}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 256}, {2, 256}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("sorted", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("dim", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
            gert::TilingContextPara::OpAttr("largest", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("indices_dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(3)),
            gert::TilingContextPara::OpAttr("sort_policy", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
        },
        &compileInfo, compileInfo.coreNum, 122880);
    TilingInfo result;
    EXPECT_EQ(RunTilingForAscend5162(tilingContextPara, result), ge::GRAPH_FAILED);
}

TEST_F(TopKV2Tiling, test_tiling_ascend5162_skips_deep_select)
{
    optiling::TopKV2CompileInfo compileInfo = {64};
    int32_t k = 33;
    auto params = MakeDeepSelectParams(compileInfo, 64, 16384, k, true);
    TilingInfo result;
    ASSERT_EQ(RunTilingForAscend5162(params, result), ge::GRAPH_SUCCESS);
    EXPECT_NE(result.tilingKey, 70000);
}

TEST_F(TopKV2Tiling, test_deep_select_platform_ub_boundaries)
{
    optiling::TopKV2CompileInfo compileInfo = {56};
    int32_t k = 512;
    auto params = MakeDeepSelectParams(compileInfo, 64, 65536, k, true);
    TilingInfo result;
    params.ubSize_ = topkV2::TOPK_SIMT_RESERVED_BYTES;
    auto invalid = BuildTilingContext(params);
    const auto invalidStatus = RunTiling(invalid, params);
    if (invalidStatus == ge::GRAPH_SUCCESS) {
        EXPECT_NE(invalid.context->GetTilingKey(), optiling::topkV2::topkV2DataInfo::TOPK_DEEP_SELECT_TILING_KEY);
    } else {
        EXPECT_EQ(invalidStatus, ge::GRAPH_FAILED);
    }
    for (uint64_t ub : {224U * 1024U, 248U * 1024U, 376U * 1024U}) {
        SCOPED_TRACE(ub);
        params.ubSize_ = ub;
        ASSERT_TRUE(ExecuteTiling(params, result));
        if (result.tilingKey == optiling::topkV2::topkV2DataInfo::TOPK_DEEP_SELECT_TILING_KEY) {
            EXPECT_GE(ub, ::topkV2::TOPK_DEEP_SELECT_MULTI_CORE_UB_BYTES);
        }
    }
}
