/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_stateless_bernoulli_tiling.cpp
 * \brief StatelessBernoulli SIMD tiling UT（arch35，基于 ExecuteTiling 按字段解码校验）
 *
 * StatelessBernoulliSimdTilingData 字段（RandomSimdTilingDataBase + 广播段表）：
 *   公共：usedCoreNum / outputSize / totalThreads / vec / randNum
 *   vec 非连续（vec==1，标量语义）：totalRows / perCoreRows / ubFactorRows
 *   vec 连续（vec==4，张量语义）：perCoreElements / ubFactorElements
 *   split 分块（标量语义大 tensor）：splitBlockCount / coreAlignSize（块表不下发，
 *   由 kernel 重算；usedCoreNum 此时 = totalCoreNum）
 *   广播段表：probDims / probSizes[8] / probStrides[8]（外→内序；标量语义保持全 0）
 *
 * 平台参数（faker）：coreNum = 64，ubSize = 262144（dcacheSize = 0，全量可用）
 * totalThreads：标量语义用 config 默认 78 × 2048 = 159744；
 *               张量语义由 BuildOpConfig 传入 counter 字宽上限 2^32-1 = 4294967295
 *              （vthread 永不回绕，ctr0(call 分量) 恒 0）
 *
 * UB buffer 表（标量无 prob 行；张量 BuildOpConfig 追加 prob，基类追加 output/rand）：
 *   标量：output {mul=sizeof(y), 1, 2}、rand {4, 1, 1}
 *   张量：prob {mul=sizeof(prob), 1, 2}、output {mul=sizeof(y), 1, 2}、rand {4, 1, 1}
 *
 * 期望值推导（与 tiling 代码公式一致）：
 *   randNum 恒 4（vec==1/4 均为 4）
 *   分核：perCore = CeilAlign(CeilDiv(total, 64), 32)，usedCoreNum = min(64, CeilDiv(total, perCore))
 *   分 UB：单粒度块字节 = Σ bufNum × colNum × Align32(CeilDiv(32×mul, div))
 *         ubFactor = FloorDiv(ubSize, 单块字节) × 32（colNum：vec 连续 1 / vec 非连续 randNum）
 *   vec 非连续 totalRows：totalCols = CeilDiv(n, T)，totalRounds = CeilDiv(totalCols, 4)，
 *         tailRoundRows = (尾轮差 1 且 n%T != 0) ? n%T : T，totalRows = (totalRounds-1)×T + tailRoundRows
 */

#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include "../../../../op_host/arch35/stateless_bernoulli_tiling_arch35.h"
#include "tiling_case_executor.h"

namespace {
optiling::RandomOperatorCompileInfo g_compileInfo = {64, 262144};
constexpr int64_t FRAMEWORK_THREADS = 78LL * 2048LL; // 标量语义 T = 159744
constexpr int64_t TENSOR_THREADS = 4294967295LL;     // 张量语义 T = counter 字宽上限 2^32-1
} // namespace

class StatelessBernoulliTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "StatelessBernoulliTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "StatelessBernoulliTest TearDown" << std::endl; }

    static const StatelessBernoulliSimdTilingData* GetTilingData(const TilingInfo& info)
    {
        EXPECT_GE(info.tilingDataSize, sizeof(StatelessBernoulliSimdTilingData));
        return reinterpret_cast<const StatelessBernoulliSimdTilingData*>(info.tilingData.get());
    }

    static void CheckCommon(const TilingInfo& info, uint64_t expectKey, int64_t expectUsedCoreNum,
                            int64_t expectOutputSize, int64_t expectTotalThreads, int64_t expectVec)
    {
        EXPECT_EQ(info.tilingKey, expectKey);
        ASSERT_EQ(info.workspaceSizes.size(), 1);
        EXPECT_EQ(info.workspaceSizes[0], 0);
        EXPECT_EQ(info.blockNum, expectUsedCoreNum);
        const auto* td = GetTilingData(info);
        EXPECT_EQ(td->usedCoreNum, expectUsedCoreNum);
        EXPECT_EQ(td->outputSize, expectOutputSize);
        EXPECT_EQ(td->totalThreads, expectTotalThreads);
        EXPECT_EQ(td->vec, expectVec);
        EXPECT_EQ(td->randNum, 4);
    }
};

// 用例1：缺省 probMode（不传属性）→ 张量语义 dense（prob 同 shape），n=1
// vec=4，T=4294967295（BuildOpConfig 传入 counter 字宽上限）；perCoreElements=32，usedCoreNum=1
// ubFactorElements = FloorDiv(262144, 448)×32 = 585×32 = 18720
// （prob fp32 双 buffer 256 + output uint8 双 buffer 64 + rand 128）
// 段表全连续合并：probDims=1，probSizes=[1]，probStrides=[1]
TEST_F(StatelessBernoulliTiling, stateless_bernoulli_tensor_default)
{
    vector<int64_t> shapeValue = {1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 101, 1, 1, TENSOR_THREADS, 4);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->perCoreElements, 32);
    EXPECT_EQ(td->ubFactorElements, 18720);
    EXPECT_EQ(td->totalRows, 0);
    EXPECT_EQ(td->perCoreRows, 0);
    EXPECT_EQ(td->ubFactorRows, 0);
    EXPECT_EQ(td->probDims, 1);
    EXPECT_EQ(td->probSizes[0], 1);
    EXPECT_EQ(td->probStrides[0], 1);
    EXPECT_EQ(td->probSizes[1], 0);
    EXPECT_EQ(td->probStrides[1], 0);
}

// 用例2：probMode=1（标量语义）→ 交织映射，n=1
// vec=1，T 用 config 默认 159744；totalCols=1，totalRounds=1（尾轮差 1）→ totalRows=1
// perCoreRows=32，usedCoreNum=1；ubFactorRows = FloorDiv(262144, 768)×32 = 341×32 = 10912
// （output uint8 双 buffer randNum=4 行 256 + rand 单 buffer 4 行 512，无 prob 行）
// 标量语义不填写 probDims/probSizes/probStrides（kernel 不消费，保持 0）
TEST_F(StatelessBernoulliTiling, stateless_bernoulli_scalar_probmode)
{
    vector<int64_t> shapeValue = {1};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 1, 1, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 1);
    EXPECT_EQ(td->perCoreRows, 32);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->perCoreElements, 0);
    EXPECT_EQ(td->ubFactorElements, 0);
    EXPECT_EQ(td->probDims, 0);
    EXPECT_EQ(td->probSizes[0], 0);
    EXPECT_EQ(td->probStrides[0], 0);
}

// 用例3：prob 广播 stride（prob=[8] → out=[4,8]，右对齐，前导维 stride=0），缺省张量语义
// vec=4，n=32 → T=4294967295（BuildOpConfig 传入）；段表（外→内）：probDims=2，probSizes=[4,8]，probStrides=[0,1]
// perCoreElements=32，usedCoreNum=1，ubFactorElements=18720
TEST_F(StatelessBernoulliTiling, stateless_bernoulli_tensor_broadcast)
{
    vector<int64_t> shapeValue = {4, 8};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{4, 8}, {4, 8}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 102, 1, 32, TENSOR_THREADS, 4);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->perCoreElements, 32);
    EXPECT_EQ(td->ubFactorElements, 18720);
    EXPECT_EQ(td->probDims, 2);
    EXPECT_EQ(td->probSizes[0], 4);
    EXPECT_EQ(td->probSizes[1], 8);
    EXPECT_EQ(td->probStrides[0], 0);
    EXPECT_EQ(td->probStrides[1], 1);
}

// 用例4：probMode=1 + shape 输入为空 tensor（输出 rank 0 标量，outputSize=1）→
//        标量语义不做广播校验（prob rank 1 > 输出 rank 0 不再误报），分片同用例2
TEST_F(StatelessBernoulliTiling, stateless_bernoulli_scalar_empty_shape_tensor)
{
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};
    int64_t shapeDummy = 0; // 空 const tensor 的 data 指针占位（0 元素不读取内容，仅要求非空）

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{0}, {0}}, ge::DT_INT64, ge::FORMAT_ND, true, &shapeDummy},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 1, 1, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 1);
    EXPECT_EQ(td->perCoreRows, 32);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->probDims, 0);
}

// 用例5：probMode=1 + prob 非单元素张量 → 报错（标量语义下单元素约束校验）
TEST_F(StatelessBernoulliTiling, stateless_bernoulli_scalar_multi_elements_prob)
{
    vector<int64_t> shapeValue = {4};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{2}, {2}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{4}, {4}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// 用例6：probMode=1 + shape 输入为 0 维 tensor（geir 图模式下输出 rank 0 标量的序列化形态）→
//        0 维等价于空 shape 列表（outputSize=1），不读占位元素，分片同用例2
TEST_F(StatelessBernoulliTiling, stateless_bernoulli_scalar_zero_dim_shape_tensor)
{
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};
    int64_t shapeDummy = 0; // 0 维 const tensor 的 data 指针占位（0 维不读取内容，仅要求非空）

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &shapeDummy},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 1, 1, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 1);
    EXPECT_EQ(td->perCoreRows, 32);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->probDims, 0);
}

TEST_F(StatelessBernoulliTiling, rank_zero_shape_modes_and_placeholder_values)
{
    int64_t seed = 6;
    int64_t offset = 8;
    for (int64_t placeholder : {0L, 1L, 7L}) {
        for (int64_t mode : {0L, 1L}) {
            gert::TilingContextPara params("StatelessBernoulli",
                                           {{{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &placeholder},
                                            {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                            {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                           {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                           {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                            {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(mode)}},
                                           &g_compileInfo);
            TilingInfo result;
            ASSERT_TRUE(ExecuteTiling(params, result));
            EXPECT_EQ(result.tilingKey, mode == 1 ? 100 : 101);
        }
    }
}

// 实际场景回归：torchair 图模式静态场景下 shape 输入为空列表的 GE 提升占位形态
// （logical [0] 0 元素 + storage [1] 占位），与 InferShape 的 0 维输出语义一致
// （outputSize=1）；prob 单元素、seed/offset 为 rank-0 未物化占位（tiling 不读值）
TEST_F(StatelessBernoulliTiling, rank_zero_empty_list_storage_promoted)
{
    int64_t placeholder = 1; // storage [1] 的占位数据，tiling 不读值
    int64_t seed = 6;
    int64_t offset = 8;
    gert::TilingContextPara params("StatelessBernoulli",
                                   {{{{0}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &placeholder},
                                    {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                    {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                   {{{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                   {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                    {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                   &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(params, info));
    CheckCommon(info, 100, 1, 1, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 1);
    EXPECT_EQ(td->perCoreRows, 32);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->probDims, 0);
}

TEST_F(StatelessBernoulliTiling, rank_zero_shape_rejects_rank_one_output)
{
    int64_t placeholder = 1;
    int64_t seed = 6;
    int64_t offset = 8;
    gert::TilingContextPara params("StatelessBernoulli",
                                   {{{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &placeholder},
                                    {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                    {{{}, {}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                   {{{{1}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                   {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                    {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                   &g_compileInfo);
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}

// StorageShape initializer order is {origin, storage}.
TEST_F(StatelessBernoulliTiling, empty_shape_list_promoted_geir_output)
{
    int64_t seed = 6;
    int64_t offset = 8;
    for (int64_t mode : {0L, 1L}) {
        gert::TilingContextPara params("StatelessBernoulli",
                                       {{{{0}, {0}}, ge::DT_INT64, ge::FORMAT_ND, false, nullptr},
                                        {{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                       {{{{}, {1}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                       {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                        {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(mode)}},
                                       &g_compileInfo);
        TilingInfo result;
        ASSERT_TRUE(ExecuteTiling(params, result));
        EXPECT_EQ(result.tilingKey, mode == 1 ? 100 : 101);
    }
}

TEST_F(StatelessBernoulliTiling, logical_scalar_native_and_promoted_forms)
{
    const gert::StorageShape native{{}, {}};
    const gert::StorageShape promoted{{}, {1}};
    int64_t seed = 6;
    int64_t offset = 8;
    for (const auto& shapeInfo : {native, promoted}) {
        for (const auto& probInfo : {native, promoted}) {
            for (const auto& outInfo : {native, promoted}) {
                for (int64_t placeholder : {0L, 1L, 7L}) {
                    for (int64_t mode : {0L, 1L}) {
                        gert::TilingContextPara params("StatelessBernoulli",
                                                       {{shapeInfo, ge::DT_INT64, ge::FORMAT_ND, true, &placeholder},
                                                        {probInfo, ge::DT_FLOAT, ge::FORMAT_ND},
                                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                                       {{outInfo, ge::DT_UINT8, ge::FORMAT_ND}},
                                                       {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                                        {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(mode)}},
                                                       &g_compileInfo);
                        TilingInfo result;
                        ASSERT_TRUE(ExecuteTiling(params, result));
                        EXPECT_EQ(result.tilingKey, mode == 1 ? 100 : 101);
                        EXPECT_EQ(result.workspaceSizes, std::vector<int64_t>{0});
                    }
                }
            }
        }
    }
}

TEST_F(StatelessBernoulliTiling, tensor_probability_rank_is_checked_before_storage_promotion)
{
    int64_t seed = 6;
    int64_t offset = 8;
    for (const auto& outInfo : {gert::StorageShape{{}, {}}, gert::StorageShape{{}, {1}}}) {
        gert::TilingContextPara params("StatelessBernoulli",
                                       {{{{0}, {0}}, ge::DT_INT64, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                       {{outInfo, ge::DT_UINT8, ge::FORMAT_ND}},
                                       {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                        {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}},
                                       &g_compileInfo);
        ExecuteTestCase(params, ge::GRAPH_FAILED);
    }
}

// 空输出（shape 值含 0 维）顺流：tiling 成功、分片字段按顺流公式落值；
// size-0 段不落段表 → probDims=0（空输出下无消费者），key 101
TEST_F(StatelessBernoulliTiling, empty_output_and_empty_probability)
{
    int64_t values[] = {0, 0};
    int64_t seed = 6;
    int64_t offset = 8;
    for (int64_t rank : {1L, 2L}) {
        const gert::StorageShape shapeInfo{{rank}, {rank}};
        const auto outInfo = rank == 1 ? gert::StorageShape{{0}, {0}} : gert::StorageShape{{0, 0}, {0, 0}};
        gert::TilingContextPara params("StatelessBernoulli",
                                       {{shapeInfo, ge::DT_INT64, ge::FORMAT_ND, true, values},
                                        {outInfo, ge::DT_FLOAT, ge::FORMAT_ND},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &seed},
                                        {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &offset}},
                                       {{outInfo, ge::DT_UINT8, ge::FORMAT_ND}},
                                       {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)},
                                        {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}},
                                       &g_compileInfo);
        TilingInfo result;
        ASSERT_TRUE(ExecuteTiling(params, result));
        EXPECT_EQ(result.tilingKey, 101);
        EXPECT_EQ(result.workspaceSizes, std::vector<int64_t>{0});
        const auto* td = GetTilingData(result);
        EXPECT_EQ(td->usedCoreNum, 1);
        EXPECT_EQ(td->outputSize, 0);
        EXPECT_EQ(td->totalThreads, TENSOR_THREADS);
        EXPECT_EQ(td->vec, 4);
        EXPECT_EQ(td->randNum, 4);
        EXPECT_EQ(td->perCoreElements, 32);
        EXPECT_EQ(td->ubFactorElements, 18720);
        EXPECT_EQ(td->probDims, 0);
        EXPECT_EQ(td->probSizes[0], 0);
        EXPECT_EQ(td->probStrides[0], 0);
    }
}

// 张量语义大 shape dense：n=122980（prob 同 shape，全连续合并单段 [122980]/[1]）
// T=4294967295（BuildOpConfig 传入 counter 字宽上限，n ≤ 4T 恒成立）
// perCoreElements = CeilAlign(CeilDiv(122980,64)=1922, 32) = 1952，usedCoreNum = 64（63×1952=122976 < 122980）
TEST_F(StatelessBernoulliTiling, tensor_dense_large_shape)
{
    vector<int64_t> shapeValue = {10, 13, 22, 43};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 101, 64, 122980, TENSOR_THREADS, 4);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->perCoreElements, 1952);
    EXPECT_EQ(td->ubFactorElements, 18720);
    EXPECT_EQ(td->probDims, 1);
    EXPECT_EQ(td->probSizes[0], 122980);
    EXPECT_EQ(td->probStrides[0], 1);
}

// 标量语义大 shape：n=122980 → totalCols=1（n < 159744），totalRounds=1（尾轮差 1）→ totalRows=122980
// perCoreRows=1952，usedCoreNum=64，ubFactorRows=10912，T 用 config 默认 159744
TEST_F(StatelessBernoulliTiling, scalar_large_shape)
{
    vector<int64_t> shapeValue = {10, 13, 22, 43};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{4}, {4}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{10, 13, 22, 43}, {10, 13, 22, 43}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 64, 122980, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 122980);
    EXPECT_EQ(td->perCoreRows, 1952);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->probDims, 0);
}

// 张量语义 fp16 prob：prob 行字节收敛为 64（双 buffer × Align32(32×2)）→
// ubFactorElements = FloorDiv(262144, 320)×32 = 819×32 = 26208；段表同用例3
TEST_F(StatelessBernoulliTiling, tensor_broadcast_fp16_prob)
{
    vector<int64_t> shapeValue = {4, 8};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{2}, {2}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{8}, {8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{4, 8}, {4, 8}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)}}, &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 102, 1, 32, TENSOR_THREADS, 4);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->ubFactorElements, 26208);
    EXPECT_EQ(td->probDims, 2);
    EXPECT_EQ(td->probSizes[0], 4);
    EXPECT_EQ(td->probSizes[1], 8);
    EXPECT_EQ(td->probStrides[0], 0);
    EXPECT_EQ(td->probStrides[1], 1);
}

// 标量语义 n=T（末列整列）：tailColRows=0 表示末列高 T，尾轮差 1 时 tailRoundRows 须取 T
// （不得取 0）；totalCols=1，totalRounds=1，totalRows=T
TEST_F(StatelessBernoulliTiling, scalar_shape_equals_total_threads)
{
    vector<int64_t> shapeValue = {159744};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{159744}, {159744}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 64, 159744, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 159744);
    EXPECT_EQ(td->perCoreRows, 2496);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->probDims, 0);
}

// 标量语义 n=5T（尾轮差 1 且末列整列）：tailColRows=0 表示末列高 T，tailRoundRows 须取 T；
// totalCols=5，totalRounds=2，tailRoundCols=1，totalRows=2T
TEST_F(StatelessBernoulliTiling, scalar_shape_equals_five_total_threads)
{
    vector<int64_t> shapeValue = {798720};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{798720}, {798720}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 64, 798720, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->totalRows, 319488);
    EXPECT_EQ(td->perCoreRows, 4992);
    EXPECT_EQ(td->ubFactorRows, 10912);
    EXPECT_EQ(td->probDims, 0);
}

// int64 输出（8B）：单粒度块字节 = prob fp32 双 buffer 256 + output int64 双 buffer 512 +
// rand 128 = 896，ubFactorElements = FloorDiv(262144, 896)×32 = 292×32 = 9344
TEST_F(StatelessBernoulliTiling, tensor_dense_int64_output)
{
    vector<int64_t> shapeValue = {256};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{256}, {256}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{256}, {256}}, ge::DT_INT64, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(4)}}, &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 101, 8, 256, TENSOR_THREADS, 4);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->perCoreElements, 32);
    EXPECT_EQ(td->ubFactorElements, 9344);
    // 行对齐粒度（8，int64）须整除分 UB 粒度（32）：ceil 后行宽不越出 buffer 预算的锚定断言
    EXPECT_EQ(td->ubFactorElements % 8, 0);
    EXPECT_EQ(td->probDims, 1);
    EXPECT_EQ(td->probSizes[0], 256);
    EXPECT_EQ(td->probStrides[0], 1);
}

// 标量语义超大 tensor（n=2^35 > 2^31-1 触发 split，块数 32）：
// splitBlockCount=32（2^35 按 2^30 节点均分）、usedCoreNum=64（=totalCoreNum 启动全核）、
// 顶层 outputSize=总量；块表预留 1280B（CeilAlign32(32×40)）后分 UB：单粒度块字节 768
// （output 256 + rand 512），ubFactorRows = FloorDiv(262144-1280, 768)×32 = 339×32 = 10848
TEST_F(StatelessBernoulliTiling, scalar_split_blocks_over_limit)
{
    int64_t hugeNumel = 1LL << 35; // 34359738368
    vector<int64_t> shapeValue = {hugeNumel};
    vector<int64_t> seedValue = {2};
    vector<int64_t> offsetValue = {8};

    gert::TilingContextPara tilingContextPara("StatelessBernoulli",
                                              {
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, shapeValue.data()},
                                                  {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, seedValue.data()},
                                                  {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, offsetValue.data()},
                                              },
                                              {{{{hugeNumel}, {hugeNumel}}, ge::DT_UINT8, ge::FORMAT_ND}},
                                              {{"dtype", Ops::Math::AnyValue::CreateFrom<int64_t>(0)},
                                               {"probMode", Ops::Math::AnyValue::CreateFrom<int64_t>(1)}},
                                              &g_compileInfo);

    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, info));
    CheckCommon(info, 100, 64, hugeNumel, FRAMEWORK_THREADS, 1);

    const auto* td = GetTilingData(info);
    EXPECT_EQ(td->splitBlockCount, 32);
    EXPECT_EQ(td->coreAlignSize, 32); // 下发链路（config 默认 32）
    EXPECT_EQ(td->ubFactorRows, 10848);
    // split 分支不填公共分片字段
    EXPECT_EQ(td->totalRows, 0);
    EXPECT_EQ(td->perCoreRows, 0);
    EXPECT_EQ(td->probDims, 0);
}

// 共享纯函数黄金值（2^35 split 场景）：块边界二分均匀覆盖、
// 块表字节数、块内 totalRows/perCoreRows/usedCoreNum 与 counter 跳号增量
TEST_F(StatelessBernoulliTiling, split_shared_pure_functions_golden)
{
    constexpr int64_t hugeNumel = 1LL << 35;
    constexpr int64_t blkSize = 1LL << 30;

    EXPECT_EQ(CountSplitBlocks(hugeNumel, 1), 32);
    EXPECT_EQ(SplitTableBytes(32), 1280);

    // 2^35 按 2^30 对齐节点均分为 32 块，块覆盖和 = 总元素数
    int64_t lo = 0;
    for (int64_t i = 0; i < 32; i++) {
        int64_t b = SplitBlockBoundary(lo, hugeNumel, 1);
        EXPECT_EQ(b - lo, blkSize);
        lo = b;
    }
    EXPECT_EQ(lo, hugeNumel);

    // 块内参数黄金值（blkSize=2^30, T=159744, randNum=4, totalCoreNum=64）：
    // totalCols=6722, tailColRows=102400, totalRounds=1681, 尾轮差 2 → totalRows=1681*T；
    // perCoreRows=268529664/64（恰 32 对齐）；delta[0]=CeilDiv(2^35, 638976)×4；delta[b>=1]=CeilDiv(2^30, 638976)×4
    EXPECT_EQ(CalcTotalRows(blkSize, FRAMEWORK_THREADS, 4), 268529664);
    EXPECT_EQ(CalcPerCore(268529664, 64, 32), 4195776);
    // 参数化对齐粒度路径：CeilAlign(4195776, 256) = 4195840（clamp 下限 256 被其蕴含）
    EXPECT_EQ(CalcPerCore(268529664, 64, 256), 4195840);
    EXPECT_EQ(CalcUsedCoreNum(268529664, 4195776, 64), 64);
    EXPECT_EQ(CalcOffsetDelta(hugeNumel, FRAMEWORK_THREADS, 4), 215096);
    EXPECT_EQ(CalcOffsetDelta(blkSize, FRAMEWORK_THREADS, 4), 6724);
}
