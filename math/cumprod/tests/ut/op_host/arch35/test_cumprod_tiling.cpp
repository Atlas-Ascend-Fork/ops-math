/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include "gtest/gtest.h"
#include "../../../../cumprod_schedule.h"
#include "tiling_case_executor.h"
#include "tiling_context_faker.h"

class CumprodTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CumprodTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CumprodTiling TearDown" << std::endl; }
};

// TilingKey packing: bit0 = Dataflow(0=A strided/1=B contiguous), bit1-3 = DtypeClass
// (0=fp32 1=fp16 2=bf16 3=int32 4=int8 5=uint8)，与op_kernel/cumprod.py的CumprodTilingKey一致
TEST_F(CumprodTilingTest, fp32_rank3_axis1_strided)
{
    int32_t axisValue = 1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 0; // Dataflow=0(A), DtypeClass=0(fp32)
    std::string expectTilingData = "2 3 4 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 2); // jobs = outer(2) * ceil(inner(4)/64) = 2
}

TEST_F(CumprodTilingTest, fp32_rank2_negative_axis_contiguous)
{
    int64_t axisValue = -1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{100, 50}, {100, 50}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{100, 50}, {100, 50}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 1; // Dataflow=1(B), DtypeClass=0(fp32)
    std::string expectTilingData = "100 50 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 8); // Independent rows fill the eight available cores.
}

TEST_F(CumprodTilingTest, int8_rank3_axis_neg1)
{
    int64_t axisValue = -1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 1 | (4 << 1); // Dataflow=1(B), DtypeClass=4(int8)
    std::string expectTilingData = "6 4 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 6); // One independent row per core.
}

TEST_F(CumprodTilingTest, bf16_rank3_axis1)
{
    int32_t axisValue = 1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{5, 7, 9}, {5, 7, 9}}, ge::DT_BF16, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{5, 7, 9}, {5, 7, 9}}, ge::DT_BF16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 0 | (2 << 1); // Dataflow=0(A), DtypeClass=2(bf16)
    std::string expectTilingData = "5 7 9 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CumprodTilingTest, uint8_rank2_axis1)
{
    int32_t axisValue = 1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{300, 129}, {300, 129}}, ge::DT_UINT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{300, 129}, {300, 129}}, ge::DT_UINT8, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 1 | (5 << 1); // Dataflow=1(B), DtypeClass=5(uint8)
    std::string expectTilingData = "300 129 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_EQ(tilingInfo.blockNum, 8); // Row tiles adapt to available parallelism.
}

// 四模式tiling key：bit4=Exclusive, bit5=Reverse（默认模式key与旧2字段布局一致）
TEST_F(CumprodTilingTest, fp32_exclusive_key)
{
    int32_t axisValue = 1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 0 | (0 << 1) | (1 << 4); // A流/fp32/exclusive
    std::string expectTilingData = "2 3 4 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CumprodTilingTest, fp32_reverse_key)
{
    int32_t axisValue = -1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{100, 50}, {100, 50}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{100, 50}, {100, 50}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 1 | (0 << 1) | (1 << 5); // B流/fp32/reverse
    std::string expectTilingData = "100 50 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CumprodTilingTest, int8_exclusive_reverse_key)
{
    int64_t axisValue = 1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{300, 129}, {300, 129}}, ge::DT_INT8, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT64, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{300, 129}, {300, 129}}, ge::DT_INT8, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(true)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(true)),
        },
        &compileInfo, 8);

    uint64_t expectTilingKey = 1 | (4 << 1) | (1 << 4) | (1 << 5); // B流/int8/exclusive+reverse
    std::string expectTilingData = "300 129 1 ";
    std::vector<size_t> expectWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(CumprodTilingTest, axis_out_of_range)
{
    int32_t axisValue = 5;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(CumprodTilingTest, unsupported_dtype)
{
    int32_t axisValue = 1;
    int64_t compileInfo = 0;
    gert::TilingContextPara tilingContextPara(
        "Cumprod",
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axisValue},
        },
        {
            {{{2, 3, 4}, {2, 3, 4}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
            gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false)),
        },
        &compileInfo, 8);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

TEST_F(CumprodTilingTest, fp32_long_axis_segmented)
{
    int32_t axis = 0;
    int64_t compileInfo = 0;
    gert::TilingContextPara params(
        "Cumprod",
        {{{{4097}, {4097}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis}},
        {{{{4097}, {4097}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false))},
        &compileInfo, 8);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, 65, "1 4097 1 ", {0});
}

TEST_F(CumprodTilingTest, fp16_native_accumulation_identity_guard)
{
    int32_t axis = 0;
    int64_t compileInfo = 0;
    gert::TilingContextPara params(
        "Cumprod",
        {{{{262144}, {262144}}, ge::DT_FLOAT16, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis}},
        {{{{262144}, {262144}}, ge::DT_FLOAT16, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false))},
        &compileInfo, 8);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, 67, "1 262144 1 ", {256});
}

TEST_F(CumprodTilingTest, narrow_inner_splits_axis_across_cores)
{
    int32_t axis = 0;
    int64_t compileInfo = 0;
    gert::TilingContextPara params(
        "Cumprod",
        {{{{65536, 64}, {65536, 64}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis}},
        {{{{65536, 64}, {65536, 64}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false))},
        &compileInfo, 8);
    ExecuteTestCase(params, ge::GRAPH_SUCCESS, 192, "1 65536 64 ", {4096});
    TilingInfo info;
    ASSERT_TRUE(ExecuteTiling(params, info));
    EXPECT_EQ(info.blockNum, 8);
}

TEST_F(CumprodTilingTest, shared_segment_schedule_boundaries)
{
    EXPECT_TRUE(CumprodSchedule::UseSegments(1, 4096, 1, 72));
    EXPECT_TRUE(CumprodSchedule::UseSegments(64, 8192, 1, 72));
    EXPECT_FALSE(CumprodSchedule::UseSegments(1024, 1024, 1, 72));
    EXPECT_FALSE(CumprodSchedule::UseSegments(1, 65536, 64, 72));
    EXPECT_FALSE(CumprodSchedule::UseSegments(1, 512, 1, 72));
    EXPECT_FALSE(CumprodSchedule::UseSegments(1, 4096, 1, 0));
}

TEST_F(CumprodTilingTest, parallel_fp32_workspace_and_tail)
{
    int32_t axis = 0;
    int64_t compileInfo = 0;
    for (int64_t n : {8193, 16777216}) {
        gert::TilingContextPara params(
            "Cumprod",
            {{{{n}, {n}}, ge::DT_FLOAT, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis}},
            {{{{n}, {n}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
             gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false))},
            &compileInfo, 8);
        const uint32_t blocks = (n == 8193) ? 1 : 8;
        ExecuteTestCase(params, ge::GRAPH_SUCCESS, 129, "1 " + std::to_string(n) + " 1 ",
                        {(n == 8193) ? 1536U : 567552U});
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(params, info));
        EXPECT_EQ(info.blockNum, blocks);
    }
}

TEST_F(CumprodTilingTest, integer_parallel_all_scan_modes)
{
    int32_t axis = 0;
    int64_t compileInfo = 0;
    for (bool exclusive : {false, true}) {
        for (bool reverse : {false, true}) {
            gert::TilingContextPara params(
                "Cumprod",
                {{{{147457}, {147457}}, ge::DT_INT32, ge::FORMAT_ND},
                 {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, &axis}},
                {{{{147457}, {147457}}, ge::DT_INT32, ge::FORMAT_ND}},
                {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(exclusive)),
                 gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(reverse))},
                &compileInfo, 8);
            const uint64_t key = 135U + (exclusive ? 16U : 0U) + (reverse ? 32U : 0U);
            ExecuteTestCase(params, ge::GRAPH_SUCCESS, key, "1 147457 1 ", {13312});
        }
    }
}

TEST_F(CumprodTilingTest, rank_one_missing_axis_data_has_unique_scan)
{
    int64_t compileInfo = 0;
    for (int64_t n : {1, 259}) {
        gert::TilingContextPara params(
            "Cumprod",
            {{{{n}, {n}}, ge::DT_INT32, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, nullptr}},
            {{{{n}, {n}}, ge::DT_INT32, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
             gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false))},
            &compileInfo, 8);
        ExecuteTestCase(params, ge::GRAPH_SUCCESS, 7, "1 " + std::to_string(n) + " 1 ", {0});
    }
}

TEST_F(CumprodTilingTest, rank_two_missing_axis_data_is_not_inferred)
{
    int64_t compileInfo = 0;
    gert::TilingContextPara params(
        "Cumprod",
        {{{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND}, {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, nullptr}},
        {{{{2, 3}, {2, 3}}, ge::DT_INT32, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("exclusive", Ops::Math::AnyValue::CreateFrom<bool>(false)),
         gert::TilingContextPara::OpAttr("reverse", Ops::Math::AnyValue::CreateFrom<bool>(false))},
        &compileInfo, 8);
    ExecuteTestCase(params, ge::GRAPH_FAILED);
}
