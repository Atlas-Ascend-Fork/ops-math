/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <limits>
#include <tuple>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "math/sinkhorn/op_host/sinkhorn_tiling.h"

using namespace std;
using namespace ge;

namespace {
gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dimensions)
{
    gert::StorageShape shape;
    auto& originShape = shape.MutableOriginShape();
    auto& storageShape = shape.MutableStorageShape();
    originShape.SetDimNum(dimensions.size());
    storageShape.SetDimNum(dimensions.size());
    for (size_t i = 0; i < dimensions.size(); ++i) {
        originShape.SetDim(i, dimensions[i]);
        storageShape.SetDim(i, dimensions[i]);
    }
    return shape;
}

// 平台参数（向量核数、UB 容量）由测试框架的平台信息注入；既有用例沿用 72 个向量核，窄列预算用例使用 56 个
constexpr uint64_t AIV_NUM = 72;
constexpr uint64_t AIV_NUM_NARROW = 56;
constexpr uint64_t UB_SIZE = 253952;
constexpr uint64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
// 每核 d1 部分和槽的 float 元素数（64B 槽），与 host 侧 D1_PARTIAL_SLOT_ELEMS 对应
constexpr size_t D1_PARTIAL_SLOT_ELEMS = 16;

// arch35 的 Tiling 只从 compileInfo 读取系统 workspace 大小
optiling::SinkhornCompileInfo MakeCompileInfo() { return {0, SYS_WORKSPACE_SIZE, 0}; }

// 窄列路径 workspace：64B 头 | d0 | 各核部分和槽 | d1 | exp(cost)，整体 64B 对齐，另加系统 workspace
size_t NarrowWorkspaceBytes(size_t rows, size_t col)
{
    const size_t alignTo64 = 64;
    const size_t d0Bytes = (rows * sizeof(float) + alignTo64 - 1) / alignTo64 * alignTo64;
    const size_t userBytes = alignTo64 + d0Bytes + AIV_NUM_NARROW * D1_PARTIAL_SLOT_ELEMS * sizeof(float) +
                             col * sizeof(float) + rows * col * sizeof(float);
    return (userBytes + alignTo64 - 1) / alignTo64 * alignTo64 + SYS_WORKSPACE_SIZE;
}
} // namespace

class SinkhornTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SinkhornTilingArch35 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SinkhornTilingArch35 TearDown" << std::endl; }
};

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_parse)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn",
        {
            {{{48, 2}, {48, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{48, 2}, {48, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001)),
        },
        &compileInfo, AIV_NUM, UB_SIZE);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "1 48 96 1 48 96 0 0 0 0 0 0 3136 6272 48 2 8 953267991 ";
    std::vector<size_t> expectWorkspaces = {16777984};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_one_by_one_workspace_is_cacheline_aligned)
{
    const std::vector<std::tuple<ge::DataType, uint64_t>> cases = {
        {ge::DT_FLOAT, 0}, {ge::DT_FLOAT16, 1}, {ge::DT_BF16, 27}};
    const std::string expectedTilingData = "1 1 1 1 1 1 0 0 0 0 0 0 3136 3136 1 1 8 953267991 ";
    for (const auto& [dtype, expectedKey] : cases) {
        optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
        gert::TilingContextPara tilingContextPara(
            "Sinkhorn", {{{{1, 1}, {1, 1}}, dtype, ge::FORMAT_ND}}, {{{{1, 1}, {1, 1}}, dtype, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo,
            AIV_NUM, UB_SIZE);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedKey, expectedTilingData, {16777472});
    }
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_empty_row)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn",
        {
            {{{0, 2}, {0, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{0, 2}, {0, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001)),
        },
        &compileInfo, AIV_NUM, UB_SIZE);
    uint64_t expectTilingKey = 0;
    string expectTilingData = "0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 2 0 953267991 ";
    std::vector<size_t> expectWorkspaces = {16777408};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectTilingData, expectWorkspaces);
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_all_float_tol_values_accepted)
{
    const std::vector<float> tolValues = {0.0f,
                                          -0.0f,
                                          -0.0001f,
                                          std::numeric_limits<float>::infinity(),
                                          -std::numeric_limits<float>::infinity(),
                                          std::numeric_limits<float>::quiet_NaN()};
    for (const float tol : tolValues) {
        optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
        gert::TilingContextPara tilingContextPara(
            "Sinkhorn",
            {
                {{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
            {
                {{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
            {
                gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(tol)),
            },
            &compileInfo, AIV_NUM, UB_SIZE);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{16777536});
    }
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_default_tol_accepted)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara("Sinkhorn", {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                              {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}}, {}, &compileInfo,
                                              AIV_NUM, UB_SIZE);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{16777536});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_zero_aiv_rejected)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo, 0,
        UB_SIZE);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_zero_ub_rejected)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo, AIV_NUM,
        0);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_invalid_shape_rejected)
{
    const std::vector<std::vector<int64_t>> invalidShapes = {
        {}, {-1, 2}, {8}, {2, 3, 4}, {2, 4169}, {1048576, 4096}, {std::numeric_limits<int64_t>::max(), 4096}};
    for (const auto& shape : invalidShapes) {
        optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
        std::vector<gert::TilingContextPara::TensorDescription> inputs = {
            {MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND}};
        std::vector<gert::TilingContextPara::TensorDescription> outputs = {
            {MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND}};
        gert::TilingContextPara tilingContextPara(
            "Sinkhorn", inputs, outputs,
            {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo,
            AIV_NUM, UB_SIZE);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
    }
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_ge_direct_col_4097_accepted)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{{{2, 4097}, {2, 4097}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{2, 4097}, {2, 4097}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo, AIV_NUM,
        UB_SIZE);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{16843008});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_row_above_10000_accepted)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{{{10001, 2}, {10001, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{10001, 2}, {10001, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo, AIV_NUM,
        UB_SIZE);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{16898688});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_insufficient_ub_rejected)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{{{8, 4096}, {8, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 4096}, {8, 4096}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo, AIV_NUM,
        1024);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_zero_tile_row_rejected)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{8, 8}, {8, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo, AIV_NUM,
        2048);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_data_shared_abi_size)
{
    // arch22 与 arch35 共享同一份序列化 ABI（op_host/sinkhorn_tiling.h）：
    // 17 个 uint64_t + 1 个 float：字段裸加为 17*8 + 4 = 140 字节，但结构体对齐要求为
    // 8（最大成员对齐），故尾部补齐到 8 的倍数 => 实际序列化尺寸 144 字节。
    // 实测值 144（此前 README/spec/CONTRACT_DECISIONS 写的 140 是未计 tail padding 的
    // 字段裸加，属文档错误，已同批更正）。
    // 两侧 tiling 各自写入、kernel 各自读取，字段顺序/类型/偏移必须逐字一致，
    // 否则 host 与 device 对同一块 tiling buffer 的解释会静默错位。
    // GetDataSize() 是运行期方法（tilingdata_base.h:86 `size_t GetDataSize() const;`），
    // 无法 static_assert，故以 UT 钉死；README 与 spec.yaml 声明的 140 由此断言背书。
    optiling::SinkhornTilingData tilingData;
    EXPECT_EQ(tilingData.GetDataSize(), 144U);
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_data_capacity_boundary)
{
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    for (const auto capacity : {143U, 144U, 145U}) {
        gert::TilingContextPara para(
            "Sinkhorn", {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {{{{8, 2}, {8, 2}}, ge::DT_FLOAT, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001F))}, &compileInfo,
            AIV_NUM, UB_SIZE, capacity);
        if (capacity < 144U) {
            ExecuteTestCase(para, ge::GRAPH_FAILED, 0, "", {});
        } else {
            ExecuteTestCase(para, ge::GRAPH_SUCCESS, 0, std::vector<size_t>{16777536});
        }
    }
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_narrow_large_row_rejected)
{
    // 窄列路径把本核全部行驻留 UB（kernel 侧 InitNarrow），预算随 aivNum/ubSize 变化。
    // [320000, 8] 时每核 5715 行：FLOAT 需 395776 字节，FLOAT16/BF16 另有 Cast 中转区需 764416 字节，
    // 均须在 host 侧拒绝，不能放行到 kernel 侧 MTE2 写 UB 越界（507035）
    const std::vector<std::tuple<std::vector<int64_t>, ge::DataType>> cases = {
        {{320000, 8}, ge::DT_FLOAT}, {{320000, 8}, ge::DT_FLOAT16}, {{320000, 8}, ge::DT_BF16}};
    for (const auto& [shape, dtype] : cases) {
        optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
        gert::TilingContextPara tilingContextPara(
            "Sinkhorn", {{MakeStorageShape(shape), dtype, ge::FORMAT_ND}},
            {{MakeStorageShape(shape), dtype, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo,
            AIV_NUM_NARROW, UB_SIZE);
        ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
    }
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_narrow_many_rows_per_core_accepted)
{
    // 窄列只按 UB 预算拦截：[300000, 1] 时每核 5358 行，UB 占用 217344 字节未超预算，照常放行
    optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
    const std::vector<int64_t> shape = {300000, 1};
    gert::TilingContextPara tilingContextPara(
        "Sinkhorn", {{MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND}},
        {{MakeStorageShape(shape), ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo,
        AIV_NUM_NARROW, UB_SIZE);
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, 0,
                    std::vector<size_t>{NarrowWorkspaceBytes(shape[0], shape[1])});
}

TEST_F(SinkhornTilingArch35, sinkhorn_tiling_narrow_row_within_limit_accepted)
{
    // 预算边界（56 核）：
    //   FLOAT   列数 8：每核 3648 行占 252160 字节通过，3649 行占 256512 字节拒绝
    //   FLOAT16 列数 8：每核 1856 行占 249088 字节通过，1857 行占 257536 字节拒绝
    //   FLOAT   列数 1：每核 6272 行占 253184 字节通过，6273 行占 255744 字节拒绝
    struct Case {
        std::vector<int64_t> shape;
        ge::DataType dtype;
        bool accepted;
    };
    const std::vector<Case> cases = {{{204288, 8}, ge::DT_FLOAT, true},   {{204344, 8}, ge::DT_FLOAT, false},
                                     {{103936, 8}, ge::DT_FLOAT16, true}, {{103992, 8}, ge::DT_FLOAT16, false},
                                     {{351232, 1}, ge::DT_FLOAT, true},   {{351288, 1}, ge::DT_FLOAT, false}};
    for (const auto& item : cases) {
        optiling::SinkhornCompileInfo compileInfo = MakeCompileInfo();
        gert::TilingContextPara tilingContextPara(
            "Sinkhorn", {{MakeStorageShape(item.shape), item.dtype, ge::FORMAT_ND}},
            {{MakeStorageShape(item.shape), item.dtype, ge::FORMAT_ND}},
            {gert::TilingContextPara::OpAttr("tol", Ops::Math::AnyValue::CreateFrom<float>(0.0001))}, &compileInfo,
            AIV_NUM_NARROW, UB_SIZE);
        if (item.accepted) {
            ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, static_cast<uint64_t>(item.dtype),
                            std::vector<size_t>{NarrowWorkspaceBytes(item.shape[0], item.shape[1])});
        } else {
            ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED, 0, "", {});
        }
    }
}
