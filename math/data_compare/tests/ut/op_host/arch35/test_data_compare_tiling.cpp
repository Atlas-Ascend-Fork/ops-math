/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * \file test_data_compare_tiling.cpp
 * \brief DataCompare Tiling UT
 *
 * 测试覆盖：
 *   1. Normal 模板路由（小 tensor，rOuter=1）
 *   2. EMPTY 模板路由（空 tensor，totalElements=0）
 *   3. Group 模板路由（大 tensor，rOuter≥2）
 *   4. 各 dtype Tiling 正确性
 *   5. UB 切分结果验证
 *   6. 不支持的 dtype 报错
 */

#include <iostream>
#include <limits>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

#include <map>
#include <string>
#include "experiment/metadef/common/util/error_manager/error_manager.h"

namespace {
namespace errmsg_test {
inline void ClearErrorMessages() { (void)ErrorManager::GetInstance().GetRawErrorMessages(); }

inline void ExpectFirstError(const std::string& expectedCode, const std::map<std::string, std::string>& expectedArgs)
{
    auto errors = ErrorManager::GetInstance().GetRawErrorMessages();
    ASSERT_FALSE(errors.empty());
    EXPECT_EQ(errors.front().error_id, expectedCode);
    for (const auto& expected : expectedArgs) {
        const auto actual = errors.front().args_map.find(expected.first);
        ASSERT_NE(actual, errors.front().args_map.end());
        EXPECT_EQ(actual->second, expected.second);
    }
}
} // namespace errmsg_test
} // namespace

#include "../../../../op_kernel/arch35/data_compare_tiling_data.h"

namespace DataCompareUT {
using namespace std;
using namespace ge;
using namespace gert;

static const std::string OP_NAME = "DataCompare";

struct DataCompareCompileInfo {
} compileInfo;

struct DataCompareTilingParam {
    std::string caseName;
    std::initializer_list<int64_t> x1Shape;
    ge::DataType dtype;
    float atol;
    float rtol;
    ge::graphStatus expectStatus;
    uint64_t coreNum;
    uint64_t ubSize;
    float expectedAtol = atol;
    float expectedRtol = rtol;
};

class DataCompareTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "DataCompareTilingTest SetUp." << std::endl; }
    static void TearDownTestCase() { std::cout << "DataCompareTilingTest TearDown." << std::endl; }
};

static void RunTilingTest(const DataCompareTilingParam& param)
{
    std::cout << "[TEST_CASE] " << param.caseName << std::endl;

    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape numShape = {{}, {}}; // 标量输出

    std::vector<gert::TilingContextPara::TensorDescription> inputTensors = {{x1Shape, param.dtype, ge::FORMAT_ND},
                                                                            {x2Shape, param.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputTensors = {{numShape, ge::DT_FLOAT, ge::FORMAT_ND}};

    // Attrs: atol(float, idx=0), rtol(float, idx=1) — 按 REG_OP 定义顺序
    std::vector<gert::TilingContextPara::OpAttr> attrs = {{"atol", Ops::Math::AnyValue::CreateFrom<float>(param.atol)},
                                                          {"rtol", Ops::Math::AnyValue::CreateFrom<float>(param.rtol)}};

    gert::TilingContextPara tilingContextPara(OP_NAME, inputTensors, outputTensors, attrs, &compileInfo, param.coreNum,
                                              param.ubSize, 4096);

    // 使用 ExecuteTiling 验证成功/失败状态
    TilingInfo tilingInfo;
    bool result = ExecuteTiling(tilingContextPara, tilingInfo);

    if (param.expectStatus == ge::GRAPH_SUCCESS) {
        EXPECT_TRUE(result) << "Tiling should succeed for case: " << param.caseName;
        if (result) {
            // 验证 TilingData 基本字段
            const DataCompareTilingData* td = reinterpret_cast<const DataCompareTilingData*>(
                tilingInfo.tilingData.get());
            if (td != nullptr) {
                // 判断是否为空 tensor（EMPTY 模板）
                bool isEmpty = false;
                for (auto d : param.x1Shape) {
                    if (d == 0) {
                        isEmpty = true;
                        break;
                    }
                }

                if (isEmpty) {
                    // EMPTY_R：单核写 0.0f，axisShape[0]=1（输出 1 元素标量）
                    EXPECT_EQ(td->usedCoreNum, 1) << "EMPTY_R: usedCoreNum should be 1";
                    EXPECT_EQ(td->axisShape[0], 1) << "EMPTY_R: axisShape[0] should be 1";
                    EXPECT_EQ(td->postReduceUbSize, 32) << "EMPTY_R: postReduceUbSize should be 32B";
                } else {
                    // Normal/Group 模板：axisNum=2, usedCoreNum>=1
                    EXPECT_EQ(td->axisNum, 2) << "axisNum should be 2 (AR pattern)";
                    EXPECT_GE(td->usedCoreNum, 1) << "usedCoreNum should be >= 1";
                }
                EXPECT_FLOAT_EQ(td->atol, param.expectedAtol);
                EXPECT_FLOAT_EQ(td->rtol, param.expectedRtol);

                std::cout << "  TilingData: axisNum=" << td->axisNum << ", axisShape=[" << td->axisShape[0] << ","
                          << td->axisShape[1] << "]"
                          << ", rUbFactor=" << td->rUbFactor << ", rLoopCntTotal=" << td->rLoopCntTotal
                          << ", usedCoreNum=" << td->usedCoreNum << ", blockNum=" << tilingInfo.blockNum << std::endl;
            }
        }
    } else {
        EXPECT_FALSE(result) << "Tiling should fail for case: " << param.caseName;
    }
}

// ─── Normal 模板（小 tensor，rOuter=1）───

TEST_F(DataCompareTilingTest, normal_fp32_small)
{
    RunTilingTest({"normal_fp32_small", {2, 3}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, normal_fp16_small)
{
    RunTilingTest({"normal_fp16_small", {4, 5}, ge::DT_FLOAT16, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, normal_bf16_small)
{
    RunTilingTest({"normal_bf16_small", {10}, ge::DT_BF16, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, normal_int8_small)
{
    RunTilingTest({"normal_int8_small", {8, 8}, ge::DT_INT8, 0.0f, 0.0f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, normal_uint8_small)
{
    RunTilingTest(
        {"normal_uint8_small", {16}, ge::DT_UINT8, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 0.0f, 0.0f});
}

TEST_F(DataCompareTilingTest, normal_int32_small)
{
    RunTilingTest(
        {"normal_int32_small", {100}, ge::DT_INT32, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 0.0f, 0.0f});
}

// ─── 标量输入（rank=0）───

TEST_F(DataCompareTilingTest, normal_scalar_rank0)
{
    RunTilingTest({"normal_scalar_rank0", {}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── 单元素 ───

TEST_F(DataCompareTilingTest, normal_single_element)
{
    RunTilingTest({"normal_single_element", {1}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── EMPTY 模板（空 tensor）───

TEST_F(DataCompareTilingTest, empty_tensor_0dim)
{
    RunTilingTest({"empty_tensor_0dim", {0, 4}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, empty_tensor_single_0dim)
{
    RunTilingTest({"empty_tensor_single_0dim", {0}, ge::DT_FLOAT16, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── Group 模板（大 tensor，rOuter≥2）───

TEST_F(DataCompareTilingTest, group_fp32_large)
{
    // 大 tensor 触发 Group 模板
    RunTilingTest({"group_fp32_large", {1024, 1024}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, group_fp16_large)
{
    RunTilingTest({"group_fp16_large", {2048, 512}, ge::DT_FLOAT16, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, group_int8_large)
{
    RunTilingTest({"group_int8_large", {4096, 256}, ge::DT_INT8, 0.0f, 0.0f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── atol=0, rtol=0 精确比较 ───

TEST_F(DataCompareTilingTest, normal_exact_compare)
{
    RunTilingTest({"normal_exact_compare", {32, 32}, ge::DT_FLOAT, 0.0f, 0.0f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── 大 atol/rtol ───

TEST_F(DataCompareTilingTest, integer_tolerances)
{
    RunTilingTest({"int32_fraction", {128}, ge::DT_INT32, 1.9f, 0.9f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 1.0f, 0.0f});
    RunTilingTest(
        {"int32_large", {128}, ge::DT_INT32, 1e38f, 0x1p32f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 0x1p63f, 0x1p32f});
    RunTilingTest({"int8_group", {65536}, ge::DT_INT8, 128.5f, 1.9f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 128.0f, 1.0f});
    RunTilingTest({"uint8_large", {128}, ge::DT_UINT8, 256.5f, 0.01f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 256.0f, 0.0f});
}

TEST_F(DataCompareTilingTest, normal_large_tolerance)
{
    RunTilingTest({"normal_large_tolerance", {64}, ge::DT_FLOAT, 1.0f, 0.5f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── 不支持的 dtype ───

TEST_F(DataCompareTilingTest, failed_unsupported_dtype)
{
    RunTilingTest({"failed_unsupported_dtype", {4, 4}, ge::DT_DOUBLE, 1e-5f, 1e-3f, ge::GRAPH_FAILED, 32, 248 * 1024});
}

// ─── atol/rtol 越界（负值 / 超上界 / NaN）───

TEST_F(DataCompareTilingTest, failed_negative_atol)
{
    RunTilingTest({"failed_negative_atol", {4, 4}, ge::DT_FLOAT, -1e-5f, 1e-3f, ge::GRAPH_FAILED, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, failed_negative_rtol)
{
    RunTilingTest({"failed_negative_rtol", {4, 4}, ge::DT_FLOAT, 1e-5f, -1e-3f, ge::GRAPH_FAILED, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, failed_tol_over_max)
{
    RunTilingTest({"failed_tol_over_max", {4, 4}, ge::DT_FLOAT, 1.1e38f, 1e-3f, ge::GRAPH_FAILED, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, failed_tol_nan)
{
    RunTilingTest({"failed_tol_nan",
                   {4, 4},
                   ge::DT_FLOAT,
                   std::numeric_limits<float>::quiet_NaN(),
                   1e-3f,
                   ge::GRAPH_FAILED,
                   32,
                   248 * 1024});
}

// ─── x1/x2 dtype 不一致 ───

TEST_F(DataCompareTilingTest, failed_dtype_mismatch)
{
    gert::StorageShape x1Shape = {{4, 4}, {4, 4}};
    gert::StorageShape numShape = {{}, {}};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensors = {{x1Shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                                            {x1Shape, ge::DT_INT32, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputTensors = {{numShape, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {{"atol", Ops::Math::AnyValue::CreateFrom<float>(1e-5f)},
                                                          {"rtol", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)}};
    gert::TilingContextPara tilingContextPara(OP_NAME, inputTensors, outputTensors, attrs, &compileInfo, 32, 248 * 1024,
                                              4096);
    TilingInfo tilingInfo;
    bool result = ExecuteTiling(tilingContextPara, tilingInfo);
    EXPECT_FALSE(result) << "Tiling should fail when x1/x2 dtype mismatch";
}

static bool RunFormatTest(ge::Format x1Format, ge::Format x2Format)
{
    gert::StorageShape x1Shape = {{1, 2, 3, 4}, {1, 2, 3, 4}};
    gert::StorageShape numShape = {{}, {}};
    std::vector<gert::TilingContextPara::TensorDescription> inputTensors = {{x1Shape, ge::DT_INT32, x1Format},
                                                                            {x1Shape, ge::DT_INT32, x2Format}};
    std::vector<gert::TilingContextPara::TensorDescription> outputTensors = {{numShape, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {{"atol", Ops::Math::AnyValue::CreateFrom<float>(1e-5f)},
                                                          {"rtol", Ops::Math::AnyValue::CreateFrom<float>(1e-3f)}};
    gert::TilingContextPara tilingContextPara(OP_NAME, inputTensors, outputTensors, attrs, &compileInfo, 32, 248 * 1024,
                                              4096);
    TilingInfo tilingInfo;
    return ExecuteTiling(tilingContextPara, tilingInfo);
}

TEST_F(DataCompareTilingTest, public_formats)
{
    EXPECT_TRUE(RunFormatTest(ge::FORMAT_NCHW, ge::FORMAT_NCHW));
    EXPECT_TRUE(RunFormatTest(ge::FORMAT_NHWC, ge::FORMAT_NHWC));
}

TEST_F(DataCompareTilingTest, dense_inputs_ignore_format_labels)
{
    EXPECT_TRUE(RunFormatTest(ge::FORMAT_HWCN, ge::FORMAT_ND));
    EXPECT_TRUE(RunFormatTest(ge::FORMAT_ND, ge::FORMAT_HWCN));
}

// ─── 高 rank ───

TEST_F(DataCompareTilingTest, normal_high_rank)
{
    RunTilingTest({"normal_high_rank", {2, 2, 2, 2}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── UB 切分详细验证 ───

static void RunDetailedTilingTest(const DataCompareTilingParam& param, int64_t expectedTotalElements)
{
    std::cout << "[TEST_CASE_DETAILED] " << param.caseName << std::endl;

    gert::StorageShape x1Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape x2Shape = {param.x1Shape, param.x1Shape};
    gert::StorageShape numShape = {{}, {}};

    std::vector<gert::TilingContextPara::TensorDescription> inputTensors = {{x1Shape, param.dtype, ge::FORMAT_ND},
                                                                            {x2Shape, param.dtype, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputTensors = {{numShape, ge::DT_FLOAT, ge::FORMAT_ND}};

    std::vector<gert::TilingContextPara::OpAttr> attrs = {{"atol", Ops::Math::AnyValue::CreateFrom<float>(param.atol)},
                                                          {"rtol", Ops::Math::AnyValue::CreateFrom<float>(param.rtol)}};

    gert::TilingContextPara tilingContextPara(OP_NAME, inputTensors, outputTensors, attrs, &compileInfo, param.coreNum,
                                              param.ubSize, 4096);

    TilingInfo tilingInfo;
    bool result = ExecuteTiling(tilingContextPara, tilingInfo);
    ASSERT_TRUE(result) << "Tiling should succeed for case: " << param.caseName;

    const DataCompareTilingData* td = reinterpret_cast<const DataCompareTilingData*>(tilingInfo.tilingData.get());
    ASSERT_NE(td, nullptr);

    // 空 tensor 特殊路径（EMPTY_R：单核写 0.0f）
    if (expectedTotalElements == 0) {
        EXPECT_EQ(td->usedCoreNum, 1) << "EMPTY_R: usedCoreNum should be 1";
        EXPECT_EQ(td->axisShape[0], 1) << "EMPTY_R: axisShape[0] should be 1";
        EXPECT_EQ(td->cacheBufUbSize, 16 * 1024);
        return;
    }

    // ─── AR pattern 基本字段 ───
    EXPECT_EQ(td->axisNum, 2);
    EXPECT_EQ(td->axisShape[0], 1) << "A axis should be 1 (All Reduce)";
    EXPECT_EQ(td->axisShape[1], expectedTotalElements) << "R axis should be totalElements";
    EXPECT_EQ(td->axisStride[0], expectedTotalElements);
    EXPECT_EQ(td->axisStride[1], 1);

    // ─── UB 切分字段 ───
    EXPECT_EQ(td->aSplitAxisIdx, 0);
    EXPECT_EQ(td->rSplitAxisIdx, 1);
    EXPECT_EQ(td->aUbFactor, 1) << "All Reduce: aUbFactor=1";
    EXPECT_EQ(td->aUbFactorAlign, 1);
    EXPECT_EQ(td->innerAProd, 1);
    EXPECT_EQ(td->innerAProdAlign, 1);
    EXPECT_EQ(td->innerRProd, 1);
    EXPECT_EQ(td->innerRProdAlign, 1);

    // ─── rUbFactor 约束 ───
    EXPECT_GT(td->rUbFactor, 0) << "rUbFactor should be > 0";
    EXPECT_LE(td->rUbFactor, expectedTotalElements) << "rUbFactor <= totalElements";
    EXPECT_GE(td->rUbFactorAlign, td->rUbFactor) << "rUbFactorAlign >= rUbFactor";

    // ─── rLoopCntTotal ───
    int64_t expectedRLC = (expectedTotalElements + td->rUbFactor - 1) / td->rUbFactor;
    EXPECT_EQ(td->rLoopCntTotal, expectedRLC) << "rLoopCntTotal = CeilDiv(total, rUbFactor)";

    // ─── 多核切分 ───
    EXPECT_EQ(td->aLoopCntTotal, 1) << "All Reduce: aLoopCntTotal=1";
    EXPECT_EQ(td->aSplitChunkCnt, 1);

    // ─── Buffer 大小 ───
    EXPECT_GT(td->preReduceUbSize, 0);
    EXPECT_GT(td->postReduceUbSize, 0);
    EXPECT_GT(td->tmpBufUbSize, 0);
    EXPECT_EQ(td->cacheBufUbSize, 16 * 1024);

    // ─── 计算用容差 ───
    EXPECT_FLOAT_EQ(td->atol, param.expectedAtol);
    EXPECT_FLOAT_EQ(td->rtol, param.expectedRtol);

    // ─── Group 判定 ───
    int64_t aOuter = td->aLoopCntTotal;
    int64_t rOuter = td->rLoopCntTotal;
    bool expectGroup = (aOuter <= static_cast<int64_t>(param.coreNum) / 2) && (rOuter > 1);
    if (expectGroup) {
        EXPECT_GT(td->rGroupCnt, 0) << "Group: rGroupCnt should be > 0";
        EXPECT_GT(td->usedCoreNum, 1) << "Group: usedCoreNum should be > 1";
    } else {
        EXPECT_EQ(td->usedCoreNum, 1) << "Normal: usedCoreNum should be 1";
    }

    std::cout << "  Detailed: rUbFactor=" << td->rUbFactor << ", rUbFactorAlign=" << td->rUbFactorAlign
              << ", rLoopCntTotal=" << td->rLoopCntTotal << ", usedCoreNum=" << td->usedCoreNum
              << ", rGroupCnt=" << td->rGroupCnt << ", preReduceUbSize=" << td->preReduceUbSize
              << ", tmpBufUbSize=" << td->tmpBufUbSize << std::endl;
}

TEST_F(DataCompareTilingTest, detailed_fp32_normal_ub_split)
{
    // 6 elements, fp32: rUbFactor 应能全载（6 < r_i_max），rLoopCntTotal=1
    RunDetailedTilingTest(
        {"detailed_fp32_normal", {2, 3}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024}, 6);
}

TEST_F(DataCompareTilingTest, detailed_fp32_group_trigger)
{
    // 1M elements, fp32: rLoopCntTotal > 1 → 触发 Group
    RunDetailedTilingTest(
        {"detailed_fp32_group", {1024, 1024}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024}, 1048576);
}

TEST_F(DataCompareTilingTest, detailed_int8_large_group)
{
    // 1M elements, int8: typeSize=1, rUbFactor 更大
    RunDetailedTilingTest(
        {"detailed_int8_group", {4096, 256}, ge::DT_INT8, 0.0f, 0.0f, ge::GRAPH_SUCCESS, 32, 248 * 1024}, 1048576);
}

TEST_F(DataCompareTilingTest, detailed_empty_tensor)
{
    RunDetailedTilingTest({"detailed_empty", {0, 4}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024}, 0);
}

TEST_F(DataCompareTilingTest, detailed_scalar_rank0)
{
    RunDetailedTilingTest({"detailed_scalar", {}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024}, 1);
}

// ─── Group 触发边界条件 ───

TEST_F(DataCompareTilingTest, group_boundary_rOuter_eq_2)
{
    // 构造恰好使 rLoopCntTotal=2 的 shape
    // fp32, coreNum=32: r_i_max ≈ (248K-16K-4)/(3*4+8) ≈ 11872
    // 需要 totalElements > 11872 → rLoopCntTotal=2 → total=23744
    RunTilingTest({"group_boundary_r2", {23744}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, normal_boundary_rOuter_eq_1)
{
    // 构造恰好使 rLoopCntTotal=1 的 shape（全载）
    // fp32: r_i_max ≈ 11872 → totalElements=11872 → rLoopCntTotal=1 → Normal
    RunTilingTest({"normal_boundary_r1", {11872}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── 不同 coreNum 下的 Group 行为 ───

TEST_F(DataCompareTilingTest, group_small_core_num)
{
    // coreNum=4, 大 tensor: aOuter=1 ≤ 4/2=2, rOuter>1 → Group
    RunTilingTest({"group_small_core", {100000}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 4, 248 * 1024});
}

TEST_F(DataCompareTilingTest, normal_fp16_medium)
{
    // fp16, 中等 size: 可能全载走 Normal
    RunTilingTest({"normal_fp16_medium", {8192}, ge::DT_FLOAT16, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

// ─── EMPTY 模板各 dtype ───

TEST_F(DataCompareTilingTest, empty_int8)
{
    RunTilingTest({"empty_int8", {0, 8}, ge::DT_INT8, 0.0f, 0.0f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, empty_bf16)
{
    RunTilingTest({"empty_bf16", {0}, ge::DT_BF16, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
}

TEST_F(DataCompareTilingTest, empty_int32)
{
    RunTilingTest(
        {"empty_int32", {4, 0, 8}, ge::DT_INT32, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024, 0.0f, 0.0f});
}

TEST_F(DataCompareTilingTest, normal_high_rank_8d_and_10d)
{
    RunTilingTest(
        {"normal_rank8", {2, 2, 2, 2, 2, 2, 2, 2}, ge::DT_FLOAT, 1e-5f, 1e-3f, ge::GRAPH_SUCCESS, 32, 248 * 1024});
    RunTilingTest({"normal_rank10",
                   {2, 2, 2, 2, 2, 2, 2, 2, 2, 2},
                   ge::DT_FLOAT,
                   1e-5f,
                   1e-3f,
                   ge::GRAPH_SUCCESS,
                   32,
                   248 * 1024});
}

} // namespace DataCompareUT

// Negative cases: assert the first structured error id reported by error_manager.

namespace DataCompareUT {

TEST_F(DataCompareTilingTest, errmsg_rank_mismatch_ez0013)
{
    gert::StorageShape x1Shape = {{4, 8}, {4, 8}};
    gert::StorageShape x2Shape = {{8}, {8}};
    gert::StorageShape numShape = {{}, {}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {{x1Shape, ge::DT_FLOAT, ge::FORMAT_ND},
                                                                      {x2Shape, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {{numShape, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {{"atol", Ops::Math::AnyValue::CreateFrom<float>(1e-5f)},
                                                          {"rtol", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)}};
    gert::TilingContextPara para(OP_NAME, inputs, outputs, attrs, &compileInfo, 64, 262144, 4096);
    errmsg_test::ClearErrorMessages();
    TilingInfo tilingInfo;
    ASSERT_FALSE(ExecuteTiling(para, tilingInfo));
    errmsg_test::ExpectFirstError("EZ0013", {{"param_names", "x1, x2"},
                                             {"op_name", "DataCompare"},
                                             {"incorrect_dims", "2, 1"},
                                             {"reason", "x1 rank must equal x2 rank"}});
}

TEST_F(DataCompareTilingTest, errmsg_x_dtype_unsupported_ez0020)
{
    gert::StorageShape x1Shape = {{4, 8}, {4, 8}};
    gert::StorageShape x2Shape = {{4, 8}, {4, 8}};
    gert::StorageShape numShape = {{}, {}};
    std::vector<gert::TilingContextPara::TensorDescription> inputs = {{x1Shape, ge::DT_DOUBLE, ge::FORMAT_ND},
                                                                      {x2Shape, ge::DT_DOUBLE, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::TensorDescription> outputs = {{numShape, ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::TilingContextPara::OpAttr> attrs = {{"atol", Ops::Math::AnyValue::CreateFrom<float>(1e-5f)},
                                                          {"rtol", Ops::Math::AnyValue::CreateFrom<float>(1e-8f)}};
    gert::TilingContextPara para(OP_NAME, inputs, outputs, attrs, &compileInfo, 64, 262144, 4096);
    errmsg_test::ClearErrorMessages();
    TilingInfo tilingInfo;
    ASSERT_FALSE(ExecuteTiling(para, tilingInfo));
    errmsg_test::ExpectFirstError("EZ0020", {{"param_name", "x1"},
                                             {"op_name", "DataCompare"},
                                             {"incorrect_dtype", "DT_DOUBLE"},
                                             {"reason", "x1 only supports DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, "
                                                        "DT_UINT8 and DT_INT32"}});
}
} // namespace DataCompareUT
