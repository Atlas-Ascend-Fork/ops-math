/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <tuple>
#include <gtest/gtest.h>
#include "math/bincount/op_host/arch35/bincount_tiling.h"
#include "experiment/metadef/common/util/error_manager/error_manager.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;

class BincountTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "BincountTilingTest SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "BincountTilingTest TearDown" << std::endl; }
};

TEST_F(BincountTilingTest, bincount_tiling_test_case1)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65792;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case2)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{10}, {10}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65536;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case3)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{10}, {10}}, ge::DT_INT64, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT64, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 66050;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case4)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case5)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{60000}, {60000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{60000}, {60000}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65536;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case6)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{60000}, {60000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{60000}, {60000}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 65792;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Test: size not resolvable as a compile-time constant reports a single EZ0037 with the parameter name
TEST_F(BincountTilingTest, bincount_tiling_size_not_const_reports_ez0037)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    gert::TilingContextPara tilingContextPara("Bincount",
                                              {
                                                  {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
                                              },
                                              {
                                                  {
                                                      {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
                                                  },
                                              },
                                              &compileInfo);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    // 本层对根因（size 编译期不可解析为常量）正式上报恰好一条 EZ0037；
    // 框架 GetConstInt/GetValueToInteger 内部可能附带 EZ9999 内部记录，不计入断言。
    const auto reports = errors.GetRawErrorMessages();
    size_t ez0037Count = 0;
    for (const auto& report : reports) {
        if (report.error_id == "EZ0037") {
            ++ez0037Count;
            EXPECT_EQ(report.args_map.at("param_name"), "size");
        }
    }
    EXPECT_EQ(ez0037Count, 1U);
}

TEST_F(BincountTilingTest, bincount_tiling_weights_array_size_mismatch_reports_ez0016)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{9}, {9}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    auto& errors = ErrorManager::GetInstance();
    ASSERT_EQ(errors.Init(), 0);
    (void)errors.GetRawErrorMessages();
    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
    const auto reports = errors.GetRawErrorMessages();
    size_t ez0016Count = 0;
    for (const auto& report : reports) {
        if (report.error_id == "EZ0016") {
            ++ez0016Count;
            EXPECT_EQ(report.args_map.at("param_names"), "weights and array");
            EXPECT_EQ(report.args_map.at("incorrect_sizes"), "9 and 10");
            EXPECT_EQ(report.args_map.at("reason"), "Non-empty weights must have the same number of elements as array");
        }
    }
    EXPECT_EQ(ez0016Count, 1U);
}

// Empty input is legal: no input elements are accumulated and the output bins are still cleared.
TEST_F(BincountTilingTest, bincount_tiling_empty_array_allowed)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    uint64_t expectTilingKey = 256;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

// Host dispatch varies with the deterministic switch only for the weights-present cell, which goes
// to SCH_ID_SIMT_DETERMIN; the cases below cover the schId 0/1/2 selection chain and both
// deterministic states for weighted and unweighted inputs.
// On device ubSize=221184 gives FP32 ubNumCanUse_=55296; this UT's compileInfo totalUbSize=262144
// minus SIMD_SIMT_DCACHE_SIZE(32KB) is 229376, so FP32 ubNumCanUse_=57344, and the bins values
// below are chosen against that 57344 threshold.
TEST_F(BincountTilingTest, bincount_tiling_test_case7_fp32_weighted_full_load)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{4096}, {4096}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{4096}, {4096}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    // schId 0 (FULL_LOAD) / outputDtype 0 (FLOAT) / isWeight 1
    uint64_t expectTilingKey = 65536;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case8_fp32_unweighted_full_load)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{4096}, {4096}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    // schId 0 (FULL_LOAD) / outputDtype 0 (FLOAT) / isWeight 0
    uint64_t expectTilingKey = 0;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case9_fp32_weighted_batch_load)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {100000};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{4096}, {4096}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{100000}, {100000}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{4096}, {4096}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{100000}, {100000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    // bins 100000 >= 57344, weights+array 8192 > 100000/100, ubLoopNum 2 <= 8
    // -> schId 1 (BATCH_LOAD) / outputDtype 0 / isWeight 1
    uint64_t expectTilingKey = 65537;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case10_fp32_weighted_sparse_not_full_load)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {200000};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{500}, {500}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{200000}, {200000}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{500}, {500}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{200000}, {200000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    // bins 200000 >= 57344, weights+array 1000 <= 200000/100
    // -> schId 2 (NOT_FULL_LOAD) / outputDtype 0 / isWeight 1
    uint64_t expectTilingKey = 65538;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case11_fp32_unweighted_ub_loop_not_full_load)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {600000};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{20000}, {20000}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{600000}, {600000}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{600000}, {600000}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);
    // bins 600000 >= 57344, weights+array 20000 > 600000/100, ubLoopNum 11 > 8
    // -> schId 2 (NOT_FULL_LOAD) / outputDtype 0 / isWeight 0
    uint64_t expectTilingKey = 2;
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}

namespace {
struct BincountDispatchResult {
    ge::graphStatus status = ge::GRAPH_FAILED;
    uint64_t tilingKey = 0;
    size_t workspaceSize = 0;
};

gert::StorageShape MakeBincountShape(int64_t length)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().AppendDim(length);
    shape.MutableStorageShape().AppendDim(length);
    return shape;
}

// ExecuteTestCase() builds its context through TilingContextPara, which carries no deterministic
// flag, so the dispatch-matrix cases drive TilingContextFaker directly to set it.
BincountDispatchResult RunBincountDispatch(int64_t arrayLength, int64_t binsLength, bool withWeights,
                                           int32_t deterministic, ge::DataType binsDataType = ge::DT_INT32)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    int64_t sizeValue = binsLength;
    const gert::StorageShape arrayShape = MakeBincountShape(arrayLength);
    const gert::StorageShape sizeShape = MakeBincountShape(1);
    const gert::StorageShape weightsShape = MakeBincountShape(withWeights ? arrayLength : 0);
    const gert::StorageShape binsShape = MakeBincountShape(binsLength);
    const gert::StorageFormat format(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType());
    gert::Tensor arrayTensor(arrayShape, format, gert::TensorPlacement::kOnHost, ge::DT_INT32, nullptr);
    gert::Tensor sizeTensor(sizeShape, format, gert::TensorPlacement::kOnHost, ge::DT_INT32, &sizeValue);
    gert::Tensor weightsTensor(weightsShape, format, gert::TensorPlacement::kOnHost, binsDataType, nullptr);
    gert::Tensor binsTensor(binsShape, format, gert::TensorPlacement::kOnHost, binsDataType, nullptr);

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    std::map<std::string, std::string> socInfo = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "262144"}};
    std::map<std::string, std::string> socVersion = {{"NpuArch", "3510"}, {"Short_SoC_version", "Ascend950"}};
    platformInfo.SetPlatformRes("SoCInfo", socInfo);
    platformInfo.SetPlatformRes("AICoreSpec", aicoreSpec);
    platformInfo.SetPlatformRes("version", socVersion);
    platformInfo.SetCoreNumByCoreType("AICore");

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspace = gert::ContinuousVector::Create<size_t>(4096);
    int32_t deterministicFlag = deterministic;
    gert::TilingContextFaker faker;
    faker.SetOpType("Bincount")
        .NodeIoNum(3, 1)
        .InputTensors({&arrayTensor, &sizeTensor, &weightsTensor})
        .OutputTensors({&binsTensor})
        .DeterministicInfo(&deterministicFlag)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .TilingData(tilingData.get())
        .Workspace(reinterpret_cast<gert::ContinuousVector*>(workspace.get()));
    auto holder = faker.Build();

    TilingContextBundle bundle;
    bundle.context = holder.GetContext();
    bundle.holder = std::move(holder);
    const gert::TilingContextPara para("Bincount", {}, {}, &compileInfo);

    BincountDispatchResult result;
    result.status = RunTiling(bundle, para);
    if (result.status == ge::GRAPH_SUCCESS) {
        result.tilingKey = bundle.context->GetTilingKey();
        result.workspaceSize = *bundle.context->GetWorkspaceSizes(1);
    }
    return result;
}
} // namespace

TEST_F(BincountTilingTest, bincount_tiling_test_case14_dispatch_weighted_determinism_off)
{
    const auto result = RunBincountDispatch(4096, 11, true, 0, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // schId 0 (FULL_LOAD) / outputDtype 0 (FLOAT) / isWeight 1
    EXPECT_EQ(result.tilingKey, 65536U);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case15_dispatch_weighted_determinism_on)
{
    const auto result = RunBincountDispatch(4096, 11, true, 1, ge::DT_FLOAT);
    ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
    // schId 3 (SIMT_DETERMIN) / outputDtype 0 (FLOAT) / isWeight 1
    EXPECT_EQ(result.tilingKey, 65539U);
    EXPECT_EQ(result.workspaceSize, optiling::WORK_SPACE_SIZE);
}

TEST_F(BincountTilingTest, bincount_tiling_direct_int32_unweighted_template_matrix)
{
    const std::vector<std::tuple<int64_t, int64_t, uint64_t>> cases = {
        {4096, 11, 256}, {1000000, 1024, 256}, {20000, 100000, 257}, {20000, 600000, 258}};
    for (const auto& [arrayLength, binsLength, expectedKey] : cases) {
        for (const int32_t deterministic : {0, 1}) {
            const auto result = RunBincountDispatch(arrayLength, binsLength, false, deterministic);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.tilingKey, expectedKey);
            EXPECT_EQ(result.workspaceSize, optiling::WORK_SPACE_SIZE);
        }
    }
}

TEST_F(BincountTilingTest, bincount_tiling_direct_int32_weighted_template_matrix)
{
    const std::vector<std::tuple<int64_t, int64_t, uint64_t>> cases = {
        {4096, 11, 65792}, {20000, 100000, 65793}, {20000, 600000, 65794}};
    for (const auto& [arrayLength, binsLength, expectedKey] : cases) {
        for (const int32_t deterministic : {0, 1}) {
            const auto result = RunBincountDispatch(arrayLength, binsLength, true, deterministic, ge::DT_INT32);
            ASSERT_EQ(result.status, ge::GRAPH_SUCCESS);
            EXPECT_EQ(result.tilingKey, expectedKey);
            EXPECT_EQ(result.workspaceSize, optiling::WORK_SPACE_SIZE);
        }
    }
}

TEST_F(BincountTilingTest, bincount_tiling_empty_float_weights_determinism)
{
    const auto nonDeterministic = RunBincountDispatch(4096, 11, false, 0, ge::DT_FLOAT);
    ASSERT_EQ(nonDeterministic.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(nonDeterministic.tilingKey, 0U);

    const auto deterministic = RunBincountDispatch(4096, 11, false, 1, ge::DT_FLOAT);
    ASSERT_EQ(deterministic.status, ge::GRAPH_SUCCESS);
    EXPECT_EQ(deterministic.tilingKey, 3U);
    EXPECT_EQ(deterministic.workspaceSize, optiling::WORK_SPACE_SIZE);
}

// Empty inputs reach host tiling only through the GE/graph path: aclnnBincount returns early on
// self->IsEmpty(). The cases below pin the two empty shapes down to GRAPH_SUCCESS and to core
// counts that keep the kernel away from array and bins.
TEST_F(BincountTilingTest, bincount_tiling_test_case16_empty_array_still_clears_bins)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {11};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{11}, {11}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{11}, {11}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    // schId 0 (FULL_LOAD) / outputDtype 0 (FLOAT) / isWeight 0
    EXPECT_EQ(tilingInfo.tilingKey, 0);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 16777216);
    // No core processes the array, the 11 bins are still cleared by 11 cores.
    EXPECT_EQ(tilingInfo.blockNum, 11U);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(BincountTilingData));
    const auto* tilingData = reinterpret_cast<const BincountTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->arraySize, 0);
    EXPECT_EQ(tilingData->needXCoreNum, 0);
    EXPECT_EQ(tilingData->formerLength, 0);
    EXPECT_EQ(tilingData->tailLength, 0);
    EXPECT_EQ(tilingData->clearYCoreNum, 11);
    EXPECT_EQ(tilingData->clearYFactor, 1);
    EXPECT_EQ(tilingData->clearYTail, 1);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case17_empty_array_and_empty_bins)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {0};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{0}, {0}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    // schId 2 (NOT_FULL_LOAD, the template without UB allocation) / outputDtype 0 / isWeight 0
    EXPECT_EQ(tilingInfo.tilingKey, 2);
    ASSERT_EQ(tilingInfo.workspaceSizes.size(), 1U);
    EXPECT_EQ(tilingInfo.workspaceSizes[0], 16777216);
    EXPECT_EQ(tilingInfo.blockNum, 1U);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(BincountTilingData));
    const auto* tilingData = reinterpret_cast<const BincountTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->size, 0);
    EXPECT_EQ(tilingData->needXCoreNum, 0);
    EXPECT_EQ(tilingData->clearYCoreNum, 0);
    EXPECT_EQ(tilingData->clearYFactor, 0);
    EXPECT_EQ(tilingData->clearYTail, 0);
}

TEST_F(BincountTilingTest, bincount_tiling_test_case18_empty_bins_with_non_empty_array)
{
    optiling::AscendCBincountCompileInfo compileInfo = {64, 262144};
    std::vector<int64_t> inputSizeValues = {0};
    gert::TilingContextPara tilingContextPara(
        "Bincount",
        {
            {{{10}, {10}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_INT32, ge::FORMAT_ND, true, inputSizeValues.data()},
            {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {
                {{{0}, {0}}, ge::DT_FLOAT, ge::FORMAT_ND},
            },
        },
        &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    // Every value is outside [0, 0), so the array must not be accumulated at all.
    EXPECT_EQ(tilingInfo.tilingKey, 2);
    EXPECT_EQ(tilingInfo.blockNum, 1U);
    ASSERT_GE(tilingInfo.tilingDataSize, sizeof(BincountTilingData));
    const auto* tilingData = reinterpret_cast<const BincountTilingData*>(tilingInfo.tilingData.get());
    EXPECT_EQ(tilingData->arraySize, 10);
    EXPECT_EQ(tilingData->needXCoreNum, 0);
    EXPECT_EQ(tilingData->formerLength, 0);
    EXPECT_EQ(tilingData->clearYCoreNum, 0);
}
