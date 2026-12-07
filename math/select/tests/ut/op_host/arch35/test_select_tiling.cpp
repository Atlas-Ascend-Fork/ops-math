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
 * \file test_select_tiling.cpp
 * \brief
 */

#include <iostream>
#include <map>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/select_tiling.h"
#include "../../../../op_kernel/arch35/select_struct.h"

using namespace std;
using namespace ge;

class SelectTiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SelectTiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "SelectTiling TearDown" << std::endl; }
};

TEST_F(SelectTiling, select_test_0)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::StorageShape conditionShape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::StorageShape x1Shape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::StorageShape x2Shape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::StorageShape yShape = {{16, 1, 4, 4, 8}, {16, 1, 4, 4, 8}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_BF16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_BF16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Select", {condition, x1, x2}, {{yShape, ge::DT_BF16, ge::FORMAT_ND}},
                                              &compileInfo);
    // Contiguous equal-shaped inputs use the advanced one-dimensional schedule.
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

TEST_F(SelectTiling, select_test_1)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::StorageShape conditionShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x1Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape x2Shape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::StorageShape yShape = {{8, 11, 12, 14, 6}, {8, 11, 12, 14, 6}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_UINT8, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Select", {condition, x1, x2}, {{yShape, ge::DT_UINT8, ge::FORMAT_ND}},
                                              &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

TEST_F(SelectTiling, select_test_2)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::StorageShape conditionShape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::StorageShape x1Shape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::StorageShape x2Shape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::StorageShape yShape = {{20, 5, 1, 9, 17, 10, 3}, {20, 5, 1, 9, 17, 10, 3}};
    gert::TilingContextPara::TensorDescription condition(conditionShape, ge::DT_BOOL, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x1(x1Shape, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara::TensorDescription x2(x2Shape, ge::DT_FLOAT16, ge::FORMAT_ND);
    gert::TilingContextPara tilingContextPara("Select", {condition, x1, x2}, {{yShape, ge::DT_FLOAT16, ge::FORMAT_ND}},
                                              &compileInfo);
    uint64_t expectedTilingKey = 9;
    std::vector<size_t> expectedWorkspaces = {0};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectedTilingKey, expectedWorkspaces);
}

// SIMT tiling key, encoded by the same macro as the tiling under test
static constexpr int64_t SIMT_TILING_KEY_CODE = 999;
static constexpr int64_t SIMT_TILING_KEY_USER_DEF = 1;
static const uint64_t SELECT_SIMT_TILING_KEY = GET_TPL_TILING_KEY(SIMT_TILING_KEY_CODE, SIMT_TILING_KEY_USER_DEF);
// DT_FLOAT broadcast one-dimensional schedule key: GET_TPL_TILING_KEY(SCH_MODE_ADVANCE, 0)
static constexpr uint64_t SELECT_FLOAT_BROADCAST_TILING_KEY = 2;

// Tensors kept alive by the caller while the tiling context is in use
struct SelectViewTensors {
    gert::Tensor condTensor;
    gert::TensorV2 x1Tensor;
    gert::TensorV2 x2Tensor;
    gert::TensorV2 yTensor;

    SelectViewTensors(int64_t x1Offset, int64_t x2Offset, int64_t yOffset = 0,
                      gert::Stride x1Stride = gert::Stride{128, 128, 1})
        : condTensor(gert::StorageShape{{64, 1, 1}, {64, 1, 1}},
                     gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()), ge::DT_BOOL),
          x1Tensor(gert::StorageShape{{64, 1, 128}, {64, 1, 128}},
                   {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost, ge::DT_FLOAT,
                   nullptr, nullptr, x1Stride, x1Offset),
          x2Tensor(gert::StorageShape{{64, 1, 128}, {64, 1, 128}},
                   {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost, ge::DT_FLOAT,
                   nullptr, nullptr, gert::Stride{128, 128, 1}, x2Offset),
          yTensor(gert::StorageShape{{64, 1, 128}, {64, 1, 128}},
                  {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost, ge::DT_FLOAT,
                  nullptr, nullptr, gert::Stride{128, 128, 1}, yOffset)
    {}
};

// Build a Select tiling context with view (stride+offset) tensors for x1/x2
static TilingContextBundle BuildSelectViewContext(SelectViewTensors& tensors, optiling::SelectCompileInfo& compileInfo)
{
    TilingContextBundle bundle;
    bundle.platformInfo = std::make_unique<fe::PlatFormInfos>();
    bundle.platformInfo->Init();
    bundle.tilingData = gert::TilingData::CreateCap(4096);
    bundle.workspace = gert::ContinuousVector::Create<size_t>(4096);
    // TensorV2 embeds Tensor as its first member, so it can be passed where Tensor* is expected.
    std::vector<gert::Tensor*> inputs = {&tensors.condTensor, reinterpret_cast<gert::Tensor*>(&tensors.x1Tensor),
                                         reinterpret_cast<gert::Tensor*>(&tensors.x2Tensor)};
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(&tensors.yTensor)};
    bundle.holder = gert::TilingContextFaker()
                        .SetOpType("Select")
                        .NodeIoNum(3, 1)
                        .IrInstanceNum({1, 1, 1}, {1})
                        .InputTensors(inputs)
                        .OutputTensors(outputs)
                        .CompileInfo(&compileInfo)
                        .PlatformInfo(reinterpret_cast<char*>(bundle.platformInfo.get()))
                        .TilingData(bundle.tilingData.get())
                        .Workspace(reinterpret_cast<gert::ContinuousVector*>(bundle.workspace.get()))
                        .Build();
    if (bundle.holder.GetContext() == nullptr) {
        bundle.context = nullptr;
        return bundle;
    }
    bundle.context = bundle.holder.GetContext();
    // PlatformAscendC reads core num / UB size from SoCInfo / AICoreSpec
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "245760"}};
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::map<std::string, std::string> intrinsics;
    bundle.context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    bundle.context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    bundle.context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    return bundle;
}

// Run the registered Select tiling function on a pre-built context
static ge::graphStatus RunSelectTiling(TilingContextBundle& bundle)
{
    if (bundle.context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::TilingContextPara para("Select", {}, {}, static_cast<void*>(nullptr));
    return RunTiling(bundle, para);
}

// x1 is a view with offset 2 float32 (8B aligned): widening to int64 is still allowed.
TEST_F(SelectTiling, select_simt_view_offset_aligned)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    SelectViewTensors tensors(2, 0);
    auto bundle = BuildSelectViewContext(tensors, compileInfo);
    auto* context = bundle.context;
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->InputIsView(1));
    ASSERT_EQ(context->GetInputOffset(1), 2);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), SELECT_SIMT_TILING_KEY);
}

// x1 is a view with offset 1 float32 (4B, misaligned for 8B access): fall back to broadcast tiling.
TEST_F(SelectTiling, select_simt_view_offset_misaligned_x1)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    SelectViewTensors tensors(1, 0);
    auto bundle = BuildSelectViewContext(tensors, compileInfo);
    auto* context = bundle.context;
    ASSERT_NE(context, nullptr);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), SELECT_FLOAT_BROADCAST_TILING_KEY);
}

// x2 is a view with offset 1 float32 (4B, misaligned for 8B access): fall back to broadcast tiling.
TEST_F(SelectTiling, select_simt_view_offset_misaligned_x2)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    SelectViewTensors tensors(0, 1);
    auto bundle = BuildSelectViewContext(tensors, compileInfo);
    auto* context = bundle.context;
    ASSERT_NE(context, nullptr);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), SELECT_FLOAT_BROADCAST_TILING_KEY);
}

// Non-view contiguous inputs (plain gert::Tensor): widening is selected as before.
TEST_F(SelectTiling, select_simt_no_view_offset)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::StorageShape condShape = {{64, 1, 1}, {64, 1, 1}};
    gert::StorageShape xShape = {{64, 1, 128}, {64, 1, 128}};
    gert::StorageShape yShape = {{64, 1, 128}, {64, 1, 128}};
    gert::Tensor condTensor(condShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                            ge::DT_BOOL);
    gert::Tensor x1Tensor(xShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                          ge::DT_FLOAT);
    gert::Tensor x2Tensor(xShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                          ge::DT_FLOAT);
    gert::Tensor yTensor(yShape, gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()),
                         ge::DT_FLOAT);

    TilingContextBundle bundle;
    bundle.platformInfo = std::make_unique<fe::PlatFormInfos>();
    bundle.platformInfo->Init();
    bundle.tilingData = gert::TilingData::CreateCap(4096);
    bundle.workspace = gert::ContinuousVector::Create<size_t>(4096);
    std::vector<gert::Tensor*> inputs = {&condTensor, &x1Tensor, &x2Tensor};
    std::vector<gert::Tensor*> outputs = {&yTensor};
    bundle.holder = gert::TilingContextFaker()
                        .SetOpType("Select")
                        .NodeIoNum(3, 1)
                        .IrInstanceNum({1, 1, 1}, {1})
                        .InputTensors(inputs)
                        .OutputTensors(outputs)
                        .CompileInfo(&compileInfo)
                        .PlatformInfo(reinterpret_cast<char*>(bundle.platformInfo.get()))
                        .TilingData(bundle.tilingData.get())
                        .Workspace(reinterpret_cast<gert::ContinuousVector*>(bundle.workspace.get()))
                        .Build();
    bundle.context = bundle.holder.GetContext();
    ASSERT_NE(bundle.context, nullptr);
    ASSERT_FALSE(bundle.context->InputIsView(1));
    ASSERT_EQ(bundle.context->GetInputOffset(1), -1);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), SELECT_SIMT_TILING_KEY);
}

// y is a view with offset 1 float32 (4B, misaligned for 8B store): fall back to broadcast tiling.
TEST_F(SelectTiling, select_simt_view_offset_misaligned_y)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    SelectViewTensors tensors(0, 0, 1);
    auto bundle = BuildSelectViewContext(tensors, compileInfo);
    auto* context = bundle.context;
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->OutputIsView(0));
    ASSERT_EQ(context->GetOutputOffset(0), 1);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), SELECT_FLOAT_BROADCAST_TILING_KEY);
}
// x1 is a view with last-axis stride 2 (offset 0): elements are not adjacent, so widening to int64 is
// rejected and the tiling falls back to broadcast.
TEST_F(SelectTiling, select_simt_view_inner_stride_ne1)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    SelectViewTensors tensors(0, 0, 0, gert::Stride{256, 128, 2});
    auto bundle = BuildSelectViewContext(tensors, compileInfo);
    auto* context = bundle.context;
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->InputIsView(1));
    ASSERT_EQ(context->GetInputOffset(1), 0);
    ASSERT_NE(context->GetInputStride(1), nullptr);
    ASSERT_EQ((*context->GetInputStride(1))[2], 2);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), SELECT_FLOAT_BROADCAST_TILING_KEY);
}

// x1 is a view with gaps between rows (shape [64,1,128] sliced from storage [64,1,256], Stride{256,128,1}):
// the kernel reads with a flat index, so it would touch the gap data; widening is rejected.
TEST_F(SelectTiling, select_simt_view_row_gap)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    SelectViewTensors tensors(0, 0, 0, gert::Stride{256, 128, 1});
    auto bundle = BuildSelectViewContext(tensors, compileInfo);
    auto* context = bundle.context;
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->InputIsView(1));
    ASSERT_EQ((*context->GetInputStride(1))[0], 256);
    ASSERT_EQ((*context->GetInputStride(1))[2], 1);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), SELECT_FLOAT_BROADCAST_TILING_KEY);
}

// x1 is a view with last-axis stride 1 but an outer-axis stride that skips elements
// (float32, Stride{129,128,1}): not contiguous, so widening to int64 is rejected.
TEST_F(SelectTiling, select_simt_view_outer_stride_misaligned)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::Tensor condTensor(gert::StorageShape{{64, 1, 1}, {64, 1, 1}},
                            gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()), ge::DT_BOOL);
    gert::TensorV2 x1Tensor(gert::StorageShape{{64, 1, 128}, {64, 1, 128}},
                            {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                            ge::DT_FLOAT, nullptr, nullptr, gert::Stride{129, 128, 1}, 0);
    gert::TensorV2 x2Tensor(gert::StorageShape{{64, 1, 128}, {64, 1, 128}},
                            {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                            ge::DT_FLOAT, nullptr, nullptr, gert::Stride{129, 128, 1}, 0);
    gert::TensorV2 yTensor(gert::StorageShape{{64, 1, 128}, {64, 1, 128}},
                           {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                           ge::DT_FLOAT, nullptr, nullptr, gert::Stride{129, 128, 1}, 0);
    TilingContextBundle bundle;
    bundle.platformInfo = std::make_unique<fe::PlatFormInfos>();
    bundle.platformInfo->Init();
    bundle.tilingData = gert::TilingData::CreateCap(4096);
    bundle.workspace = gert::ContinuousVector::Create<size_t>(4096);
    std::vector<gert::Tensor*> inputs = {&condTensor, reinterpret_cast<gert::Tensor*>(&x1Tensor),
                                         reinterpret_cast<gert::Tensor*>(&x2Tensor)};
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(&yTensor)};
    bundle.holder = gert::TilingContextFaker()
                        .SetOpType("Select")
                        .NodeIoNum(3, 1)
                        .IrInstanceNum({1, 1, 1}, {1})
                        .InputTensors(inputs)
                        .OutputTensors(outputs)
                        .CompileInfo(&compileInfo)
                        .PlatformInfo(reinterpret_cast<char*>(bundle.platformInfo.get()))
                        .TilingData(bundle.tilingData.get())
                        .Workspace(reinterpret_cast<gert::ContinuousVector*>(bundle.workspace.get()))
                        .Build();
    bundle.context = bundle.holder.GetContext();
    ASSERT_NE(bundle.context, nullptr);
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "245760"}};
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::map<std::string, std::string> intrinsics;
    bundle.context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    bundle.context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    bundle.context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ASSERT_TRUE(bundle.context->InputIsView(1));
    ASSERT_EQ(bundle.context->GetInputOffset(1), 0);
    ASSERT_EQ((*bundle.context->GetInputStride(1))[2], 1);
    ASSERT_EQ((*bundle.context->GetInputStride(1))[0], 129);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), SELECT_FLOAT_BROADCAST_TILING_KEY);
}

// x1 is a fully contiguous view whose outer-axis stride (45) is not a multiple of 2 elements (float32,
// shape [64,4,45], Stride{180,45,1}): flat addressing stays aligned via the base offset, so widening is kept.
TEST_F(SelectTiling, select_simt_view_contiguous_outer_stride_odd)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::Tensor condTensor(gert::StorageShape{{64, 1, 1}, {64, 1, 1}},
                            gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()), ge::DT_BOOL);
    gert::TensorV2 x1Tensor(gert::StorageShape{{64, 4, 45}, {64, 4, 45}},
                            {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                            ge::DT_FLOAT, nullptr, nullptr, gert::Stride{180, 45, 1}, 0);
    gert::TensorV2 x2Tensor(gert::StorageShape{{64, 4, 45}, {64, 4, 45}},
                            {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                            ge::DT_FLOAT, nullptr, nullptr, gert::Stride{180, 45, 1}, 0);
    gert::TensorV2 yTensor(gert::StorageShape{{64, 4, 45}, {64, 4, 45}},
                           {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                           ge::DT_FLOAT, nullptr, nullptr, gert::Stride{180, 45, 1}, 0);
    TilingContextBundle bundle;
    bundle.platformInfo = std::make_unique<fe::PlatFormInfos>();
    bundle.platformInfo->Init();
    bundle.tilingData = gert::TilingData::CreateCap(4096);
    bundle.workspace = gert::ContinuousVector::Create<size_t>(4096);
    std::vector<gert::Tensor*> inputs = {&condTensor, reinterpret_cast<gert::Tensor*>(&x1Tensor),
                                         reinterpret_cast<gert::Tensor*>(&x2Tensor)};
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(&yTensor)};
    bundle.holder = gert::TilingContextFaker()
                        .SetOpType("Select")
                        .NodeIoNum(3, 1)
                        .IrInstanceNum({1, 1, 1}, {1})
                        .InputTensors(inputs)
                        .OutputTensors(outputs)
                        .CompileInfo(&compileInfo)
                        .PlatformInfo(reinterpret_cast<char*>(bundle.platformInfo.get()))
                        .TilingData(bundle.tilingData.get())
                        .Workspace(reinterpret_cast<gert::ContinuousVector*>(bundle.workspace.get()))
                        .Build();
    bundle.context = bundle.holder.GetContext();
    ASSERT_NE(bundle.context, nullptr);
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "245760"}};
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::map<std::string, std::string> intrinsics;
    bundle.context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    bundle.context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    bundle.context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ASSERT_TRUE(bundle.context->InputIsView(1));
    ASSERT_EQ((*bundle.context->GetInputStride(1))[2], 1);
    ASSERT_EQ((*bundle.context->GetInputStride(1))[1], 45);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), SELECT_SIMT_TILING_KEY);
}

// Origin shape may differ from storage shape, so contiguity is judged on the storage shape: x1/x2/y storage
// [64,1,128] with Stride{128,128,1} is contiguous while the origin shape is [1,64,1,128]; widening is kept.
TEST_F(SelectTiling, select_simt_view_origin_ne_storage_contiguous)
{
    optiling::SelectCompileInfo compileInfo = {64, 245760};
    gert::Tensor condTensor(gert::StorageShape{{64, 1, 1}, {64, 1, 1}},
                            gert::StorageFormat(ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()), ge::DT_BOOL);
    gert::TensorV2 x1Tensor(gert::StorageShape{{1, 64, 1, 128}, {64, 1, 128}},
                            {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                            ge::DT_FLOAT, nullptr, nullptr, gert::Stride{128, 128, 1}, 0);
    gert::TensorV2 x2Tensor(gert::StorageShape{{1, 64, 1, 128}, {64, 1, 128}},
                            {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                            ge::DT_FLOAT, nullptr, nullptr, gert::Stride{128, 128, 1}, 0);
    gert::TensorV2 yTensor(gert::StorageShape{{1, 64, 1, 128}, {64, 1, 128}},
                           {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, gert::TensorPlacement::kOnHost,
                           ge::DT_FLOAT, nullptr, nullptr, gert::Stride{128, 128, 1}, 0);
    TilingContextBundle bundle;
    bundle.platformInfo = std::make_unique<fe::PlatFormInfos>();
    bundle.platformInfo->Init();
    bundle.tilingData = gert::TilingData::CreateCap(4096);
    bundle.workspace = gert::ContinuousVector::Create<size_t>(4096);
    std::vector<gert::Tensor*> inputs = {&condTensor, reinterpret_cast<gert::Tensor*>(&x1Tensor),
                                         reinterpret_cast<gert::Tensor*>(&x2Tensor)};
    std::vector<gert::Tensor*> outputs = {reinterpret_cast<gert::Tensor*>(&yTensor)};
    bundle.holder = gert::TilingContextFaker()
                        .SetOpType("Select")
                        .NodeIoNum(3, 1)
                        .IrInstanceNum({1, 1, 1}, {1})
                        .InputTensors(inputs)
                        .OutputTensors(outputs)
                        .CompileInfo(&compileInfo)
                        .PlatformInfo(reinterpret_cast<char*>(bundle.platformInfo.get()))
                        .TilingData(bundle.tilingData.get())
                        .Workspace(reinterpret_cast<gert::ContinuousVector*>(bundle.workspace.get()))
                        .Build();
    bundle.context = bundle.holder.GetContext();
    ASSERT_NE(bundle.context, nullptr);
    std::map<std::string, std::string> socInfos = {{"ai_core_cnt", "64"}, {"core_type_list", "AICore"}};
    std::map<std::string, std::string> aicoreSpec = {{"ub_size", "245760"}};
    std::map<std::string, std::string> versionInfos = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    std::map<std::string, std::string> intrinsics;
    bundle.context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    bundle.context->GetPlatformInfo()->SetPlatformRes("version", versionInfos);
    bundle.context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    bundle.context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ASSERT_TRUE(bundle.context->InputIsView(1));
    ASSERT_EQ(bundle.context->GetInputOffset(1), 0);
    ASSERT_EQ(bundle.context->GetInputShape(1)->GetShape().GetDimNum(), 4u);
    ASSERT_EQ(bundle.context->GetInputShape(1)->GetStorageShape().GetDimNum(), 3u);
    ASSERT_EQ((*bundle.context->GetInputStride(1)).GetDimNum(), 3u);

    ASSERT_EQ(RunSelectTiling(bundle), ge::GRAPH_SUCCESS);
    EXPECT_EQ(bundle.context->GetTilingKey(), SELECT_SIMT_TILING_KEY);
}
