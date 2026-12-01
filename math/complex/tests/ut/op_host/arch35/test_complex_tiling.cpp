/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstring>
#include <map>
#include <string>
#include <gtest/gtest.h>
#include "platform/platform_infos_def.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/complex_tiling_arch35.h"
#include "../../../../op_kernel/arch35/complex_struct.h"

namespace {
class ComplexTilingTest : public testing::Test {
protected:
    gert::TilingContextPara MakeContext(const gert::StorageShape& real, const gert::StorageShape& imag,
                                        const gert::StorageShape& out, ge::DataType inputDtype = ge::DT_FLOAT,
                                        ge::DataType outputDtype = ge::DT_COMPLEX64)
    {
        return {"Complex",
                {{real, inputDtype, ge::FORMAT_ND}, {imag, inputDtype, ge::FORMAT_ND}},
                {{out, outputDtype, ge::FORMAT_ND}},
                &compileInfo_};
    }

    TilingContextBundle MakeNonEmptyContext(const gert::TilingContextPara& para)
    {
        auto bundle = BuildTilingContext(para);
        // Nonempty broadcast tiling reads the AIV count and UB size from the mock platform.
        std::map<std::string, std::string> soc = {{"ai_core_cnt", std::to_string(compileInfo_.coreNum)},
                                                  {"vector_core_cnt", std::to_string(compileInfo_.coreNum)},
                                                  {"core_type_list", "AICore"}};
        std::map<std::string, std::string> spec = {{"ub_size", std::to_string(compileInfo_.ubSize)}};
        bundle.platformInfo->SetPlatformRes("SoCInfo", soc);
        bundle.platformInfo->SetPlatformRes("AICoreSpec", spec);
        bundle.platformInfo->SetCoreNumByCoreType("AICore");
        return bundle;
    }

    void CheckEmptyTiling(const gert::TilingContextPara& para)
    {
        TilingInfo info;
        ASSERT_TRUE(ExecuteTiling(para, info));
        const uint64_t emptyKey = GET_TPL_TILING_KEY(COMPLEX_TPL_SCH_MODE_EMPTY);
        EXPECT_EQ(static_cast<uint64_t>(info.tilingKey), emptyKey);
        EXPECT_EQ(info.blockNum, 1U);
        EXPECT_EQ(info.workspaceSizes, std::vector<int64_t>{0});
        ComplexEmptyTilingData data{};
        ASSERT_EQ(info.tilingDataSize, sizeof(data));
        std::memcpy(&data, info.tilingData.get(), sizeof(data));
        EXPECT_EQ(data.numel, 0);
    }

private:
    optiling::ComplexCompileInfo compileInfo_ = {64, 245760};
};

TEST_F(ComplexTilingTest, empty_vector)
{
    const gert::StorageShape empty = {{0}, {0}};
    CheckEmptyTiling(MakeContext(empty, empty, empty));
}

TEST_F(ComplexTilingTest, multiple_zero_dimensions)
{
    const gert::StorageShape empty = {{0, 0}, {0, 0}};
    CheckEmptyTiling(MakeContext(empty, empty, empty, ge::DT_FLOAT16, ge::DT_COMPLEX32));
}

TEST_F(ComplexTilingTest, empty_tensor_broadcast)
{
    const gert::StorageShape empty = {{2, 0, 3}, {2, 0, 3}};
    CheckEmptyTiling(MakeContext(empty, {{1, 1, 3}, {1, 1, 3}}, empty));
}

TEST_F(ComplexTilingTest, scalar_broadcast_to_empty)
{
    const gert::StorageShape empty = {{2, 0, 3}, {2, 0, 3}};
    CheckEmptyTiling(MakeContext({{}, {}}, empty, empty));
}

TEST_F(ComplexTilingTest, empty_output_view_with_nonempty_storage)
{
    const gert::StorageShape empty = {{0}, {0}};
    const gert::StorageShape emptyView = {{0}, {8}};
    const auto para = MakeContext(empty, {{1}, {1}}, emptyView);
    gert::TensorV2 out(emptyView, {ge::FORMAT_ND, ge::FORMAT_ND, gert::ExpandDimsType()}, ge::DT_COMPLEX64);
    auto bundle = BuildTilingContext(para);
    // The builder takes Tensor pointers; TensorV2 embeds Tensor as its first member.
    auto holder = gert::TilingContextFaker()
                      .SetOpType("Complex")
                      .NodeIoNum(2, 1)
                      .InputTensors({bundle.inputTensors[0].get(), bundle.inputTensors[1].get()})
                      .OutputTensors({reinterpret_cast<gert::Tensor*>(&out)})
                      .CompileInfo(para.compileInfo_)
                      .PlatformInfo(bundle.platformInfo.get())
                      .TilingData(bundle.tilingData.get())
                      .Workspace(reinterpret_cast<gert::ContinuousVector*>(bundle.workspace.get()))
                      .Build();
    auto* context = holder.GetContext();
    ASSERT_NE(context, nullptr);
    ASSERT_TRUE(context->OutputIsView(0));
    bundle.context = context;
    ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
    EXPECT_EQ(context->GetTilingKey(), GET_TPL_TILING_KEY(COMPLEX_TPL_SCH_MODE_EMPTY));
    EXPECT_EQ(context->GetBlockDim(), 1U);
}

TEST_F(ComplexTilingTest, unresolved_dimension_with_zero_fails)
{
    const gert::StorageShape unresolved = {{0, -1, 3}, {0, -1, 3}};
    const auto para = MakeContext(unresolved, unresolved, unresolved);
    ExecuteTestCaseForEle(para, ge::GRAPH_FAILED, false, 0, false, "", {});
}

TEST_F(ComplexTilingTest, incompatible_empty_broadcast_fails)
{
    const gert::StorageShape empty = {{2, 0, 3}, {2, 0, 3}};
    const auto para = MakeContext(empty, {{2, 2, 3}, {2, 2, 3}}, empty);
    ExecuteTestCaseForEle(para, ge::GRAPH_FAILED, false, 0, false, "", {});
}

TEST_F(ComplexTilingTest, incompatible_empty_dtypes_fail)
{
    const gert::StorageShape empty = {{0}, {0}};
    const auto para = MakeContext(empty, empty, empty, ge::DT_FLOAT, ge::DT_COMPLEX32);
    ExecuteTestCaseForEle(para, ge::GRAPH_FAILED, false, 0, false, "", {});
}
TEST_F(ComplexTilingTest, nonempty_broadcast_uses_compute_tiling)
{
    const auto para = MakeContext({{8}, {8}}, {{1}, {1}}, {{8}, {8}});
    auto bundle = MakeNonEmptyContext(para);
    ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
    EXPECT_NE(bundle.context->GetTilingKey(), GET_TPL_TILING_KEY(COMPLEX_TPL_SCH_MODE_EMPTY));
    EXPECT_GT(bundle.context->GetBlockDim(), 0U);
}

TEST_F(ComplexTilingTest, incompatible_nonempty_dtypes_fail)
{
    const gert::StorageShape shape = {{8}, {8}};
    const auto wrongPair = MakeContext(shape, shape, shape, ge::DT_FLOAT, ge::DT_COMPLEX32);
    auto pairBundle = MakeNonEmptyContext(wrongPair);
    EXPECT_EQ(RunTiling(pairBundle, wrongPair), ge::GRAPH_FAILED);

    auto mixedInputs = MakeContext(shape, shape, shape);
    mixedInputs.inputTensorDesc_[1].dtype_ = ge::DT_FLOAT16;
    auto mixedBundle = MakeNonEmptyContext(mixedInputs);
    EXPECT_EQ(RunTiling(mixedBundle, mixedInputs), ge::GRAPH_FAILED);
}

TEST_F(ComplexTilingTest, nonempty_output_must_match_broadcast)
{
    const gert::StorageShape input = {{1, 3}, {1, 3}};
    const auto para = MakeContext(input, input, {{2, 3}, {2, 3}});
    auto bundle = MakeNonEmptyContext(para);
    EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
}

TEST_F(ComplexTilingTest, input_rank_above_eight_fails)
{
    const gert::StorageShape shape = {{1, 1, 1, 1, 1, 1, 1, 1, 2}, {1, 1, 1, 1, 1, 1, 1, 1, 2}};
    const auto para = MakeContext(shape, shape, shape);
    auto bundle = MakeNonEmptyContext(para);
    EXPECT_EQ(RunTiling(bundle, para), ge::GRAPH_FAILED);
}
} // namespace
