/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <map>
#include <memory>
#include <gtest/gtest.h>

#include "any_value.h"
#include "base/context_builder/op_tiling_parse_context_builder.h"
#include "base/registry/op_impl_space_registry_v2.h"
#include "platform/platform_infos_def.h"
#include "infershape_case_executor.h"
#include "infershape_context_faker.h"

namespace {
constexpr int64_t kXDim0 = 2;
constexpr int64_t kXDim1 = 3;
constexpr int64_t kXDim2 = 4;

gert::InfershapeContextPara BuildContext(const std::vector<int64_t>& perm, const std::vector<int64_t>& shape,
                                         bool transposeFirst)
{
    return gert::InfershapeContextPara(
        "ConfusionTransposeD",
        {
            {{{kXDim0, kXDim1, kXDim2}, {kXDim0, kXDim1, kXDim2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"perm", Ops::Math::AnyValue::CreateFrom(perm)},
            {"shape", Ops::Math::AnyValue::CreateFrom(shape)},
            {"transpose_first", Ops::Math::AnyValue::CreateFrom(transposeFirst)},
        });
}
} // namespace

TEST(ConfusionTransposeDInferShapeTest, transpose_first_true_uses_shape_attr)
{
    auto context = BuildContext({0, 1, 2}, {4, 3, 2}, true);
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{4, 3, 2}});
}

TEST(ConfusionTransposeDInferShapeTest, transpose_first_false_applies_perm_to_shape_attr)
{
    auto context = BuildContext({0, 2, 1}, {4, 3, 2}, false);
    ExecuteTestCase(context, ge::GRAPH_SUCCESS, {{4, 2, 3}});
}

TEST(ConfusionTransposeDInferShapeTest, transpose_first_false_perm_size_mismatch_failed)
{
    auto context = BuildContext({0, 1}, {4, 3, 2}, false);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ConfusionTransposeDInferShapeTest, transpose_first_false_perm_out_of_range_failed)
{
    auto context = BuildContext({0, 1, 3}, {4, 3, 2}, false);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ConfusionTransposeDInferShapeTest, transpose_first_false_perm_negative_failed)
{
    auto context = BuildContext({0, -1, 1}, {4, 3, 2}, false);
    ExecuteTestCase(context, ge::GRAPH_FAILED);
}

TEST(ConfusionTransposeDInferShapeTest, unknown_rank_input_passed_through)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ConfusionTransposeD",
        {
            {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {"perm", Ops::Math::AnyValue::CreateFrom(std::vector<int64_t>{0, 1, 2})},
            {"shape", Ops::Math::AnyValue::CreateFrom(std::vector<int64_t>{4, 3, 2})},
            {"transpose_first", Ops::Math::AnyValue::CreateFrom(false)},
        });
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, {{-2}});
}

TEST(ConfusionTransposeDTilingParseTest, parse_propagates_invalid_platform_resources)
{
    auto registry = gert::DefaultOpImplSpaceRegistryV2::GetInstance().GetSpaceRegistry();
    ASSERT_NE(registry, nullptr);
    const auto* impl = registry->GetOpImpl("ConfusionTransposeD");
    ASSERT_NE(impl, nullptr);
    if (impl->tiling == nullptr && impl->tiling_parse == nullptr) {
        GTEST_SKIP() << "ConfusionTransposeD has no tiling implementation for this target";
    }
    ASSERT_NE(impl->tiling_parse, nullptr);
    ASSERT_NE(impl->compile_info_creator, nullptr);
    ASSERT_NE(impl->compile_info_deleter, nullptr);
    std::unique_ptr<void, decltype(impl->compile_info_deleter)> compileInfo(impl->compile_info_creator(),
                                                                            impl->compile_info_deleter);
    ASSERT_NE(compileInfo.get(), nullptr);
    fe::PlatFormInfos platform;
    ASSERT_TRUE(platform.Init());
    std::map<std::string, std::string> soc{{"ai_core_cnt", "8"}, {"core_type_list", "AICore"}};
    platform.SetPlatformRes("SoCInfo", soc);
    platform.SetCoreNumByCoreType("AICore");
    for (const auto ubSize : {"262144", "0"}) {
        std::map<std::string, std::string> spec{{"ub_size", ubSize}};
        platform.SetPlatformRes("AICoreSpec", spec);
        gert::OpTilingParseContextBuilder builder;
        builder.OpType("ConfusionTransposeD").OpName("ConfusionTransposeD").IONum(1, 1);
        builder.InputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.OutputTensorDesc(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND);
        builder.CompiledInfo(compileInfo.get()).CompiledJson("{}").PlatformInfo(&platform);
        auto holder = builder.Build();
        ASSERT_NE(holder.GetContext(), nullptr);
        EXPECT_EQ(impl->tiling_parse(reinterpret_cast<gert::KernelContext*>(holder.GetContext())),
                  std::string(ubSize) == "0" ? ge::GRAPH_FAILED : ge::GRAPH_SUCCESS);
    }
}
