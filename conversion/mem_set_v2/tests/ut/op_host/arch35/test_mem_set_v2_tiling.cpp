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
 * \file test_mem_set_v2_tiling.cpp
 * \brief
 */

#include <iostream>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "../../../../op_host/arch35/mem_set_v2_tiling_arch35.h"

using namespace std;

class MemSetV2Tiling : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "MemSetV2Tiling SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "MemSetV2Tiling TearDown" << std::endl; }
};
struct MemSetV2CompileInfo {
    uint32_t coreNum = 0;
    uint64_t ubSize = 0;
};

TEST_F(MemSetV2Tiling, test_tiling_float_case)
{
    MemSetV2CompileInfo compileInfo = {40, 65536};
    gert::TilingContextPara tilingContextPara(
        "MemSetV2",
        {
            {{{1500, 512, 1}, {1500, 512, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1500, 1, 128}, {1500, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {{{{1500, 512, 128}, {1500, 512, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{1500, 512, 128}, {1500, 512, 128}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {gert::TilingContextPara::OpAttr("values_int", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::TilingContextPara::OpAttr("values_float", Ops::Math::AnyValue::CreateFrom<float>(0.0f))},
        &compileInfo);
    uint64_t expectTilingKey = 10002;
    string expectTilingData = "64 262144 1 0 0 0 0 0 94742683582464 47 0 57344 0 0 0 ";
    std::vector<size_t> expectWorkspaces = {16777216};
    ExecuteTestCase(tilingContextPara, ge::GRAPH_SUCCESS, expectTilingKey, expectWorkspaces);
}
namespace {
// TilingContext::GetPlatformInfo() 从第 (输入数+输出数+1) 个输入项取指针。这里只把该项置空，
// 构造 platformInfo 为空的场景。保存输入项的接口 MutableInput 位于受保护基类 KernelContext 中，
// 按成员指针的访问规则，通过派生类的静态成员取得该接口，不做内存重解释。
struct TilingContextAccessor : gert::TilingContext {
    static gert::Chain* InputOf(gert::TilingContext* context, size_t index)
    {
        using Func = gert::Chain* (gert::TilingContext::*)(size_t) const;
        const Func func = &TilingContextAccessor::MutableInput;
        return (context->*func)(index);
    }
};

void SetPlatformInfoNull(gert::TilingContext* context)
{
    auto* computeNodeInfo = context->GetComputeNodeInfo();
    ASSERT_NE(computeNodeInfo, nullptr);
    const size_t index = computeNodeInfo->GetInputsNum() + computeNodeInfo->GetOutputsNum();
    auto* platformInfoValue = TilingContextAccessor::InputOf(context, index + 1);
    ASSERT_NE(platformInfoValue, nullptr);
    platformInfoValue->GetValue<fe::PlatFormInfos*>() = nullptr;
}
} // namespace

TEST_F(MemSetV2Tiling, test_tiling_null_platform_info_case)
{
    // 平台信息为空时 tiling 应直接返回失败，不得把空指针传入平台对象导致进程崩溃
    MemSetV2CompileInfo compileInfo = {40, 65536};
    gert::TilingContextPara tilingContextPara(
        "MemSetV2",
        {
            {{{1500, 512, 1}, {1500, 512, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1500, 1, 128}, {1500, 1, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{1500, 512, 128}, {1500, 512, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1500, 512, 128}, {1500, 512, 128}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {gert::TilingContextPara::OpAttr("values_int", Ops::Math::AnyValue::CreateFrom<int64_t>(0)),
         gert::TilingContextPara::OpAttr("values_float", Ops::Math::AnyValue::CreateFrom<float>(0.0f))},
        &compileInfo);
    auto bundle = BuildTilingContext(tilingContextPara);
    SetPlatformInfoNull(bundle.context);
    ASSERT_EQ(bundle.context->GetPlatformInfo(), nullptr);

    EXPECT_EQ(RunTiling(bundle, tilingContextPara), ge::GRAPH_FAILED);
}
