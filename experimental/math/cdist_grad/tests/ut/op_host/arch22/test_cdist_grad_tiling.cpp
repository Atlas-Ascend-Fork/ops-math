/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <limits>
#include <gtest/gtest.h>
#include "tiling_case_executor.h"
#include "../../../../op_kernel/common/cdist_grad_tiling_data.h"

namespace {
struct CdistGradCompileInfo {};

gert::TilingContextPara MakeContext(float p, CdistGradCompileInfo& compileInfo)
{
    return gert::TilingContextPara("CdistGrad",
                                   {{{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{2, 8}, {2, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{3, 8}, {3, 8}}, ge::DT_FLOAT, ge::FORMAT_ND},
                                    {{{2, 3}, {2, 3}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{{{2, 8}, {2, 8}}, ge::DT_FLOAT, ge::FORMAT_ND}},
                                   {{"p", Ops::Math::AnyValue::CreateFrom<float>(p)}}, &compileInfo);
}

TEST(ExperimentalCdistGradTiling, RejectsInvalidP)
{
    CdistGradCompileInfo compileInfo;
    for (float p : {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity(), -2.5f, -1.000002f,
                    -0.999998f}) {
        SCOPED_TRACE(p);
        ExecuteTestCase(MakeContext(p, compileInfo), ge::GRAPH_FAILED);
    }
}

TEST(ExperimentalCdistGradTiling, SelectsNormMode)
{
    CdistGradCompileInfo compileInfo;
    struct NormCase {
        float p;
        int64_t mode;
    };
    const NormCase cases[] = {{1.0f, 0},  {2.0f, 1},        {std::numeric_limits<float>::infinity(), 2},
                              {-1.0f, 2}, {-1.0000002f, 2}, {-0.9999998f, 2},
                              {0.0f, 3},  {1.5f, 3}};
    for (const auto& test : cases) {
        SCOPED_TRACE(test.p);
        auto para = MakeContext(test.p, compileInfo);
        auto bundle = BuildTilingContext(para);
        ASSERT_EQ(RunTiling(bundle, para), ge::GRAPH_SUCCESS);
        const auto* data = bundle.context->GetTilingData<CdistGradTilingData>();
        ASSERT_NE(data, nullptr);
        EXPECT_EQ(data->pModeInt, test.mode);
        const float expectedP = test.mode == 2 ? std::numeric_limits<float>::infinity() : test.p;
        EXPECT_EQ(data->pValueF, expectedP);
    }
}
} // namespace
