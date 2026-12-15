/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_cdist_grad_tiling.cpp
 * \brief Tiling UT for CdistGrad on arch22 (ascend910b / ascend910_93).
 *
 * arch22 的 tiling 从 platform 取 coreNum/ubSize，并自行解析 grad 的 3 维以上形状；
 * 本用例覆盖正常输入的 tiling 成功路径与 rank 不足时的参数失败路径。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

namespace {
// arch22 的 CdistGradCompileInfo 是空结构体，tiling 不读 compileInfo，仅需传一个非空指针。
struct CdistGradCompileInfoForUt {
    uint32_t reserved = 0;
};
} // namespace

class CdistGradTilingArch22 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CdistGradTilingArch22 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CdistGradTilingArch22 TearDown" << std::endl; }
};

// ST 用例中的合法输入形状：grad[1,7,9] / x1[1,7,1] / x2[1,9,1] / cdist[1,7] -> y[1,7,1]
TEST_F(CdistGradTilingArch22, cdist_grad_tiling_float16_p2_success)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{1, 7, 9}, {1, 7, 9}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 7, 1}, {1, 7, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 9, 1}, {1, 9, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{1, 7}, {1, 7}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{1, 7, 1}, {1, 7, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(2.0f)),
        },
        &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_NE(tilingInfo.tilingKey, 0UL);
    EXPECT_GT(tilingInfo.blockNum, 0UL);
    EXPECT_GT(tilingInfo.tilingDataSize, 0UL);
}

// p 取非 2 的一般值，走 PGeneral 分支，仍应 tiling 成功
TEST_F(CdistGradTilingArch22, cdist_grad_tiling_float32_pgeneral_success)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{2, 5, 7}, {2, 5, 7}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 5, 1}, {2, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 7, 1}, {2, 7, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{2, 5}, {2, 5}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{2, 5, 1}, {2, 5, 1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(1.5f)),
        },
        &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_NE(tilingInfo.tilingKey, 0UL);
    EXPECT_GT(tilingInfo.blockNum, 0UL);
}

// arch22 要求 grad 至少 3 维，rank 为 2 时应在参数校验出口失败
TEST_F(CdistGradTilingArch22, cdist_grad_tiling_rank_too_small_failed)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{7, 9}, {7, 9}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7, 1}, {7, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{9, 1}, {9, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{7}, {7}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{7, 1}, {7, 1}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(2.0f)),
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
