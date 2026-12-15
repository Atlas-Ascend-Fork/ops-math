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
 * \brief Tiling UT for CdistGrad on arch35 (ascend950 / ascend960).
 *
 * 覆盖重心是错误码整改后的失败出口：不支持的 dtype 与 rank < 2 的输入必须返回 GRAPH_FAILED
 * （而不是被 DAG 分派吞掉后误报 dtype），合法的 float32/float16/bfloat16 输入仍需 tiling 成功。
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"

using namespace std;
using namespace ge;

namespace {
// 与 op_host/arch35/cdist_grad_tiling_arch35.cpp 中的 CdistGradCompileInfo 保持相同布局
// （struct CdistGradCompileInfo { ReduceOpCompileInfo opInfo; }，opInfo 为 5 个 uint64_t）。
struct CdistGradCompileInfoForUt {
    uint64_t vectorCoreNum = 48;  // AI vector core 数
    uint64_t ubSize = 196608;     // 192 KB unified buffer
    uint64_t cacheLineSize = 512; // cache line，单位 bytes
    uint64_t ubBlockSize = 32;    // UB block，单位 bytes
    uint64_t vRegSize = 256;      // vector register，单位 bytes
};
} // namespace

class CdistGradTilingArch35 : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "CdistGradTilingArch35 SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "CdistGradTilingArch35 TearDown" << std::endl; }
};

// float32 常规输入（rank 2）应正常完成 tiling 并给出 tilingKey 与 blockDim
TEST_F(CdistGradTilingArch35, cdist_grad_tiling_float32_p2_success)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_FLOAT, ge::FORMAT_ND},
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

// float16 输入同样应命中 2 字节 DAG，tiling 成功
TEST_F(CdistGradTilingArch35, cdist_grad_tiling_float16_pinf_success)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
            {{{4, 8}, {4, 8}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            {{{4, 8, 16}, {4, 8, 16}}, ge::DT_FLOAT16, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(-1.0f)),
        },
        &compileInfo);

    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(tilingContextPara, tilingInfo));
    EXPECT_NE(tilingInfo.tilingKey, 0UL);
    EXPECT_GT(tilingInfo.blockNum, 0UL);
}

// double（8 字节）没有对应 DAG，必须在 tiling 阶段失败并给出 dtype 类错误，而不是产生错误的 tiling
TEST_F(CdistGradTilingArch35, cdist_grad_tiling_unsupported_dtype_double_failed)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_DOUBLE, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(2.0f)),
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// DT_INT32 与 float32 同为 4 字节，整改前按元素字节数的门禁会放行并落入 float DAG，
// 这里回归"按显式 dtype 白名单拒绝"的行为。
TEST_F(CdistGradTilingArch35, cdist_grad_tiling_unsupported_dtype_int32_failed)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
            {{{8}, {8}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            {{{8, 16}, {8, 16}}, ge::DT_INT32, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(2.0f)),
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}

// rank 小于 2 的 grad 不满足 CdistGrad 的输入约束，应在参数校验出口失败
TEST_F(CdistGradTilingArch35, cdist_grad_tiling_rank_too_small_failed)
{
    CdistGradCompileInfoForUt compileInfo;

    gert::TilingContextPara tilingContextPara(
        "CdistGrad",
        {
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
            {{{1}, {1}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            {{{16}, {16}}, ge::DT_FLOAT, ge::FORMAT_ND},
        },
        {
            gert::TilingContextPara::OpAttr("p", Ops::Math::AnyValue::CreateFrom<float>(2.0f)),
        },
        &compileInfo);

    ExecuteTestCase(tilingContextPara, ge::GRAPH_FAILED);
}
