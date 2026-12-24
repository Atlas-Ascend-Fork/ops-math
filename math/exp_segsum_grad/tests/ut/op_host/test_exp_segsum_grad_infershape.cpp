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
 * \file test_exp_segsum_grad_infershape.cpp
 * \brief ExpSegsumGrad InferShape UT
 */

#include <iostream>
#include <vector>
#include <gtest/gtest.h>
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

namespace {
constexpr int64_t EXP_SEGSUM_GRAD_4D_BATCH = 1;
constexpr int64_t EXP_SEGSUM_GRAD_4D_HEAD = 2;
constexpr int64_t EXP_SEGSUM_GRAD_4D_SEQ = 3;
constexpr int64_t EXP_SEGSUM_GRAD_4D_HIDDEN = 3;
constexpr int64_t EXP_SEGSUM_GRAD_5D_BATCH = 2;
constexpr int64_t EXP_SEGSUM_GRAD_5D_HEAD = 1;
constexpr int64_t EXP_SEGSUM_GRAD_5D_SEQ = 3;
constexpr int64_t EXP_SEGSUM_GRAD_5D_HIDDEN = 4;
constexpr int64_t EXP_SEGSUM_GRAD_5D_TAIL = 4;
constexpr int64_t EXP_SEGSUM_GRAD_RANK1_DIM = 8;
constexpr int64_t EXP_SEGSUM_GRAD_UNKNOWN_DIM = -2;
} // namespace

class ExpSegsumGradInfershape : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "ExpSegsumGradInfershape SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "ExpSegsumGradInfershape TearDown" << std::endl; }
};

TEST_F(ExpSegsumGradInfershape, infershape_4d_fp32)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ExpSegsumGrad",
        {{{{EXP_SEGSUM_GRAD_4D_BATCH, EXP_SEGSUM_GRAD_4D_HEAD, EXP_SEGSUM_GRAD_4D_SEQ, EXP_SEGSUM_GRAD_4D_HIDDEN},
           {EXP_SEGSUM_GRAD_4D_BATCH, EXP_SEGSUM_GRAD_4D_HEAD, EXP_SEGSUM_GRAD_4D_SEQ, EXP_SEGSUM_GRAD_4D_HIDDEN}},
          ge::DT_FLOAT,
          ge::FORMAT_ND},
         {{{EXP_SEGSUM_GRAD_4D_BATCH, EXP_SEGSUM_GRAD_4D_HEAD, EXP_SEGSUM_GRAD_4D_SEQ, EXP_SEGSUM_GRAD_4D_HIDDEN},
           {EXP_SEGSUM_GRAD_4D_BATCH, EXP_SEGSUM_GRAD_4D_HEAD, EXP_SEGSUM_GRAD_4D_SEQ, EXP_SEGSUM_GRAD_4D_HIDDEN}},
          ge::DT_FLOAT,
          ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {EXP_SEGSUM_GRAD_4D_BATCH, EXP_SEGSUM_GRAD_4D_HEAD, EXP_SEGSUM_GRAD_4D_SEQ}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ExpSegsumGradInfershape, infershape_5d_fp16)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ExpSegsumGrad",
        {{{{EXP_SEGSUM_GRAD_5D_BATCH, EXP_SEGSUM_GRAD_5D_HEAD, EXP_SEGSUM_GRAD_5D_SEQ, EXP_SEGSUM_GRAD_5D_HIDDEN,
            EXP_SEGSUM_GRAD_5D_TAIL},
           {EXP_SEGSUM_GRAD_5D_BATCH, EXP_SEGSUM_GRAD_5D_HEAD, EXP_SEGSUM_GRAD_5D_SEQ, EXP_SEGSUM_GRAD_5D_HIDDEN,
            EXP_SEGSUM_GRAD_5D_TAIL}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND},
         {{{EXP_SEGSUM_GRAD_5D_BATCH, EXP_SEGSUM_GRAD_5D_HEAD, EXP_SEGSUM_GRAD_5D_SEQ, EXP_SEGSUM_GRAD_5D_HIDDEN,
            EXP_SEGSUM_GRAD_5D_TAIL},
           {EXP_SEGSUM_GRAD_5D_BATCH, EXP_SEGSUM_GRAD_5D_HEAD, EXP_SEGSUM_GRAD_5D_SEQ, EXP_SEGSUM_GRAD_5D_HIDDEN,
            EXP_SEGSUM_GRAD_5D_TAIL}},
          ge::DT_FLOAT16,
          ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {
        {EXP_SEGSUM_GRAD_5D_BATCH, EXP_SEGSUM_GRAD_5D_HEAD, EXP_SEGSUM_GRAD_5D_SEQ, EXP_SEGSUM_GRAD_5D_HIDDEN}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ExpSegsumGradInfershape, infershape_unknown_rank)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ExpSegsumGrad",
        {{{{EXP_SEGSUM_GRAD_UNKNOWN_DIM}, {EXP_SEGSUM_GRAD_UNKNOWN_DIM}}, ge::DT_BF16, ge::FORMAT_ND},
         {{{EXP_SEGSUM_GRAD_UNKNOWN_DIM}, {EXP_SEGSUM_GRAD_UNKNOWN_DIM}}, ge::DT_BF16, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_BF16, ge::FORMAT_ND}});
    std::vector<std::vector<int64_t>> expectOutputShape = {{EXP_SEGSUM_GRAD_UNKNOWN_DIM}};
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_SUCCESS, expectOutputShape);
}

TEST_F(ExpSegsumGradInfershape, infershape_rank_one_invalid)
{
    gert::InfershapeContextPara infershapeContextPara(
        "ExpSegsumGrad",
        {{{{EXP_SEGSUM_GRAD_RANK1_DIM}, {EXP_SEGSUM_GRAD_RANK1_DIM}}, ge::DT_FLOAT, ge::FORMAT_ND},
         {{{EXP_SEGSUM_GRAD_RANK1_DIM}, {EXP_SEGSUM_GRAD_RANK1_DIM}}, ge::DT_FLOAT, ge::FORMAT_ND}},
        {{{{}, {}}, ge::DT_FLOAT, ge::FORMAT_ND}});
    ExecuteTestCase(infershapeContextPara, ge::GRAPH_FAILED, {});
}
