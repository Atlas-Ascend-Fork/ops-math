/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "graph/attr_value.h"
#include "infershape_context_faker.h"
#include "infershape_case_executor.h"

using namespace ge;

class masked_scale : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "masked_scale SetUp" << std::endl; }

    static void TearDownTestCase() { std::cout << "masked_scale TearDown" << std::endl; }
};

// 静态同形状: 成功, y 与 x 同形
TEST_F(masked_scale, masked_scale_infer_shape_static_same)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{2, 3}, {2, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{2, 3}, {2, 3}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 静态尺寸不一致([2,3] vs [4,5]): 尺寸前置检查拦截
TEST_F(masked_scale, masked_scale_infer_shape_static_size_mismatch)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{2, 3}, {2, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{4, 5}, {4, 5}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

// 静态尺寸相同但形状错位([2,3] vs [3,2]): 尺寸检查放行, 广播校验拦截
TEST_F(masked_scale, masked_scale_infer_shape_static_same_size_diff_shape)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{2, 3}, {2, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{3, 2}, {3, 2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    ExecuteTestCase(para, ge::GRAPH_FAILED, {});
}

// 静态可广播([2,3] vs [3]): 对齐 1.0 广播语义(b0b8d52ec9 删除 size 检查后), y=[2,3]
TEST_F(masked_scale, masked_scale_infer_shape_static_broadcastable)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{2, 3}, {2, 3}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{3}, {3}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{2, 3}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 标量 mask([5] vs []): 广播放行, y=[5]
TEST_F(masked_scale, masked_scale_infer_shape_scalar_mask)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{5}, {5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{}, {}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{5}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 未知维(-1): size 连乘为负跳过前置检查, BroadcastShape 以已知维推导, y=[3,5]
TEST_F(masked_scale, masked_scale_infer_shape_unknown_dim)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{-1, 5}, {-1, 5}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{3, 5}, {3, 5}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{3, 5}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 未知秩(-2): 跳过前置检查, 广播输出未知秩
TEST_F(masked_scale, masked_scale_infer_shape_unknown_rank)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{-2}, {-2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}

// 未知秩混合已知维(x=[-2], mask=[5,-2]): size 均为负跳过, 广播置未知秩
TEST_F(masked_scale, masked_scale_infer_shape_unknown_rank_mixed)
{
    gert::InfershapeContextPara para("MaskedScale",
                                     {
                                         {{{-2}, {-2}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                         {{{5, -2}, {5, -2}}, ge::DT_UINT8, ge::FORMAT_ND},
                                     },
                                     {
                                         {{{}, {}}, ge::DT_FLOAT16, ge::FORMAT_ND},
                                     });
    std::vector<std::vector<int64_t>> expectOutputShape = {{-2}};
    ExecuteTestCase(para, ge::GRAPH_SUCCESS, expectOutputShape);
}
