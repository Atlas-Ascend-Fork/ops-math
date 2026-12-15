/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include <array>
#include "gtest/gtest.h"

#include "math/cumprod/op_api/aclnn_cumprod.h"

#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_cumprod_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "cumprod_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "cumprod_test TearDown" << endl; }
};

// CheckNotNull_self_nullptr
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_self_nullptr)
{
    auto selfDesc = nullptr;
    auto scalar_desc = ScalarDesc(1.0f);
    aclDataType dtypeDesc = ACL_FLOAT;
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(selfDesc, scalar_desc, dtypeDesc), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_cumprod_test, l2_cumprod_abnormal_out_nullptr)
{
    auto inputDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(1));
    uint64_t workspaceSize = 0;

    auto undefinedDtypeUt = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED),
                                      OUTPUT((aclTensor*)nullptr));
    EXPECT_EQ(undefinedDtypeUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);

    auto explicitDtypeUt = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_FLOAT), OUTPUT((aclTensor*)nullptr));
    EXPECT_EQ(explicitDtypeUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

// CheckNotNull_inplace_self_nullptr: 原地入口input为空指针时应在判空处返回161001，而非前置解引用导致进程崩溃
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_inplace_self_nullptr)
{
    auto dimDesc = ScalarDesc(static_cast<int32_t>(1));

    auto ut = OP_API_UT(aclnnInplaceCumprod, INPUT(nullptr, dimDesc), OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// CheckShape: 资料约束输入不超过8维，rank=9应在第一段返回161002，而不是放行到第二段由AICPU失败
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_input_rank_9)
{
    auto inputDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// CheckShape: 8维为资料允许的上限，不能被误拦截
TEST_F(l2_cumprod_test, l2_cumprod_normal_input_rank_8)
{
    auto inputDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
    auto outDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// CheckShape: 原地入口与out-of-place共用CheckShape，rank=9同样应在第一段返回161002
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_inplace_input_rank_9)
{
    auto inputDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));

    auto ut = OP_API_UT(aclnnInplaceCumprod, INPUT(inputDesc, dimDesc), OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_cumprod_test, l2_cumprod_normal_inplace_input_rank_8)
{
    auto inputDesc = TensorDesc({2, 2, 2, 2, 2, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));

    auto ut = OP_API_UT(aclnnInplaceCumprod, INPUT(inputDesc, dimDesc), OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

// 空Tensor：资料声明支持，早退返回workspaceSize=0
TEST_F(l2_cumprod_test, l2_cumprod_normal_empty_tensor)
{
    auto inputDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
    auto outDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0u);
}

// 空Tensor且首维为0，原地入口同样应支持
TEST_F(l2_cumprod_test, l2_cumprod_normal_inplace_empty_tensor)
{
    auto inputDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));

    auto ut = OP_API_UT(aclnnInplaceCumprod, INPUT(inputDesc, dimDesc), OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0u);
}

TEST_F(l2_cumprod_test, l2_cumprod_accepts_legacy_dtypes)
{
    // Empty tensors exercise public dtype validation independently of device dispatch.
    for (const auto dtype : {ACL_DOUBLE, ACL_INT16, ACL_INT64, ACL_UINT16, ACL_UINT32, ACL_UINT64}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        auto inputDesc = TensorDesc({0, 3}, dtype, ACL_FORMAT_ND);
        auto outDesc = TensorDesc({0, 3}, dtype, ACL_FORMAT_ND);
        auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
        auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, dtype), OUTPUT(outDesc));
        uint64_t workspaceSize = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0u);
    }
}

TEST_F(l2_cumprod_test, l2_cumprod_inplace_accepts_legacy_dtypes)
{
    for (const auto dtype : {ACL_DOUBLE, ACL_INT16, ACL_INT64, ACL_UINT16, ACL_UINT32, ACL_UINT64}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        auto inputDesc = TensorDesc({0, 3}, dtype, ACL_FORMAT_ND);
        auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
        auto ut = OP_API_UT(aclnnInplaceCumprod, INPUT(inputDesc, dimDesc), OUTPUT());
        uint64_t workspaceSize = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
        EXPECT_EQ(workspaceSize, 0u);
    }
}

TEST_F(l2_cumprod_test, l2_cumprod_normal_inplace_empty_tensor_tail_zero)
{
    auto inputDesc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(-1));

    auto ut = OP_API_UT(aclnnInplaceCumprod, INPUT(inputDesc, dimDesc), OUTPUT());

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0u);
}

TEST_F(l2_cumprod_test, l2_cumprod_normal_rank_8_empty_tensor)
{
    auto inputDesc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
    auto outDesc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspaceSize, 0u);
}

// 空Tensor不绕过参数校验：dim越界、out与input shape不一致仍需返回161002
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_empty_tensor_dim_out_of_range)
{
    auto inputDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(2));
    auto outDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_cumprod_test, l2_cumprod_abnormal_empty_input_nonempty_out)
{
    auto inputDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
    auto outDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// rank=9的空Tensor同样超出"不超过8维"约束，应返回161002
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_rank_9_empty_tensor)
{
    auto inputDesc = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(0));
    auto outDesc = TensorDesc({0, 1, 1, 1, 1, 1, 1, 1, 1}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// dtype指定时，out的数据类型必须与dtype一致
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_out_dtype_not_match_dtype)
{
    auto inputDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(1));
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_FLOAT16), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// dtype=ACL_DT_UNDEFINED时，out的数据类型必须与input一致
TEST_F(l2_cumprod_test, l2_cumprod_abnormal_out_dtype_not_match_input)
{
    auto inputDesc = TensorDesc({2, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dimDesc = ScalarDesc(static_cast<int32_t>(1));
    auto outDesc = TensorDesc({2, 2}, ACL_FLOAT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnCumprod, INPUT(inputDesc, dimDesc, ACL_DT_UNDEFINED), OUTPUT(outDesc));

    // only test GetWorkspaceSize
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}
