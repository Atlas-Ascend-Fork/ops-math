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
