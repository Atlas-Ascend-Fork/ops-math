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
#include "../../../op_api/aclnn_cdist_backward.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

namespace {
aclnnStatus GetWorkspaceSize(float p)
{
    auto grad = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x1 = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto x2 = TensorDesc({3, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto cdist = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({2, 8}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnCdistBackward, INPUT(grad, x1, x2, cdist, p), OUTPUT(out));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST(ExperimentalCdistBackward, RejectsInvalidP)
{
    for (float p : {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::infinity(), -2.5f, -1.000002f,
                    -0.999998f}) {
        EXPECT_EQ(GetWorkspaceSize(p), ACLNN_ERR_PARAM_INVALID) << "p=" << p;
    }
}

TEST(ExperimentalCdistBackward, AcceptsValidP)
{
    for (float p : {0.0f, 2.0f, std::numeric_limits<float>::infinity(), -1.0f, -1.0000002f, -0.9999998f}) {
        EXPECT_EQ(GetWorkspaceSize(p), ACLNN_SUCCESS) << "p=" << p;
    }
}
} // namespace
