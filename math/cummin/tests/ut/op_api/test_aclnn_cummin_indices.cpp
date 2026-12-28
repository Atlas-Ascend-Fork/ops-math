/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "math/cummin/op_api/aclnn_cummin.h"
#include "gtest/gtest.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/tensor_desc.h"

using std::make_tuple;

TEST(CumminIndices, ScanAxisLengthLimit)
{
    const auto check = [](int64_t depth, int64_t dim, aclDataType indexType, aclnnStatus expected) {
        const auto input = TensorDesc({1, depth}, ACL_DOUBLE, ACL_FORMAT_ND);
        const auto values = TensorDesc({1, depth}, ACL_DOUBLE, ACL_FORMAT_ND);
        const auto indices = TensorDesc({1, depth}, indexType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnCummin, INPUT(input, dim), OUTPUT(values, indices));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
    };

    constexpr int64_t limit = INT32_MAX;
    check(limit, -1, ACL_INT32, ACLNN_SUCCESS);
    check(limit + 1, -1, ACL_INT32, ACLNN_ERR_PARAM_INVALID);
    check(limit + 1, 1, ACL_INT64, ACLNN_SUCCESS);
    check(limit + 1, 0, ACL_INT32, ACLNN_SUCCESS);
}
