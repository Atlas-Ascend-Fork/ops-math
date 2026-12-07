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
#include "gtest/gtest.h"
#include "opdev/op_log.h"
#include "../../../op_api/aclnn_channel_shuffle.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace op;

TEST(ChannelShuffleRankValidation, RejectsRankBeforeChannelAccess)
{
    for (const auto& shape : std::vector<std::vector<int64_t>>{{}, {4}, {1, 4}}) {
        auto self = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
        auto out = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(self, int64_t{2}), OUTPUT(out));
        uint64_t workspace = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST(ChannelShuffleRankValidation, ValidRankThreeControl)
{
    auto self = TensorDesc({1, 4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto out = TensorDesc({1, 4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(self, int64_t{2}), OUTPUT(out));
    uint64_t workspace = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace), ACL_SUCCESS);
}

TEST(ChannelShuffleRankValidation, ValidRankRejectsInvalidGroups)
{
    // Rank is valid, so these failures must come from attribute validation.
    for (int64_t groups : {int64_t{0}, int64_t{3}}) {
        SCOPED_TRACE(groups);
        auto self = TensorDesc({1, 4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
        auto out = TensorDesc({1, 4, 2}, ACL_FLOAT, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnChannelShuffle, INPUT(self, groups), OUTPUT(out));
        uint64_t workspace = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace), ACLNN_ERR_PARAM_INVALID);
    }
}
