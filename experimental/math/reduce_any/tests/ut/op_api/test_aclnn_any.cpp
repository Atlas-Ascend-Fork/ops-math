/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdio>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "../../../op_api/aclnn_any.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/array_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

// Capture only this translation unit's copies of the shape checks, independent of the SDK log level.
#pragma push_macro("OP_LOGE")
#pragma push_macro("OP_LOGE_WITHOUT_REPORT")
#undef OP_LOGE
#undef OP_LOGE_WITHOUT_REPORT
#define OP_LOGE(code, ...) std::printf(__VA_ARGS__)
#define OP_LOGE_WITHOUT_REPORT(code, ...) std::printf(__VA_ARGS__)
#include "../../../op_api/reduce_any_shape.h"
#pragma pop_macro("OP_LOGE_WITHOUT_REPORT")
#pragma pop_macro("OP_LOGE")

namespace {
TEST(AclnnAny, RejectsNullWorkspaceAndExecutorBeforeEmptyTensorHandling)
{
    auto dim = IntArrayDesc(std::vector<int64_t>{0}).ToAclType();
    auto out = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND).ToAclType();
    for (int64_t size : {0, 2}) {
        auto self = TensorDesc({size}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnAnyGetWorkspaceSize(self.get(), dim.get(), false, out.get(), nullptr, &executor),
                  ACLNN_ERR_PARAM_NULLPTR);
        EXPECT_EQ(executor, nullptr);
        EXPECT_EQ(aclnnAnyGetWorkspaceSize(self.get(), dim.get(), false, out.get(), &workspaceSize, nullptr),
                  ACLNN_ERR_PARAM_NULLPTR);
    }
}

TEST(AclnnAny, RejectsOutOfRangeSecondAxis)
{
    auto self = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto out = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND).ToAclType();
    for (int64_t axis : {-3, 2}) {
        auto dim = IntArrayDesc(std::vector<int64_t>{0, axis}).ToAclType();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnAnyGetWorkspaceSize(self.get(), dim.get(), false, out.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(executor, nullptr);

        testing::internal::CaptureStdout();
        const bool valid = NsReduceAny::CheckDim(self.get(), dim.get());
        const auto log = testing::internal::GetCapturedStdout();
        EXPECT_FALSE(valid);
        EXPECT_NE(log.find("dim[1]=" + std::to_string(axis) + " is out of range [-2, 1]"), std::string::npos) << log;
    }
}

TEST(AclnnAny, ReportsInferenceFailureWithActualAndExpectedShapes)
{
    auto self = TensorDesc({2, 3, 5}, ACL_FLOAT, ACL_FORMAT_ND).ToAclType();
    auto dim = IntArrayDesc(std::vector<int64_t>{-2}).ToAclType();
    auto out = TensorDesc({7}, ACL_BOOL, ACL_FORMAT_ND).ToAclType();
    const op::Shape expected{2, 1, 5};
    testing::internal::CaptureStdout();
    const bool success = NsReduceAny::InferOutputShape(self.get(), dim.get(), true, out.get(),
                                                       [] { return ACLNN_ERR_INNER_NULLPTR; });
    const auto log = testing::internal::GetCapturedStdout();
    EXPECT_FALSE(success);
    EXPECT_NE(log.find("InferShape failed, ret=" + std::to_string(ACLNN_ERR_INNER_NULLPTR)), std::string::npos) << log;
    EXPECT_NE(log.find(std::string("input=") + op::ToString(self->GetViewShape()).GetString()), std::string::npos)
        << log;
    EXPECT_NE(log.find(std::string("output=") + op::ToString(out->GetViewShape()).GetString()), std::string::npos)
        << log;
    EXPECT_NE(log.find(std::string("expected=") + op::ToString(expected).GetString()), std::string::npos) << log;
}

void CheckEmptyReduction(const std::vector<int64_t>& axes, bool keepDim, const std::vector<int64_t>& shape,
                         aclnnStatus expected)
{
    SCOPED_TRACE(testing::Message() << "axes=" << testing::PrintToString(axes) << ", keepDim=" << keepDim
                                    << ", out=" << testing::PrintToString(shape));
    auto self = TensorDesc({2, 0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(axes);
    auto out = TensorDesc(shape, ACL_BOOL, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnAny, INPUT(self, dim, keepDim), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), expected);
}

TEST(AclnnAny, RejectsMismatchedShapesBeforeEmptyCopyOrFill)
{
    CheckEmptyReduction({1}, false, {0}, ACLNN_ERR_PARAM_INVALID);
    CheckEmptyReduction({1}, false, {3, 2}, ACLNN_ERR_PARAM_INVALID);
    CheckEmptyReduction({-2}, true, {2, 3}, ACLNN_ERR_PARAM_INVALID);
    CheckEmptyReduction({0}, false, {0}, ACLNN_ERR_PARAM_INVALID);
    CheckEmptyReduction({0}, false, {3}, ACLNN_ERR_PARAM_INVALID);
    CheckEmptyReduction({}, false, {0}, ACLNN_ERR_PARAM_INVALID);
}

TEST(AclnnAny, AcceptsEmptyOutputsFalseFillsAndScalarEquivalents)
{
    CheckEmptyReduction({0}, false, {0, 3}, ACLNN_SUCCESS);
    CheckEmptyReduction({1}, false, {2, 3}, ACLNN_SUCCESS);
    CheckEmptyReduction({-2}, true, {2, 1, 3}, ACLNN_SUCCESS);
    CheckEmptyReduction({0, -1}, true, {1, 0, 1}, ACLNN_SUCCESS);
    CheckEmptyReduction({}, false, {}, ACLNN_SUCCESS);
    CheckEmptyReduction({}, false, {1, 1}, ACLNN_SUCCESS);
    CheckEmptyReduction({}, true, {}, ACLNN_SUCCESS);
}

TEST(AclnnAny, ReducesEmptyAxisListToScalar)
{
    auto self = TensorDesc({2, 3}, ACL_BOOL, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(std::vector<int64_t>{});
    auto out = TensorDesc({}, ACL_BOOL, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnAny, INPUT(self, dim, false), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}
} // namespace
