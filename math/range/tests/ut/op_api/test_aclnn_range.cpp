/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <limits>
#include <vector>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_range.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_range_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "range_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "range_test TearDown" << endl; }
};

TEST_F(l2_range_test, aclnnRange_0_to_10_step_1_float)
{
    // start
    double startValue = 0.0;
    aclDataType startDtype = ACL_FLOAT;
    // end
    double endValue = 10.0;
    aclDataType endDtype = ACL_FLOAT;
    // step
    double stepValue = 1.0;
    aclDataType stepDtype = ACL_FLOAT;
    // output
    const vector<int64_t>& outShape = {10};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto startDesc = ScalarDesc(startValue, startDtype);
    auto endDesc = ScalarDesc(endValue, endDtype);
    auto stepDesc = ScalarDesc(stepValue, stepDtype);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_range_test, aclnnRange_0_to_100_step_5_int32)
{
    // start
    int64_t startValue = 0;
    aclDataType startDtype = ACL_INT32;
    // end
    int64_t endValue = 100;
    aclDataType endDtype = ACL_INT32;
    // step
    int64_t stepValue = 5;
    aclDataType stepDtype = ACL_INT32;
    // output
    const vector<int64_t>& outShape = {20};
    aclDataType outDtype = ACL_INT32;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto startDesc = ScalarDesc(startValue);
    auto endDesc = ScalarDesc(endValue);
    auto stepDesc = ScalarDesc(stepValue);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0, 0);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

static aclnnStatus CheckRangeSize(double start, double end, double step, const vector<int64_t>& shape,
                                  aclDataType outType = ACL_DOUBLE)
{
    auto startDesc = ScalarDesc(start);
    auto endDesc = ScalarDesc(end);
    auto stepDesc = ScalarDesc(step);
    auto outDesc = TensorDesc(shape, outType, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outDesc));
    uint64_t workspaceSize = 0;
    return ut.TestGetWorkspaceSize(&workspaceSize);
}

TEST_F(l2_range_test, aclnnRange_double_out_capacity)
{
    EXPECT_EQ(CheckRangeSize(0, 8, 1, {8}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(0, 8, 1, {2, 4}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(0, 8, 1, {3, 3}), ACLNN_SUCCESS);
    EXPECT_EQ(CheckRangeSize(0, 8, 1, {10}), ACLNN_SUCCESS);
    EXPECT_EQ(CheckRangeSize(5, 5, 1, {0}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(0, 1, 0.3, {3}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(0, 1, 0.3, {4}), ACLNN_SUCCESS);
}

TEST_F(l2_range_test, aclnnRange_double_uses_actual_aicpu_limit)
{
    // 按当前 AICPU 实际接收的半开区间校验，不能按数学闭区间多拦截一个元素。
    EXPECT_EQ(CheckRangeSize(8, 0, -1, {7}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(8, 0, -1, {8}), ACLNN_SUCCESS);
    EXPECT_EQ(CheckRangeSize(10000, 10008, 1, {8}), ACLNN_SUCCESS);
    EXPECT_EQ(CheckRangeSize(0, 8e-14, 1e-14, {9}), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(0, 8e-14, 1e-14, {18}), ACLNN_SUCCESS);
}

TEST_F(l2_range_test, aclnnRange_capacity_depends_on_backend)
{
    const auto originalSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(soc);
        EXPECT_EQ(CheckRangeSize(0, 8, 1, {8}), ACLNN_ERR_PARAM_INVALID);
        for (auto dtype : {ACL_FLOAT16, ACL_FLOAT, ACL_BF16, ACL_INT32, ACL_INT64}) {
            EXPECT_EQ(CheckRangeSize(0, 8, 1, {8}, dtype), ACLNN_SUCCESS);
        }
    }
    op::SetPlatformSocVersion(op::SocVersion::ASCEND310B);
    EXPECT_EQ(CheckRangeSize(0, 8, 1, {7}, ACL_INT64), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(CheckRangeSize(0, 8, 1, {8}, ACL_INT64), ACLNN_SUCCESS);
    EXPECT_EQ(CheckRangeSize(8, 0, -1, {7}, ACL_INT64), ACLNN_ERR_PARAM_INVALID);
    op::SetPlatformSocVersion(originalSoc);
}

// 空指针校验：入参为空时应返回 ACLNN_ERR_PARAM_NULLPTR（161001）
TEST_F(l2_range_test, aclnnRange_start_nullptr)
{
    auto endDesc = ScalarDesc(10.0, ACL_FLOAT);
    auto stepDesc = ScalarDesc(1.0, ACL_FLOAT);
    auto outTensorDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(nullptr, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_range_test, aclnnRange_end_nullptr)
{
    auto startDesc = ScalarDesc(0.0, ACL_FLOAT);
    auto stepDesc = ScalarDesc(1.0, ACL_FLOAT);
    auto outTensorDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, nullptr, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_range_test, aclnnRange_step_nullptr)
{
    auto startDesc = ScalarDesc(0.0, ACL_FLOAT);
    auto endDesc = ScalarDesc(10.0, ACL_FLOAT);
    auto outTensorDesc = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, nullptr), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_range_test, aclnnRange_out_nullptr)
{
    auto startDesc = ScalarDesc(0.0, ACL_FLOAT);
    auto endDesc = ScalarDesc(10.0, ACL_FLOAT);
    auto stepDesc = ScalarDesc(1.0, ACL_FLOAT);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(nullptr));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// NaN 校验：NaN 与任何数比较都为 false，不能只靠 start < end 拦截，需返回参数非法（161002）
TEST_F(l2_range_test, aclnnRange_start_nan)
{
    auto startDesc = ScalarDesc(std::numeric_limits<float>::quiet_NaN(), ACL_FLOAT);
    auto endDesc = ScalarDesc(8.0, ACL_FLOAT);
    auto stepDesc = ScalarDesc(1.0, ACL_FLOAT);
    auto outTensorDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_range_test, aclnnRange_end_nan)
{
    auto startDesc = ScalarDesc(0.0, ACL_FLOAT);
    auto endDesc = ScalarDesc(std::numeric_limits<float>::quiet_NaN(), ACL_FLOAT);
    auto stepDesc = ScalarDesc(1.0, ACL_FLOAT);
    auto outTensorDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_range_test, aclnnRange_step_nan)
{
    auto startDesc = ScalarDesc(0.0, ACL_FLOAT);
    auto endDesc = ScalarDesc(8.0, ACL_FLOAT);
    auto stepDesc = ScalarDesc(std::numeric_limits<float>::quiet_NaN(), ACL_FLOAT);
    auto outTensorDesc = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// out 为整型时 NaN 也需在 ToInt64 转换前拦截，避免未定义行为
TEST_F(l2_range_test, aclnnRange_start_nan_int32_out)
{
    auto startDesc = ScalarDesc(std::numeric_limits<float>::quiet_NaN(), ACL_FLOAT);
    auto endDesc = ScalarDesc(8.0, ACL_FLOAT);
    auto stepDesc = ScalarDesc(1.0, ACL_FLOAT);
    auto outTensorDesc = TensorDesc({8}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnRange, INPUT(startDesc, endDesc, stepDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
