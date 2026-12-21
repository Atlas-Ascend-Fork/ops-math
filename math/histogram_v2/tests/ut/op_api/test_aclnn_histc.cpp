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
#include <cmath>
#include <complex>
#include <vector>
#include <limits>
#include "gtest/gtest.h"

#include "../../../op_api/aclnn_histc.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

// Named boundary-probe constants for scalar-value test cases (avoid magic numbers).
constexpr double kFloatOverflowProbe = 1e100;                  // far beyond FLT_MAX, must overflow float
constexpr double kFloatOverflowProbeLarge = 1e200;             // even larger float-overflow probe
constexpr double kInt64UpperExclusive = 9223372036854775808.0; // 2^63: first value >= int64 upper bound (same constant
                                                               // as kInt64Upper in aclnn_histc.cpp)

class l2_histc_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "histc_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "histc_test TearDown" << endl; }

    // Restore the default platform after every test (some tests switch platform to
    // exercise the AiCore / AiCPU / RegBase branches in histogram.cpp).
    void TearDown() override { op::SetPlatformSocVersion(op::SocVersion::ASCEND910B); }
};

TEST_F(l2_histc_test, case_000_workspace)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_001_float32_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_002_float16_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_003_int32_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_008_1_dim_input_tensor)
{
    auto selfTensor = TensorDesc({8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_009_3_dim_input_tensor)
{
    auto selfTensor = TensorDesc({1, 2, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_010_5_dim_input_tensor)
{
    auto selfTensor = TensorDesc({1, 2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_011_8_dim_input_tensor)
{
    auto selfTensor = TensorDesc({1, 2, 3, 4, 5, 6, 7, 8}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_012_bins_coverage)
{
    auto selfTensor = TensorDesc({3, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({10}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 10;
    auto minScalar = ScalarDesc(-10.0f);
    auto maxScalar = ScalarDesc(10.0f);

    auto ut1 = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut1.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    outTensor = TensorDesc({12}, ACL_FLOAT, ACL_FORMAT_ND);
    bins = 12;
    auto ut2 = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    workspaceSize = 0;
    aclRet = ut2.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);

    outTensor = TensorDesc({14}, ACL_FLOAT, ACL_FORMAT_ND);
    bins = 14;
    auto ut3 = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    workspaceSize = 0;
    aclRet = ut3.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_014_NHWC)
{
    auto selfTensor = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_NHWC).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_NHWC);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-10.0f);
    auto maxScalar = ScalarDesc(10.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_015_NCHW)
{
    auto selfTensor = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_NCHW).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_NCHW);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-10.0f);
    auto maxScalar = ScalarDesc(10.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_016_HWCN)
{
    auto selfTensor = TensorDesc({2, 3, 4, 5}, ACL_FLOAT, ACL_FORMAT_HWCN).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_HWCN);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-10.0f);
    auto maxScalar = ScalarDesc(10.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_018_empty_tensor)
{
    auto selfTensor = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({2}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 2;
    auto minScalar = ScalarDesc(-10.0f);
    auto maxScalar = ScalarDesc(10.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_histc_test, case_019_float32_min_greater_max)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(9.0f);
    auto maxScalar = ScalarDesc(-9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_020_min_greater_max)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(9.0f);
    auto maxScalar = ScalarDesc(-9.0f);

    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));

    uint64_t workspaceSize = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// ---------------------- nullptr checks (CheckNotNull) ----------------------
TEST_F(l2_histc_test, case_021_null_self)
{
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT((aclTensor*)nullptr, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_histc_test, case_022_null_out)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT((aclTensor*)nullptr));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_histc_test, case_023_null_min)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, (aclScalar*)nullptr, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_histc_test, case_024_null_max)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, (aclScalar*)nullptr), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_NULLPTR);
}

// ---------------------- dtype validity (CheckDtypeValid) ----------------------
TEST_F(l2_histc_test, case_025_invalid_self_dtype)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_DOUBLE, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_026_invalid_out_dtype)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_DOUBLE, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------- bins / shape checks ----------------------
TEST_F(l2_histc_test, case_027_bins_non_positive)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 0;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_028_out_wrong_dim)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_029_out_size_ne_bins)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({5}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_030_self_exceed_max_dim)
{
    auto selfTensor = TensorDesc({1, 1, 1, 1, 1, 1, 1, 1, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------- min/max inf & nan (CheckMinMaxIsInfNan) ----------------------
TEST_F(l2_histc_test, case_031_min_pos_inf_only)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(std::numeric_limits<float>::infinity());
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_032_max_nan)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(std::numeric_limits<float>::quiet_NaN());
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_033_min_max_both_pos_inf)
{
    // min == max == +inf is a valid equal range (CheckMinMaxInfEqual) and triggers min/max recompute.
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(std::numeric_limits<float>::infinity());
    auto maxScalar = ScalarDesc(std::numeric_limits<float>::infinity());
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_034_min_max_both_neg_inf)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-std::numeric_limits<float>::infinity());
    auto maxScalar = ScalarDesc(-std::numeric_limits<float>::infinity());
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// ---------------------- min == max recompute (NeedComputeMinMax / AllMinMax) ----------------------
TEST_F(l2_histc_test, case_035_float_min_eq_max)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0f);
    auto maxScalar = ScalarDesc(0.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_036_int_min_eq_max)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0f);
    auto maxScalar = ScalarDesc(0.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_037_scalar_self_min_eq_max)
{
    // 0-dim self exercises the AllMinMax dimNum == 0 branch.
    auto selfTensor = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-1, 1);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0f);
    auto maxScalar = ScalarDesc(0.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// ---------------------- remaining integer dtypes ----------------------
TEST_F(l2_histc_test, case_038_int8_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_039_uint8_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_040_int16_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_041_int64_normal)
{
    auto selfTensor = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// ---------------------- platform-specific dispatch (histogram.cpp) ----------------------
// RegBase (ascend950) with fp32 output exercises the AiCore RegBase desDtype branch.
TEST_F(l2_histc_test, case_042_regbase_out_fp32)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// RegBase with min == max exercises the NeedComputeMinMax RegBase recompute path.
TEST_F(l2_histc_test, case_043_regbase_min_eq_max)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0f);
    auto maxScalar = ScalarDesc(0.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// A non-AiCore-supported arch (ascend910 / DAV_1001) routes to the AiCPU path.
TEST_F(l2_histc_test, case_044_aicpu_path)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// AiCPU path with fp16 input exercises the desDtype fp16->fp32 promotion branch.
TEST_F(l2_histc_test, case_045_aicpu_fp16)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// ascend310p (DAV_2002) is AiCore-supported and covers that npuArch branch.
TEST_F(l2_histc_test, case_046_dav2002_path)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND310P);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-9.0f);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

// ---------------------- uint64 scalar int64 overflow checks (RegBase) ----------------------
TEST_F(l2_histc_test, case_047_regbase_uint64_scalar_at_int64_max)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(static_cast<uint64_t>(0));
    auto maxScalar = ScalarDesc(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_048_regbase_uint64_scalar_overflow_wrap_min)
{
    // UINT64_MAX wraps to -1 if converted to int64 without overflow check, which would
    // silently pass min <= max against max=10.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(std::numeric_limits<uint64_t>::max());
    auto maxScalar = ScalarDesc(static_cast<uint64_t>(10));
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_049_regbase_uint64_scalar_overflow_boundary)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(0, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    // 2^63 is the first uint64 value beyond the int64 range. It must first be stored in a uint64_t
    // variable before passing to ScalarDesc; otherwise the expression has type unsigned long long,
    // which is ambiguous among the ScalarDesc(double)/(float) overloads (all are Conversion-grade).
    const uint64_t int64MaxPlusOne = static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
    auto minScalar = ScalarDesc(static_cast<uint64_t>(0));
    auto maxScalar = ScalarDesc(int64MaxPlusOne);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------- double scalar float overflow checks (RegBase) ----------------------
TEST_F(l2_histc_test, case_050_regbase_double_scalar_overflow_float_both_pos)
{
    // Both 1e100 and 1e200 overflow float to +inf; must be rejected instead of treated as +inf == +inf.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(kFloatOverflowProbe);
    auto maxScalar = ScalarDesc(kFloatOverflowProbeLarge);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_051_regbase_double_scalar_overflow_float_single)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0);
    auto maxScalar = ScalarDesc(kFloatOverflowProbe);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_052_regbase_double_scalar_both_pos_inf)
{
    // True double +inf == +inf must still pass and trigger min/max recompute.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(std::numeric_limits<double>::infinity());
    auto maxScalar = ScalarDesc(std::numeric_limits<double>::infinity());
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_054_regbase_double_scalar_at_float_max)
{
    // FLT_MAX itself must pass (the boundary is strictly greater-than); otherwise legitimate fp32
    // ranges at the limit would be wrongly rejected.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    const double floatMax = static_cast<double>(std::numeric_limits<float>::max());
    auto minScalar = ScalarDesc(-floatMax);
    auto maxScalar = ScalarDesc(floatMax);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_055_regbase_double_scalar_just_above_float_max)
{
    // The next double after FLT_MAX is already outside the float range and must be rejected, even
    // though ToFloat() would round it back to FLT_MAX.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    const double floatMax = static_cast<double>(std::numeric_limits<float>::max());
    auto minScalar = ScalarDesc(0.0);
    auto maxScalar = ScalarDesc(std::nextafter(floatMax, std::numeric_limits<double>::infinity()));
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------- non-real scalar dtype checks (RegBase) ----------------------
TEST_F(l2_histc_test, case_053_regbase_complex_scalar_rejected)
{
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    int64_t bins = 3;
    std::complex<float> minVal(1.0f, 2.0f);
    // The scalar is owned and released by the OP_API_UT framework (~OpApiUt -> ReleaseAclTypes -> delete);
    // do NOT call aclDestroyScalar here, which would double-free.
    aclScalar* minScalar = aclCreateScalar(&minVal, ACL_COMPLEX64);
    ASSERT_NE(minScalar, nullptr);
    auto maxScalar = ScalarDesc(9.0f);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// ---------------------- integer self with int64 / double payload scalars (RegBase) ----------------------
TEST_F(l2_histc_test, case_056_regbase_int64_scalar_in_range)
{
    // Integer-payload scalars are always exact within int64 and pass through unchanged.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(static_cast<int64_t>(-5));
    auto maxScalar = ScalarDesc(static_cast<int64_t>(10));
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(l2_histc_test, case_057_regbase_double_scalar_int64_overflow)
{
    // Float-payload scalars >= 2^63 cannot be converted to int64 bounds; they must be rejected
    // instead of wrapping to INT64_MIN.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(0.0);
    auto maxScalar = ScalarDesc(kInt64UpperExclusive);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_histc_test, case_058_regbase_double_scalar_truncated_to_int64)
{
    // CUDA checked_convert semantics: float-payload scalars are truncated toward zero before the
    // bounds comparison, so -10.5/10.5 -> [-10, 10] is valid.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    auto selfTensor = TensorDesc({3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto outTensor = TensorDesc({3}, ACL_INT32, ACL_FORMAT_ND);
    int64_t bins = 3;
    auto minScalar = ScalarDesc(-10.5);
    auto maxScalar = ScalarDesc(10.5);
    auto ut = OP_API_UT(aclnnHistc, INPUT(selfTensor, bins, minScalar, maxScalar), OUTPUT(outTensor));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}
