/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "../../../op_api/aclnn_aminmax.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"

using namespace std;

class l2_aminmax_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_aminmax_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "l2_aminmax_test TearDown" << endl; }
};

// self为空指针
TEST_F(l2_aminmax_test, l2_aminmax_test_nullptr_self)
{
    auto minOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(nullptr, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// dim为空指针
TEST_F(l2_aminmax_test, l2_aminmax_test_nullptr_dim)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, nullptr, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// minOut为空指针
TEST_F(l2_aminmax_test, l2_aminmax_test_nullptr_minout)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(nullptr, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// maxOut为空指针
TEST_F(l2_aminmax_test, l2_aminmax_test_nullptr_maxout)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, nullptr));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_NE(getWorkspaceResult, ACLNN_ERR_INNER_NULLPTR);
}

// 正常路径，float32
TEST_F(l2_aminmax_test, l2_aminmax_test_dtype_float32)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto minOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，float16
TEST_F(l2_aminmax_test, l2_aminmax_test_dtype_float16)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT16, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto minOutDesc = TensorDesc({1, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_FLOAT16, ACL_FORMAT_ND).Precision(0.001, 0.001);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，int64
TEST_F(l2_aminmax_test, l2_aminmax_test_dtype_int64)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto minOutDesc = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_INT64, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，dim为1
TEST_F(l2_aminmax_test, l2_aminmax_test_dim_1)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto minOutDesc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto maxOutDesc = TensorDesc({2, 1}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto dim = IntArrayDesc(vector<int64_t>{1});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
    // ut.TestPrecision();
}

// 正常路径，keepDim为false
TEST_F(l2_aminmax_test, l2_aminmax_test_keepdim_false)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto minOutDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto maxOutDesc = TensorDesc({4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = false;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
    // ut.TestPrecision();
}

// self为空tensor
TEST_F(l2_aminmax_test, l2_aminmax_test_empty_self)
{
    auto selfDesc = TensorDesc({2, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({1, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{0});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACL_SUCCESS);
}

// 异常路径，dim值不在self范围内
TEST_F(l2_aminmax_test, l2_aminmax_dim_invalid)
{
    auto selfDesc = TensorDesc({2, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 4}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{2});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 多轴列表中的正、负越界轴均应在入参校验时报错
TEST_F(l2_aminmax_test, l2_aminmax_multi_dim_invalid)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);

    for (const auto& axes : {vector<int64_t>{0, 5}, vector<int64_t>{-3, 0}}) {
        auto dim = IntArrayDesc(axes);
        auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, false), OUTPUT(minOutDesc, maxOutDesc));

        uint64_t workspaceSize = 0;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

// 所有合法轴已出现时，仍须检查列表末尾的轴
TEST_F(l2_aminmax_test, l2_aminmax_multi_dim_invalid_after_all_axes)
{
    auto selfDesc = TensorDesc({2, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{0, 1, 5});
    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, false), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 标量允许 -1 和 0，但不能跳过多轴列表的范围检查
TEST_F(l2_aminmax_test, l2_aminmax_scalar_multi_dim)
{
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);

    auto validDim = IntArrayDesc(vector<int64_t>{0, -1});
    auto validUt = OP_API_UT(aclnnAminmax, INPUT(selfDesc, validDim, false), OUTPUT(minOutDesc, maxOutDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(validUt.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);

    auto invalidDim = IntArrayDesc(vector<int64_t>{0, 1});
    auto invalidUt = OP_API_UT(aclnnAminmax, INPUT(selfDesc, invalidDim, false), OUTPUT(minOutDesc, maxOutDesc));
    EXPECT_EQ(invalidUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 异常路径，负dim指向首轴且首轴为空
TEST_F(l2_aminmax_test, l2_aminmax_empty_axis_neg_dim)
{
    auto selfDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({1, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{-2});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 异常路径，keepDim=false时负dim指向空轴仍被拒绝
TEST_F(l2_aminmax_test, l2_aminmax_empty_axis_neg_dim_keepdim_false)
{
    auto selfDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{-2});
    bool keepDim = false;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 异常路径，负dim指向末轴且末轴为空
TEST_F(l2_aminmax_test, l2_aminmax_empty_axis_neg_dim_last)
{
    auto selfDesc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({3, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({3, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{-1});
    bool keepDim = true;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_ERR_PARAM_INVALID);
}

// 正常路径，空输入但被归约轴非空时输出为空tensor
TEST_F(l2_aminmax_test, l2_aminmax_empty_self_non_empty_reduction_axis)
{
    auto selfDesc = TensorDesc({0, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{-1});
    bool keepDim = false;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}

// 正常路径，标量输入的负dim不触发空轴检查
TEST_F(l2_aminmax_test, l2_aminmax_scalar_neg_dim1)
{
    auto selfDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto minOutDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto maxOutDesc = TensorDesc({}, ACL_FLOAT, ACL_FORMAT_ND);
    auto dim = IntArrayDesc(vector<int64_t>{-1});
    bool keepDim = false;

    auto ut = OP_API_UT(aclnnAminmax, INPUT(selfDesc, dim, keepDim), OUTPUT(minOutDesc, maxOutDesc));

    uint64_t workspaceSize = 0;
    aclnnStatus getWorkspaceResult = ut.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(getWorkspaceResult, ACLNN_SUCCESS);
}
