/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <vector>
#include "gtest/gtest.h"
#include "../../../op_api/aclnn_triangular_solve.h"
#include "op_api_ut_common/tensor_desc.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/platform.h"
using namespace std;

class L2TriangularSolveTest : public testing::Test {
protected:
    void SetUp() override { op::SetPlatformNpuArch(NpuArch::DAV_3510); }

    void TearDown() override
    {
        op::SetPlatformSocVersion(previousSoc_);
        if (op::GetCurrentPlatformInfo().GetCurNpuArch() != arch_) {
            op::SetPlatformNpuArch(arch_);
        }
    }

private:
    const op::SocVersion previousSoc_ = op::GetCurrentPlatformInfo().GetSocVersion();
    const NpuArch arch_ = op::GetCurrentPlatformInfo().GetCurNpuArch();
};

TEST_F(L2TriangularSolveTest, case_normal)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_nullptr)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt1 = OP_API_UT(aclnnTriangularSolve, INPUT(nullptr, aDesc, upper, transpose, unitriangular),
                            OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize1 = 0;
    aclnnStatus status1 = apiUt1.TestGetWorkspaceSize(&workspaceSize1);
    EXPECT_EQ(status1, ACLNN_ERR_PARAM_NULLPTR);

    auto apiUt2 = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, nullptr, upper, transpose, unitriangular),
                            OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize2 = 0;
    aclnnStatus status2 = apiUt2.TestGetWorkspaceSize(&workspaceSize2);
    EXPECT_EQ(status2, ACLNN_ERR_PARAM_NULLPTR);

    auto apiUt3 = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                            OUTPUT(nullptr, mDesc));
    uint64_t workspaceSize3 = 0;
    aclnnStatus status3 = apiUt3.TestGetWorkspaceSize(&workspaceSize3);
    EXPECT_EQ(status3, ACLNN_ERR_PARAM_NULLPTR);

    auto apiUt4 = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                            OUTPUT(xDesc, nullptr));
    uint64_t workspaceSize4 = 0;
    aclnnStatus status4 = apiUt4.TestGetWorkspaceSize(&workspaceSize4);
    EXPECT_EQ(status4, ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_dtype_valid)
{
    vector<aclDataType> validTypes = {ACL_FLOAT, ACL_DOUBLE, ACL_COMPLEX64, ACL_COMPLEX128, ACL_FLOAT16};

    int length = validTypes.size();
    for (int i = 0; i < length; i++) {
        auto aDesc = TensorDesc({1, 1, 3, 3}, validTypes[i], ACL_FORMAT_ND)
                         .Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
        auto bDesc = TensorDesc({1, 1, 3, 4}, validTypes[i], ACL_FORMAT_ND)
                         .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});

        bool upper = true;
        bool transpose = false;
        bool unitriangular = false;

        auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
        auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

        auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                               OUTPUT(xDesc, mDesc));
        uint64_t workspaceSize = 0;
        aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
        if (validTypes[i] != ACL_FLOAT16) {
            EXPECT_EQ(status, ACLNN_SUCCESS);
        } else {
            EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
        }
    }
}

TEST_F(L2TriangularSolveTest, ascend950_bf16_broadcast_unitriangular)
{
    auto aDesc = TensorDesc({2, 1, 64, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto bDesc = TensorDesc({3, 64, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({2, 3, 64, 128}, ACL_BF16, ACL_FORMAT_ND);
    auto mDesc = TensorDesc({2, 3, 64, 64}, ACL_BF16, ACL_FORMAT_ND);
    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, false, true, true), OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, ascend950_bf16_order_limit_without_matrix)
{
    for (int64_t order : {512, 513}) {
        auto aDesc = TensorDesc({order, order}, ACL_BF16, ACL_FORMAT_ND);
        auto bDesc = TensorDesc({order, 1}, ACL_BF16, ACL_FORMAT_ND);
        auto xDesc = TensorDesc(bDesc);
        auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, true, false, false), OUTPUT(xDesc, nullptr));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), order == 512 ? ACLNN_SUCCESS : ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(L2TriangularSolveTest, ascend950_float_above_panel_limit)
{
    auto aDesc = TensorDesc({513, 513}, ACL_FLOAT, ACL_FORMAT_ND);
    auto bDesc = TensorDesc({2, 513, 1}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc(bDesc);
    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, false, false, false), OUTPUT(xDesc, nullptr));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, AcceptBf16ByNpuArchitecture)
{
    // The platform stub maps both product names to the same NPU architecture.
    op::SetPlatformSocVersion(op::SocVersion::ASCEND350);
    auto aDesc = TensorDesc({16, 16}, ACL_BF16, ACL_FORMAT_ND);
    auto bDesc = TensorDesc({16, 1}, ACL_BF16, ACL_FORMAT_ND);
    auto xDesc = TensorDesc(bDesc);
    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, false, false, false), OUTPUT(xDesc, nullptr));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, RejectBf16OnEarlierArchitectures)
{
    for (auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(soc);
        auto aDesc = TensorDesc({16, 16}, ACL_BF16, ACL_FORMAT_ND);
        auto bDesc = TensorDesc({16, 1}, ACL_BF16, ACL_FORMAT_ND);
        auto xDesc = TensorDesc(bDesc);
        auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, false, false, false), OUTPUT(xDesc, nullptr));
        uint64_t workspaceSize = 0;
        EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
    }
}

TEST_F(L2TriangularSolveTest, case_dtype_diff)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND)
                     .Value(vector<double>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_dim_less_2)
{
    auto aDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3});
    auto bDesc = TensorDesc({3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_dim_more_8)
{
    auto aDesc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 1, 1, 1, 1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_a_square)
{
    auto aDesc = TensorDesc({1, 1, 3, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_matrix_shape)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 2, 4}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_shape_broadcast_fail)
{
    auto aDesc = TensorDesc({1, 2, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
    auto bDesc = TensorDesc({1, 3, 2, 2}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_shape_broadcast_succ)
{
    auto aDesc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_shape_broadcast_out_fail)
{
    auto aDesc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(L2TriangularSolveTest, case_empty)
{
    auto aDesc = TensorDesc({1, 0, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = false;

    auto xDesc = TensorDesc({1, 0, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc({1, 0, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_zero_width_broadcasted_a_preserves_nonempty_matrix_output)
{
    auto aDesc = TensorDesc({1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 0, 0, 2, 3, 0, 4, 5, 6});
    auto bDesc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({1, 3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, false, false, false), OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_zero_width_without_matrix_output)
{
    auto aDesc = TensorDesc({3, 3}, ACL_FLOAT, ACL_FORMAT_ND);
    auto bDesc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);
    auto xDesc = TensorDesc({3, 0}, ACL_FLOAT, ACL_FORMAT_ND);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, true, false, false), OUTPUT(xDesc, nullptr));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(apiUt.TestGetWorkspaceSize(&workspaceSize), ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_transpose_true)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = true;
    bool unitriangular = false;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_unitriangular_true)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_FLOAT, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_FLOAT, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = true;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_SUCCESS);
}

TEST_F(L2TriangularSolveTest, case_unitriangular_failure)
{
    auto aDesc = TensorDesc({1, 1, 3, 3}, ACL_DOUBLE, ACL_FORMAT_ND).Value(vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
    auto bDesc = TensorDesc({1, 1, 3, 4}, ACL_DOUBLE, ACL_FORMAT_ND)
                     .Value(vector<float>{2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2});
    bool upper = true;
    bool transpose = false;
    bool unitriangular = true;

    auto xDesc = TensorDesc(bDesc).Precision(0.0001, 0.0001);
    auto mDesc = TensorDesc(aDesc).Precision(0.0001, 0.0001);

    auto apiUt = OP_API_UT(aclnnTriangularSolve, INPUT(bDesc, aDesc, upper, transpose, unitriangular),
                           OUTPUT(xDesc, mDesc));
    uint64_t workspaceSize = 0;
    aclnnStatus status = apiUt.TestGetWorkspaceSize(&workspaceSize);
    EXPECT_EQ(status, ACLNN_ERR_PARAM_INVALID);
}
