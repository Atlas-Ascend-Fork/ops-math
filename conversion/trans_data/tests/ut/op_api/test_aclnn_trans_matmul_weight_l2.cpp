/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <array>
#include <vector>
#include "gtest/gtest.h"

#include "conversion/trans_data/op_api/aclnn_trans_matmul_weight.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"

using namespace op;
using namespace std;

class l2_trans_matmul_weight_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "l2_trans_matmul_weight_test SetUp" << endl; }
    static void TearDownTestCase() { cout << "l2_trans_matmul_weight_test TearDown" << endl; }
};

TEST_F(l2_trans_matmul_weight_test, ascend950_transpose_materialized_before_nz_conversion)
{
    auto prevSoc = GetCurrentPlatformInfo().GetSocVersion();
    SetPlatformNpuArch(NpuArch::DAV_3510);
    auto weight = TensorDesc({256, 96}, ACL_INT8, ACL_FORMAT_ND, {1, 256}, 0, {96, 256}).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnTransMatmulWeightGetWorkspaceSize(weight.get(), &workspaceSize, &executor);
    SetPlatformSocVersion(prevSoc);
    ASSERT_EQ(ret, ACLNN_SUCCESS);
    EXPECT_EQ(weight->GetStorageFormat(), Format::FORMAT_FRACTAL_NZ);
    // The NZ consumer infers transpose from these two strides.
    ASSERT_EQ(weight->GetViewStrides().size(), 2U);
    EXPECT_EQ(weight->GetViewStrides()[0], 96);
    EXPECT_EQ(weight->GetViewStrides()[1], 1);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_normal_dim2_input)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_normal_dim3_input)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_empty)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 0}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_dim_larger_than_6)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 16, 16, 16, 16, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_invalid_format)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_FRACTAL_NZ);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_nullptr)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    uint64_t weightSize = 0;
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSize(nullptr, &weightSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_nullptr_2)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    aclIntArray* tensorShape = nullptr;
    vector<int64_t> tensorShapeVec = {32, 16};
    tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSize(tensorShape, nullptr);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_invalid)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    aclIntArray* tensorShape = nullptr;
    vector<int64_t> tensorShapeVec = {16, 16, 16, 16, 16, 32, 16};
    tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSize(tensorShape, &workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_matmul_weight_test, ascend950_dim_larger_than_2)
{
    SetPlatformNpuArch(NpuArch::DAV_3510);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 16, 32}, ACL_FLOAT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_matmul_weight_test, ascend310P_test_normal_input_int8)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    // 使用**Desc描述host api输入输出
    auto x1_desc = TensorDesc({16, 32}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnTransMatmulWeight, INPUT(x1_desc), OUTPUT());

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
}

TEST_F(l2_trans_matmul_weight_test, ascend310P_test_nullptr)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    uint64_t weightSize = 0;
    aclDataType dataType = aclDataType::ACL_INT8;
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSizeV2(nullptr, dataType, &weightSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_trans_matmul_weight_test, ascend310P_test_nullptr_2)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    aclIntArray* tensorShape = nullptr;
    vector<int64_t> tensorShapeVec = {32, 16};
    aclDataType dataType = aclDataType::ACL_INT8;
    tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSizeV2(tensorShape, dataType, nullptr);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_trans_matmul_weight_test, ascend310P_test_invalid_shape)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    aclIntArray* tensorShape = nullptr;
    uint64_t weightSize = 0;
    vector<int64_t> tensorShapeVec = {0, 16};
    aclDataType dataType = aclDataType::ACL_INT8;
    tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSizeV2(tensorShape, dataType, &weightSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_matmul_weight_test, ascend310P_test_invalid_shape_dim)
{
    SetPlatformNpuArch(NpuArch::DAV_2002);
    aclIntArray* tensorShape = nullptr;
    uint64_t weightSize = 0;
    vector<int64_t> tensorShapeVec = {2, 2, 2, 2, 2, 32, 16};
    aclDataType dataType = aclDataType::ACL_FLOAT16;
    tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());
    aclnnStatus aclRet = aclnnCalculateMatmulWeightSizeV2(tensorShape, dataType, &weightSize);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_v2_valid_dtype)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    vector<int64_t> tensorShapeVec = {16, 16};
    aclIntArray* tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());

    uint64_t weightSize = 0;
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_FLOAT16, &weightSize), ACLNN_SUCCESS);
    EXPECT_EQ(weightSize, 256U);

    weightSize = 0;
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_BF16, &weightSize), ACLNN_SUCCESS);
    EXPECT_EQ(weightSize, 256U);

    weightSize = 0;
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_INT8, &weightSize), ACLNN_SUCCESS);
    EXPECT_EQ(weightSize, 512U);

    aclDestroyIntArray(tensorShape);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_v2_invalid_dtype)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    vector<int64_t> tensorShapeVec = {16, 16};
    aclIntArray* tensorShape = aclCreateIntArray(tensorShapeVec.data(), tensorShapeVec.size());
    uint64_t weightSize = 0;

    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_FLOAT, &weightSize),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_INT32, &weightSize),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_BOOL, &weightSize),
              ACLNN_ERR_PARAM_INVALID);

    aclDestroyIntArray(tensorShape);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_calculate_weight_size_overflow)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    const vector<int64_t> shape = {2147483648LL, 4294967296LL};
    aclIntArray* tensorShape = aclCreateIntArray(shape.data(), shape.size());
    ASSERT_NE(tensorShape, nullptr);
    uint64_t weightSize = 1;
    EXPECT_EQ(aclnnCalculateMatmulWeightSize(tensorShape, &weightSize), ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(weightSize, 1U);
    EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_FLOAT16, &weightSize),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(weightSize, 1U);
    aclDestroyIntArray(tensorShape);
}

TEST_F(l2_trans_matmul_weight_test, ascend910B2_test_calculate_weight_size_negative_dim)
{
    SetPlatformNpuArch(NpuArch::DAV_2201);
    const vector<vector<int64_t>> shapes = {{-32, 16}, {-1, 16}, {16, -1}, {-17, -17}, {-1, 16, 16}};
    for (const auto& shape : shapes) {
        aclIntArray* tensorShape = aclCreateIntArray(shape.data(), shape.size());
        ASSERT_NE(tensorShape, nullptr);
        uint64_t weightSize = 1;
        EXPECT_EQ(aclnnCalculateMatmulWeightSize(tensorShape, &weightSize), ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(weightSize, 1U);
        EXPECT_EQ(aclnnCalculateMatmulWeightSizeV2(tensorShape, aclDataType::ACL_FLOAT16, &weightSize),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(weightSize, 1U);
        aclDestroyIntArray(tensorShape);
    }
}
