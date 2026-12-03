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
#include <cmath>
#include <limits>
#include <vector>
#include "gtest/gtest.h"

#include "../../../../op_host/op_api/aclnn_dropout_gen_mask.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"

using namespace std;

class l2_dropout_gen_mask_test_v2 : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "dropout_gen_mask_test_v2 SetUp" << endl; }

    static void TearDownTestCase() { cout << "dropout_gen_mask_test_v2 TearDown" << endl; }
};

static inline int64_t ComputeByteSizeAlign(const vector<int64_t>& shape)
{
    int64_t num = 1;
    for (size_t i = 0; i < shape.size(); i++) {
        num *= shape[i];
    }
    return (num + 128 - 1) / 128 * 128 / 8;
}

// input nullptr
TEST_F(l2_dropout_gen_mask_test_v2, case_001)
{
    const vector<int64_t> shape = {2, 16, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 1;

    int64_t seed = 1234;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2, INPUT((aclIntArray*)nullptr, p, seed, offset, dataType),
                        OUTPUT(mask_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// out nullptr
TEST_F(l2_dropout_gen_mask_test_v2, case_002)
{
    const vector<int64_t> shape = {2, 16, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 1;

    int64_t seed = 1234;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto ut = OP_API_UT(aclnnDropoutGenMaskV2, INPUT(shapeArray, p, seed, offset, dataType),
                        OUTPUT((aclTensor*)nullptr));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// check dtype valid
TEST_F(l2_dropout_gen_mask_test_v2, case_003)
{
    const vector<int64_t> shape = {2, 16, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 1;

    int64_t seed = 1234;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2, INPUT(shapeArray, p, seed, offset, dataType), OUTPUT(mask_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// check p
TEST_F(l2_dropout_gen_mask_test_v2, case_004)
{
    const vector<int64_t> shape = {2, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 1.5;

    int64_t seed = 213;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2, INPUT(shapeArray, p, seed, offset, dataType), OUTPUT(mask_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// check shape
TEST_F(l2_dropout_gen_mask_test_v2, case_005)
{
    const vector<int64_t> shape = {2, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 0.5;

    int64_t seed = 213;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto mask_desc = TensorDesc({32}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2, INPUT(shapeArray, p, seed, offset, dataType), OUTPUT(mask_desc));

    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// check p 为 NaN / ±inf：均为非法取值，首段须返回 161002（#5559）
TEST_F(l2_dropout_gen_mask_test_v2, case_006_p_nan_inf_invalid)
{
    const vector<double> invalidP = {std::nan(""), std::numeric_limits<double>::infinity(),
                                     -std::numeric_limits<double>::infinity()};
    const vector<int64_t> shape = {2, 1, 3};
    int64_t seed = 213;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;

    for (size_t i = 0; i < invalidP.size(); i++) {
        auto shapeArray = IntArrayDesc(shape);
        auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnDropoutGenMaskV2, INPUT(shapeArray, invalidP[i], seed, offset, dataType),
                            OUTPUT(mask_desc));

        uint64_t workspace_size = 0;
        aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
        EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID) << "p index = " << i;
    }
}

// V2Tensor seedTensor 为 nullptr：首段返回 161001（#3358，曾静默返回成功）
TEST_F(l2_dropout_gen_mask_test_v2, case_008_tensor_seed_nullptr)
{
    const vector<int64_t> shape = {2, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 0.5;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto offsetTensorDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2Tensor,
                        INPUT(shapeArray, p, (aclTensor*)nullptr, offsetTensorDesc, offset, dataType),
                        OUTPUT(mask_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// V2Tensor offsetTensor 为 nullptr：首段返回 161001（#3358，曾宿主侧 SIGSEGV）
TEST_F(l2_dropout_gen_mask_test_v2, case_009_tensor_offset_nullptr)
{
    const vector<int64_t> shape = {2, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 0.5;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto seedTensorDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2Tensor,
                        INPUT(shapeArray, p, seedTensorDesc, (aclTensor*)nullptr, offset, dataType), OUTPUT(mask_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// V2Tensor seedTensor 与 offsetTensor 同时为 nullptr：首段返回 161001
TEST_F(l2_dropout_gen_mask_test_v2, case_010_tensor_seed_offset_nullptr)
{
    const vector<int64_t> shape = {2, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = 0.5;
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2Tensor,
                        INPUT(shapeArray, p, (aclTensor*)nullptr, (aclTensor*)nullptr, offset, dataType),
                        OUTPUT(mask_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

// V2Tensor p 为 NaN：首段返回 161002（#5559）
TEST_F(l2_dropout_gen_mask_test_v2, case_011_tensor_p_nan_invalid)
{
    const vector<int64_t> shape = {2, 1, 3};
    auto shapeArray = IntArrayDesc(shape);
    double p = std::nan("");
    int64_t offset = 0;
    aclDataType dataType = ACL_FLOAT;
    auto seedTensorDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto offsetTensorDesc = TensorDesc({1}, ACL_INT64, ACL_FORMAT_ND);
    auto mask_desc = TensorDesc({ComputeByteSizeAlign(shape)}, ACL_UINT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnDropoutGenMaskV2Tensor,
                        INPUT(shapeArray, p, seedTensorDesc, offsetTensorDesc, offset, dataType), OUTPUT(mask_desc));

    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}
