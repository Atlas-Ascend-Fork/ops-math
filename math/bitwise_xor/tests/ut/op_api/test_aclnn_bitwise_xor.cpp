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

#include "../../../op_api/aclnn_bitwise_xor_tensor.h"
#include "../../../op_api/aclnn_bitwise_xor_scalar.h"

#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_bitwise_xor_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "bitwise_xor_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "bitwise_xor_test TearDown" << endl; }
};

// === Tensor version ===
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_int8)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({3, 3, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_INT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_uint8)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto other_desc = TensorDesc({3, 3, 3}, ACL_UINT8, ACL_FORMAT_ND).ValueRange(0, 10);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_UINT8, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_int16)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({3, 3, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_INT16, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_int32)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({3, 3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_int64)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({3, 3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_bool)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto other_desc = TensorDesc({3, 3, 3}, ACL_BOOL, ACL_FORMAT_ND).ValueRange(0, 1);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_BOOL, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_broadcast)
{
    auto self_desc = TensorDesc({2, 3, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({1, 3, 4}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({2, 3, 4}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_1d)
{
    auto self_desc = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({10}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// === Scalar version ===
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_int32)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(5);
    auto out_desc = TensorDesc({3, 3, 3}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_int64)
{
    auto self_desc = TensorDesc({3, 3, 3}, ACL_INT64, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto scalar_desc = ScalarDesc(int64_t(3));
    auto out_desc = TensorDesc({3, 3, 3}, ACL_INT64, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// === Error cases ===
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_nullptr)
{
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT((aclTensor*)nullptr, (aclTensor*)nullptr),
                        OUTPUT((aclTensor*)nullptr));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_mismatched_shape)
{
    auto self_desc = TensorDesc({3, 5}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto other_desc = TensorDesc({3, 5}, ACL_INT32, ACL_FORMAT_ND).ValueRange(-10, 10);
    auto out_desc = TensorDesc({2, 5}, ACL_INT32, ACL_FORMAT_ND);
    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
}

// Empty self/other/out with consistent shapes: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});
    auto other_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});
    auto out_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Empty selfRef/other with consistent shapes: early-exit returns SUCCESS and workspaceSize is 0.
TEST_F(l2_bitwise_xor_test, case_inplace_bitwise_xor_tensor_empty)
{
    auto self_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});
    auto other_desc = TensorDesc({2, 0}, ACL_INT32, ACL_FORMAT_ND, {}, 0, {});

    auto ut = OP_API_UT(aclnnInplaceBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT());
    uint64_t workspace_size = 5;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_SUCCESS);
    EXPECT_EQ(workspace_size, 0u);
}

// Doc claim (README): aclnnBitwiseXorTensor accepts BOOL and the 8 integer types on Ascend 950.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_ascend950_all_declared_dtypes_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    for (aclDataType dataType :
         {ACL_BOOL, ACL_INT8, ACL_INT16, ACL_INT32, ACL_INT64, ACL_UINT8, ACL_UINT16, ACL_UINT32, ACL_UINT64}) {
        auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
        auto other_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
        auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): on Atlas A2/A3 aclnnBitwiseXorTensor accepts BOOL/INT8/INT16/INT32/INT64/UINT8.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_ascend910b_default_dtypes_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto socVersion : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(socVersion);
        for (aclDataType dataType : {ACL_BOOL, ACL_INT8, ACL_INT16, ACL_INT32, ACL_INT64, ACL_UINT8}) {
            auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
            auto other_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
            auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
            uint64_t workspace_size = 5;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
        }
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): on Atlas A2/A3 aclnnBitwiseXorTensor rejects self/other of UINT16/UINT32/UINT64.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_ascend910b_uint16_uint32_uint64_rejected)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto socVersion : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(socVersion);
        for (aclDataType dataType : {ACL_UINT16, ACL_UINT32, ACL_UINT64}) {
            auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
            auto other_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
            auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
            uint64_t workspace_size = 5;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
        }
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): aclnn out additionally supports FLOAT/FLOAT16/DOUBLE/BF16/COMPLEX64/COMPLEX128 beyond integer
// types.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_out_float_and_complex_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto socVersion : {op::SocVersion::ASCEND950, op::SocVersion::ASCEND910B}) {
        op::SetPlatformSocVersion(socVersion);
        for (aclDataType dataType : {ACL_FLOAT, ACL_FLOAT16, ACL_DOUBLE, ACL_BF16, ACL_COMPLEX64, ACL_COMPLEX128}) {
            auto self_desc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 10);
            auto other_desc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 10);
            auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
            uint64_t workspace_size = 5;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
        }
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): on Ascend 950 the Scalar API accepts BOOL and the 8 integer types (incl. UINT32/UINT64).
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_ascend950_all_declared_dtypes_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    for (aclDataType dataType :
         {ACL_BOOL, ACL_INT8, ACL_INT16, ACL_INT32, ACL_INT64, ACL_UINT8, ACL_UINT16, ACL_UINT32, ACL_UINT64}) {
        auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
        auto scalar_desc = dataType == ACL_BOOL ? ScalarDesc(bool(true)) : ScalarDesc(uint64_t(1));
        auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): on Atlas A2/A3 the Scalar API accepts BOOL/INT8/INT16/INT32/INT64/UINT8.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_ascend910b_default_dtypes_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto socVersion : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(socVersion);
        for (aclDataType dataType : {ACL_BOOL, ACL_INT8, ACL_INT16, ACL_INT32, ACL_INT64, ACL_UINT8}) {
            auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
            auto scalar_desc = dataType == ACL_BOOL ? ScalarDesc(bool(true)) : ScalarDesc(int64_t(1));
            auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
            uint64_t workspace_size = 5;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
        }
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): on Atlas A2/A3 the Scalar API rejects self/other of UINT16/UINT32/UINT64.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_ascend910b_uint16_uint32_uint64_rejected)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto socVersion : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(socVersion);
        for (aclDataType dataType : {ACL_UINT16, ACL_UINT32, ACL_UINT64}) {
            auto self_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND).ValueRange(0, 10);
            auto scalar_desc = ScalarDesc(uint64_t(1));
            auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
            uint64_t workspace_size = 5;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);
        }
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): on Ascend 950 and Atlas A2/A3 the Scalar API out supports FLOAT/FLOAT16/DOUBLE/BF16.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_out_float_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    for (auto socVersion : {op::SocVersion::ASCEND950, op::SocVersion::ASCEND910B}) {
        op::SetPlatformSocVersion(socVersion);
        for (aclDataType dataType : {ACL_FLOAT, ACL_FLOAT16, ACL_DOUBLE, ACL_BF16}) {
            auto self_desc = TensorDesc({2, 3}, ACL_INT32, ACL_FORMAT_ND).ValueRange(0, 10);
            auto scalar_desc = ScalarDesc(int64_t(1));
            auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
            auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
            uint64_t workspace_size = 5;
            EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
        }
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): self/other/out rank does not exceed 8; rank 8 is accepted and rank 9 is rejected.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_rank_8_accepted_9_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};
    auto out9 = TensorDesc(shape9, ACL_INT32, ACL_FORMAT_ND);
    auto ut9 = OP_API_UT(
        aclnnBitwiseXorTensor,
        INPUT(TensorDesc(shape9, ACL_INT32, ACL_FORMAT_ND), TensorDesc(shape9, ACL_INT32, ACL_FORMAT_ND)),
        OUTPUT(out9));
    uint64_t workspace_size = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);

    auto out8 = TensorDesc(shape8, ACL_INT32, ACL_FORMAT_ND);
    auto ut8 = OP_API_UT(
        aclnnBitwiseXorTensor,
        INPUT(TensorDesc(shape8, ACL_INT32, ACL_FORMAT_ND), TensorDesc(shape8, ACL_INT32, ACL_FORMAT_ND)),
        OUTPUT(out8));
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}

// Doc claim (docs/aclnnBitwiseXorTensor): out only needs to be convertible from the deduced data type; out is not
// restricted per product.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_tensor_ascend910_out_dtypes_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    for (aclDataType dataType : {ACL_BF16, ACL_UINT16, ACL_UINT32, ACL_UINT64, ACL_COMPLEX64, ACL_COMPLEX128}) {
        auto self_desc = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(0, 10);
        auto other_desc = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(0, 10);
        auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnBitwiseXorTensor, INPUT(self_desc, other_desc), OUTPUT(out_desc));
        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (docs/aclnnBitwiseXorScalar): out only needs to be convertible from the deduced data type; out is not
// restricted per product.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_ascend910_out_dtypes_accepted)
{
    const auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910);
    for (aclDataType dataType : {ACL_BF16, ACL_UINT16, ACL_UINT32, ACL_UINT64, ACL_COMPLEX64, ACL_COMPLEX128}) {
        auto self_desc = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND).ValueRange(0, 10);
        auto scalar_desc = ScalarDesc(int8_t(1));
        auto out_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
        auto ut = OP_API_UT(aclnnBitwiseXorScalar, INPUT(self_desc, scalar_desc), OUTPUT(out_desc));
        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformSocVersion(currentSoc);
}

// Doc claim (README): Scalar API self rank does not exceed 8; rank 8 is accepted and rank 9 is rejected.
TEST_F(l2_bitwise_xor_test, case_bitwise_xor_scalar_rank_8_accepted_9_rejected)
{
    vector<int64_t> shape9 = {1, 1, 1, 1, 1, 1, 1, 1, 2};
    vector<int64_t> shape8 = {1, 1, 1, 1, 1, 1, 1, 2};
    auto ut9 = OP_API_UT(aclnnBitwiseXorScalar,
                         INPUT(TensorDesc(shape9, ACL_INT32, ACL_FORMAT_ND), ScalarDesc(int64_t(1))),
                         OUTPUT(TensorDesc(shape9, ACL_INT32, ACL_FORMAT_ND)));
    uint64_t workspace_size = 5;
    EXPECT_EQ(ut9.TestGetWorkspaceSize(&workspace_size), ACLNN_ERR_PARAM_INVALID);

    auto ut8 = OP_API_UT(aclnnBitwiseXorScalar,
                         INPUT(TensorDesc(shape8, ACL_INT32, ACL_FORMAT_ND), ScalarDesc(int64_t(1))),
                         OUTPUT(TensorDesc(shape8, ACL_INT32, ACL_FORMAT_ND)));
    EXPECT_EQ(ut8.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
}
