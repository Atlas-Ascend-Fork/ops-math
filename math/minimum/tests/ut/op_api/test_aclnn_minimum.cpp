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
#include "../../../op_api/aclnn_minimum.h"
#include "op_api_ut_common/op_api_ut.h"
#include "op_api_ut_common/scalar_desc.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace std;

class l2_minimum_test : public testing::Test {
protected:
    static void SetUpTestCase() { cout << "minimum_test SetUp" << endl; }

    static void TearDownTestCase() { cout << "minimum_test TearDown" << endl; }
};

// DOUBLE 输入时，连续广播轴/非广播轴合并后共 6 段，超过 broadcast_relationship.md 的限制，第一阶段应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_027_aclnnMinimum_double_broadcast_6_segments_invalid)
{
    const vector<int64_t>& selfShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType selfDtype = ACL_DOUBLE;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {32, 1, 7, 1, 1, 3, 1, 1};
    aclDataType otherDtype = ACL_DOUBLE;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType outDtype = ACL_DOUBLE;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(-1, 1);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(-1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

// DOUBLE 输入时，广播合并后为 5 段，未超过限制，应正常放行
TEST_F(l2_minimum_test, aclnnMinimum_028_aclnnMinimum_double_broadcast_5_segments_success)
{
    const vector<int64_t>& selfShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType selfDtype = ACL_DOUBLE;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {32, 1, 7, 1, 1, 3, 1, 7};
    aclDataType otherDtype = ACL_DOUBLE;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType outDtype = ACL_DOUBLE;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(-1, 1);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(-1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// INT16 输入同样受广播分段限制，6 段时应返回参数错误
TEST_F(l2_minimum_test, aclnnMinimum_029_aclnnMinimum_int16_broadcast_6_segments_invalid)
{
    const vector<int64_t>& selfShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType selfDtype = ACL_INT16;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {32, 1, 7, 1, 1, 3, 1, 1};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {32, 4, 7, 4, 2, 3, 1, 7};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_001_aclnnMinimum_1_4_3_2_1_6_5_1_float_nd_2_1_3_2_1_1_5_5_float_nd)
{
    // left input
    const vector<int64_t>& selfShape = {1, 4, 3, 2, 1, 6, 5, 1};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {2, 1, 3, 2, 1, 1, 5, 5};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {2, 4, 3, 2, 1, 6, 5, 5};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(-1, 1);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(-1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_002_aclnnMinimum_56_32_17_17_float16_nchw_56_1_1_17_float16_nchw)
{
    // left input
    const vector<int64_t>& selfShape = {56, 32, 17, 17};
    aclDataType selfDtype = ACL_FLOAT16;
    aclFormat selfFormat = ACL_FORMAT_NCHW;
    // right input
    const vector<int64_t>& otherShape = {56, 1, 1, 17};
    aclDataType otherDtype = ACL_FLOAT16;
    aclFormat otherFormat = ACL_FORMAT_NCHW;
    // output
    const vector<int64_t>& outShape = {56, 32, 17, 17};
    aclDataType outDtype = ACL_FLOAT16;
    aclFormat outFormat = ACL_FORMAT_NCHW;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(-1, 1);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(-1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_003_aclnnMinimum_6_3_7_9_float64_nchw_6_3_7_9_float64_nhwc)
{
    // left input
    const vector<int64_t>& selfShape = {6, 3, 7, 9};
    aclDataType selfDtype = ACL_DOUBLE;
    aclFormat selfFormat = ACL_FORMAT_NCHW;
    // right input
    const vector<int64_t>& otherShape = {6, 3, 7, 9};
    aclDataType otherDtype = ACL_DOUBLE;
    aclFormat otherFormat = ACL_FORMAT_NHWC;
    // output
    const vector<int64_t>& outShape = {6, 3, 7, 9};
    aclDataType outDtype = ACL_DOUBLE;
    aclFormat outFormat = ACL_FORMAT_NDHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_004_aclnnMinimum_64_31_31_16_7_8_uint8_nhwc_64_31_1_1_7_8_uint8_nhwc_float16)
{
    // left input
    const vector<int64_t>& selfShape = {64, 31, 31, 16, 7, 8};
    aclDataType selfDtype = ACL_UINT8;
    aclFormat selfFormat = ACL_FORMAT_NHWC;
    // right input
    const vector<int64_t>& otherShape = {64, 31, 1, 1, 7, 8};
    aclDataType otherDtype = ACL_UINT8;
    aclFormat otherFormat = ACL_FORMAT_NHWC;
    // output
    const vector<int64_t>& outShape = {64, 31, 31, 16, 7, 8};
    aclDataType outDtype = ACL_FLOAT16;
    aclFormat outFormat = ACL_FORMAT_NHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_005_aclnnMinimum_1_1_16_29_int8_hwcn_32_32_16_1_int8_hwcn_int32)
{
    // left input
    const vector<int64_t>& selfShape = {1, 1, 16, 29};
    aclDataType selfDtype = ACL_INT8;
    aclFormat selfFormat = ACL_FORMAT_HWCN;
    // right input
    const vector<int64_t>& otherShape = {32, 32, 16, 1};
    aclDataType otherDtype = ACL_INT8;
    aclFormat otherFormat = ACL_FORMAT_HWCN;
    // output
    const vector<int64_t>& outShape = {32, 32, 16, 29};
    aclDataType outDtype = ACL_INT32;
    aclFormat outFormat = ACL_FORMAT_HWCN;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_006_aclnnMinimum_1_5_1_16_45_int16_ndhwc_32_5_32_16_1_int16_ndhwc_float32)
{
    // left input
    const vector<int64_t>& selfShape = {1, 5, 1, 16, 45};
    aclDataType selfDtype = ACL_INT16;
    aclFormat selfFormat = ACL_FORMAT_NDHWC;
    // right input
    const vector<int64_t>& otherShape = {32, 5, 32, 16, 1};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_NDHWC;
    // output
    const vector<int64_t>& outShape = {32, 5, 32, 16, 45};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_NDHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_007_aclnnMinimum_32_16_int32_ndhwc_32_5_32_16_int32_ndhwc)
{
    // left input
    const vector<int64_t>& selfShape = {32, 16};
    aclDataType selfDtype = ACL_INT32;
    aclFormat selfFormat = ACL_FORMAT_NDHWC;
    // right input
    const vector<int64_t>& otherShape = {32, 5, 32, 16};
    aclDataType otherDtype = ACL_INT32;
    aclFormat otherFormat = ACL_FORMAT_NDHWC;
    // output
    const vector<int64_t>& outShape = {32, 5, 32, 16};
    aclDataType outDtype = ACL_INT32;
    aclFormat outFormat = ACL_FORMAT_NDHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_008_aclnnMinimum_23_71_16_5_1_int64_ncdhw_1_1_16_5_23_int64_ndhwc)
{
    // left input
    const vector<int64_t>& selfShape = {23, 71, 16, 5, 1};
    aclDataType selfDtype = ACL_INT64;
    aclFormat selfFormat = ACL_FORMAT_NCDHW;
    // right input
    const vector<int64_t>& otherShape = {1, 1, 16, 5, 23};
    aclDataType otherDtype = ACL_INT64;
    aclFormat otherFormat = ACL_FORMAT_NCDHW;
    // output
    const vector<int64_t>& outShape = {23, 71, 16, 5, 23};
    aclDataType outDtype = ACL_INT64;
    aclFormat outFormat = ACL_FORMAT_NCDHW;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_009_aclnnMinimum_92_111_1_7_3_1_6_nd_92_111_1_7_3_1_6_bool_nd)
{
    // left input
    const vector<int64_t>& selfShape = {92, 111, 1, 7, 3, 1, 6};
    aclDataType selfDtype = ACL_BOOL;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {92, 111, 1, 7, 3, 1, 6};
    aclDataType otherDtype = ACL_BOOL;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {92, 111, 1, 7, 3, 1, 6};
    aclDataType outDtype = ACL_BOOL;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_013_aclnnMinimum_92_111_1_7_3_1_6_bool_nd_92_111_1_7_3_1_6_int32_nd_int64)
{
    // left input
    const vector<int64_t>& selfShape = {92, 111, 1, 7, 3, 1, 6};
    aclDataType selfDtype = ACL_BOOL;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {92, 111, 1, 7, 3, 1, 6};
    aclDataType otherDtype = ACL_INT32;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {92, 111, 1, 7, 3, 1, 6};
    aclDataType outDtype = ACL_INT64;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_014_aclnnMinimum_1_5_1_16_129_int16_ndhwc_32_5_32_16_1_int32_ndhwc_float32)
{
    // left input
    const vector<int64_t>& selfShape = {1, 5, 1, 16, 129};
    aclDataType selfDtype = ACL_INT16;
    aclFormat selfFormat = ACL_FORMAT_NDHWC;
    // right input
    const vector<int64_t>& otherShape = {32, 5, 32, 16, 1};
    aclDataType otherDtype = ACL_INT32;
    aclFormat otherFormat = ACL_FORMAT_NDHWC;
    // output
    const vector<int64_t>& outShape = {32, 5, 32, 16, 129};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_NDHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_015_aclnnMinimum_230_71_float32_nchw_230_1_float16_nchw_float64)
{
    // left input
    const vector<int64_t>& selfShape = {230, 71};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_NCHW;
    // right input
    const vector<int64_t>& otherShape = {230, 1};
    aclDataType otherDtype = ACL_FLOAT16;
    aclFormat otherFormat = ACL_FORMAT_NCHW;
    // output
    const vector<int64_t>& outShape = {230, 71};
    aclDataType outDtype = ACL_DOUBLE;
    aclFormat outFormat = ACL_FORMAT_NCHW;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_016_aclnnMinimum_1_0_1_2_float32_nd_2_1_0_1_float32_nd_empty_tensor)
{
    // left input
    const vector<int64_t>& selfShape = {1, 0, 1, 2};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {2, 1, 0, 1};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {2, 0, 0, 2};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_017_aclnnMinimum_100_int8_100_int8_in_overflow)
{
    // left input
    const vector<int64_t>& selfShape = {100};
    aclDataType selfDtype = ACL_INT8;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {100};
    aclDataType otherDtype = ACL_INT8;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {100};
    aclDataType outDtype = ACL_INT8;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).ValueRange(257, 300);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).ValueRange(1, 1);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_018_aclnnMinimum_1_2_float16_2_1_float16_boundary_value)
{
    // left input
    const vector<int64_t>& selfShape = {1, 2};
    aclDataType selfDtype = ACL_FLOAT16;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {2, 1};
    aclDataType otherDtype = ACL_FLOAT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {2, 2};
    aclDataType outDtype = ACL_FLOAT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<float>{65504.0, -65504.0});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<float>{1, -1});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_020_aclnnMinimum_5_4_float32_input_not_contiguous)
{
    auto selfTensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-2, 2);
    auto otherTensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-2, 2);
    auto outTensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_021_aclnnMinimum_5_4_float32_out_not_contiguous)
{
    auto selfTensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND).ValueRange(-2, 2);
    auto otherTensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).ValueRange(-2, 2);
    auto outTensorDesc = TensorDesc({5, 4}, ACL_FLOAT, ACL_FORMAT_ND, {1, 5}, 0, {4, 5}).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

TEST_F(l2_minimum_test, aclnnMinimum_022_aclnnMinimum_input_out_nullptr)
{
    auto tensor_desc = TensorDesc({10, 5}, ACL_FLOAT, ACL_FORMAT_ND);

    auto ut_l = OP_API_UT(aclnnMinimum, INPUT(nullptr, tensor_desc), OUTPUT(tensor_desc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut_l.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut_r = OP_API_UT(aclnnMinimum, INPUT(tensor_desc, nullptr), OUTPUT(tensor_desc));
    // SAMPLE: only test GetWorkspaceSize
    aclRet = ut_r.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);

    auto ut_o = OP_API_UT(aclnnMinimum, INPUT(tensor_desc, tensor_desc), OUTPUT(nullptr));
    // SAMPLE: only test GetWorkspaceSize
    aclRet = ut_o.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_NULLPTR);
}

TEST_F(l2_minimum_test, aclnnMinimum_023_aclnnMinimum_input_error_shape)
{
    // left input
    const vector<int64_t>& selfShape = {123, 11, 2};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {123, 8, 2};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {123, 11, 2};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_024_aclnnMinimum_input_error_shape_and_empty_tensor)
{
    // left input
    const vector<int64_t>& selfShape = {123, 0, 2};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {1, 8, 2};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {123, 0, 2};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_025_aclnnMinimum_input_out_diff_shape)
{
    // left input
    const vector<int64_t>& selfShape = {123, 11, 2};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {123, 11, 2};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {123, 8, 2};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_026_aclnnMinimum_out_error_cast_dtype)
{
    // left input
    const vector<int64_t>& selfShape = {6, 12, 11, 1};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_NHWC;
    // right input
    const vector<int64_t>& otherShape = {6, 12, 11, 1};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_NHWC;
    // output
    const vector<int64_t>& outShape = {6, 12, 11, 1};
    aclDataType outDtype = ACL_INT32;
    aclFormat outFormat = ACL_FORMAT_NHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_026_1_aclnnMinimum_ascend950_out_dtype_compute)
{
    // FLOAT->INT32 is a cross-class cast: aclnn_minimum.cpp CheckComputeDtype rejects it via
    // OP_CHECK_RESULT_DTYPE_CAST_FAILED (float to int loses precision), independent of the
    // same-dtype narrowing fix. Out dtype must be castable from the promoted input type.
    auto curSocVersion = op::GetCurrentPlatformInfo().GetSocVersion();
    if (curSocVersion != op::SocVersion::ASCEND950) {
        op::SetPlatformSocVersion(op::SocVersion::ASCEND950);
    }

    const vector<int64_t>& selfShape = {2, 3};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2, 3};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2, 3};
    aclDataType outDtype = ACL_INT32;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat)
                              .Value(vector<float>{1.2, -3.4, 5.6, 7.8, -9.1, 2.3});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat)
                               .Value(vector<float>{0.5, -4.5, 6.1, 7.2, -8.8, 3.9});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
    if (curSocVersion != op::SocVersion::ASCEND950) {
        op::SetPlatformSocVersion(curSocVersion);
    }
}

TEST_F(l2_minimum_test, aclnnMinimum_027_aclnnMinimum_error_input_dtype)
{
    // left input
    const vector<int64_t>& selfShape = {6, 12, 11, 16};
    aclDataType selfDtype = ACL_UINT64;
    aclFormat selfFormat = ACL_FORMAT_NHWC;
    // right input
    const vector<int64_t>& otherShape = {6, 12, 11, 1};
    aclDataType otherDtype = ACL_UINT64;
    aclFormat otherFormat = ACL_FORMAT_NHWC;
    // output
    const vector<int64_t>& outShape = {6, 12, 11, 16};
    aclDataType outDtype = ACL_UINT64;
    aclFormat outFormat = ACL_FORMAT_NHWC;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_028_aclnnMinimum_input_error_shape_len)
{
    // left input
    const vector<int64_t>& selfShape = {2, 3, 4, 5, 6, 7, 8, 9, 10};
    aclDataType selfDtype = ACL_FLOAT;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {2, 3, 4, 5, 6, 7, 8, 9, 1};
    aclDataType otherDtype = ACL_FLOAT;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {2, 3, 4, 5, 6, 7, 8, 9, 10};
    aclDataType outDtype = ACL_FLOAT;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, ascend910B2_aclnnMaximum_029_aclnnMaximum_2_3_4_bfloat16)
{
    // left input
    const vector<int64_t>& selfShape = {2, 3, 4};
    aclDataType selfDtype = ACL_BF16;
    aclFormat selfFormat = ACL_FORMAT_ND;
    // right input
    const vector<int64_t>& otherShape = {2, 3, 4};
    aclDataType otherDtype = ACL_BF16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    // output
    const vector<int64_t>& outShape = {2, 3, 4};
    aclDataType outDtype = ACL_BF16;
    aclFormat outFormat = ACL_FORMAT_ND;

    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat);
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat);
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Precision(0.0001, 0.0001);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    // SAMPLE: only test GetWorkspaceSize
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 文档声明（aclnnMinimum.md）：self/other/out 支持
// FLOAT、FLOAT16、DOUBLE、INT32、INT64、INT16、INT8、UINT8、BOOL、BFLOAT16。
TEST_F(l2_minimum_test, test_minimum_dtype_list_accepted)
{
    auto currentSoc = op::GetCurrentPlatformInfo().GetSocVersion();
    op::SetPlatformSocVersion(op::SocVersion::ASCEND910B);
    for (aclDataType dataType : {ACL_FLOAT, ACL_FLOAT16, ACL_DOUBLE, ACL_INT32, ACL_INT64, ACL_INT16, ACL_INT8,
                                 ACL_UINT8, ACL_BOOL, ACL_BF16}) {
        auto tensor_self = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
        auto tensor_other = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);
        auto out_tensor_desc = TensorDesc({2, 3}, dataType, ACL_FORMAT_ND);

        auto ut = OP_API_UT(aclnnMinimum, INPUT(tensor_self, tensor_other), OUTPUT(out_tensor_desc));

        uint64_t workspace_size = 5;
        EXPECT_EQ(ut.TestGetWorkspaceSize(&workspace_size), ACL_SUCCESS);
    }
    op::SetPlatformSocVersion(currentSoc);
}

// 950 INT8 张量 x 0 维 INT16 输入、广播合并后 6 段：computeType 按张量侧取 INT8 不受限，与 master 一致放行
namespace op {
extern SocVersion g_socVersion;
extern NpuArch g_npuArchOverride;
} // namespace op

// 保存/恢复平台 mock 字段（SocVersion、NpuArch 覆盖值）的守卫：
// SetPlatformSocVersion 会复位 NpuArch 覆盖值、SetPlatformNpuArch 会连带改写 SocVersion，
// 析构时直接写回两个全局量以精确保留「进入时是否存在 arch 覆盖」的状态，
// 异常路径（ASSERT 失败即 return）也能完整还原。
// 默认按 NpuArch 固定 950（DAV_3510）；传入 false 时固定到非 RegBase（DAV_2201）。
class MaxMinSocGuard {
public:
    explicit MaxMinSocGuard(bool isRegBase = true) : originSoc_(op::g_socVersion), originArch_(op::g_npuArchOverride)
    {
        if (isRegBase) {
            op::SetPlatformNpuArch(NpuArch::DAV_3510);
        } else {
            op::SetPlatformNpuArch(NpuArch::DAV_2201);
        }
    }
    ~MaxMinSocGuard()
    {
        op::g_socVersion = originSoc_;
        op::g_npuArchOverride = originArch_;
    }

private:
    op::SocVersion originSoc_;
    NpuArch originArch_;
};

// 非 RegBase INT8 张量 x 0 维 INT16 输入、广播合并后 6 段：推导类型 INT16 受段数限制，应返回参数错误。
// 需固定平台：RegBase 上 computeType 按张量侧取 INT8 不受限，见
// aclnnMinimum_ascend950_mixed_int8_tensor_int16_scalar_broadcast_6_segments_success
TEST_F(l2_minimum_test, aclnnMinimum_mixed_int8_tensor_int16_scalar_broadcast_6_segments_invalid)
{
    MaxMinSocGuard socGuard(false);

    auto selfTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT8, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_mixed_int8_tensor_int16_scalar_broadcast_6_segments_success)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT8, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({2, 1, 2, 1, 2, 2, 2, 1}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 950 同 dtype INT16 输入、广播合并后 6 段：段数限制按输入 dtype 判定，不随 INT16->INT32
// 计算类型变化而放宽，应返回参数错误

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_broadcast_6_segments_invalid)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({32, 1, 7, 1, 1, 3, 1, 1}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 950 同 dtype INT16 输入、广播合并后 5 段：未超限制，应正常放行

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_broadcast_5_segments_success)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({32, 1, 7, 1, 1, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 950 混合 dtype INT8/INT16 推导为 INT16、广播合并后 6 段：按推导 dtype 判定，应返回参数错误

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_mixed_int8_int16_broadcast_6_segments_invalid)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT8, ACL_FORMAT_ND);
    auto otherTensorDesc = TensorDesc({32, 1, 7, 1, 1, 3, 1, 1}, ACL_INT16, ACL_FORMAT_ND);
    auto outTensorDesc = TensorDesc({32, 4, 7, 4, 2, 3, 1, 7}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_PARAM_INVALID);
}

// 950同dtype整型窄化组合：min-then-cast语义，INT32按输入类型计算后转换到INT16
// 本层仅覆盖参数校验与GetWorkspaceSize链路；min-then-cast数值语义由ST上板用例验证

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_same_dtype_narrow_semantics)
{
    MaxMinSocGuard socGuard;

    const vector<int64_t>& selfShape = {2};
    aclDataType selfDtype = ACL_INT32;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2};
    aclDataType otherDtype = ACL_INT32;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    // 期望：min(65536,-1)=-1；min(65535,2)=2（按输入类型INT32计算，结果转换INT16）
    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<int32_t>{65536, 65535});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<int32_t>{-1, 2});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Value(vector<int16_t>{-1, 2});

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 950同dtype(INT16)输入+INT16输出：按输入INT16计算，结果不Cast

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_same_dtype_aicore_route)
{
    MaxMinSocGuard socGuard;

    const vector<int64_t>& selfShape = {2};
    aclDataType selfDtype = ACL_INT16;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    // 期望：min(300,100)=100；min(-5,3)=-5（INT16值域内无窄化）
    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<int16_t>{300, -5});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<int16_t>{100, 3});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Value(vector<int16_t>{100, -5});

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// 混合dtype(INT8/INT16)输入+INT16输出：推导类型INT16，按INT16计算

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int8_int16_mixed_dtype_aicore_route)
{
    MaxMinSocGuard socGuard;

    const vector<int64_t>& selfShape = {2};
    aclDataType selfDtype = ACL_INT8;
    aclFormat selfFormat = ACL_FORMAT_ND;
    const vector<int64_t>& otherShape = {2};
    aclDataType otherDtype = ACL_INT16;
    aclFormat otherFormat = ACL_FORMAT_ND;
    const vector<int64_t>& outShape = {2};
    aclDataType outDtype = ACL_INT16;
    aclFormat outFormat = ACL_FORMAT_ND;

    // 期望：min(-5,3)=-5；min(100,1000)=100（INT16值域内无窄化）
    auto selfTensorDesc = TensorDesc(selfShape, selfDtype, selfFormat).Value(vector<int8_t>{-5, 100});
    auto otherTensorDesc = TensorDesc(otherShape, otherDtype, otherFormat).Value(vector<int16_t>{3, 1000});
    auto outTensorDesc = TensorDesc(outShape, outDtype, outFormat).Value(vector<int16_t>{-5, 100});

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspace_size = 0;
    aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspace_size);
    EXPECT_EQ(aclRet, ACL_SUCCESS);
}

// GetComputeType 分支矩阵：覆盖同dtype窄化/变号、INT16计算、混合dtype、BOOL/DOUBLE与非法组合的返回码
struct ComputeTypeCase {
    aclDataType selfDtype;
    aclDataType otherDtype;
    aclDataType outDtype;
    aclnnStatus expected;
    const char* branch; // GetComputeType 命中的分支
    const char* note;   // 预期 computeType
};

// 分支矩阵用例：仅断言 GetWorkspaceSize 返回码，数值语义由 ST 上板用例验证
class MinimumComputeTypeMatrix : public l2_minimum_test, public testing::WithParamInterface<ComputeTypeCase> {};

TEST_P(MinimumComputeTypeMatrix, get_workspace_size_route)
{
    MaxMinSocGuard socGuard;
    const auto& p = GetParam();
    SCOPED_TRACE(testing::Message() << p.branch << " | " << p.note);

    const vector<int64_t> shape = {2, 3};
    const bool isBool = p.selfDtype == ACL_BOOL && p.otherDtype == ACL_BOOL;
    TensorDesc selfTensorDesc(shape, p.selfDtype, ACL_FORMAT_ND);
    TensorDesc otherTensorDesc(shape, p.otherDtype, ACL_FORMAT_ND);
    if (!isBool) {
        selfTensorDesc.ValueRange(-5, 5);
        otherTensorDesc.ValueRange(-5, 5);
    }
    TensorDesc outTensorDesc(shape, p.outDtype, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), p.expected);
}

INSTANTIATE_TEST_SUITE_P(
    RegBaseDtypeMatrix, MinimumComputeTypeMatrix,
    testing::Values(
        // 同 dtype · 不窄化：computeType = inDtype，needOutputCast = false
        ComputeTypeCase{ACL_INT8, ACL_INT8, ACL_INT8, ACL_SUCCESS, "same-dtype", "computeType=INT8, no cast"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_INT32, ACL_SUCCESS, "same-dtype", "computeType=INT32, no cast"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=FLOAT, no cast"},
        // 同 dtype · 整型窄化：按输入类型计算后结果 Cast
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_INT8, ACL_SUCCESS, "same-dtype", "computeType=INT16->cast INT8"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_INT16, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast INT16"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_INT8, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast INT8"},
        ComputeTypeCase{ACL_INT64, ACL_INT64, ACL_INT32, ACL_SUCCESS, "same-dtype", "computeType=INT64->cast INT32"},
        // 同 dtype · 变号（signed->unsigned）：按输入类型计算后结果 Cast
        ComputeTypeCase{ACL_INT8, ACL_INT8, ACL_UINT8, ACL_SUCCESS, "same-dtype", "computeType=INT8->cast UINT8"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_UINT8, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast UINT8"},
        // 同 dtype · INT16：按输入 INT16 计算
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_INT16, ACL_SUCCESS, "same-dtype", "computeType=INT16, no cast"},
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=INT16->cast FLOAT"},
        ComputeTypeCase{ACL_INT16, ACL_INT16, ACL_INT32, ACL_SUCCESS, "same-dtype", "computeType=INT16->cast INT32"},
        // 同 dtype · 整型->浮点：按输入类型计算后结果 Cast
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=INT32->cast FLOAT"},
        ComputeTypeCase{ACL_INT64, ACL_INT64, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=INT64->cast FLOAT"},
        ComputeTypeCase{ACL_UINT8, ACL_UINT8, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=UINT8->cast FLOAT"},
        // 同 dtype · 浮点->浮点窄化
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_FLOAT16, ACL_SUCCESS, "same-dtype",
                        "computeType=FLOAT->cast FLOAT16"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_BF16, ACL_SUCCESS, "same-dtype", "computeType=FLOAT->cast BF16"},
        // 同 dtype · DOUBLE / BOOL：DOUBLE 保持原类型（AICPU 参考实现支持），BOOL 走 LogicalAnd
        ComputeTypeCase{ACL_DOUBLE, ACL_DOUBLE, ACL_DOUBLE, ACL_SUCCESS, "same-dtype", "computeType=DOUBLE, no cast"},
        ComputeTypeCase{ACL_DOUBLE, ACL_DOUBLE, ACL_FLOAT, ACL_SUCCESS, "same-dtype", "computeType=DOUBLE->cast FLOAT"},
        ComputeTypeCase{ACL_BOOL, ACL_BOOL, ACL_BOOL, ACL_SUCCESS, "same-dtype", "computeType=BOOL -> LogicalAnd"},
        // 混合 dtype · 推导 INT16：按 INT16 计算
        ComputeTypeCase{ACL_INT8, ACL_INT16, ACL_INT16, ACL_SUCCESS, "mixed-dtype",
                        "promote=INT16->computeType=INT32->cast INT16"},
        ComputeTypeCase{ACL_INT16, ACL_INT8, ACL_INT16, ACL_SUCCESS, "mixed-dtype",
                        "promote=INT16->computeType=INT32->cast INT16"},
        ComputeTypeCase{ACL_INT8, ACL_INT16, ACL_INT8, ACL_SUCCESS, "mixed-dtype",
                        "promote=INT16->computeType=INT32->cast INT8"},
        // 混合 dtype · 推导 INT32 / INT64 / FLOAT
        ComputeTypeCase{ACL_INT8, ACL_INT32, ACL_INT32, ACL_SUCCESS, "mixed-dtype", "promote=INT32, no cast"},
        ComputeTypeCase{ACL_INT8, ACL_INT32, ACL_INT64, ACL_SUCCESS, "mixed-dtype", "promote=INT32->cast INT64"},
        ComputeTypeCase{ACL_INT32, ACL_INT64, ACL_INT64, ACL_SUCCESS, "mixed-dtype", "promote=INT64, no cast"},
        ComputeTypeCase{ACL_INT32, ACL_FLOAT, ACL_FLOAT, ACL_SUCCESS, "mixed-dtype", "promote=FLOAT, no cast"},
        ComputeTypeCase{ACL_INT8, ACL_FLOAT16, ACL_FLOAT, ACL_SUCCESS, "mixed-dtype", "promote=FLOAT16->cast FLOAT"},
        ComputeTypeCase{ACL_BOOL, ACL_INT32, ACL_INT32, ACL_SUCCESS, "mixed-dtype", "promote=INT32, no cast"},
        // 非法组合 · 浮点提升结果不可 Cast 到整型 out
        ComputeTypeCase{ACL_INT32, ACL_FLOAT, ACL_INT32, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "promote=FLOAT cannot cast to INT32"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_INT32, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "FLOAT cannot cast to INT32"},
        ComputeTypeCase{ACL_FLOAT16, ACL_INT8, ACL_INT8, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "promote=FLOAT16 cannot cast to INT8"},
        // 非法组合 · 非 BOOL 提升结果不可 Cast 到 BOOL out
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_BOOL, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "INT32 cannot cast to BOOL"},
        ComputeTypeCase{ACL_FLOAT, ACL_FLOAT, ACL_BOOL, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "FLOAT cannot cast to BOOL"},
        // 非法组合 · dtype 不在支持列表
        ComputeTypeCase{ACL_UINT16, ACL_UINT16, ACL_UINT16, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "UINT16 not in support list"},
        ComputeTypeCase{ACL_INT32, ACL_INT32, ACL_UINT16, ACLNN_ERR_PARAM_INVALID, "invalid",
                        "UINT16 out not in support list"}));

// 同 dtype · 0-dim 标量：self 与 other（标量）同为 INT16，走同 dtype 分支按 INT16 计算

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_tensor_int16_scalar_same_dtype)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto otherTensorDesc = TensorDesc({}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto outTensorDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}

// 混合 dtype · 0-dim 标量 + 窄化 out：标量 INT8 与张量 INT16 推导 INT16，结果 Cast 到 INT8

TEST_F(l2_minimum_test, aclnnMinimum_ascend950_int16_tensor_int8_scalar_narrow)
{
    MaxMinSocGuard socGuard;

    auto selfTensorDesc = TensorDesc({2, 3}, ACL_INT16, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto otherTensorDesc = TensorDesc({}, ACL_INT8, ACL_FORMAT_ND).ValueRange(-5, 5);
    auto outTensorDesc = TensorDesc({2, 3}, ACL_INT8, ACL_FORMAT_ND);

    auto ut = OP_API_UT(aclnnMinimum, INPUT(selfTensorDesc, otherTensorDesc), OUTPUT(outTensorDesc));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACL_SUCCESS);
}
