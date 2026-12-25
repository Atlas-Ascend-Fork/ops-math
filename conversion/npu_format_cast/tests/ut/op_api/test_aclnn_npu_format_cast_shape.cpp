/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <memory>
#include <vector>

#include "conversion/npu_format_cast/op_host/op_api/aclnn_npu_format_cast.h"
#include "gtest/gtest.h"
#include "op_api_ut_common/tensor_desc.h"
#include "opdev/platform.h"

using namespace op;

class NpuFormatCastShapeTest : public testing::Test {
protected:
    void SetUp() override
    {
        prevSocVersion_ = GetCurrentPlatformInfo().GetSocVersion();
        SetPlatformSocVersion(SocVersion::ASCEND910B);
    }

    void TearDown() override { SetPlatformSocVersion(prevSocVersion_); }

private:
    SocVersion prevSocVersion_ = SocVersion::ASCEND910B;
};

TEST_F(NpuFormatCastShapeTest, NdToNzUsesAdditionalDtypeForC0)
{
    auto srcTensor = TensorDesc({17, 65}, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    const struct {
        int dtype;
        int64_t c1;
        int64_t c0;
    } cases[] = {{-1, 5, 16}, {ACL_FLOAT4_E2M1, 2, 64}, {ACL_FLOAT4_E1M2, 2, 64}, {ACL_HIFLOAT4, 2, 64}};

    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.dtype);
        int64_t* dstShape = nullptr;
        uint64_t dstShapeSize = 0;
        int actualFormat = ACL_FORMAT_UNDEFINED;

        const auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(
            srcTensor.get(), ACL_FORMAT_FRACTAL_NZ, testCase.dtype, &dstShape, &dstShapeSize, &actualFormat);
        const std::unique_ptr<int64_t[]> shape(dstShape);
        ASSERT_EQ(ret, ACLNN_SUCCESS);
        ASSERT_NE(shape, nullptr);
        ASSERT_EQ(dstShapeSize, 4U);
        EXPECT_EQ(std::vector<int64_t>(shape.get(), shape.get() + dstShapeSize),
                  (std::vector<int64_t>{testCase.c1, 2, 16, testCase.c0}));
        EXPECT_EQ(actualFormat, ACL_FORMAT_FRACTAL_NZ);
    }
}

TEST_F(NpuFormatCastShapeTest, NchwToNc1hwc0Uses64ForFourBitDtype)
{
    auto srcTensor = TensorDesc({1, 65, 2, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    int64_t* dstShape = nullptr;
    uint64_t dstShapeSize = 0;
    int actualFormat = ACL_FORMAT_UNDEFINED;

    const auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(srcTensor.get(), ACL_FORMAT_NC1HWC0, ACL_FLOAT4_E2M1,
                                                              &dstShape, &dstShapeSize, &actualFormat);
    const std::unique_ptr<int64_t[]> shape(dstShape);
    ASSERT_EQ(ret, ACLNN_SUCCESS);
    ASSERT_NE(shape, nullptr);
    ASSERT_EQ(dstShapeSize, 5U);
    EXPECT_EQ(std::vector<int64_t>(shape.get(), shape.get() + dstShapeSize), (std::vector<int64_t>{1, 2, 2, 3, 64}));
    EXPECT_EQ(actualFormat, ACL_FORMAT_NC1HWC0);
}

TEST_F(NpuFormatCastShapeTest, RejectsUnsupportedAdditionalDtype)
{
    auto srcTensor = TensorDesc({1, 65, 2, 3}, ACL_FLOAT16, ACL_FORMAT_NCHW).ToAclType();
    int64_t* dstShape = nullptr;
    uint64_t dstShapeSize = 0;
    int actualFormat = ACL_FORMAT_UNDEFINED;

    const auto ret = aclnnNpuFormatCastCalculateSizeAndFormat(srcTensor.get(), ACL_FORMAT_NC1HWC0, ACL_INT4, &dstShape,
                                                              &dstShapeSize, &actualFormat);
    const std::unique_ptr<int64_t[]> shape(dstShape);
    EXPECT_EQ(ret, ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(shape, nullptr);
    EXPECT_EQ(dstShapeSize, 0U);
    EXPECT_EQ(actualFormat, ACL_FORMAT_UNDEFINED);
}

TEST_F(NpuFormatCastShapeTest, NzToNdRejectsZeroN0)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    const std::vector<int64_t> viewShape = {9, 0};
    auto srcTensor = TensorDesc(viewShape, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, {0, 1, 0, 16}).ToAclType();
    auto dstTensor = TensorDesc(viewShape, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;

    EXPECT_EQ(aclnnNpuFormatCastGetWorkspaceSize(srcTensor.get(), dstTensor.get(), &workspaceSize, &executor),
              ACLNN_ERR_PARAM_INVALID);
    EXPECT_EQ(executor, nullptr);
}

TEST_F(NpuFormatCastShapeTest, NdToNzRejectsMismatchedStorageShape)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    const std::vector<int64_t> viewShape = {32, 64};
    auto src = TensorDesc(viewShape, ACL_FLOAT16, ACL_FORMAT_ND).ToAclType();
    // Expected [4, 2, 16, 16]. Also reject layouts with the correct element count.
    const std::vector<std::vector<int64_t>> invalidShapes = {
        {1, 1, 16, 16}, {2, 4, 16, 16}, {4, 4, 8, 16}, {2, 2, 16, 32}};
    for (const auto& shape : invalidShapes) {
        SCOPED_TRACE(testing::PrintToString(shape));
        auto dst = TensorDesc(viewShape, ACL_FLOAT16, ACL_FORMAT_FRACTAL_NZ, {}, 0, shape).ToAclType();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        EXPECT_EQ(aclnnNpuFormatCastGetWorkspaceSize(src.get(), dst.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(executor, nullptr);
    }
}

TEST_F(NpuFormatCastShapeTest, NdToNzChecksBatchedStorageShape)
{
    SetPlatformSocVersion(SocVersion::ASCEND950);
    const std::vector<int64_t> viewShape = {3, 17, 31};
    const struct {
        aclFormat format;
        aclDataType dtype;
        std::vector<int64_t> storageShape;
    } cases[] = {
        {ACL_FORMAT_FRACTAL_NZ, ACL_FLOAT16, {3, 2, 2, 16, 16}},
        {ACL_FORMAT_FRACTAL_NZ_C0_16, ACL_INT8, {3, 2, 2, 16, 16}},
        {ACL_FORMAT_FRACTAL_NZ_C0_32, ACL_INT8, {3, 1, 2, 16, 32}},
    };
    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.format);
        auto src = TensorDesc(viewShape, testCase.dtype, ACL_FORMAT_ND).ToAclType();
        auto shape = testCase.storageShape;
        auto dst = TensorDesc(viewShape, testCase.dtype, testCase.format, {}, 0, shape).ToAclType();
        uint64_t workspaceSize = 0;
        aclOpExecutor* executor = nullptr;
        ASSERT_EQ(aclnnNpuFormatCastGetWorkspaceSize(src.get(), dst.get(), &workspaceSize, &executor), ACLNN_SUCCESS);
        ASSERT_NE(executor, nullptr);
        aclDestroyAclOpExecutor(executor);

        --shape[0];
        auto invalidDst = TensorDesc(viewShape, testCase.dtype, testCase.format, {}, 0, shape).ToAclType();
        executor = nullptr;
        EXPECT_EQ(aclnnNpuFormatCastGetWorkspaceSize(src.get(), invalidDst.get(), &workspaceSize, &executor),
                  ACLNN_ERR_PARAM_INVALID);
        EXPECT_EQ(executor, nullptr);
    }
}
