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
