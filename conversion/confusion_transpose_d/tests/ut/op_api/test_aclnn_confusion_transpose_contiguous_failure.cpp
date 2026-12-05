/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gtest/gtest.h"
#include "op_api_ut_common/op_api_ut.h"
#include "opdev/op_dfx.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/contiguous.h"
#include "../../../op_api/confusion_transpose.h"

namespace l0op {
static thread_local bool contiguousCalled = false;
static const aclTensor* FailContiguous(const aclTensor* x, aclOpExecutor*)
{
    contiguousCalled = true;
    EXPECT_FALSE(op::IsContiguous(x));
    return nullptr;
}

static const aclTensor* UnexpectedTranspose(const aclTensor*, const aclIntArray*, const aclIntArray*, bool, aclTensor*,
                                            aclOpExecutor*)
{
    ADD_FAILURE() << "ConfusionTransposeD was called after Contiguous failed";
    return nullptr;
}
} // namespace l0op

// Compile an isolated copy of the entry point so other ACLNN tests keep their real L0 functions.
#pragma redefine_extname aclnnConfusionTransposeGetWorkspaceSize testContiguousFailureGetWorkspaceSize
#pragma redefine_extname aclnnConfusionTranspose testContiguousFailure
// A cache hit would bypass the injected Contiguous call.
#undef L2_DFX_PHASE_1
#define L2_DFX_PHASE_1 L2_DFX_PHASE_1_WITHOUT_CACHE
#define Contiguous FailContiguous
#define ConfusionTransposeD UnexpectedTranspose
#include "../../../op_api/aclnn_confusion_transpose.cpp"
#undef ConfusionTransposeD
#undef Contiguous

TEST(ConfusionTransposePhaseOneTest, propagates_contiguous_failure)
{
    const std::vector<int64_t> shape{2, 3};
    auto x = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND, {1, 2}, 0, {3, 2});
    auto out = TensorDesc(shape, ACL_FLOAT, ACL_FORMAT_ND);
    auto perm = IntArrayDesc(std::vector<int64_t>{1, 0});
    auto target = IntArrayDesc(shape);
    l0op::contiguousCalled = false;
    auto ut = OP_API_UT(aclnnConfusionTranspose, INPUT(x, perm, target, true), OUTPUT(out));
    uint64_t workspaceSize = 0;
    EXPECT_EQ(ut.TestGetWorkspaceSize(&workspaceSize), ACLNN_ERR_INNER_NULLPTR);
    EXPECT_TRUE(l0op::contiguousCalled);
}
