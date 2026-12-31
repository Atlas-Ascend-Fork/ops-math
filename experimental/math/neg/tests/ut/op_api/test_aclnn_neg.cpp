/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <memory>
#include <vector>
#include <gtest/gtest.h>
#include "aclnn/acl_meta.h"
#include "opdev/common_types.h"
#include "opdev/platform.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/framework_op.h"
#include "opdev/tensor_view_utils.h"
#include "../../../op_api/neg.h"

// The API UT launcher does not enqueue AI Core kernels. Observe the real L2 dispatch
// and evaluate the packed stride-two addresses on the CPU before the views expire.
namespace l0op {
static thread_local bool g_packed = false;
static thread_local bool g_staged = false;

static const aclTensor* ProbePackedNeg(const aclTensor* x, aclTensor* y, aclOpExecutor*)
{
    g_packed = true;
    const auto& shape = y->GetViewShape();
    if (shape.GetDimNum() == 2 && shape[1] == 1) {
        const auto* input = static_cast<const float*>(x->GetData());
        auto* output = static_cast<float*>(y->GetData());
        for (int64_t i = 0; i < shape[0]; ++i) {
            output[i] = -input[2 * i];
        }
    }
    return y;
}

static const aclTensor* ObserveContiguous(const aclTensor* x, aclOpExecutor* executor)
{
    g_staged = !op::IsContiguous(x);
    return Contiguous(x, executor);
}
} // namespace l0op

namespace op {
static aclnnStatus ObserveCopy(const aclTensor* src, const aclTensor* dst, aclOpExecutor* executor)
{
    l0op::g_staged = true;
    return CopyNpuToNpu(src, dst, executor);
}
} // namespace op

// Keep these probes local to this translation unit and retain the normal cache lookup.
// The macro names intentionally match the intercepted l0op/op function identifiers.
#pragma redefine_extname aclnnNegGetWorkspaceSize negViewQuery
#pragma redefine_extname aclnnNeg negViewRun
#pragma redefine_extname aclnnInplaceNegGetWorkspaceSize negInplaceViewQuery
#pragma redefine_extname aclnnInplaceNeg negInplaceViewRun
#define NegAiCore ProbePackedNeg
#define Contiguous ObserveContiguous
#define CopyNpuToNpu ObserveCopy
#include "../../../op_api/aclnn_neg.cpp"
#undef CopyNpuToNpu
#undef Contiguous
#undef NegAiCore

namespace {
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

TensorPtr Tensor(float* data, int64_t storage, const std::vector<int64_t>& shape, const std::vector<int64_t>& strides,
                 int64_t viewOffset = 0, int64_t storageOffset = 0)
{
    TensorPtr tensor(aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), viewOffset, ACL_FORMAT_ND,
                                     &storage, 1, data),
                     aclDestroyTensor);
    if (tensor) {
        tensor->SetStorageOffset(storageOffset);
    }
    return tensor;
}

class NegViews : public testing::Test {
protected:
    void SetUp() override { op::SetPlatformSocVersion(op::SocVersion::ASCEND950); }
    void TearDown() override { op::SetPlatformSocVersion(previous_); }

    void Query(const TensorPtr& x, const TensorPtr& y, aclnnStatus expected, bool staged = false)
    {
        ASSERT_TRUE(x);
        ASSERT_TRUE(y);
        l0op::g_packed = false;
        l0op::g_staged = false;
        uint64_t workspace = 0;
        aclOpExecutor* executor = nullptr;
        const auto status = aclnnNegGetWorkspaceSize(x.get(), y.get(), &workspace, &executor);
        EXPECT_EQ(status, expected);
        if (expected == ACLNN_SUCCESS) {
            EXPECT_NE(executor, nullptr);
            EXPECT_EQ(l0op::g_staged, staged);
            EXPECT_EQ(l0op::g_packed, !staged && !op::IsContiguous(x.get()));
            if (l0op::g_packed && executor != nullptr) {
                EXPECT_NE(aclSetAclOpExecutorRepeatable(executor), ACLNN_SUCCESS);
            }
        } else {
            EXPECT_EQ(executor, nullptr);
            EXPECT_FALSE(l0op::g_packed);
            EXPECT_FALSE(l0op::g_staged);
        }
        if (executor != nullptr) {
            aclDestroyAclOpExecutor(executor);
        }
    }

private:
    const op::SocVersion previous_ = op::GetCurrentPlatformInfo().GetSocVersion();
};

TEST_F(NegViews, repeated_packed_queries_preserve_offsets)
{
    std::vector<float> input(16);
    std::vector<float> output(8);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>(i + 1);
    }
    for (int64_t offset : {0, 3}) {
        auto x = Tensor(input.data(), 16, {4}, {2}, 1, offset);
        auto y = Tensor(output.data(), 8, {4}, {1}, 0, offset);
        for (int i = 0; i < 2; ++i) {
            input[offset + 1] += 1.0f;
            Query(x, y, ACLNN_SUCCESS);
            for (int64_t j = 0; j < 4; ++j) {
                EXPECT_FLOAT_EQ(output[offset + j], -input[offset + 1 + 2 * j]);
            }
            EXPECT_EQ(x->GetStorageOffset(), offset);
            EXPECT_EQ(x->GetViewOffset(), 1);
            EXPECT_EQ(x->GetViewStrides()[0], 2);
            EXPECT_EQ(x->GetStorageShape().GetShapeSize(), 16);
            EXPECT_EQ(y->GetStorageShape().GetShapeSize(), 8);
            EXPECT_EQ(y->GetStorageOffset(), offset);
            EXPECT_EQ(y->GetViewOffset(), 0);
            EXPECT_EQ(x->GetData(), input.data() + offset + 1);
            EXPECT_EQ(y->GetData(), output.data() + offset);
        }
    }
}

TEST_F(NegViews, reject_combined_offset_overrun_before_fallback)
{
    std::vector<float> input(2048);
    std::vector<float> output(1024);
    auto y = Tensor(output.data(), 80, {5, 16}, {16, 1});
    Query(Tensor(input.data(), 128, {5, 16}, {24, 1}, 4, 12), y, ACLNN_SUCCESS);
    Query(Tensor(input.data(), 128, {5, 16}, {24, 1}, 4, 13), y, ACLNN_ERR_PARAM_INVALID);
    auto transposedOut = Tensor(output.data(), 1024, {2, 64, 8}, {512, 8, 1});
    Query(Tensor(input.data(), 2048, {2, 64, 8}, {16, 32, 1}, 3, 5), transposedOut, ACLNN_SUCCESS);
    Query(Tensor(input.data(), 2048, {2, 64, 8}, {16, 32, 1}, 3, 6), transposedOut, ACLNN_ERR_PARAM_INVALID);
    auto x = Tensor(input.data(), 16, {4}, {2});
    Query(x, Tensor(output.data(), 8, {4}, {1}, 1, 4), ACLNN_ERR_PARAM_INVALID);
    Query(x, Tensor(output.data(), 8, {4}, {1}, 0, 5), ACLNN_ERR_PARAM_INVALID);
    Query(Tensor(input.data(), 16, {4}, {2}, 1, -1), Tensor(output.data(), 4, {4}, {1}), ACLNN_ERR_PARAM_INVALID);
    Query(Tensor(input.data(), 16, {4}, {2}, 1, INT64_MAX), Tensor(output.data(), 4, {4}, {1}),
          ACLNN_ERR_PARAM_INVALID);
}

TEST_F(NegViews, valid_unsupported_stride_still_stages)
{
    std::vector<float> input(16);
    std::vector<float> output(4);
    auto y = Tensor(output.data(), 4, {4}, {1});
    Query(Tensor(input.data(), 16, {4}, {3}, 1, 5), y, ACLNN_SUCCESS, true);
    Query(Tensor(input.data(), 16, {4}, {3}, 1, 6), y, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(NegViews, disjoint_then_overlapping_same_shapes)
{
    std::vector<float> data(6144);
    auto x = Tensor(data.data(), 4096, {2048}, {2});
    Query(x, Tensor(data.data() + 4096, 2048, {2048}, {1}), ACLNN_SUCCESS);
    Query(x, Tensor(data.data() + 2048, 2048, {2048}, {1}), ACLNN_SUCCESS, true);
    Query(x, Tensor(data.data(), 2048, {2048}, {1}), ACLNN_SUCCESS, true);
    Query(x, Tensor(data.data() + 4095, 2048, {2048}, {1}), ACLNN_SUCCESS);
}

TEST_F(NegViews, offsets_move_the_overlap_boundary)
{
    std::vector<float> data(32);
    auto x = Tensor(data.data() + 4, 16, {4}, {2}, 1, 2);
    Query(x, Tensor(data.data(), 8, {4}, {1}, 0, 3), ACLNN_SUCCESS);
    Query(x, Tensor(data.data(), 8, {4}, {1}, 0, 4), ACLNN_SUCCESS, true);
    Query(x, Tensor(data.data() + 13, 4, {4}, {1}), ACLNN_SUCCESS, true);
    Query(x, Tensor(data.data() + 14, 4, {4}, {1}), ACLNN_SUCCESS);
}

TEST_F(NegViews, reject_overflow_in_strides_and_byte_addresses)
{
    std::vector<float> data(16);
    auto y = Tensor(data.data() + 8, 4, {4}, {1});
    Query(Tensor(data.data(), 8, {4}, {INT64_MAX}), y, ACLNN_ERR_PARAM_INVALID);
    Query(Tensor(data.data(), INT64_MAX, {4}, {2}, 0, INT64_MAX / sizeof(float)), y, ACLNN_ERR_PARAM_INVALID);
    auto* nearEnd = reinterpret_cast<float*>(UINTPTR_MAX - sizeof(float) + 1);
    Query(Tensor(nearEnd, 8, {4}, {2}), y, ACLNN_ERR_PARAM_INVALID);
}

TEST_F(NegViews, dense_aliases_only_stage_shifted_writes)
{
    std::vector<float> data(16);
    auto x = Tensor(data.data(), 8, {8}, {1});
    Query(x, Tensor(data.data() + 8, 8, {8}, {1}), ACLNN_SUCCESS);
    Query(x, Tensor(data.data() + 1, 8, {8}, {1}), ACLNN_SUCCESS, true);
    Query(x, x, ACLNN_SUCCESS);
}

TEST_F(NegViews, legacy_soc_stages_strided_inputs)
{
    std::vector<float> input(16);
    std::vector<float> output(4);
    for (const auto soc : {op::SocVersion::ASCEND910B, op::SocVersion::ASCEND910_93}) {
        op::SetPlatformSocVersion(soc);
        Query(Tensor(input.data(), 16, {4}, {2}), Tensor(output.data(), 4, {4}, {1}), ACLNN_SUCCESS, true);
    }
}
} // namespace
