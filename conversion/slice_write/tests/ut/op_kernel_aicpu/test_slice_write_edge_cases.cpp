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
#include <string>

#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

namespace {
uint32_t RunSliceWriteKernel(const std::shared_ptr<aicpu::NodeDef>& node)
{
    std::string serialized;
    node->SerializeToString(serialized);
    aicpu::CpuKernelContext ctx(aicpu::HOST);
    const uint32_t init_ret = ctx.Init(node.get());
    if (init_ret != aicpu::KERNEL_STATUS_OK) {
        return init_ret;
    }
    return aicpu::CpuKernelRegister::Instance().RunCpuKernel(ctx);
}

TEST(SliceWriteEdgeCases, RejectEmptyBeginTensor)
{
    constexpr int64_t kCount = 2;
    float input[kCount] = {1.0F, 2.0F};
    int32_t begin = 0;
    float value = 3.0F;
    auto node = aicpu::CpuKernelUtils::CreateNodeDef();
    aicpu::NodeDefBuilder(node.get(), "SliceWrite", "SliceWrite")
        .Input({"x", aicpu::DT_FLOAT, {kCount}, input})
        .Input({"begin", aicpu::DT_INT32, {0}, &begin})
        .Input({"value", aicpu::DT_FLOAT, {1}, &value})
        .Output({"x", aicpu::DT_FLOAT, {kCount}, input});
    EXPECT_EQ(RunSliceWriteKernel(node), aicpu::KERNEL_STATUS_INNER_ERROR);
    EXPECT_EQ(input[0], 1.0F);
    EXPECT_EQ(input[1], 2.0F);
}

TEST(SliceWriteEdgeCases, RejectNegativeBeginOffset)
{
    constexpr int64_t kCount = 2;
    float input[kCount] = {1.0F, 2.0F};
    int32_t begin = -1;
    float value = 3.0F;
    auto node = aicpu::CpuKernelUtils::CreateNodeDef();
    aicpu::NodeDefBuilder(node.get(), "SliceWrite", "SliceWrite")
        .Input({"x", aicpu::DT_FLOAT, {kCount}, input})
        .Input({"begin", aicpu::DT_INT32, {1}, &begin})
        .Input({"value", aicpu::DT_FLOAT, {1}, &value})
        .Output({"x", aicpu::DT_FLOAT, {kCount}, input});
    EXPECT_EQ(RunSliceWriteKernel(node), aicpu::KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(input[0], 1.0F);
    EXPECT_EQ(input[1], 2.0F);
}

TEST(SliceWriteEdgeCases, RejectMismatchedValueDataType)
{
    constexpr int64_t kCount = 2;
    float input[kCount] = {1.0F, 2.0F};
    int32_t begin = 0;
    int32_t value = 3;
    auto node = aicpu::CpuKernelUtils::CreateNodeDef();
    aicpu::NodeDefBuilder(node.get(), "SliceWrite", "SliceWrite")
        .Input({"x", aicpu::DT_FLOAT, {kCount}, input})
        .Input({"begin", aicpu::DT_INT32, {1}, &begin})
        .Input({"value", aicpu::DT_INT32, {1}, &value})
        .Output({"x", aicpu::DT_FLOAT, {kCount}, input});
    EXPECT_EQ(RunSliceWriteKernel(node), aicpu::KERNEL_STATUS_PARAM_INVALID);
    EXPECT_EQ(input[0], 1.0F);
    EXPECT_EQ(input[1], 2.0F);
}
} // namespace
