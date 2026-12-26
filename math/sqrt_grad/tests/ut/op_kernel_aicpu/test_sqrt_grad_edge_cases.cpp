/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <complex>
#include <limits>

#include "gtest/gtest.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"
#include "utils/aicpu_test_utils.h"

namespace {
TEST(SqrtGradEdgeCases, ComplexZeroAndNanWriteOutput)
{
    constexpr int64_t kCount = 3;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    using Complex = std::complex<float>;
    Complex x[kCount] = {Complex{}, Complex(nan, 1.0F), Complex(1.0F, 1.0F)};
    Complex dy[kCount] = {Complex(2.0F, 2.0F), Complex(1.0F, 1.0F), Complex(2.0F, 2.0F)};
    Complex output[kCount] = {};
    auto node = aicpu::CpuKernelUtils::CreateNodeDef();
    aicpu::NodeDefBuilder(node.get(), "SqrtGrad", "SqrtGrad")
        .Input({"x1", aicpu::DT_COMPLEX64, {kCount}, x})
        .Input({"x2", aicpu::DT_COMPLEX64, {kCount}, dy})
        .Output({"y", aicpu::DT_COMPLEX64, {kCount}, output});
    std::string node_def_str;
    node->SerializeToString(node_def_str);
    aicpu::CpuKernelContext ctx(aicpu::HOST);
    EXPECT_EQ(ctx.Init(node.get()), aicpu::KERNEL_STATUS_OK);
    const uint32_t ret = aicpu::CpuKernelRegister::Instance().RunCpuKernel(ctx);
    EXPECT_EQ(ret, aicpu::KERNEL_STATUS_OK);
    EXPECT_TRUE(std::isnan(output[0].real()) || std::isinf(output[0].real()));
    EXPECT_TRUE(std::isnan(output[0].imag()) || std::isinf(output[0].imag()));
    EXPECT_TRUE(std::isnan(output[1].real()));
    EXPECT_TRUE(std::isnan(output[1].imag()));
    EXPECT_EQ(output[2], Complex(0.0F, 1.0F));
}
} // namespace
