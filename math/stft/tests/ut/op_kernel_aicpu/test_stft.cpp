/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <complex>
#include "utils/aicpu_test_utils.h"
#include "cpu_kernel_utils.h"
#include "node_def_builder.h"

using namespace aicpu;
using std::string;

namespace {
TEST(STFTAicpu, RealImpulse)
{
    float x[] = {1, 0, 0, 0};
    std::complex<float> out[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_FLOAT, {4}, x}).Output({"y", DT_COMPLEX64, {3, 1}, out}).Attr("n_fft", 4);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (auto z : out) {
        EXPECT_EQ(z, std::complex<float>(1, 0));
    }
}

TEST(STFTAicpu, ComplexWindowAndNormalization)
{
    double x[] = {1, 0, 0, 0};
    std::complex<float> window[] = {{0, 2}, {1, 0}, {1, 0}, {1, 0}};
    std::complex<double> out[4] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_DOUBLE, {4}, x})
        .Input({"window", DT_COMPLEX64, {4}, window})
        .Output({"y", DT_COMPLEX128, {4, 1}, out})
        .Attr("n_fft", 4)
        .Attr("normalized", true)
        .Attr("onesided", false);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (auto z : out) {
        EXPECT_EQ(z, std::complex<double>(0, 1));
    }
}

TEST(STFTAicpu, RealPairsBatched)
{
    std::complex<double> x[] = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
    double out[8] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_COMPLEX128, {2, 2}, x})
        .Output({"y", DT_DOUBLE, {2, 1, 2, 2}, out})
        .Attr("n_fft", 1)
        .Attr("hop_length", 1)
        .Attr("onesided", false)
        .Attr("return_complex", false);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_OK);
    for (int i = 0; i < 8; ++i) {
        EXPECT_EQ(out[i], i + 1);
    }
}

TEST(STFTAicpu, RejectOneSidedComplex)
{
    std::complex<float> x[4] = {};
    std::complex<float> out[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_COMPLEX64, {4}, x})
        .Output({"y", DT_COMPLEX64, {3, 1}, out})
        .Attr("n_fft", 4)
        .Attr("onesided", true);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(STFTAicpu, RejectShortWindow)
{
    float x[4] = {};
    float window[1] = {1};
    std::complex<float> out[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_FLOAT, {4}, x})
        .Input({"window", DT_FLOAT, {1}, window})
        .Output({"y", DT_COMPLEX64, {3, 1}, out})
        .Attr("n_fft", 4);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(STFTAicpu, MissingFftSize)
{
    float x[4] = {};
    std::complex<float> out[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_FLOAT, {4}, x}).Output({"y", DT_COMPLEX64, {3, 1}, out});
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(STFTAicpu, UnsupportedInput)
{
    int32_t x[4] = {};
    std::complex<float> y[3] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_INT32, {4}, x}).Output({"y", DT_COMPLEX64, {3, 1}, y}).Attr("n_fft", 4);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}

TEST(STFTAicpu, WrongOutputLength)
{
    float x[4] = {};
    std::complex<float> y[2] = {};
    auto node = CpuKernelUtils::CreateNodeDef();
    NodeDefBuilder builder(node.get(), "STFT", "STFT");
    builder.Input({"x", DT_FLOAT, {4}, x}).Output({"y", DT_COMPLEX64, {2, 1}, y}).Attr("n_fft", 4);
    RUN_KERNEL(node, HOST, KERNEL_STATUS_PARAM_INVALID);
}
} // namespace
