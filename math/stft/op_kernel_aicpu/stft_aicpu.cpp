/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "stft_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include <cmath>
#include <complex>
#include <vector>
#include <unsupported/Eigen/FFT>
namespace aicpu {
namespace {
constexpr uint32_t INPUTS_WITH_WINDOW = 2;
constexpr size_t BATCHED_RANK = 2;
constexpr int64_t WINDOW_CENTER_DIVISOR = 2;
constexpr int64_t SPECTRUM_HALF_DIVISOR = 2;
constexpr int64_t ONESIDED_EXTRA_BINS = 1;
constexpr int64_t REAL_IMAG_COMPONENTS = 2;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr const char* STFT_OP_NAME = "STFT";
constexpr int64_t DEFAULT_HOP_DIVISOR = 4;
constexpr uint32_t WINDOW_INPUT = 1;
using Complex = std::complex<double>;

bool IsComplex(DataType type) { return type == DT_COMPLEX64 || type == DT_COMPLEX128; }

bool IsDouble(DataType type) { return type == DT_DOUBLE || type == DT_COMPLEX128; }

bool IsSupported(DataType type) { return IsComplex(type) || type == DT_FLOAT || type == DT_DOUBLE; }

Complex Read(const Tensor* tensor, int64_t index)
{
    const auto* data = tensor->GetData();
    switch (tensor->GetDataType()) {
        case DT_COMPLEX128:
            return static_cast<const Complex*>(data)[index];
        case DT_COMPLEX64:
            return static_cast<const std::complex<float>*>(data)[index];
        case DT_DOUBLE:
            return static_cast<const double*>(data)[index];
        default:
            return static_cast<const float*>(data)[index];
    }
}

struct FrameParams {
    int64_t batch;
    int64_t length;
    int64_t fft;
    int64_t hop;
    int64_t window;
    int64_t frames;
    int64_t bins;
    bool normalized;
};

template <typename T>
void Transform(const Tensor* input, const Tensor* window, Tensor* output, const FrameParams& frameParams)
{
    std::vector<Complex> weights(frameParams.fft);
    const int64_t left = (frameParams.fft - frameParams.window) / WINDOW_CENTER_DIVISOR;
    for (int64_t i = 0; i < frameParams.window; ++i) {
        weights[left + i] = window ? Read(window, i) : Complex(1.0, 0.0);
    }
    std::vector<Complex> frame(frameParams.fft);
    std::vector<Complex> spectrum(frameParams.fft);
    Eigen::FFT<double> fft;
    const double scale = frameParams.normalized ? std::sqrt(static_cast<double>(frameParams.fft)) : 1.0;
    auto* values = static_cast<T*>(output->GetData());
    for (int64_t b = 0; b < frameParams.batch; ++b) {
        for (int64_t j = 0; j < frameParams.frames; ++j) {
            const int64_t start = b * frameParams.length + j * frameParams.hop;
            for (int64_t k = 0; k < frameParams.fft; ++k) {
                frame[k] = Read(input, start + k) * weights[k];
            }
            if (frameParams.fft == 1) {
                spectrum[0] = frame[0];
            } else {
                fft.fwd(spectrum, frame);
            }
            for (int64_t k = 0; k < frameParams.bins; ++k) {
                // Both complex and real-pair outputs use interleaved real and imaginary components.
                const int64_t offset = REAL_IMAG_COMPONENTS * ((b * frameParams.bins + k) * frameParams.frames + j);
                values[offset] = static_cast<T>(spectrum[k].real() / scale);
                values[offset + 1] = static_cast<T>(spectrum[k].imag() / scale);
            }
        }
    }
}
} // namespace

uint32_t STFTCpuKernel::Compute(CpuKernelContext& ctx)
{
    const auto count = ctx.GetInputsSize();
    KERNEL_CHECK_FALSE(count == 1 || count == INPUTS_WITH_WINDOW, KERNEL_STATUS_PARAM_INVALID,
                       "Expected x and an optional window, got %u inputs.", count);
    const auto status = NormalCheck(ctx, count, OUTPUT_COUNT);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    const Tensor* signal = ctx.Input(0);
    const Tensor* window = count == INPUTS_WITH_WINDOW ? ctx.Input(WINDOW_INPUT) : nullptr;
    const auto shape = signal->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE((shape.size() == 1 || shape.size() == BATCHED_RANK) && IsSupported(signal->GetDataType()) &&
                           (!window || IsSupported(window->GetDataType())),
                       KERNEL_STATUS_PARAM_INVALID,
                       "Expected rank-1 or rank-2 x and floating or complex inputs, got x=[%s] type %d and window type "
                       "%d (-1 if absent).",
                       VectorToString(shape).c_str(), static_cast<int>(signal->GetDataType()),
                       window ? static_cast<int>(window->GetDataType()) : -1);
    const bool hasComplex = IsComplex(signal->GetDataType()) || (window && IsComplex(window->GetDataType()));
    const bool highPrecision = IsDouble(signal->GetDataType()) || (window && IsDouble(window->GetDataType()));
    const bool onesided = ctx.GetAttr("onesided") ? ctx.GetAttr("onesided")->GetBool() : !hasComplex;
    KERNEL_CHECK_FALSE(!hasComplex || !onesided, KERNEL_STATUS_PARAM_INVALID,
                       "onesided=true is invalid for complex x or window. Set onesided=false.");
    const auto* fftAttr = ctx.GetAttr("n_fft");
    KERNEL_CHECK_NULLPTR(fftAttr, KERNEL_STATUS_PARAM_INVALID, "n_fft is required.");
    FrameParams frameParams{};
    frameParams.batch = shape.size() == BATCHED_RANK ? shape[0] : 1;
    frameParams.length = shape.back();
    frameParams.fft = fftAttr->GetInt();
    KERNEL_CHECK_FALSE(frameParams.fft > 0 && frameParams.fft <= frameParams.length && frameParams.fft <= INT32_MAX,
                       KERNEL_STATUS_PARAM_INVALID, "n_fft=%ld must be in [1, min(input length %ld, INT32_MAX)].",
                       frameParams.fft, frameParams.length);
    frameParams.hop = ctx.GetAttr("hop_length") ? ctx.GetAttr("hop_length")->GetInt() : 0;
    if (frameParams.hop == 0) {
        frameParams.hop = frameParams.fft / DEFAULT_HOP_DIVISOR;
    }
    frameParams.window = ctx.GetAttr("win_length") ? ctx.GetAttr("win_length")->GetInt() : 0;
    if (frameParams.window == 0) {
        frameParams.window = frameParams.fft;
    }
    KERNEL_CHECK_FALSE(frameParams.hop > 0, KERNEL_STATUS_PARAM_INVALID,
                       "Effective hop_length must be positive, got %ld.", frameParams.hop);
    KERNEL_CHECK_FALSE(frameParams.window > 0 && frameParams.window <= frameParams.fft, KERNEL_STATUS_PARAM_INVALID,
                       "win_length=%ld must be in [1, n_fft=%ld].", frameParams.window, frameParams.fft);
    if (window) {
        KERNEL_CHECK_FALSE(window->GetTensorShape()->GetDims() == 1 && window->NumElements() == frameParams.window,
                           KERNEL_STATUS_PARAM_INVALID, "Expected window shape [%ld], got [%s].", frameParams.window,
                           VectorToString(window->GetTensorShape()->GetDimSizes()).c_str());
    }
    frameParams.frames = 1 + (frameParams.length - frameParams.fft) / frameParams.hop;
    frameParams.bins = onesided ? frameParams.fft / SPECTRUM_HALF_DIVISOR + ONESIDED_EXTRA_BINS : frameParams.fft;
    frameParams.normalized = ctx.GetAttr("normalized") && ctx.GetAttr("normalized")->GetBool();
    auto* output = ctx.Output(0);
    const auto type = output->GetDataType();
    const int64_t components = IsComplex(type) ? 1 : REAL_IMAG_COMPONENTS;
    KERNEL_CHECK_FALSE(IsSupported(type) && IsDouble(type) == highPrecision, KERNEL_STATUS_PARAM_INVALID,
                       "Expected %s precision floating or complex output, got type %d.",
                       highPrecision ? "double" : "single", static_cast<int>(type));
    int64_t elements;
    KERNEL_CHECK_FALSE(!__builtin_mul_overflow(frameParams.batch, frameParams.frames, &elements) &&
                           !__builtin_mul_overflow(elements, frameParams.bins, &elements) &&
                           !__builtin_mul_overflow(elements, components, &elements),
                       KERNEL_STATUS_PARAM_INVALID,
                       "Output size exceeds INT64 for batch=%ld, frames=%ld, bins=%ld and components=%ld.",
                       frameParams.batch, frameParams.frames, frameParams.bins, components);
    KERNEL_CHECK_FALSE(output->NumElements() == elements, KERNEL_STATUS_PARAM_INVALID,
                       "Expected %ld output elements, got %ld.", elements, output->NumElements());
    if (highPrecision) {
        Transform<double>(signal, window, output, frameParams);
    } else {
        Transform<float>(signal, window, output, frameParams);
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(STFT_OP_NAME, STFTCpuKernel);
} // namespace aicpu
