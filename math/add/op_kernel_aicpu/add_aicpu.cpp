/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "add_aicpu.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <type_traits>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "aicpu/math_aicpu_register.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "cpu_kernel_utils.h"

namespace {
const char* const kAdd = "Add";
constexpr int64_t kParallelBytesThresh = 192LL * 1024LL;
// per-shard target ~256 KiB of output. Sized large enough to amortize
constexpr int64_t kBytesPerShard = 256LL * 1024LL;

template <typename T, bool SignedIntegral = std::is_integral<T>::value && std::is_signed<T>::value>
struct AddEigenType {
    using type = T;
};

template <typename T>
struct AddEigenType<T, true> {
    using type = std::make_unsigned_t<T>;
};

template <typename T>
inline T AddValue(T x, T y, std::true_type)
{
    using U = std::make_unsigned_t<T>;
    return static_cast<T>(static_cast<U>(x) + static_cast<U>(y));
}

template <typename T>
inline T AddValue(T x, T y, std::false_type)
{
    return x + y;
}

template <typename T>
inline T AddValue(T x, T y)
{
    return AddValue(x, y, std::integral_constant < bool, std::is_integral<T>::value&& std::is_signed<T>::value > {});
}
} // namespace

namespace aicpu {
uint32_t CheckPermissionType(const CpuKernelContext& ctx)
{
    const DataType input0_data_type = ctx.Input(kFirstInputIndex)->GetDataType();
    const DataType input1_data_type = ctx.Input(kSecondInputIndex)->GetDataType();
    const DataType output_data_type = ctx.Output(kFirstOutputIndex)->GetDataType();
    if (input0_data_type != output_data_type) {
        KERNEL_LOG_ERROR("[Add] Output must have the same dtype as input, but got "
                         "input0[%s] input1[%s] output[%s].",
                         DTypeStr(input0_data_type).c_str(), DTypeStr(input1_data_type).c_str(),
                         DTypeStr(output_data_type).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

uint32_t AddCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalMathCheck(ctx), "Normal match check params failed.");
    KERNEL_HANDLE_ERROR(CheckPermissionType(ctx), "Type permission check failed.");
    Tensor* input0 = ctx.Input(kFirstInputIndex);
    Tensor* input1 = ctx.Input(kSecondInputIndex);
    if ((input0->GetDataSize() == 0) || (input1->GetDataSize() == 0)) {
        KERNEL_LOG_INFO("[%s] Input is empty tensor.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_OK;
    }

    const DataType input0_data_type = input0->GetDataType();
    KERNEL_LOG_INFO("[%s] Compute begin, dtype=%d, in0_bytes=%lu, in1_bytes=%lu, out_bytes=%lu.",
                    ctx.GetOpType().c_str(), static_cast<int>(input0_data_type), input0->GetDataSize(),
                    input1->GetDataSize(), ctx.Output(kFirstOutputIndex)->GetDataSize());

    // choose compute function depend on dataType
    switch (input0_data_type) {
        case DT_FLOAT16:
            return AddCompute<Eigen::half>(ctx);
        case DT_FLOAT:
            return AddCompute<float>(ctx);
        case DT_DOUBLE:
            return AddCompute<double>(ctx);
        case DT_INT8:
            return AddCompute<int8_t>(ctx);
        case DT_INT16:
            return AddCompute<int16_t>(ctx);
        case DT_INT32:
            return AddCompute<int32_t>(ctx);
        case DT_INT64:
            return AddCompute<int64_t>(ctx);
        case DT_UINT8:
            return AddCompute<uint8_t>(ctx);
        case DT_UINT16:
            return AddCompute<uint16_t>(ctx);
        case DT_UINT32:
            return AddCompute<uint32_t>(ctx);
        case DT_UINT64:
            return AddCompute<uint64_t>(ctx);
        case DT_COMPLEX64:
            return AddCompute<std::complex<float>>(ctx);
        case DT_COMPLEX128:
            return AddCompute<std::complex<double>>(ctx);
        default:
            KERNEL_LOG_ERROR("[%s] Data type of input is not supported, got dtype=[%s]. "
                             "Expect one of {FP16,FP32,FP64,INT8..INT64,UINT8..UINT64,CPX64,CPX128}.",
                             ctx.GetOpType().c_str(), DTypeStr(input0_data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename Body>
uint32_t AddCpuKernel::RunMaybeParallel(const CpuKernelContext& ctx, const char* tag, int64_t total, int64_t elem_bytes,
                                        const Body& body) const
{
    if (elem_bytes > 0 && total >= 0 && total < kParallelBytesThresh / elem_bytes) {
        const int64_t total_bytes = total * elem_bytes;
        KERNEL_LOG_INFO("[%s] %s serial path, total_bytes=%ld.", ctx.GetOpType().c_str(), tag, total_bytes);
        body(0, total);
        return KERNEL_STATUS_OK;
    }
    // Guard against zero/negative elem_bytes. All current callers pass
    // sizeof(T) which is always >= 1, but this keeps the divisor safe for
    // any future caller and silences static analyzers.
    if (__builtin_expect(elem_bytes <= 0, 0)) {
        KERNEL_LOG_ERROR("[%s] %s invalid elem_bytes=%ld, fallback to serial.", ctx.GetOpType().c_str(), tag,
                         elem_bytes);
        body(0, total);
        return KERNEL_STATUS_OK;
    }
    const int64_t per_unit = std::max<int64_t>(1, kBytesPerShard / elem_bytes);
    KERNEL_LOG_INFO("[%s] %s parallel path, total=%ld, per_unit=%ld.", ctx.GetOpType().c_str(), tag, total, per_unit);
    const uint32_t rc = CpuKernelUtils::ParallelFor(ctx, total, per_unit, body);
    if (__builtin_expect(rc != KERNEL_STATUS_OK, 0)) {
        KERNEL_LOG_ERROR("[%s] %s ParallelFor failed, rc=%u, total=%ld, per_unit=%ld.", ctx.GetOpType().c_str(), tag,
                         rc, total, per_unit);
        return rc;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t AddCpuKernel::AddSameShape(const CpuKernelContext& ctx, const T* x0, const T* x1, T* y, int64_t total) const
{
    auto body = [x0, x1, y](int64_t beg, int64_t end) {
        const int64_t n = end - beg;
        using E = typename AddEigenType<T>::type;
        const E* a_ptr = PtrToPtr<const T, const E>(x0 + beg);
        const E* b_ptr = PtrToPtr<const T, const E>(x1 + beg);
        E* out_ptr = PtrToPtr<T, E>(y + beg);
        Eigen::TensorMap<Eigen::Tensor<const E, 1>> input0(a_ptr, n);
        Eigen::TensorMap<Eigen::Tensor<const E, 1>> input1(b_ptr, n);
        Eigen::TensorMap<Eigen::Tensor<E, 1>> output(out_ptr, n);
        output = input0 + input1;
    };
    return RunMaybeParallel(ctx, "same-shape", total, static_cast<int64_t>(sizeof(T)), body);
}

uint32_t AddCpuKernel::ValidateAndBroadcast(const CpuKernelContext& ctx, BCalcInfo& calc_info) const
{
    Bcast bcast;
    if (bcast.GenerateBcastInfo(calc_info) != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("[%s] Generate broadcast info failed.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    bcast.GetBcastVec(calc_info);
    KERNEL_CHECK_FALSE(calc_info.shape_out.size() <= static_cast<size_t>(kRank8), KERNEL_STATUS_PARAM_INVALID,
                       "[%s] Rank of input/output must be <= 8.", ctx.GetOpType().c_str());
    return KERNEL_STATUS_OK;
}

#if defined(__aarch64__) && defined(__ARM_NEON)
template <bool LeftScalar>
int64_t AddScalarVector(const Eigen::half* vector, Eigen::half scalar, Eigen::half* output, int64_t count,
                        std::true_type)
{
    constexpr int64_t lanes = sizeof(float32x4_t) / sizeof(float);
    constexpr int sign_shift = 16;
    constexpr uint32_t sign_mask = 0x80000000U;
    constexpr uint16_t half_quiet_nan = 0x7E00U;
    const float scalar_float = static_cast<float>(scalar);
    const bool scalar_is_nan = std::isnan(scalar_float);
    const uint16x4_t scalar_sign = vdup_n_u16(
        std::signbit(scalar_float) ? static_cast<uint16_t>(sign_mask >> sign_shift) : 0U);
    const float32x4_t splat = vdupq_n_f32(scalar_float);
    int64_t i = 0;
    for (; count - i >= lanes; i += lanes) {
        const float32x4_t input = vcvt_f32_f16(vld1_f16(PtrToPtr<const Eigen::half, const __fp16>(vector + i)));
        const float32x4_t sum = LeftScalar ? vaddq_f32(splat, input) : vaddq_f32(input, splat);
        const uint16x4_t is_nan = vmovn_u32(vmvnq_u32(vceqq_f32(sum, sum)));
        uint16x4_t sign = vshrn_n_u32(vandq_u32(vreinterpretq_u32_f32(sum), vdupq_n_u32(sign_mask)), sign_shift);
        if (scalar_is_nan) {
            const uint16x4_t input_nan = vmovn_u32(vmvnq_u32(vceqq_f32(input, input)));
            const uint16x4_t input_sign = vshrn_n_u32(vandq_u32(vreinterpretq_u32_f32(input), vdupq_n_u32(sign_mask)),
                                                      sign_shift);
            sign = LeftScalar ? scalar_sign : vbsl_u16(input_nan, input_sign, scalar_sign);
        }
        const uint16x4_t canonical_nan = vorr_u16(sign, vdup_n_u16(half_quiet_nan));
        const uint16x4_t half = vreinterpret_u16_f16(vcvt_f16_f32(sum));
        vst1_u16(PtrToPtr<Eigen::half, uint16_t>(output + i), vbsl_u16(is_nan, canonical_nan, half));
    }
    return i;
}
#endif

template <bool LeftScalar, typename T>
int64_t AddScalarVector(const T*, T, T*, int64_t, std::false_type)
{
    return 0;
}

template <bool LeftScalar, typename T, typename Packet>
inline void AddScalarPacketBlock(const T* input, Packet value, T* output)
{
    const Packet source = Eigen::internal::ploadu<Packet>(input);
    const Packet result = LeftScalar ? Eigen::internal::padd(value, source) : Eigen::internal::padd(source, value);
    Eigen::internal::pstoreu<T>(output, result);
}

template <bool LeftScalar, typename T>
int64_t AddScalarVector(const T* vec, T scalar, T* output, int64_t count, std::true_type)
{
    using Traits = Eigen::internal::packet_traits<T>;
    using Packet = typename Traits::type;
    constexpr int64_t lanes = Traits::size;
    constexpr int64_t packets_per_block = 2;
    constexpr int64_t block_lanes = lanes * packets_per_block;
    int64_t i = 0;
    const Packet value = Eigen::internal::pset1<Packet>(scalar);
    for (; count - i >= block_lanes; i += block_lanes) {
        AddScalarPacketBlock<LeftScalar>(vec + i, value, output + i);
        AddScalarPacketBlock<LeftScalar>(vec + i + lanes, value, output + i + lanes);
    }
    for (; count - i >= lanes; i += lanes) {
        AddScalarPacketBlock<LeftScalar>(vec + i, value, output + i);
    }
    return i;
}

template <typename T, bool LeftScalar>
void AddScalarPacket(const T* vec, T scalar, T* output, int64_t count)
{
    using Traits = Eigen::internal::packet_traits<T>;
#if defined(__aarch64__) && defined(__ARM_NEON)
    using PacketSupport = std::integral_constant<bool, (Traits::Vectorizable && Traits::HasAdd) ||
                                                           std::is_same<T, Eigen::half>::value>;
#else
    using PacketSupport = std::integral_constant<bool, Traits::Vectorizable && Traits::HasAdd>;
#endif
    int64_t i = AddScalarVector<LeftScalar>(vec, scalar, output, count, PacketSupport{});
    for (; i < count; ++i) {
        output[i] = LeftScalar ? AddValue(scalar, vec[i]) : AddValue(vec[i], scalar);
    }
}

template <typename T>
uint32_t RunScalarPacket(const BCalcInfo& calc_info, const T* x0, const T* x1, T* output, bool leftScalar)
{
    const auto* vectorTensor = leftScalar ? calc_info.input_1 : calc_info.input_0;
    const int64_t elements = calc_info.output->NumElements();
    KERNEL_CHECK_FALSE(elements >= 0 &&
                           static_cast<uint64_t>(elements) <= calc_info.output->GetDataSize() / sizeof(T) &&
                           static_cast<uint64_t>(elements) <= vectorTensor->GetDataSize() / sizeof(T),
                       KERNEL_STATUS_PARAM_INVALID, "Invalid scalar broadcast element count.");
    if (leftScalar) {
        AddScalarPacket<T, true>(x1, *x0, output, elements);
    } else {
        AddScalarPacket<T, false>(x0, *x1, output, elements);
    }
    return KERNEL_STATUS_OK;
}

inline __attribute__((always_inline)) bool IsScalarTensor(const Tensor& tensor, size_t elementSize)
{
    return tensor.GetDataSize() == elementSize && tensor.GetTensorShape()->GetDims() == 0;
}

struct AddRowBroadcast {
    uint64_t left_stride[kRank8];
    uint64_t right_stride[kRank8];
    uint64_t elements;
};

template <typename T>
bool BuildAddRows(const BCalcInfo& info, AddRowBroadcast& plan)
{
    uint64_t left_count = 1;
    uint64_t right_count = 1;
    uint64_t out_count = 1;
    for (size_t i = info.shape_out.size(); i > 0; --i) {
        const size_t d = i - 1;
        const int64_t left = info.reshape_0[d];
        const int64_t right = info.reshape_1[d];
        const int64_t size = info.shape_out[d];
        if (left <= 0 || right <= 0 || size <= 0) {
            return false;
        }
        plan.left_stride[d] = left == 1 ? 0U : left_count;
        plan.right_stride[d] = right == 1 ? 0U : right_count;
        if (__builtin_mul_overflow(left_count, static_cast<uint64_t>(left), &left_count) ||
            __builtin_mul_overflow(right_count, static_cast<uint64_t>(right), &right_count) ||
            __builtin_mul_overflow(out_count, static_cast<uint64_t>(size), &out_count)) {
            return false;
        }
    }
    plan.elements = out_count;
    return left_count <= info.input_0->GetDataSize() / sizeof(T) &&
           right_count <= info.input_1->GetDataSize() / sizeof(T) &&
           out_count <= info.output->GetDataSize() / sizeof(T);
}

template <typename T>
inline void AddOneRow(const T* left, const T* right, T* output, int64_t width, bool left_scalar, bool right_scalar)
{
    if (left_scalar) {
        AddScalarPacket<T, true>(right, *left, output, width);
    } else if (right_scalar) {
        AddScalarPacket<T, false>(left, *right, output, width);
    } else {
        for (uint64_t i = 0; i < static_cast<uint64_t>(width); ++i) {
            output[i] = AddValue(left[i], right[i]);
        }
    }
}

template <typename T>
bool AddBroadcastRows(const BCalcInfo& info, const T* left, const T* right, T* output)
{
    if ((!std::is_integral<T>::value && !std::is_same<T, double>::value) || info.shape_out.size() < kRank3) {
        return false;
    }
    AddRowBroadcast plan{};
    if (!BuildAddRows<T>(info, plan)) {
        return false;
    }
    const size_t last = info.shape_out.size() - 1;
    const int64_t width = info.shape_out[last];
    const auto row_width = static_cast<uint64_t>(width);
    uint64_t coords[kRank8] = {};
    uint64_t left_offset = 0;
    uint64_t right_offset = 0;
    for (uint64_t pos = 0; pos < plan.elements; pos += row_width) {
        AddOneRow(left + left_offset, right + right_offset, output + pos, width, plan.left_stride[last] == 0U,
                  plan.right_stride[last] == 0U);
        for (size_t i = last; i > 0; --i) {
            const size_t d = i - 1;
            ++coords[d];
            if (coords[d] < static_cast<uint64_t>(info.shape_out[d])) {
                left_offset += plan.left_stride[d];
                right_offset += plan.right_stride[d];
                break;
            }
            left_offset -= (coords[d] - 1) * plan.left_stride[d];
            right_offset -= (coords[d] - 1) * plan.right_stride[d];
            coords[d] = 0;
        }
    }
    return true;
}

template <typename T>
uint32_t AddCpuKernel::AddCompute(const CpuKernelContext& ctx) const
{
    BCalcInfo calc_info;
    calc_info.input_0 = ctx.Input(kFirstInputIndex);
    calc_info.input_1 = ctx.Input(kSecondInputIndex);
    calc_info.output = ctx.Output(kFirstOutputIndex);
    T* const x0_ptr = PtrToPtr<void, T>(calc_info.input_0->GetData());
    T* const x1_ptr = PtrToPtr<void, T>(calc_info.input_1->GetData());
    T* const y_ptr = PtrToPtr<void, T>(calc_info.output->GetData());
    KERNEL_CHECK_NULLPTR(x0_ptr, KERNEL_STATUS_PARAM_INVALID, "[%s] Get input[0] data failed", ctx.GetOpType().c_str());
    KERNEL_CHECK_NULLPTR(x1_ptr, KERNEL_STATUS_PARAM_INVALID, "[%s] Get input[1] data failed", ctx.GetOpType().c_str());
    KERNEL_CHECK_NULLPTR(y_ptr, KERNEL_STATUS_PARAM_INVALID, "[%s] Get output data failed", ctx.GetOpType().c_str());

    if (IsScalarTensor(*calc_info.input_0, sizeof(T)) && IsScalarTensor(*calc_info.input_1, sizeof(T)) &&
        IsScalarTensor(*calc_info.output, sizeof(T))) {
        *y_ptr = AddValue(*x0_ptr, *x1_ptr);
        return KERNEL_STATUS_OK;
    }

    const uint32_t vrc = ValidateAndBroadcast(ctx, calc_info);
    if (vrc != KERNEL_STATUS_OK) {
        return vrc;
    }
    if (calc_info.shape_out.empty()) {
        *y_ptr = AddValue(*x0_ptr, *x1_ptr);
        return KERNEL_STATUS_OK;
    }
    const bool firstSame = calc_info.reshape_0 == calc_info.shape_out;
    const bool secondSame = calc_info.reshape_1 == calc_info.shape_out;
    if (firstSame && secondSame) {
        return AddSameShape<T>(ctx, x0_ptr, x1_ptr, y_ptr, calc_info.output->NumElements());
    }
    if (!std::is_same<T, std::complex<double>>::value) {
        constexpr size_t packetMinElements = 1024;
        if (calc_info.output->GetDataSize() / sizeof(T) >= packetMinElements) {
            const bool leftScalar = secondSame && calc_info.input_0->GetDataSize() == sizeof(T) &&
                                    calc_info.input_0->NumElements() == 1;
            const bool rightScalar = firstSame && calc_info.input_1->GetDataSize() == sizeof(T) &&
                                     calc_info.input_1->NumElements() == 1;
            if (leftScalar || rightScalar) {
                return RunScalarPacket(calc_info, x0_ptr, x1_ptr, y_ptr, leftScalar);
            }
        }
    }
    if (AddBroadcastRows(calc_info, x0_ptr, x1_ptr, y_ptr)) {
        return KERNEL_STATUS_OK;
    }
    return AddCalculateWithRankCheck<T>(ctx, calc_info);
}

template <typename T>
uint32_t AddCpuKernel::AddCalculateWithRankCheck(const CpuKernelContext& ctx, BCalcInfo& calc_info) const
{
    const int32_t rank = static_cast<int32_t>(calc_info.shape_out.size());
    switch (rank) {
        case kRank1:
            return AddCalculateWithAlignedCheck<kRank1, T>(ctx, calc_info);
        case kRank2:
            return AddCalculateWithAlignedCheck<kRank2, T>(ctx, calc_info);
        case kRank3:
            return AddCalculateWithAlignedCheck<kRank3, T>(ctx, calc_info);
        case kRank4:
            return AddCalculateWithAlignedCheck<kRank4, T>(ctx, calc_info);
        case kRank5:
            return AddCalculateWithAlignedCheck<kRank5, T>(ctx, calc_info);
        case kRank6:
            return AddCalculateWithAlignedCheck<kRank6, T>(ctx, calc_info);
        case kRank7:
            return AddCalculateWithAlignedCheck<kRank7, T>(ctx, calc_info);
        case kRank8:
            return AddCalculateWithAlignedCheck<kRank8, T>(ctx, calc_info);
        default:
            KERNEL_LOG_ERROR("[%s] Rank of output must be in [0,8], got rank=%zu.", ctx.GetOpType().c_str(),
                             calc_info.shape_out.size());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <int32_t RANK, typename T>
uint32_t AddCpuKernel::AddCalculateWithAlignedCheck(const CpuKernelContext& ctx, BCalcInfo& calc_info) const
{
    (void)ctx;
    if (AlignedCheck(calc_info)) {
        return AddCalculate<RANK, T, Eigen::Aligned>(calc_info);
    }
    return AddCalculate<RANK, T, Eigen::Unaligned>(calc_info);
}

bool AddCpuKernel::AlignedCheck(const BCalcInfo& calc_info) const
{
    return AddrAlignedCheck(calc_info.input_0->GetData()) && AddrAlignedCheck(calc_info.input_1->GetData()) &&
           AddrAlignedCheck(calc_info.output->GetData());
}

template <int32_t RANK, typename T, int32_t OPTION>
uint32_t AddCpuKernel::AddCalculate(BCalcInfo& calc_info) const
{
    using E = typename AddEigenType<T>::type;
    const int64_t x0_elements = calc_info.input_0->NumElements();
    const int64_t x1_elements = calc_info.input_1->NumElements();
    auto* x0 = PtrToPtr<void, E>(calc_info.input_0->GetData());
    auto* x1 = PtrToPtr<void, E>(calc_info.input_1->GetData());
    Eigen::TensorMap<Eigen::Tensor<E, 1>, OPTION> input0(x0, x0_elements);
    Eigen::TensorMap<Eigen::Tensor<E, 1>, OPTION> input1(x1, x1_elements);
    Eigen::TensorMap<Eigen::Tensor<E, 1>, OPTION> output(PtrToPtr<void, E>(calc_info.output->GetData()),
                                                         calc_info.output->NumElements());
    if (x0_elements == 1) {
        const E v0 = *x0;
        output = input1.constant(v0) + input1;
        return KERNEL_STATUS_OK;
    }

    if (x1_elements == 1) {
        const E v1 = *x1;
        output = input0 + input0.constant(v1);
        return KERNEL_STATUS_OK;
    }

    Eigen::DSizes<Eigen::DenseIndex, RANK> reshape0;
    Eigen::DSizes<Eigen::DenseIndex, RANK> reshape1;
    Eigen::DSizes<Eigen::DenseIndex, RANK> shape_out;
    Eigen::array<Eigen::DenseIndex, RANK> bcast0;
    Eigen::array<Eigen::DenseIndex, RANK> bcast1;

    for (int32_t i = 0; i < RANK; i++) {
        reshape0[(RANK - i) - 1] = calc_info.reshape_0[i];
        reshape1[(RANK - i) - 1] = calc_info.reshape_1[i];
        shape_out[(RANK - i) - 1] = calc_info.shape_out[i];
        bcast0[(RANK - i) - 1] = calc_info.bcast_0[i];
        bcast1[(RANK - i) - 1] = calc_info.bcast_1[i];
    }
    output.reshape(shape_out) = input0.reshape(reshape0).broadcast(bcast0) + input1.reshape(reshape1).broadcast(bcast1);
    return KERNEL_STATUS_OK;
}

OPS_MATH_REGISTER_CPU_KERNELV2(kAdd, AddCpuKernel);
} // namespace aicpu
