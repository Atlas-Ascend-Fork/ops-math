/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sub_aicpu.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cmath>
#include <memory>
#include <utility>
#include <cstdint>
#include <cinttypes>
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#include <cpuid.h>
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif
#include "utils/log.h"
#include "utils/status.h"

namespace aicpu {
namespace {
constexpr int32_t kMaxRank = 8;
constexpr uint32_t kInputs = 2;
constexpr uint32_t kOutputs = 1;
constexpr char kSub[] = "Sub";

struct Axis {
    int64_t extent = 1;
    int64_t leftStride = 0;
    int64_t rightStride = 0;
};

struct BroadcastPlan {
    std::array<Axis, kMaxRank> axes{};
    int32_t rank = 0;
    int64_t elements = 1;
};

// Inspect dimensions without multiplying them: a zero extent makes the tensor empty.
bool IsEmptyShape(const TensorShape& shape)
{
    bool empty = false;
    for (int32_t i = 0; i < shape.GetDims(); ++i) {
        const auto dim = shape.GetDimSize(i);
        if (dim < 0) {
            return false;
        }
        empty = empty || dim == 0;
    }
    return empty;
}

int64_t OutputElements(const Tensor& tensor, bool expectEmpty)
{
    if (expectEmpty) {
        auto shape = tensor.GetTensorShape();
        if (shape != nullptr && IsEmptyShape(*shape)) {
            return 0;
        }
    }
    return tensor.NumElements();
}

// Cache common ranks inline so the two framework shape handles need not overlap.
// For higher input ranks the folded broadcast rank can still fit the kernel limit.
struct InputShape {
    int32_t rank = 0;
    std::array<int64_t, kMaxRank> dims{};
    std::shared_ptr<TensorShape> extended;

    bool Read(const Tensor& tensor, const char* name)
    {
        auto shape = tensor.GetTensorShape();
        if (shape == nullptr) {
            KERNEL_LOG_ERROR("Sub input %s has no shape.", name);
            return false;
        }
        if (tensor.GetData() == nullptr && !IsEmptyShape(*shape)) {
            KERNEL_LOG_ERROR("Sub input %s has no data for a nonempty tensor.", name);
            return false;
        }
        rank = shape->GetDims();
        if (rank > kMaxRank) {
            extended = std::move(shape);
        } else {
            for (int32_t i = 0; i < rank; ++i) {
                dims[i] = shape->GetDimSize(i);
            }
        }
        if (rank < 0) {
            KERNEL_LOG_ERROR("Sub input %s has rank %d. Expected a nonnegative rank.", name, rank);
            return false;
        }
        return true;
    }

    int64_t FromRight(int32_t i) const
    {
        if (i >= rank) {
            return 1;
        }
        const auto index = rank - 1 - i;
        return extended ? extended->GetDimSize(index) : dims[index];
    }
};

bool CanBroadcast(int64_t a, int64_t b) { return a >= 0 && b >= 0 && (a == b || a == 1 || b == 1); }

// A valid empty broadcast never reads either input or needs a stride. Recheck every
// axis when a nonempty plan would exceed a limit before reaching its zero extent.
bool TryEmptyPlan(const InputShape& left, const InputShape& right, BroadcastPlan& plan)
{
    bool empty = false;
    for (int32_t i = 0; i < std::max(left.rank, right.rank); ++i) {
        const int64_t a = left.FromRight(i);
        const int64_t b = right.FromRight(i);
        if (!CanBroadcast(a, b)) {
            return false;
        }
        empty = empty || a == 0 || b == 0;
    }
    if (empty) {
        plan.elements = 0;
    }
    return empty;
}

struct AxisSizes {
    int32_t index;
    int64_t left;
    int64_t right;
};

enum class PlanLimit { ELEMENTS, FOLDED_EXTENT, RANK, INPUT_SIZE };

// An outer zero extent may still make the broadcast valid.
__attribute__((always_inline)) inline bool ResolvePlanLimit(const InputShape& left, const InputShape& right,
                                                            BroadcastPlan& plan, const AxisSizes& sizes,
                                                            PlanLimit limit)
{
    if (TryEmptyPlan(left, right, plan)) {
        return true;
    }
    const int64_t extent = sizes.left == 1 ? sizes.right : sizes.left;
    switch (limit) {
        case PlanLimit::ELEMENTS:
            KERNEL_LOG_ERROR("Sub broadcast element count exceeds INT64_MAX at axis %d from the right (size %" PRId64
                             ").",
                             sizes.index, extent);
            break;
        case PlanLimit::FOLDED_EXTENT:
            KERNEL_LOG_ERROR("Sub folded dimension exceeds INT64_MAX at axis %d from the right (size %" PRId64 ").",
                             sizes.index, extent);
            break;
        case PlanLimit::RANK:
            KERNEL_LOG_ERROR("Sub broadcast requires at least %d folded axes. The maximum is %d.", plan.rank + 1,
                             kMaxRank);
            break;
        case PlanLimit::INPUT_SIZE:
            KERNEL_LOG_ERROR("Sub input element count exceeds INT64_MAX at axis %d from the right (sizes %" PRId64
                             " and %" PRId64 ").",
                             sizes.index, sizes.left, sizes.right);
            break;
    }
    return false;
}

bool MakePlan(const InputShape& left, const InputShape& right, BroadcastPlan& plan)
{
    int64_t leftSize = 1;
    int64_t rightSize = 1;
    for (int32_t i = 0; i < std::max(left.rank, right.rank); ++i) {
        const int64_t a = left.FromRight(i);
        const int64_t b = right.FromRight(i);
        if (!CanBroadcast(a, b)) {
            KERNEL_LOG_ERROR("Sub broadcast axis %d from the right has input sizes %" PRId64 " and %" PRId64
                             ". Expected nonnegative sizes that are equal or include a singleton.",
                             i, a, b);
            return false;
        }
        const int64_t extent = a == 1 ? b : a;
        if (extent == 1) {
            continue;
        }
        if (__builtin_mul_overflow(plan.elements, extent, &plan.elements)) {
            return ResolvePlanLimit(left, right, plan, {i, a, b}, PlanLimit::ELEMENTS);
        }
        if (plan.rank > 0 && (plan.axes[plan.rank - 1].leftStride == 0) == (a == 1) &&
            (plan.axes[plan.rank - 1].rightStride == 0) == (b == 1)) {
            Axis& axis = plan.axes[plan.rank - 1];
            if (__builtin_mul_overflow(axis.extent, extent, &axis.extent)) {
                return ResolvePlanLimit(left, right, plan, {i, a, b}, PlanLimit::FOLDED_EXTENT);
            }
        } else {
            if (plan.rank == kMaxRank) {
                return ResolvePlanLimit(left, right, plan, {i, a, b}, PlanLimit::RANK);
            }
            plan.axes[plan.rank++] = {extent, a == 1 ? 0 : leftSize, b == 1 ? 0 : rightSize};
        }
        if (__builtin_mul_overflow(leftSize, a, &leftSize) || __builtin_mul_overflow(rightSize, b, &rightSize)) {
            return ResolvePlanLimit(left, right, plan, {i, a, b}, PlanLimit::INPUT_SIZE);
        }
    }
    if (plan.rank == 0) {
        plan.axes[plan.rank++] = {1, 1, 1};
    }
    return true;
}

// Convert binary16 to binary32 exactly, including signed zero and NaN sign.
template <typename To, typename From>
To CopyBits(From source)
{
    static_assert(sizeof(To) == sizeof(From));
    To value{};
    const auto* bytes = static_cast<const unsigned char*>(static_cast<const void*>(&source));
    auto* dst = static_cast<unsigned char*>(static_cast<void*>(&value));
    std::copy_n(bytes, sizeof(value), dst);
    return value;
}

constexpr uint16_t kHalfSign = 0x8000U;
constexpr uint16_t kHalfInfinity = 0x7c00U;
constexpr uint16_t kHalfQuietBit = 0x0200U;
constexpr uint32_t kFloatSign = 0x80000000U;
constexpr unsigned kFractionShift = 13; // binary32 has 23 fraction bits and binary16 has 10.
constexpr unsigned kExponentShift = 23;
constexpr unsigned kHalfToFloatSignShift = 16;
constexpr uint32_t kBiasDelta = 127 - 15;
constexpr uint32_t kHalfSpecialExponentFactor = 2U;
constexpr float kHalfSubnormalScale = 0x1p-24f;
constexpr float kHalfSubnormalInverseScale = 0x1p24f;

struct Binary16 {
    uint16_t bits;

    float Value() const
    {
#if defined(__aarch64__)
        return static_cast<float>(CopyBits<__fp16>(bits));
#else
        constexpr uint16_t kHalfMinNormal = 0x0400U;
        const uint32_t magnitude = bits & ~kHalfSign;
        if (magnitude < kHalfMinNormal) {
            const float value = static_cast<float>(magnitude) * kHalfSubnormalScale;
            return (bits & kHalfSign) != 0 ? -value : value;
        }
        const uint32_t sign = static_cast<uint32_t>(bits & kHalfSign) << kHalfToFloatSignShift;
        const uint32_t bias = magnitude >= kHalfInfinity ? kHalfSpecialExponentFactor * kBiasDelta : kBiasDelta;
        return CopyBits<float>(sign | ((magnitude << kFractionShift) + (bias << kExponentShift)));
#endif
    }
};

Binary16 operator-(Binary16 lhs, Binary16 rhs)
{
    const float difference = lhs.Value() - rhs.Value();
    if (std::isnan(difference)) {
        const uint16_t source = (rhs.bits & ~kHalfSign) > kHalfInfinity ? rhs.bits : lhs.bits;
        const uint16_t bits = (source & ~kHalfSign) > kHalfInfinity ? source : kHalfSign | kHalfInfinity;
        return {static_cast<uint16_t>(bits | kHalfQuietBit)};
    }
#if defined(__aarch64__)
    return {CopyBits<uint16_t>(static_cast<__fp16>(difference))};
#else
    constexpr uint32_t kHalfOverflow = 0x47800000U;  // 65536 in binary32.
    constexpr uint32_t kHalfMinNormal = 0x38800000U; // 2^-14 in binary32.
    const uint32_t raw = CopyBits<uint32_t>(difference);
    const uint32_t magnitude = raw & ~kFloatSign;
    const uint16_t sign = static_cast<uint16_t>((raw >> kHalfToFloatSignShift) & kHalfSign);
    uint32_t rounded;
    if (magnitude >= kHalfOverflow) {
        rounded = kHalfInfinity;
    } else if (magnitude < kHalfMinNormal) {
        // Differences of two binary16 values are multiples of the minimum subnormal.
        rounded = static_cast<uint32_t>(std::abs(difference) * kHalfSubnormalInverseScale);
    } else {
        constexpr uint32_t kRoundBias = (1U << (kFractionShift - 1)) - 1;
        const uint32_t odd = (magnitude >> kFractionShift) & 1U;
        rounded = (magnitude - (kBiasDelta << kExponentShift) + kRoundBias + odd) >> kFractionShift;
    }
    return {static_cast<uint16_t>(sign | rounded)};
#endif
}

template <class T>
T SubtractElement(T lhs, T rhs)
{
    return lhs - rhs;
}

template <class T>
std::complex<T> SubtractElement(std::complex<T> lhs, std::complex<T> rhs)
{
    // torch CPU evaluates x + (-1 + 0i) * y. The cross terms carry Inf, NaN and signed zero.
    const T real = -rhs.real() - T{0} * rhs.imag();
    const T imag = T{0} * rhs.real() - rhs.imag();
    return {lhs.real() + real, lhs.imag() + imag};
}

template <bool leftScalar, bool rightScalar, class T>
void SubtractBlock(const T* left, const T* right, T* out, const Axis& inner)
{
    constexpr size_t kBlock = 16;
    const size_t length = static_cast<size_t>(inner.extent);
    size_t i = 0;
    for (; length - i >= kBlock; i += kBlock) {
        for (size_t j = 0; j < kBlock; ++j) {
            out[i + j] = SubtractElement(left[leftScalar ? 0 : i + j], right[rightScalar ? 0 : i + j]);
        }
    }
    for (; i < length; ++i) {
        out[i] = SubtractElement(left[leftScalar ? 0 : i], right[rightScalar ? 0 : i]);
    }
}

template <class T>
void SubtractScalarRun(const T* a, const T* b, T* out, const Axis& inner)
{
    if (inner.leftStride == 0) {
        SubtractBlock<true, false>(a, b, out, inner);
    } else if (inner.rightStride == 0) {
        SubtractBlock<false, true>(a, b, out, inner);
    } else {
        SubtractBlock<false, false>(a, b, out, inner);
    }
}

// Pack 128-bit differences for contiguous, scalar-left and scalar-right runs.
template <class T>
void SubtractRun(const T* left, const T* right, T* out, const Axis& inner)
{
    constexpr size_t kPacketBytes = 16;
    constexpr size_t lanes = kPacketBytes / sizeof(T);
    typedef T Packet __attribute__((vector_size(kPacketBytes), aligned(1), may_alias));
    const size_t length = static_cast<size_t>(inner.extent);
    const bool leftScalar = inner.leftStride == 0;
    const bool rightScalar = inner.rightStride == 0;
    Packet leftFill;
    Packet rightFill;
    for (size_t lane = 0; lane < lanes; ++lane) {
        leftFill[lane] = *left;
        rightFill[lane] = *right;
    }
    const auto* a = static_cast<const Packet*>(static_cast<const void*>(left));
    const auto* b = static_cast<const Packet*>(static_cast<const void*>(right));
    auto* dst = static_cast<Packet*>(static_cast<void*>(out));
    const size_t packets = length / lanes;
    for (size_t i = 0; i < packets; ++i) {
        dst[i] = (leftScalar ? leftFill : a[i]) - (rightScalar ? rightFill : b[i]);
    }
    for (size_t i = packets * lanes; i < length; ++i) {
        out[i] = static_cast<T>(left[leftScalar ? 0 : i] - right[rightScalar ? 0 : i]);
    }
}

#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
__attribute__((target("f16c"))) void SubtractHalfF16c(const Binary16* left, const Binary16* right, Binary16* out,
                                                      const Axis& inner)
{
    constexpr size_t kLanes = 4;
    const auto length = static_cast<size_t>(inner.extent);
    const bool leftScalar = inner.leftStride == 0;
    const bool rightScalar = inner.rightStride == 0;
    size_t i = 0;
    for (; length - i >= kLanes; i += kLanes) {
        const auto a = leftScalar ? _mm_set1_epi16(left->bits) :
                                    _mm_loadl_epi64(static_cast<const __m128i_u*>(static_cast<const void*>(left + i)));
        const auto b = rightScalar ?
                           _mm_set1_epi16(right->bits) :
                           _mm_loadl_epi64(static_cast<const __m128i_u*>(static_cast<const void*>(right + i)));
        const auto difference = _mm_sub_ps(_mm_cvtph_ps(a), _mm_cvtph_ps(b));
        auto result = _mm_cvtps_ph(difference, _MM_FROUND_TO_NEAREST_INT);
        // Keep the operand payload when quieting a NaN.
        if (_mm_movemask_ps(_mm_cmpunord_ps(difference, difference)) != 0) {
            for (size_t j = 0; j < kLanes; ++j) {
                out[i + j] = left[leftScalar ? 0 : i + j] - right[rightScalar ? 0 : i + j];
            }
        } else {
            _mm_storel_epi64(static_cast<__m128i_u*>(static_cast<void*>(out + i)), result);
        }
    }
    for (; i < length; ++i) {
        out[i] = left[leftScalar ? 0 : i] - right[rightScalar ? 0 : i];
    }
}
#endif

#if defined(__aarch64__)
void SubtractHalfNeon(const Binary16* left, const Binary16* right, Binary16* out, const Axis& inner)
{
    constexpr size_t kLanes = 4;
    const auto length = static_cast<size_t>(inner.extent);
    const bool leftScalar = inner.leftStride == 0;
    const bool rightScalar = inner.rightStride == 0;
    size_t i = 0;
    for (; length - i >= kLanes; i += kLanes) {
        const auto a = leftScalar ? vdup_n_u16(left->bits) : vld1_u16(&left[i].bits);
        const auto b = rightScalar ? vdup_n_u16(right->bits) : vld1_u16(&right[i].bits);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        const auto bits = vreinterpret_u16_f16(vsub_f16(vreinterpret_f16_u16(a), vreinterpret_f16_u16(b)));
#else
        const auto x = vcvt_f32_f16(vreinterpret_f16_u16(a));
        const auto y = vcvt_f32_f16(vreinterpret_f16_u16(b));
        const auto bits = vreinterpret_u16_f16(vcvt_f16_f32(vsubq_f32(x, y)));
#endif
        const auto nan = vcgt_u16(vbic_u16(bits, vdup_n_u16(kHalfSign)), vdup_n_u16(kHalfInfinity));
        if (vmaxv_u16(nan) != 0) {
            for (size_t j = 0; j < kLanes; ++j) {
                out[i + j] = left[leftScalar ? 0 : i + j] - right[rightScalar ? 0 : i + j];
            }
            continue;
        }
        vst1_u16(&out[i].bits, bits);
    }
    for (; i < length; ++i) {
        out[i] = left[leftScalar ? 0 : i] - right[rightScalar ? 0 : i];
    }
}
#endif

void SubtractRun(const Binary16* left, const Binary16* right, Binary16* out, const Axis& inner)
{
#if defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__)
#if __GNUC__ >= 11
    const bool hasF16c = __builtin_cpu_supports("f16c");
#else
    // Older GCC checks OS support for AVX but cannot query F16C by name.
    static const bool hasF16c = [] {
        constexpr unsigned int kFeatureLeaf = 1;
        unsigned int eax = 0;
        unsigned int ebx = 0;
        unsigned int ecx = 0;
        unsigned int edx = 0;
        return __builtin_cpu_supports("avx") && __get_cpuid(kFeatureLeaf, &eax, &ebx, &ecx, &edx) != 0 &&
               (ecx & bit_F16C) != 0U;
    }();
#endif
    if (hasF16c) {
        SubtractHalfF16c(left, right, out, inner);
        return;
    }
#endif
#if defined(__aarch64__)
    SubtractHalfNeon(left, right, out, inner);
#else
    SubtractScalarRun(left, right, out, inner);
#endif
}

template <class T>
void SubtractRun(const std::complex<T>* left, const std::complex<T>* right, std::complex<T>* out, const Axis& inner)
{
    SubtractScalarRun(left, right, out, inner);
}

#if defined(__aarch64__)
void SubtractRun(const std::complex<float>* left, const std::complex<float>* right, std::complex<float>* out,
                 const Axis& inner)
{
    if (inner.rightStride == 0) {
        // Apply the complex scale once for the entire broadcast row.
        const auto re = -right->real() - 0.0F * right->imag();
        const auto im = 0.0F * right->real() - right->imag();
        const float32x4_t offset = {re, im, re, im};
        const auto* src = static_cast<const float*>(static_cast<const void*>(left));
        auto* dst = static_cast<float*>(static_cast<void*>(out));
        constexpr size_t kPairs = 2;
        constexpr size_t kComponents = 2 * kPairs;
        const size_t length = static_cast<size_t>(inner.extent);
        for (size_t packets = length / kPairs; packets != 0; --packets) {
            vst1q_f32(dst, vaddq_f32(vld1q_f32(src), offset));
            src += kComponents;
            dst += kComponents;
        }
        if (length % kPairs != 0) {
            out[length - 1] = left[length - 1] + std::complex<float>{re, im};
        }
        return;
    }
    if (inner.leftStride == 0) {
        SubtractScalarRun(left, right, out, inner);
        return;
    }
    constexpr int64_t kLanes = 4;
    const auto* a = static_cast<const float*>(static_cast<const void*>(left));
    const auto* b = static_cast<const float*>(static_cast<const void*>(right));
    auto* dst = static_cast<float*>(static_cast<void*>(out));
    const auto zero = vdupq_n_f32(0.0F);
    int64_t i = 0;
    for (; inner.extent - i >= kLanes; i += kLanes) {
        const auto lhs = vld2q_f32(a);
        const auto rhs = vld2q_f32(b);
        const auto real = vsubq_f32(vnegq_f32(rhs.val[0]), vmulq_f32(zero, rhs.val[1]));
        const auto imag = vsubq_f32(vmulq_f32(zero, rhs.val[0]), rhs.val[1]);
        const float32x4x2_t difference = {{vaddq_f32(lhs.val[0], real), vaddq_f32(lhs.val[1], imag)}};
        vst2q_f32(dst, difference);
        constexpr size_t kComponents = 2 * kLanes;
        a += kComponents;
        b += kComponents;
        dst += kComponents;
    }
    for (; i < inner.extent; ++i) {
        out[i] = SubtractElement(left[i], right[i]);
    }
}

void SubtractRun(const std::complex<double>* left, const std::complex<double>* right, std::complex<double>* out,
                 const Axis& inner)
{
    if (inner.leftStride == 0 || inner.rightStride == 0) {
        SubtractScalarRun(left, right, out, inner);
        return;
    }
    const float64x2_t signedZero = {-0.0, 0.0};
    const auto* a = static_cast<const double*>(static_cast<const void*>(left));
    const auto* b = static_cast<const double*>(static_cast<const void*>(right));
    auto* dst = static_cast<double*>(static_cast<void*>(out));
    constexpr size_t kComponents = 2;
    const size_t length = static_cast<size_t>(inner.extent);
    for (size_t i = 0; i < length; ++i) {
        const auto rhs = vld1q_f64(b);
        const auto swapped = vextq_f64(rhs, rhs, 1);
        const auto scaled = vsubq_f64(vmulq_f64(swapped, signedZero), rhs);
        vst1q_f64(dst, vaddq_f64(vld1q_f64(a), scaled));
        a += kComponents;
        b += kComponents;
        dst += kComponents;
    }
}
#endif

template <class T>
void Subtract(const Tensor& lhs, const Tensor& rhs, Tensor& result, const BroadcastPlan& plan)
{
    const auto* left = static_cast<const T*>(lhs.GetData());
    const auto* right = static_cast<const T*>(rhs.GetData());
    auto* out = static_cast<T*>(result.GetData());
    const Axis& inner = plan.axes[0];
    std::array<int64_t, kMaxRank> coord{};
    int64_t x = 0;
    int64_t y = 0;
    for (int64_t pos = 0; pos < plan.elements; pos += inner.extent) {
        SubtractRun(left + x, right + y, out + pos, inner);
        for (int32_t d = 1; d < plan.rank; ++d) {
            const auto& axis = plan.axes[d];
            if (coord[d] < axis.extent - 1) {
                ++coord[d];
                x += axis.leftStride;
                y += axis.rightStride;
                break;
            }
            x -= coord[d] * axis.leftStride;
            y -= coord[d] * axis.rightStride;
            coord[d] = 0;
        }
    }
}

uint32_t CheckDataTypes(DataType dtype, const Tensor& right, const Tensor& out)
{
    KERNEL_CHECK_FALSE(dtype == right.GetDataType(), KERNEL_STATUS_INNER_ERROR,
                       "Sub input data types must match. Got x1=%d and x2=%d.", static_cast<int>(dtype),
                       static_cast<int>(right.GetDataType()));
    const auto outputType = out.GetDataType();
    KERNEL_CHECK_FALSE(outputType == dtype, KERNEL_STATUS_PARAM_INVALID,
                       "Sub output y has data type %d. Expected %d to match the inputs.", static_cast<int>(outputType),
                       static_cast<int>(dtype));
    return KERNEL_STATUS_OK;
}

uint32_t DispatchSub(DataType dtype, const Tensor* left, const Tensor* right, Tensor* out, const BroadcastPlan& plan)
{
    switch (dtype) {
        case DT_FLOAT:
            Subtract<float>(*left, *right, *out, plan);
            break;
        case DT_DOUBLE:
            Subtract<double>(*left, *right, *out, plan);
            break;
        case DT_FLOAT16:
            Subtract<Binary16>(*left, *right, *out, plan);
            break;
        case DT_UINT8:
        case DT_INT8:
            Subtract<uint8_t>(*left, *right, *out, plan);
            break;
        case DT_UINT16:
        case DT_INT16:
            Subtract<uint16_t>(*left, *right, *out, plan);
            break;
        case DT_INT32:
            Subtract<uint32_t>(*left, *right, *out, plan);
            break;
        case DT_INT64:
            Subtract<uint64_t>(*left, *right, *out, plan);
            break;
        case DT_COMPLEX64:
            Subtract<std::complex<float>>(*left, *right, *out, plan);
            break;
        case DT_COMPLEX128:
            Subtract<std::complex<double>>(*left, *right, *out, plan);
            break;
        default:
            KERNEL_LOG_ERROR("Unsupported Sub input data type %d. Expected int8, uint8, int16, uint16, int32, int64, "
                             "float16, float32, float64, complex64, or complex128.",
                             static_cast<int>(dtype));
            return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}
} // namespace

uint32_t SubCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_CHECK_FALSE(ctx.GetInputsSize() >= kInputs && ctx.GetOutputsSize() == kOutputs, KERNEL_STATUS_PARAM_INVALID,
                       "Sub tensor counts: inputs=%u, outputs=%u. Expected inputs >= %u and outputs = %u.",
                       ctx.GetInputsSize(), ctx.GetOutputsSize(), kInputs, kOutputs);
    auto* left = ctx.Input(0);
    auto* right = ctx.Input(1);
    auto* out = ctx.Output(0);
    KERNEL_CHECK_FALSE(left != nullptr && right != nullptr && out != nullptr, KERNEL_STATUS_INNER_ERROR,
                       "Sub is missing the %s tensor.", left == nullptr ? "x1" : (right == nullptr ? "x2" : "output"));
    InputShape leftShape;
    InputShape rightShape;
    if (!leftShape.Read(*left, "x1") || !rightShape.Read(*right, "x2")) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto dtype = left->GetDataType();
    const auto status = CheckDataTypes(dtype, *right, *out);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    BroadcastPlan plan;
    if (!MakePlan(leftShape, rightShape, plan)) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int64_t outputElements = OutputElements(*out, plan.elements == 0);
    KERNEL_CHECK_FALSE(outputElements == plan.elements, KERNEL_STATUS_PARAM_INVALID,
                       "Sub output element count is %" PRId64 ". Expected %" PRId64 " after broadcasting.",
                       outputElements, plan.elements);
    KERNEL_CHECK_FALSE(plan.elements == 0 || out->GetData() != nullptr, KERNEL_STATUS_PARAM_INVALID,
                       "Sub output data is missing for element count %" PRId64 ".", plan.elements);
    KERNEL_LOG_DEBUG("Sub input data type is [%d].", static_cast<int>(dtype));
    return DispatchSub(dtype, left, right, out, plan);
}

REGISTER_CPU_KERNEL(kSub, SubCpuKernel);
} // namespace aicpu
