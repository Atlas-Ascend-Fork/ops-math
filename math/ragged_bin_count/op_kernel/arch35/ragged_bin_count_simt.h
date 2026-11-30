/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ragged_bin_count_simt.h
 * \brief SIMT implementation for RaggedBinCount on DAV_3510.
 */
#ifndef RAGGED_BIN_COUNT_SIMT_H
#define RAGGED_BIN_COUNT_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "ragged_bin_count_precision_policy.h"
#include "ragged_bin_count_tiling_data.h"

namespace NsRaggedBinCount {

using namespace AscendC;

constexpr uint32_t THREAD_NUM_U32 = 1024U;
constexpr uint32_t THREAD_NUM_U64 = 512U;
constexpr uint32_t MAPPING_MODE_ROW = 0U;
constexpr uint32_t MAPPING_MODE_VALUE = 1U;
constexpr uint32_t MAPPING_MODE_DETERMINISTIC = 2U;
constexpr uint32_t UB_BLOCK_BYTES = 32U;
// The compensated ROW path scans a short row once per bin. Keep the total
// comparison work bounded so long or wide histograms retain the original
// value-parallel scatter schedule.
constexpr int64_t PRECISE_ROW_MAX_VALUES = 256;
constexpr int64_t PRECISE_ROW_MAX_BINS = 64;
constexpr int64_t PRECISE_ROW_MAX_WORK = 4096;
// VALUE mapping is selected for a few long, highly contended rows. When the
// histogram has only one or two bins, thousands of threads otherwise race on
// the same FP32 atomic and the last bit can vary between launches. The shared
// precision-policy header bounds a deterministic multi-core reduction to this
// subdomain; wider VALUE histograms retain the original scatter schedule.

template <bool BINARY_OUTPUT, bool HAS_WEIGHTS>
__simt_callee__ inline void ScatterWrite(__gm__ float* output, int64_t outputOffset, uint64_t valueIndex,
                                         __gm__ float* weights)
{
    if constexpr (BINARY_OUTPUT) {
        // The bin only has to be set once and every writer stores the same
        // value, so reading first is safe and skips most of the atomics: a
        // stale "not set" costs one redundant exchange, and "already set" can
        // only be observed after some thread wrote 1.0F.  Output stays bitwise
        // in {0.0F, 1.0F}.
        //
        // Four variants were measured on the 74 binary cases of the performance
        // set (median NPU time, and how many fall below folded G/N 0.1):
        //
        //   asc_atomic_exch            correct   424 us   51/74 below   <- was here
        //   read + asc_atomic_exch     correct   1.27x faster, 47/74    <- is here
        //   plain store                WRONG     75x faster,   0/32
        //   asc_atomic_or(0x3F800000)  correct   0.6x, i.e. SLOWER, 56/74
        //
        // The plain store is not merely risky, it is measurably wrong: cores
        // write back whole cache lines, so a 16-row x 1-bin output (64 B, 16
        // cores) kept only one core's writes -- 6.25% correct.  The corruption
        // fraction tracks output size exactly, which is the false-sharing
        // signature, and it is why the atomic cannot simply be dropped.
        //
        // So every GM atomic serialises under contention and swapping which
        // atomic is used does not help; the read above is the only cheap win
        // available without restructuring.  ScatterWriteLocal below is the
        // restructuring: when the output fits in UB the host switches the
        // scatter over to it and this path only runs for outputs too large to
        // privatise, where the hits are spread thin enough not to serialise.
        if (output[outputOffset] != 1.0F) {
            (void)asc_atomic_exch(output + outputOffset, 1.0F);
        }
    } else if constexpr (HAS_WEIGHTS) {
        (void)asc_atomic_add(output + outputOffset, weights[valueIndex]);
    } else {
        (void)asc_atomic_add(output + outputOffset, 1.0F);
    }
}

template <bool BINARY_OUTPUT, bool HAS_WEIGHTS>
__simt_callee__ inline void ScatterWriteLocal(__ubuf__ float* histogram, int64_t outputOffset, uint64_t valueIndex,
                                              __gm__ float* weights)
{
    // Same three cases as ScatterWrite, but against the core's private UB copy of the output. The
    // atomics stay -- the 1024 threads of one core still collide on a bin -- yet they now resolve in
    // core-local SRAM instead of crossing to GM, and no cache line is shared with another core.
    if constexpr (BINARY_OUTPUT) {
        if (histogram[outputOffset] != 1.0F) {
            (void)asc_atomic_exch(histogram + outputOffset, 1.0F);
        }
    } else if constexpr (HAS_WEIGHTS) {
        (void)asc_atomic_add(histogram + outputOffset, weights[valueIndex]);
    } else {
        (void)asc_atomic_add(histogram + outputOffset, 1.0F);
    }
}

template <bool PRIVATE, bool BINARY_OUTPUT, bool HAS_WEIGHTS>
__simt_callee__ inline void ScatterDispatch(__gm__ float* output, __ubuf__ float* histogram, int64_t outputOffset,
                                            uint64_t valueIndex, __gm__ float* weights)
{
    if constexpr (PRIVATE) {
        ScatterWriteLocal<BINARY_OUTPUT, HAS_WEIGHTS>(histogram, outputOffset, valueIndex, weights);
    } else {
        ScatterWrite<BINARY_OUTPUT, HAS_WEIGHTS>(output, outputOffset, valueIndex, weights);
    }
}

// Knuth TwoSum: sum is the rounded high part and error recovers the low part
// discarded by that addition. A non-finite high part is already the required
// IEEE result; only a NaN compensation is cleared so it cannot poison a later
// finite add, matching the established RegBase reduction convention.
__simt_callee__ inline void CompensatedTwoSum(float lhs, float rhs, float& sum, float& error)
{
    sum = lhs + rhs;
    const float rhsVirtual = sum - lhs;
    error = (lhs - (sum - rhsVirtual)) + (rhs - rhsVirtual);
    if (error != error) {
        error = 0.0F;
    }
}

__simt_callee__ inline bool IsFiniteFloat(float value)
{
    union FloatBits {
        float f;
        uint32_t u;
    } bits;
    bits.f = value;
    return (bits.u & 0x7F800000U) != 0x7F800000U;
}

__simt_callee__ inline bool RequiresExactAddition(float lhs, float rhs)
{
    union FloatBits {
        float f;
        uint32_t u;
    } lhsBits, rhsBits;
    lhsBits.f = lhs;
    rhsBits.f = rhs;
    const uint32_t lhsAbs = lhsBits.u & 0x7FFFFFFFU;
    const uint32_t rhsAbs = rhsBits.u & 0x7FFFFFFFU;
    const uint32_t lhsExponent = lhsAbs >> 23U;
    const uint32_t rhsExponent = rhsAbs >> 23U;

    // The exact accumulator consumes IEEE-754 fields directly. Route
    // non-finite values and non-zero subnormal inputs through it so this path
    // does not depend on the SIMT arithmetic mode's NaN or denormal handling.
    //
    // A normal in one of the lowest 23 raw exponent bands has a subnormal ULP.
    // Route it before arithmetic as well: even when paired with a much larger
    // value, TwoSum's discarded residual can be subnormal and FTZ can erase it
    // before a post-addition check observes it. Raw exponent 24 is the first
    // band whose ULP is the minimum normal; its exp-23 boundary neighbour is
    // already selected by the other operand.
    const bool lhsRequiresExact = lhsExponent == 0xFFU || (lhsExponent == 0U && lhsAbs != 0U) ||
                                  (lhsExponent > 0U && lhsExponent <= 23U);
    const bool rhsRequiresExact = rhsExponent == 0xFFU || (rhsExponent == 0U && rhsAbs != 0U) ||
                                  (rhsExponent > 0U && rhsExponent <= 23U);
    return lhsRequiresExact || rhsRequiresExact;
}

__simt_callee__ inline bool CompensatedAccumulate(float value, float& high, float& low)
{
    float sum = 0.0F;
    float error = 0.0F;
    bool requiresExact = RequiresExactAddition(high, value);
    CompensatedTwoSum(high, value, sum, error);
    requiresExact = requiresExact || !IsFiniteFloat(sum);

    // The high/low expansion can represent two FP32 components exactly. If
    // adding the new error to the old low part needs a third component, the
    // final high + low may round on the wrong side of a halfway point. Detect
    // that residual and let the caller rescan with the exact accumulator.
    float correction = 0.0F;
    float correctionResidual = 0.0F;
    requiresExact = RequiresExactAddition(low, error) || requiresExact;
    CompensatedTwoSum(low, error, correction, correctionResidual);
    requiresExact = requiresExact || !IsFiniteFloat(correction) || correctionResidual != 0.0F;
    requiresExact = RequiresExactAddition(sum, correction) || requiresExact;
    CompensatedTwoSum(sum, correction, high, low);
    requiresExact = requiresExact || !IsFiniteFloat(high);
    return requiresExact;
}

// A finite FP32 value is an integer multiple of 2^-149. The largest finite
// value needs bit 276 in that unit. Six 64-bit limbs cover the exact signed
// sum of any int64-sized row (highest magnitude bit at most 339), including
// deterministic mode, whose rows are not bounded by the precision policy.
// This slow path is entered when the lightweight TwoSum path cannot guarantee
// mode-independent correct rounding: non-finite/subnormal/low-band inputs,
// finite intermediate overflow, or a third component needed to retain the
// exact low-order residual.
struct ExactFloatAccumulator {
    uint64_t limb0;
    uint64_t limb1;
    uint64_t limb2;
    uint64_t limb3;
    uint64_t limb4;
    uint64_t limb5;
    bool hasNan;
    bool hasPositiveInf;
    bool hasNegativeInf;
};

__simt_callee__ inline uint64_t AddWithCarry(uint64_t& target, uint64_t value)
{
    const uint64_t previous = target;
    target += value;
    return target < previous ? 1ULL : 0ULL;
}

__simt_callee__ inline uint64_t SubWithBorrow(uint64_t& target, uint64_t value)
{
    const uint64_t previous = target;
    target -= value;
    return previous < value ? 1ULL : 0ULL;
}

__simt_callee__ inline void AddAccumulatorWord(ExactFloatAccumulator& accumulator, uint32_t wordIndex, uint64_t value)
{
    uint64_t carry = 0ULL;
    if (wordIndex == 0U) {
        carry = AddWithCarry(accumulator.limb0, value);
        carry = carry == 0ULL ? 0ULL : AddWithCarry(accumulator.limb1, carry);
        carry = carry == 0ULL ? 0ULL : AddWithCarry(accumulator.limb2, carry);
        carry = carry == 0ULL ? 0ULL : AddWithCarry(accumulator.limb3, carry);
        if (carry != 0ULL) {
            carry = AddWithCarry(accumulator.limb4, carry);
            accumulator.limb5 += carry;
        }
    } else if (wordIndex == 1U) {
        carry = AddWithCarry(accumulator.limb1, value);
        carry = carry == 0ULL ? 0ULL : AddWithCarry(accumulator.limb2, carry);
        carry = carry == 0ULL ? 0ULL : AddWithCarry(accumulator.limb3, carry);
        if (carry != 0ULL) {
            carry = AddWithCarry(accumulator.limb4, carry);
            accumulator.limb5 += carry;
        }
    } else if (wordIndex == 2U) {
        carry = AddWithCarry(accumulator.limb2, value);
        carry = carry == 0ULL ? 0ULL : AddWithCarry(accumulator.limb3, carry);
        if (carry != 0ULL) {
            carry = AddWithCarry(accumulator.limb4, carry);
            accumulator.limb5 += carry;
        }
    } else if (wordIndex == 3U) {
        carry = AddWithCarry(accumulator.limb3, value);
        if (carry != 0ULL) {
            carry = AddWithCarry(accumulator.limb4, carry);
            accumulator.limb5 += carry;
        }
    } else {
        carry = AddWithCarry(accumulator.limb4, value);
        accumulator.limb5 += carry;
    }
}

__simt_callee__ inline void SubAccumulatorWord(ExactFloatAccumulator& accumulator, uint32_t wordIndex, uint64_t value)
{
    uint64_t borrow = 0ULL;
    if (wordIndex == 0U) {
        borrow = SubWithBorrow(accumulator.limb0, value);
        borrow = borrow == 0ULL ? 0ULL : SubWithBorrow(accumulator.limb1, borrow);
        borrow = borrow == 0ULL ? 0ULL : SubWithBorrow(accumulator.limb2, borrow);
        borrow = borrow == 0ULL ? 0ULL : SubWithBorrow(accumulator.limb3, borrow);
        if (borrow != 0ULL) {
            borrow = SubWithBorrow(accumulator.limb4, borrow);
            accumulator.limb5 -= borrow;
        }
    } else if (wordIndex == 1U) {
        borrow = SubWithBorrow(accumulator.limb1, value);
        borrow = borrow == 0ULL ? 0ULL : SubWithBorrow(accumulator.limb2, borrow);
        borrow = borrow == 0ULL ? 0ULL : SubWithBorrow(accumulator.limb3, borrow);
        if (borrow != 0ULL) {
            borrow = SubWithBorrow(accumulator.limb4, borrow);
            accumulator.limb5 -= borrow;
        }
    } else if (wordIndex == 2U) {
        borrow = SubWithBorrow(accumulator.limb2, value);
        borrow = borrow == 0ULL ? 0ULL : SubWithBorrow(accumulator.limb3, borrow);
        if (borrow != 0ULL) {
            borrow = SubWithBorrow(accumulator.limb4, borrow);
            accumulator.limb5 -= borrow;
        }
    } else if (wordIndex == 3U) {
        borrow = SubWithBorrow(accumulator.limb3, value);
        if (borrow != 0ULL) {
            borrow = SubWithBorrow(accumulator.limb4, borrow);
            accumulator.limb5 -= borrow;
        }
    } else {
        borrow = SubWithBorrow(accumulator.limb4, value);
        accumulator.limb5 -= borrow;
    }
}

__simt_callee__ inline void AccumulateExactFloat(float value, ExactFloatAccumulator& accumulator)
{
    union FloatBits {
        float f;
        uint32_t u;
    } bits;
    bits.f = value;
    const uint32_t sign = bits.u >> 31U;
    const uint32_t exponent = (bits.u >> 23U) & 0xFFU;
    uint32_t mantissa = bits.u & 0x007FFFFFU;
    if (exponent == 0xFFU) {
        if (mantissa != 0U) {
            accumulator.hasNan = true;
        } else if (sign == 0U) {
            accumulator.hasPositiveInf = true;
        } else {
            accumulator.hasNegativeInf = true;
        }
        return;
    }
    if (exponent == 0U) {
        if (mantissa == 0U) {
            return;
        }
    } else {
        mantissa |= 0x00800000U;
    }

    const uint32_t shift = exponent == 0U ? 0U : exponent - 1U;
    const uint32_t wordIndex = shift >> 6U;
    const uint32_t bitOffset = shift & 63U;
    const uint64_t lowPart = static_cast<uint64_t>(mantissa) << bitOffset;
    const uint64_t highPart = bitOffset == 0U ? 0ULL : static_cast<uint64_t>(mantissa) >> (64U - bitOffset);
    if (sign == 0U) {
        AddAccumulatorWord(accumulator, wordIndex, lowPart);
        if (highPart != 0ULL) {
            AddAccumulatorWord(accumulator, wordIndex + 1U, highPart);
        }
    } else {
        SubAccumulatorWord(accumulator, wordIndex, lowPart);
        if (highPart != 0ULL) {
            SubAccumulatorWord(accumulator, wordIndex + 1U, highPart);
        }
    }
}

__simt_callee__ inline uint64_t GetAccumulatorWord(const ExactFloatAccumulator& accumulator, uint32_t wordIndex)
{
    if (wordIndex == 0U) {
        return accumulator.limb0;
    }
    if (wordIndex == 1U) {
        return accumulator.limb1;
    }
    if (wordIndex == 2U) {
        return accumulator.limb2;
    }
    if (wordIndex == 3U) {
        return accumulator.limb3;
    }
    if (wordIndex == 4U) {
        return accumulator.limb4;
    }
    return wordIndex == 5U ? accumulator.limb5 : 0ULL;
}

__simt_callee__ inline void MakeAccumulatorMagnitude(ExactFloatAccumulator& accumulator)
{
    accumulator.limb0 = ~accumulator.limb0;
    accumulator.limb1 = ~accumulator.limb1;
    accumulator.limb2 = ~accumulator.limb2;
    accumulator.limb3 = ~accumulator.limb3;
    accumulator.limb4 = ~accumulator.limb4;
    accumulator.limb5 = ~accumulator.limb5;
    AddAccumulatorWord(accumulator, 0U, 1ULL);
}

__simt_callee__ inline int32_t HighestBitInWord(uint64_t value)
{
    int32_t bit = 0;
    if (value >= (1ULL << 32U)) {
        value >>= 32U;
        bit += 32;
    }
    if (value >= (1ULL << 16U)) {
        value >>= 16U;
        bit += 16;
    }
    if (value >= (1ULL << 8U)) {
        value >>= 8U;
        bit += 8;
    }
    if (value >= (1ULL << 4U)) {
        value >>= 4U;
        bit += 4;
    }
    if (value >= (1ULL << 2U)) {
        value >>= 2U;
        bit += 2;
    }
    if (value >= (1ULL << 1U)) {
        ++bit;
    }
    return bit;
}

__simt_callee__ inline int32_t HighestAccumulatorBit(const ExactFloatAccumulator& accumulator)
{
    if (accumulator.limb5 != 0ULL) {
        return 320 + HighestBitInWord(accumulator.limb5);
    }
    if (accumulator.limb4 != 0ULL) {
        return 256 + HighestBitInWord(accumulator.limb4);
    }
    if (accumulator.limb3 != 0ULL) {
        return 192 + HighestBitInWord(accumulator.limb3);
    }
    if (accumulator.limb2 != 0ULL) {
        return 128 + HighestBitInWord(accumulator.limb2);
    }
    if (accumulator.limb1 != 0ULL) {
        return 64 + HighestBitInWord(accumulator.limb1);
    }
    if (accumulator.limb0 != 0ULL) {
        return HighestBitInWord(accumulator.limb0);
    }
    return -1;
}

__simt_callee__ inline uint64_t ShiftAccumulatorRight(const ExactFloatAccumulator& accumulator, uint32_t shift)
{
    const uint32_t wordIndex = shift >> 6U;
    const uint32_t bitOffset = shift & 63U;
    uint64_t value = GetAccumulatorWord(accumulator, wordIndex) >> bitOffset;
    if (bitOffset != 0U) {
        value |= GetAccumulatorWord(accumulator, wordIndex + 1U) << (64U - bitOffset);
    }
    return value;
}

__simt_callee__ inline bool AnyAccumulatorBitsBelow(const ExactFloatAccumulator& accumulator, uint32_t bitCount)
{
    const uint32_t completeWords = bitCount >> 6U;
    for (uint32_t index = 0U; index < completeWords; ++index) {
        if (GetAccumulatorWord(accumulator, index) != 0ULL) {
            return true;
        }
    }
    const uint32_t remainingBits = bitCount & 63U;
    if (remainingBits == 0U) {
        return false;
    }
    const uint64_t mask = (1ULL << remainingBits) - 1ULL;
    return (GetAccumulatorWord(accumulator, completeWords) & mask) != 0ULL;
}

__simt_callee__ inline float FinalizeExactFloat(ExactFloatAccumulator accumulator)
{
    union FloatBits {
        float f;
        uint32_t u;
    } result;
    if (accumulator.hasNan || (accumulator.hasPositiveInf && accumulator.hasNegativeInf)) {
        result.u = 0x7FC00000U;
        return result.f;
    }
    if (accumulator.hasPositiveInf) {
        result.u = 0x7F800000U;
        return result.f;
    }
    if (accumulator.hasNegativeInf) {
        result.u = 0xFF800000U;
        return result.f;
    }

    const bool negative = (accumulator.limb5 >> 63U) != 0ULL;
    if (negative) {
        MakeAccumulatorMagnitude(accumulator);
    }
    int32_t highestBit = HighestAccumulatorBit(accumulator);
    if (highestBit < 0) {
        result.u = 0U;
        return result.f;
    }
    if (highestBit <= 22) {
        result.u = (negative ? 0x80000000U : 0U) | static_cast<uint32_t>(accumulator.limb0);
        return result.f;
    }

    const uint32_t rightShift = static_cast<uint32_t>(highestBit - 23);
    uint64_t significand = ShiftAccumulatorRight(accumulator, rightShift) & 0x00FFFFFFULL;
    if (rightShift != 0U) {
        const bool roundBit = ((GetAccumulatorWord(accumulator, (rightShift - 1U) >> 6U) >> ((rightShift - 1U) & 63U)) &
                               1ULL) != 0ULL;
        const bool sticky = AnyAccumulatorBitsBelow(accumulator, rightShift - 1U);
        if (roundBit && (sticky || ((significand & 1ULL) != 0ULL))) {
            ++significand;
            if (significand == 0x01000000ULL) {
                significand >>= 1U;
                ++highestBit;
            }
        }
    }

    const int32_t exponent = highestBit - 22;
    if (exponent >= 255) {
        result.u = negative ? 0xFF800000U : 0x7F800000U;
        return result.f;
    }
    result.u = (negative ? 0x80000000U : 0U) | (static_cast<uint32_t>(exponent) << 23U) |
               (static_cast<uint32_t>(significand) & 0x007FFFFFU);
    return result.f;
}

template <bool PRIVATE>
__simt_callee__ inline void WritePreciseRowResult(__gm__ float* output, __ubuf__ float* histogram, int64_t outputOffset,
                                                  float value)
{
    if constexpr (PRIVATE) {
        // The precise paths give one core exclusive final ownership of each
        // output element; all other private histograms retain +0.0 there.
        histogram[outputOffset] = value;
    } else {
        // Keep the GM write atomic: different rows owned by different cores can
        // share a cache line even though no two threads own the same element.
        (void)asc_atomic_add(output + outputOffset, value);
    }
}

constexpr uint32_t PRECISE_PARTIAL_HAS_HIT = 1U;
constexpr uint32_t PRECISE_PARTIAL_REQUIRES_EXACT = 2U;

struct PreciseValuePartial {
    float high;
    float low;
    uint32_t flags;
    uint32_t reserved;
};

static_assert(sizeof(PreciseValuePartial) == PRECISE_VALUE_PARTIAL_BYTES,
              "host and kernel disagree on the precise VALUE partial size");

template <typename VALUE_TYPE, typename INDEX_TYPE>
__simt_callee__ inline uint32_t AccumulatePreciseRange(INDEX_TYPE rangeBegin, INDEX_TYPE rangeEnd, int64_t bin,
                                                       __gm__ VALUE_TYPE* values, __gm__ float* weights, float& high,
                                                       float& low)
{
    bool hasHit = false;
    bool requiresExact = false;
    high = 0.0F;
    low = 0.0F;
    for (INDEX_TYPE valueIndex = rangeBegin; valueIndex < rangeEnd; ++valueIndex) {
        if (static_cast<int64_t>(values[valueIndex]) == bin) {
            requiresExact = CompensatedAccumulate(weights[valueIndex], high, low) || requiresExact;
            hasHit = true;
        }
    }
    return (hasHit ? PRECISE_PARTIAL_HAS_HIT : 0U) | (requiresExact ? PRECISE_PARTIAL_REQUIRES_EXACT : 0U);
}

template <typename VALUE_TYPE, typename INDEX_TYPE>
__simt_callee__ inline float AccumulateExactBin(INDEX_TYPE rowBegin, INDEX_TYPE rowEnd, int64_t bin,
                                                __gm__ VALUE_TYPE* values, __gm__ float* weights)
{
    ExactFloatAccumulator accumulator{};
    for (INDEX_TYPE valueIndex = rowBegin; valueIndex < rowEnd; ++valueIndex) {
        if (static_cast<int64_t>(values[valueIndex]) == bin) {
            AccumulateExactFloat(weights[valueIndex], accumulator);
        }
    }
    return FinalizeExactFloat(accumulator);
}

template <typename VALUE_TYPE, typename INDEX_TYPE>
__simt_callee__ inline bool AccumulatePreciseBin(INDEX_TYPE rowBegin, INDEX_TYPE rowEnd, int64_t bin,
                                                 __gm__ VALUE_TYPE* values, __gm__ float* weights, float& rowResult)
{
    float high = 0.0F;
    float low = 0.0F;
    const uint32_t flags = AccumulatePreciseRange<VALUE_TYPE, INDEX_TYPE>(rowBegin, rowEnd, bin, values, weights, high,
                                                                          low);
    if ((flags & PRECISE_PARTIAL_HAS_HIT) == 0U) {
        return false;
    }
    rowResult = (flags & PRECISE_PARTIAL_REQUIRES_EXACT) != 0U ?
                    AccumulateExactBin<VALUE_TYPE, INDEX_TYPE>(rowBegin, rowEnd, bin, values, weights) :
                    high + low;
    return true;
}

__simt_callee__ inline bool UsePreciseRowPath(int64_t rowLength, int64_t numBins)
{
    return rowLength > 0 && rowLength <= PRECISE_ROW_MAX_VALUES && numBins > 0 && numBins <= PRECISE_ROW_MAX_BINS &&
           rowLength * numBins <= PRECISE_ROW_MAX_WORK;
}

__simt_callee__ inline int64_t FindRaggedRow(__gm__ int64_t* splits, int64_t numRows, int64_t valueIndex)
{
    // Find the first row whose end split is greater than valueIndex. Using
    // upper-bound semantics correctly skips empty rows represented by repeated splits.
    int64_t low = 0;
    int64_t high = numRows;
    while (low < high) {
        const int64_t middle = low + ((high - low) >> 1);
        if (splits[middle + 1] <= valueIndex) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low >= numRows) {
        return -1;
    }
    const int64_t rowBegin = splits[low];
    const int64_t rowEnd = splits[low + 1];
    return (rowBegin <= valueIndex && valueIndex < rowEnd) ? low : -1;
}

template <typename INDEX_TYPE, uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void InitializeOutputAndFlag(
    uint32_t coreIdx, uint32_t coreNum, int64_t outputElements, __gm__ float* output, __gm__ uint32_t* invalidFlag)
{
    const INDEX_TYPE first = static_cast<INDEX_TYPE>(coreIdx) * static_cast<INDEX_TYPE>(blockDim.x) +
                             static_cast<INDEX_TYPE>(threadIdx.x);
    const INDEX_TYPE stride = static_cast<INDEX_TYPE>(blockDim.x) * static_cast<INDEX_TYPE>(coreNum);
    if (coreIdx == 0U && threadIdx.x == 0U) {
        *invalidFlag = 0U;
    }
    for (INDEX_TYPE index = first; index < static_cast<INDEX_TYPE>(outputElements); index += stride) {
        output[index] = 0.0F;
    }
}

constexpr uint32_t INVALID_INPUT = 1U;
constexpr uint32_t HAS_BIN = 2U;
constexpr uint32_t NONFINITE_WEIGHT = 4U;
constexpr uint32_t LONG_ROW = 8U;
constexpr uint32_t DIGIT_MASK_SHIFT = 4U;

struct WeightDigits {
    uint32_t plane;
    uint64_t digits;
    bool negative;
    bool finite;
};

__simt_callee__ inline WeightDigits SplitWeight(float weight)
{
    union {
        float value;
        uint32_t bits;
    } raw;
    raw.value = weight;
    const uint32_t exponent = (raw.bits >> 23U) & 255U;
    const uint32_t shift = exponent == 0U ? 0U : exponent - 1U;
    const uint32_t mantissa = (raw.bits & 0x7fffffU) | (exponent == 0U ? 0U : 0x800000U);
    return {shift / 32U, static_cast<uint64_t>(mantissa) << (shift % 32U), raw.bits >> 31U != 0U, exponent != 255U};
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ValidateInputs(
    uint32_t coreIdx, uint32_t coreNum, int64_t numSplits, int64_t numValues, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ uint32_t* invalidFlag, int64_t numBins)
{
    const INDEX_TYPE first = static_cast<INDEX_TYPE>(coreIdx) * static_cast<INDEX_TYPE>(blockDim.x) +
                             static_cast<INDEX_TYPE>(threadIdx.x);
    const INDEX_TYPE stride = static_cast<INDEX_TYPE>(blockDim.x) * static_cast<INDEX_TYPE>(coreNum);

    const bool firstHits = numValues > 0 && static_cast<uint64_t>(values[0]) < static_cast<uint64_t>(numBins);
    uint32_t flags = first == 0 && firstHits ? HAS_BIN : 0U;
    for (INDEX_TYPE splitIndex = first; splitIndex < static_cast<INDEX_TYPE>(numSplits); splitIndex += stride) {
        const int64_t split = splits[splitIndex];
        bool invalid = split < 0 || split > numValues;
        invalid = invalid || (splitIndex == 0U && split != 0);
        invalid = invalid || (splitIndex + 1U == static_cast<INDEX_TYPE>(numSplits) && split != numValues);
        if (splitIndex + 1U < static_cast<INDEX_TYPE>(numSplits)) {
            const int64_t next = splits[splitIndex + 1U];
            invalid = invalid || split > next;
            if (numValues <= 8192 && !invalid && next - split > DETERMINISTIC_DIRECT_ROW_VALUES) {
                flags |= LONG_ROW;
            }
        }
        if (invalid) {
            flags |= INVALID_INPUT;
        }
    }

    for (INDEX_TYPE valueIndex = first; valueIndex < static_cast<INDEX_TYPE>(numValues); valueIndex += stride) {
        const int64_t bin = values[valueIndex];
        if (bin < 0) {
            flags |= INVALID_INPUT;
        } else if (!firstHits && bin < numBins) {
            flags |= HAS_BIN;
        }
    }
    for (uint32_t step = warpSize / 2; step != 0U; step /= 2) {
        flags |= asc_shfl_down(flags, step);
    }
    if (threadIdx.x % warpSize == 0U && flags != 0U) {
        (void)asc_atomic_or(invalidFlag, flags);
    }
}

// Inspect weights only after the whole-input validation barrier.
template <typename VALUE_TYPE, uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void InspectWeightDigits(
    uint32_t coreIdx, uint32_t coreNum, int64_t numValues, int64_t numBins, __gm__ VALUE_TYPE* values,
    __gm__ float* weights, __gm__ uint32_t* flagsGm, __ubuf__ uint32_t* warpFlags)
{
    uint32_t flags = 0U;
    for (int64_t i = static_cast<int64_t>(coreIdx) * blockDim.x + threadIdx.x; i < numValues;
         i += static_cast<int64_t>(coreNum) * blockDim.x) {
        if (values[i] < numBins) {
            const WeightDigits weight = SplitWeight(weights[i]);
            const uint32_t mask = static_cast<uint32_t>(static_cast<uint32_t>(weight.digits) != 0U) |
                                  (static_cast<uint32_t>((weight.digits >> 32U) != 0U) << 1U);
            flags |= weight.finite ? mask << (DIGIT_MASK_SHIFT + weight.plane) : NONFINITE_WEIGHT;
        }
    }
    for (uint32_t step = warpSize / 2; step != 0U; step /= 2) {
        flags |= asc_shfl_down(flags, step);
    }
    if (threadIdx.x % warpSize == 0U) {
        warpFlags[threadIdx.x / warpSize] = flags;
    }
    asc_syncthreads();
    if (threadIdx.x == 0U) {
        for (uint32_t warp = 1; warp < blockDim.x / warpSize; ++warp) {
            flags |= warpFlags[warp];
        }
        (void)asc_atomic_or(flagsGm, flags);
    }
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool PRIVATE, bool BINARY_OUTPUT,
          bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ScatterByRow(
    uint32_t coreIdx, uint32_t coreNum, int64_t numRows, int64_t numValues, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ float* output, __ubuf__ float* histogram)
{
    if constexpr (HAS_WEIGHTS && !BINARY_OUTPUT) {
        // Flatten (row, bin) across the whole launch. The former row-first
        // mapping used only numBins threads while each core serially visited
        // its rows; for a 64x32 output that left 992 of 1024 threads idle.
        // Each flattened task still owns exactly one output element and scans
        // that row in fixed input order, so the precision contract is
        // unchanged while all cores and threads can participate.
        const INDEX_TYPE firstOutput = static_cast<INDEX_TYPE>(coreIdx) * static_cast<INDEX_TYPE>(blockDim.x) +
                                       static_cast<INDEX_TYPE>(threadIdx.x);
        const INDEX_TYPE outputStride = static_cast<INDEX_TYPE>(blockDim.x) * static_cast<INDEX_TYPE>(coreNum);
        const INDEX_TYPE outputElements = static_cast<INDEX_TYPE>(numRows * numBins);
        for (INDEX_TYPE outputIndex = firstOutput; outputIndex < outputElements; outputIndex += outputStride) {
            const INDEX_TYPE row = outputIndex / static_cast<INDEX_TYPE>(numBins);
            const int64_t bin = static_cast<int64_t>(outputIndex % static_cast<INDEX_TYPE>(numBins));
            const int64_t rowBegin = splits[row];
            const int64_t rowEnd = splits[row + 1U];
            if (rowBegin < 0 || rowEnd < rowBegin || rowEnd > numValues ||
                !UsePreciseRowPath(rowEnd - rowBegin, numBins)) {
                continue;
            }
            float rowResult = 0.0F;
            if (AccumulatePreciseBin<VALUE_TYPE, INDEX_TYPE>(static_cast<INDEX_TYPE>(rowBegin),
                                                             static_cast<INDEX_TYPE>(rowEnd), bin, values, weights,
                                                             rowResult)) {
                WritePreciseRowResult<PRIVATE>(output, histogram, static_cast<int64_t>(outputIndex), rowResult);
            }
        }
    }

    for (INDEX_TYPE row = static_cast<INDEX_TYPE>(coreIdx); row < static_cast<INDEX_TYPE>(numRows);
         row += static_cast<INDEX_TYPE>(coreNum)) {
        const int64_t rowBegin = splits[row];
        const int64_t rowEnd = splits[row + 1];
        if (rowBegin < 0 || rowEnd < rowBegin || rowEnd > numValues) {
            continue;
        }
        const int64_t rowLength = rowEnd - rowBegin;
        if constexpr (HAS_WEIGHTS && !BINARY_OUTPUT) {
            if (UsePreciseRowPath(rowLength, numBins)) {
                continue;
            }
        }
        const INDEX_TYPE first = static_cast<INDEX_TYPE>(rowBegin) + static_cast<INDEX_TYPE>(threadIdx.x);
        for (INDEX_TYPE valueIndex = first; valueIndex < static_cast<INDEX_TYPE>(rowEnd);
             valueIndex += static_cast<INDEX_TYPE>(blockDim.x)) {
            const int64_t bin = static_cast<int64_t>(values[valueIndex]);
            if (bin >= 0 && bin < numBins) {
                const int64_t outputOffset = static_cast<int64_t>(row) * numBins + bin;
                ScatterDispatch<PRIVATE, BINARY_OUTPUT, HAS_WEIGHTS>(output, histogram, outputOffset,
                                                                     static_cast<uint64_t>(valueIndex), weights);
            }
        }
    }
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void BuildPreciseValuePartials(
    uint32_t coreIdx, uint32_t coreNum, int64_t outputElements, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ PreciseValuePartial* partials)
{
    const int64_t logicalTasks = outputElements * PRECISE_VALUE_PARTITIONS_PER_CORE;
    const int64_t totalPartitions = static_cast<int64_t>(coreNum) * PRECISE_VALUE_PARTITIONS_PER_CORE;
    for (int64_t logicalTask = static_cast<int64_t>(threadIdx.x); logicalTask < logicalTasks;
         logicalTask += static_cast<int64_t>(blockDim.x)) {
        const int64_t outputIndex = logicalTask / PRECISE_VALUE_PARTITIONS_PER_CORE;
        const int64_t localPartition = logicalTask - outputIndex * PRECISE_VALUE_PARTITIONS_PER_CORE;
        const int64_t globalPartition = static_cast<int64_t>(coreIdx) * PRECISE_VALUE_PARTITIONS_PER_CORE +
                                        localPartition;
        const int64_t row = outputIndex / numBins;
        const int64_t bin = outputIndex - row * numBins;
        const int64_t rowBegin = splits[row];
        const int64_t rowLength = splits[row + 1] - rowBegin;
        const int64_t baseLength = rowLength / totalPartitions;
        const int64_t extraPartitions = rowLength - baseLength * totalPartitions;
        const int64_t rangeBegin = rowBegin + globalPartition * baseLength +
                                   (globalPartition < extraPartitions ? globalPartition : extraPartitions);
        const int64_t rangeLength = baseLength + (globalPartition < extraPartitions ? 1 : 0);
        float high = 0.0F;
        float low = 0.0F;
        const uint32_t flags = AccumulatePreciseRange<VALUE_TYPE, INDEX_TYPE>(
            static_cast<INDEX_TYPE>(rangeBegin), static_cast<INDEX_TYPE>(rangeBegin + rangeLength), bin, values,
            weights, high, low);
        const int64_t slotIndex = (static_cast<int64_t>(coreIdx) * outputElements + outputIndex) *
                                      PRECISE_VALUE_PARTITIONS_PER_CORE +
                                  localPartition;
        // SIMT scalar GM stores from different cores can evict whole cache
        // lines over one another. Atomic exchange is uncontended here (every
        // slot has one producer) and makes each field globally visible before
        // the cross-core barrier without a separate DCache clean protocol.
        (void)asc_atomic_exch(&partials[slotIndex].high, high);
        (void)asc_atomic_exch(&partials[slotIndex].low, low);
        (void)asc_atomic_exch(&partials[slotIndex].flags, flags);
    }
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void FinalizePreciseValuePartials(
    uint32_t coreIdx, uint32_t coreNum, int64_t outputElements, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ PreciseValuePartial* partials, __gm__ float* output)
{
    if (coreIdx != 0U) {
        return;
    }
    for (int64_t outputIndex = static_cast<int64_t>(threadIdx.x); outputIndex < outputElements;
         outputIndex += static_cast<int64_t>(blockDim.x)) {
        float high = 0.0F;
        float low = 0.0F;
        bool hasHit = false;
        bool requiresExact = false;
        for (int64_t core = 0; core < static_cast<int64_t>(coreNum); ++core) {
            for (int64_t partition = 0; partition < PRECISE_VALUE_PARTITIONS_PER_CORE; ++partition) {
                const int64_t slotIndex = (core * outputElements + outputIndex) * PRECISE_VALUE_PARTITIONS_PER_CORE +
                                          partition;
                const uint32_t partialFlags = partials[slotIndex].flags;
                if ((partialFlags & PRECISE_PARTIAL_HAS_HIT) == 0U) {
                    continue;
                }
                const float partialHigh = partials[slotIndex].high;
                const float partialLow = partials[slotIndex].low;
                hasHit = true;
                requiresExact = requiresExact || ((partialFlags & PRECISE_PARTIAL_REQUIRES_EXACT) != 0U);
                requiresExact = CompensatedAccumulate(partialHigh, high, low) || requiresExact;
                requiresExact = CompensatedAccumulate(partialLow, high, low) || requiresExact;
            }
        }
        if (hasHit) {
            const int64_t row = outputIndex / numBins;
            const int64_t bin = outputIndex - row * numBins;
            const float result = requiresExact ? AccumulateExactBin<VALUE_TYPE, INDEX_TYPE>(
                                                     static_cast<INDEX_TYPE>(splits[row]),
                                                     static_cast<INDEX_TYPE>(splits[row + 1]), bin, values, weights) :
                                                 high + low;
            // Only block zero reaches this point, so distinct threads can
            // store their exclusively owned output elements without a GM
            // atomic or the cross-core cache-line race of VALUE scatter.
            (void)asc_atomic_exch(output + outputIndex, result);
        }
    }
}

struct DeterministicPartial {
    uint64_t words[8]; // Six signed accumulator limbs, non-finite flags, padding.
};

static_assert(sizeof(DeterministicPartial) == DETERMINISTIC_PARTIAL_BYTES,
              "host and kernel disagree on the deterministic partial size");

struct IntegerHistogram {
    uint64_t words[16]; // Positive magnitude, negative magnitude, flags, padding.
};

static_assert(sizeof(IntegerHistogram) == DETERMINISTIC_HISTOGRAM_SLOT_BYTES,
              "host and kernel disagree on the integer histogram slot size");

__simt_callee__ inline uint64_t MergeAccumulatorWord(uint64_t& destination, uint64_t value, uint64_t carry)
{
    const uint64_t firstCarry = AddWithCarry(destination, value);
    const uint64_t secondCarry = AddWithCarry(destination, carry);
    return firstCarry | secondCarry;
}

__simt_callee__ inline void MergeDeterministicPartial(ExactFloatAccumulator& sum, __gm__ DeterministicPartial* partial)
{
    uint64_t carry = AddWithCarry(sum.limb0, partial->words[0]);
    carry = MergeAccumulatorWord(sum.limb1, partial->words[1], carry);
    carry = MergeAccumulatorWord(sum.limb2, partial->words[2], carry);
    carry = MergeAccumulatorWord(sum.limb3, partial->words[3], carry);
    carry = MergeAccumulatorWord(sum.limb4, partial->words[4], carry);
    (void)MergeAccumulatorWord(sum.limb5, partial->words[5], carry);
    const uint64_t flags = partial->words[6];
    sum.hasNan = sum.hasNan || ((flags & 1U) != 0U);
    sum.hasPositiveInf = sum.hasPositiveInf || ((flags & 2U) != 0U);
    sum.hasNegativeInf = sum.hasNegativeInf || ((flags & 4U) != 0U);
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void BuildDeterministicPartials(
    uint32_t coreIdx, uint32_t coreNum, int64_t numValues, int64_t outputElements, int64_t numBins, int64_t partitions,
    __gm__ int64_t* splits, __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ DeterministicPartial* partials)
{
    const int64_t totalPartitions = static_cast<int64_t>(coreNum) * partitions;
    for (int64_t task = threadIdx.x; task < outputElements * partitions; task += blockDim.x) {
        const int64_t outputIndex = task / partitions;
        const int64_t localPartition = task % partitions;
        const int64_t partition = static_cast<int64_t>(coreIdx) * partitions + localPartition;
        const int64_t row = outputIndex / numBins;
        const int64_t bin = outputIndex % numBins;
        const int64_t length = splits[row + 1] - splits[row];
        const int64_t baseLength = length / totalPartitions;
        const int64_t extra = length % totalPartitions;
        const int64_t begin = splits[row] + partition * baseLength + (partition < extra ? partition : extra);
        const int64_t end = begin + baseLength + (partition < extra ? 1 : 0);
        const int64_t slot = (static_cast<int64_t>(coreIdx) * outputElements + outputIndex) * partitions +
                             localPartition;
        if constexpr (HAS_WEIGHTS) {
            if (numValues <= PRECISE_VALUE_MAX_WORK) {
                float high = 0.0F;
                float low = 0.0F;
                const uint32_t flags = AccumulatePreciseRange<VALUE_TYPE, INDEX_TYPE>(
                    static_cast<INDEX_TYPE>(begin), static_cast<INDEX_TYPE>(end), bin, values, weights, high, low);
                auto partial = reinterpret_cast<__gm__ PreciseValuePartial*>(partials + slot);
                if ((flags & PRECISE_PARTIAL_HAS_HIT) != 0U) {
                    (void)asc_atomic_exch(&partial->high, high);
                    (void)asc_atomic_exch(&partial->low, low);
                }
                (void)asc_atomic_exch(&partial->flags, flags);
                continue;
            }
        }
        ExactFloatAccumulator sum{};
        uint64_t count = 0U;
        for (INDEX_TYPE index = static_cast<INDEX_TYPE>(begin); index < static_cast<INDEX_TYPE>(end); ++index) {
            if (static_cast<int64_t>(values[index]) == bin) {
                if constexpr (HAS_WEIGHTS) {
                    AccumulateExactFloat(weights[index], sum);
                } else {
                    ++count;
                }
            }
        }
        if constexpr (HAS_WEIGHTS) {
            // Atomic exchange bypasses dirty cache-line writeback between cores;
            // every word still has exactly one producer.
            for (uint32_t word = 0U; word < 6U; ++word) {
                (void)asc_atomic_exch(&partials[slot].words[word], GetAccumulatorWord(sum, word));
            }
            const uint64_t flags = static_cast<uint64_t>(sum.hasNan) |
                                   (static_cast<uint64_t>(sum.hasPositiveInf) << 1U) |
                                   (static_cast<uint64_t>(sum.hasNegativeInf) << 2U);
            (void)asc_atomic_exch(&partials[slot].words[6], flags);
        } else {
            (void)asc_atomic_exch(&partials[slot].words[0], count);
        }
    }
}

template <typename VALUE_TYPE, typename INDEX_TYPE>
__simt_callee__ inline float ReduceCompensatedPartials(int64_t outputIndex, uint32_t coreNum, int64_t outputElements,
                                                       int64_t numBins, int64_t partitions, __gm__ int64_t* splits,
                                                       __gm__ VALUE_TYPE* values, __gm__ float* weights,
                                                       __gm__ DeterministicPartial* partials)
{
    const int64_t row = outputIndex / numBins;
    const int64_t bin = outputIndex % numBins;
    float high = 0.0F;
    float low = 0.0F;
    for (int64_t core = 0; core < static_cast<int64_t>(coreNum); ++core) {
        for (int64_t partition = 0; partition < partitions; ++partition) {
            const int64_t slot = (core * outputElements + outputIndex) * partitions + partition;
            auto partial = reinterpret_cast<__gm__ PreciseValuePartial*>(partials + slot);
            const uint32_t flags = partial->flags;
            if ((flags & PRECISE_PARTIAL_HAS_HIT) == 0U) {
                continue;
            }
            if ((flags & PRECISE_PARTIAL_REQUIRES_EXACT) != 0U || CompensatedAccumulate(partial->high, high, low) ||
                CompensatedAccumulate(partial->low, high, low)) {
                return AccumulateExactBin<VALUE_TYPE, INDEX_TYPE>(static_cast<INDEX_TYPE>(splits[row]),
                                                                  static_cast<INDEX_TYPE>(splits[row + 1]), bin, values,
                                                                  weights);
            }
        }
    }
    return high + low;
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void FinalizeDeterministicPartials(
    uint32_t coreIdx, uint32_t coreNum, int64_t numValues, int64_t outputElements, int64_t numBins, int64_t partitions,
    __gm__ int64_t* splits, __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ DeterministicPartial* partials,
    __gm__ float* output)
{
    const int64_t first = static_cast<int64_t>(threadIdx.x) * coreNum + coreIdx;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * coreNum;
    for (int64_t outputIndex = first; outputIndex < outputElements; outputIndex += stride) {
        if constexpr (HAS_WEIGHTS) {
            if (numValues <= PRECISE_VALUE_MAX_WORK) {
                const float result = ReduceCompensatedPartials<VALUE_TYPE, INDEX_TYPE>(
                    outputIndex, coreNum, outputElements, numBins, partitions, splits, values, weights, partials);
                (void)asc_atomic_exch(output + outputIndex, result);
                continue;
            }
        }
        ExactFloatAccumulator sum{};
        uint64_t count = 0U;
        for (int64_t core = 0; core < static_cast<int64_t>(coreNum); ++core) {
            for (int64_t partition = 0; partition < partitions; ++partition) {
                const int64_t slot = (core * outputElements + outputIndex) * partitions + partition;
                if constexpr (HAS_WEIGHTS) {
                    MergeDeterministicPartial(sum, partials + slot);
                } else {
                    count += partials[slot].words[0];
                }
            }
        }
        const float result = HAS_WEIGHTS ? FinalizeExactFloat(sum) : static_cast<float>(count);
        (void)asc_atomic_exch(output + outputIndex, result);
    }
}

// Integer limb additions commute modulo 2^384. Each atomic's returned old word
// determines its carry, which is fully propagated before the final barrier.
// No reader observes the intermediate multiword state.
__simt_callee__ inline void AddIntegerHistogram(__gm__ IntegerHistogram* slot, float weight)
{
    union {
        float value;
        uint32_t bits;
    } magnitude;
    magnitude.value = weight;
    const bool negative = (magnitude.bits >> 31U) != 0U;
    magnitude.bits &= 0x7FFFFFFFU;
    ExactFloatAccumulator value{};
    AccumulateExactFloat(magnitude.value, value);
    const uint32_t base = negative ? 6U : 0U;
    uint64_t carry = 0U;
    bool firstNonzero = false;
    for (uint32_t word = 0U; word < 6U; ++word) {
        const uint64_t limb = GetAccumulatorWord(value, word);
        const uint64_t increment = limb + carry;
        carry = static_cast<uint64_t>(increment < limb);
        if (increment != 0U) {
            const uint64_t previous = asc_atomic_add(&slot->words[base + word], increment);
            carry += static_cast<uint64_t>(previous > ~increment);
            firstNonzero = firstNonzero || previous == 0U;
        }
    }
    const uint64_t flags = static_cast<uint64_t>(value.hasNan) |
                           (static_cast<uint64_t>(value.hasPositiveInf) << (negative ? 2U : 1U));
    // The first nonzero limb update observes zero and publishes the active bit.
    // Finite zero needs no update; all producers finish before flags are read.
    if (firstNonzero || flags != 0U) {
        (void)asc_atomic_or(&slot->words[12], flags | 8U);
    }
}

__aicore__ inline void InitializeIntegerHistogram(uint32_t coreIdx, uint32_t coreNum, int64_t outputElements,
                                                  __gm__ IntegerHistogram* histogram, TPipe* pipe)
{
    constexpr uint32_t tileWords = DETERMINISTIC_ZERO_BUFFER_BYTES / sizeof(uint32_t);
    constexpr int64_t wordsPerSlot = DETERMINISTIC_HISTOGRAM_SLOT_BYTES / sizeof(uint32_t);
    const int64_t slotsPerCore = outputElements / coreNum + static_cast<int64_t>(outputElements % coreNum != 0);
    const int64_t begin = static_cast<int64_t>(coreIdx) * slotsPerCore * wordsPerSlot;
    const int64_t lastSlot = (static_cast<int64_t>(coreIdx) + 1) * slotsPerCore;
    const int64_t end = (lastSlot < outputElements ? lastSlot : outputElements) * wordsPerSlot;
    TQue<TPosition::VECOUT, 1> queue;
    pipe->InitBuffer(queue, 1, tileWords * sizeof(uint32_t));
    LocalTensor<uint32_t> zeros = queue.AllocTensor<uint32_t>();
    Duplicate(zeros, uint32_t{0}, tileWords);
    queue.EnQue(zeros);
    zeros = queue.DeQue<uint32_t>();
    GlobalTensor<uint32_t> target;
    target.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(histogram), outputElements * wordsPerSlot);
    for (int64_t offset = begin; offset < end; offset += tileWords) {
        const uint32_t count = static_cast<uint32_t>(end - offset < tileWords ? end - offset : tileWords);
        DataCopy(target[offset], zeros, count);
    }
    queue.FreeTensor(zeros);
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ScatterIntegerHistogram(
    uint32_t coreIdx, uint32_t coreNum, int64_t numRows, int64_t numValues, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ IntegerHistogram* histogram)
{
    const INDEX_TYPE first = static_cast<INDEX_TYPE>(coreIdx) * blockDim.x + threadIdx.x;
    const INDEX_TYPE stride = static_cast<INDEX_TYPE>(coreNum) * blockDim.x;
    for (INDEX_TYPE index = first; index < static_cast<INDEX_TYPE>(numValues); index += stride) {
        const int64_t bin = static_cast<int64_t>(values[index]);
        if (bin < 0 || bin >= numBins) {
            continue;
        }
        const int64_t row = FindRaggedRow(splits, numRows, static_cast<int64_t>(index));
        if (row >= 0) {
            auto slot = histogram + row * numBins + bin;
            if constexpr (HAS_WEIGHTS) {
                AddIntegerHistogram(slot, weights[index]);
            } else {
                (void)asc_atomic_add(&slot->words[0], uint64_t{1});
            }
        }
    }
}

template <uint32_t THREAD_NUM, bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void FinalizeIntegerHistogram(
    uint32_t coreIdx, uint32_t coreNum, int64_t outputElements, __gm__ IntegerHistogram* histogram,
    __gm__ float* output)
{
    const int64_t first = static_cast<int64_t>(coreIdx) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(coreNum) * blockDim.x;
    for (int64_t index = first; index < outputElements; index += stride) {
        float result = 0.0F;
        if constexpr (HAS_WEIGHTS) {
            const uint64_t flags = histogram[index].words[12];
            if ((flags & 8U) == 0U) {
                continue;
            }
            ExactFloatAccumulator sum{histogram[index].words[0],
                                      histogram[index].words[1],
                                      histogram[index].words[2],
                                      histogram[index].words[3],
                                      histogram[index].words[4],
                                      histogram[index].words[5],
                                      false,
                                      false,
                                      false};
            ExactFloatAccumulator negative{histogram[index].words[6],
                                           histogram[index].words[7],
                                           histogram[index].words[8],
                                           histogram[index].words[9],
                                           histogram[index].words[10],
                                           histogram[index].words[11],
                                           false,
                                           false,
                                           false};
            MakeAccumulatorMagnitude(negative);
            uint64_t carry = AddWithCarry(sum.limb0, negative.limb0);
            carry = MergeAccumulatorWord(sum.limb1, negative.limb1, carry);
            carry = MergeAccumulatorWord(sum.limb2, negative.limb2, carry);
            carry = MergeAccumulatorWord(sum.limb3, negative.limb3, carry);
            carry = MergeAccumulatorWord(sum.limb4, negative.limb4, carry);
            (void)MergeAccumulatorWord(sum.limb5, negative.limb5, carry);
            sum.hasNan = (flags & 1U) != 0U;
            sum.hasPositiveInf = (flags & 2U) != 0U;
            sum.hasNegativeInf = (flags & 4U) != 0U;
            result = FinalizeExactFloat(sum);
        } else {
            if (histogram[index].words[0] == 0U) {
                continue;
            }
            result = static_cast<float>(histogram[index].words[0]);
        }
        (void)asc_atomic_exch(output + index, result);
    }
}

// Sum each base-2^32 digit independently in a signed 64-bit slot. With at
// most INT32_MAX inputs per launch, even a bin hit by every value cannot
// overflow a slot. Carry propagation and rounding happen once per output.
template <typename Pointer>
__simt_callee__ inline float RoundDigitSums(Pointer digits, uint32_t firstPlane, uint32_t planes)
{
    ExactFloatAccumulator sum{};
    for (uint32_t part = 0; part < planes; ++part) {
        const uint64_t bits = digits[part];
        if (bits == 0U) {
            continue;
        }
        const bool negative = (bits >> 63U) != 0U;
        const uint64_t magnitude = negative ? uint64_t{0} - bits : bits;
        const uint32_t plane = firstPlane + part;
        const uint32_t word = plane / 2U;
        const uint32_t shift = (plane % 2U) * 32U;
        const uint64_t low = magnitude << shift;
        const uint64_t high = shift == 0U ? 0ULL : magnitude >> 32U;
        if (negative) {
            SubAccumulatorWord(sum, word, low);
            if (high != 0U) {
                SubAccumulatorWord(sum, word + 1U, high);
            }
        } else {
            AddAccumulatorWord(sum, word, low);
            if (high != 0U) {
                AddAccumulatorWord(sum, word + 1U, high);
            }
        }
    }
    return FinalizeExactFloat(sum);
}

template <typename VALUE_TYPE, uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ScatterDigits(
    uint32_t coreIdx, uint32_t coreNum, uint32_t numRows, uint32_t numBins, uint32_t firstPlane, uint32_t planes,
    uint32_t tileBins, uint32_t partitions, uint64_t rowStride, __gm__ int64_t* splits, __gm__ VALUE_TYPE* values,
    __gm__ float* weights, __ubuf__ uint64_t* local, __gm__ uint64_t* sums, __gm__ float* output)
{
    const uint32_t tiles = 1U + (numBins - 1U) / tileBins;
    const uint64_t rowTiles = static_cast<uint64_t>(numRows) * tiles;
    for (uint64_t task = coreIdx; task < rowTiles * partitions; task += coreNum) {
        const uint64_t rowTile = task / partitions;
        const uint32_t row = rowTile / tiles;
        const uint32_t tileStart = static_cast<uint32_t>(rowTile % tiles) * tileBins;
        const uint32_t width = numBins - tileStart < tileBins ? numBins - tileStart : tileBins;
        const uint32_t slots = width * planes;
        for (uint32_t j = threadIdx.x; j < slots; j += blockDim.x) {
            local[j] = 0ULL;
        }
        asc_syncthreads();
        const uint32_t rowBegin = static_cast<uint32_t>(splits[row]);
        const uint32_t length = static_cast<uint32_t>(splits[row + 1]) - rowBegin;
        const uint32_t partition = task % partitions;
        const uint32_t chunk = length / partitions;
        const uint32_t begin = rowBegin + partition * chunk;
        const uint32_t end = partition + 1U == partitions ? rowBegin + length : begin + chunk;
        for (uint32_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
            const uint64_t offset = static_cast<uint64_t>(values[i]) - tileStart;
            if (offset >= width) {
                continue;
            }
            const WeightDigits weight = SplitWeight(weights[i]);
            for (uint32_t part = 0U; part < 2U; ++part) {
                const uint64_t digit = static_cast<uint32_t>(weight.digits >> (part * 32U));
                if (digit != 0U) {
                    const uint32_t slot = static_cast<uint32_t>(offset) * planes + weight.plane + part - firstPlane;
                    auto words = reinterpret_cast<__ubuf__ uint32_t*>(local + slot);
                    const uint32_t increment = weight.negative ? 0U - static_cast<uint32_t>(digit) :
                                                                 static_cast<uint32_t>(digit);
                    const uint32_t old = asc_atomic_add(words, increment);
                    const uint32_t high = static_cast<uint32_t>(old > ~increment) -
                                          static_cast<uint32_t>(weight.negative);
                    if (high != 0U) {
                        (void)asc_atomic_add(words + 1U, high);
                    }
                }
            }
        }
        asc_syncthreads();
        const uint64_t base = (static_cast<uint64_t>(row) * partitions + partition) * rowStride +
                              static_cast<uint64_t>(tileStart) * planes;
        if (partitions == 1U) {
            // Interior cache lines belong exclusively to this tile. Two
            // neighboring row tiles may share the leading or trailing line.
            auto rowOutput = output + static_cast<uint64_t>(row) * numBins + tileStart;
            constexpr uintptr_t lineMask = 255U;
            const uintptr_t firstWhole = (reinterpret_cast<uintptr_t>(rowOutput) + lineMask) & ~lineMask;
            const uintptr_t endWhole = reinterpret_cast<uintptr_t>(rowOutput + width) & ~lineMask;
            for (uint32_t j = threadIdx.x; j < width; j += blockDim.x) {
                const auto digits = local + j * planes;
                uint64_t active = 0U;
                for (uint32_t part = 0U; part < planes; ++part) {
                    active |= digits[part];
                }
                if (active == 0U) {
                    continue;
                }
                const float value = RoundDigitSums(digits, firstPlane, planes);
                const uintptr_t address = reinterpret_cast<uintptr_t>(rowOutput + j);
                if (address >= firstWhole && address < endWhole) {
                    rowOutput[j] = value;
                } else {
                    (void)asc_atomic_exch(rowOutput + j, value);
                }
            }
            asc_syncthreads();
            continue;
        }
        for (uint32_t j = threadIdx.x; j < slots; j += blockDim.x) {
            sums[base + j] = local[j];
        }
        asc_syncthreads();
    }
}

template <uint32_t THREAD_NUM>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void FinalizeDigits(
    uint32_t coreIdx, uint32_t coreNum, int64_t outputs, uint32_t firstPlane, uint32_t planes, uint32_t numBins,
    uint32_t partitions, uint64_t rowStride, __gm__ uint64_t* sums, __gm__ float* output)
{
    for (int64_t i = static_cast<int64_t>(coreIdx) * blockDim.x + threadIdx.x; i < outputs;
         i += static_cast<int64_t>(coreNum) * blockDim.x) {
        uint64_t digits[4]{};
        const uint64_t base = static_cast<uint64_t>(i / numBins) * partitions * rowStride + (i % numBins) * planes;
        for (uint32_t shard = 0U; shard < partitions; ++shard) {
            for (uint32_t part = 0U; part < planes; ++part) {
                digits[part] += sums[base + shard * rowStride + part];
            }
        }
        output[i] = RoundDigitSums(digits, firstPlane, planes);
    }
}

// On sparse short rows, only the first occurrence of a bin writes it.
// Reuse the direct path's exact same row reduction and rounding.
template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ComputeOccupiedBins(
    uint32_t coreIdx, uint32_t coreNum, int64_t numValues, int64_t numRows, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ float* output)
{
    const INDEX_TYPE stride = static_cast<INDEX_TYPE>(blockDim.x) * coreNum;
    for (INDEX_TYPE i = static_cast<INDEX_TYPE>(coreIdx) * blockDim.x + threadIdx.x;
         i < static_cast<INDEX_TYPE>(numValues); i += stride) {
        const int64_t bin = values[i];
        if (bin >= numBins) {
            continue;
        }
        const int64_t row = FindRaggedRow(splits, numRows, i);
        const INDEX_TYPE begin = static_cast<INDEX_TYPE>(splits[row]);
        INDEX_TYPE first = begin;
        while (first < i && values[first] != bin) {
            ++first;
        }
        if (first != i) {
            continue;
        }
        const INDEX_TYPE end = static_cast<INDEX_TYPE>(splits[row + 1]);
        float result = 0.0F;
        if constexpr (HAS_WEIGHTS) {
            (void)AccumulatePreciseBin<VALUE_TYPE, INDEX_TYPE>(i, end, bin, values, weights, result);
        } else {
            uint64_t count = 1U;
            for (INDEX_TYPE j = i + 1U; j < end; ++j) {
                count += values[j] == bin;
            }
            result = static_cast<float>(count);
        }
        (void)asc_atomic_exch(output + row * numBins + bin, result);
    }
}

// Large outputs avoid a workspace proportional to cores * output size. Each
// output has one producer and scans its row in input order. Atomic exchange
// prevents different cores sharing a cache line from losing each other's stores.
template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ComputeDeterministicOutputs(
    uint32_t coreIdx, uint32_t coreNum, int64_t outputElements, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ float* output)
{
    const INDEX_TYPE first = static_cast<INDEX_TYPE>(threadIdx.x) * coreNum + coreIdx;
    const INDEX_TYPE stride = static_cast<INDEX_TYPE>(coreNum) * blockDim.x;
    for (INDEX_TYPE index = first; index < static_cast<INDEX_TYPE>(outputElements); index += stride) {
        const int64_t row = index / numBins;
        const int64_t bin = index % numBins;
        const INDEX_TYPE begin = static_cast<INDEX_TYPE>(splits[row]);
        const INDEX_TYPE end = static_cast<INDEX_TYPE>(splits[row + 1]);
        float result = 0.0F;
        if constexpr (HAS_WEIGHTS) {
            (void)AccumulatePreciseBin<VALUE_TYPE, INDEX_TYPE>(begin, end, bin, values, weights, result);
        } else {
            uint64_t count = 0U;
            for (INDEX_TYPE valueIndex = begin; valueIndex < end; ++valueIndex) {
                count += static_cast<int64_t>(values[valueIndex]) == bin ? 1U : 0U;
            }
            result = static_cast<float>(count);
        }
        (void)asc_atomic_exch(output + index, result);
    }
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, bool PRIVATE, bool BINARY_OUTPUT,
          bool HAS_WEIGHTS>
__simt_vf__ __aicore__ __launch_bounds__(THREAD_NUM) inline void ScatterByValue(
    uint32_t coreIdx, uint32_t coreNum, int64_t numRows, int64_t numValues, int64_t numBins, __gm__ int64_t* splits,
    __gm__ VALUE_TYPE* values, __gm__ float* weights, __gm__ float* output, __ubuf__ float* histogram)
{
    const INDEX_TYPE first = static_cast<INDEX_TYPE>(coreIdx) * static_cast<INDEX_TYPE>(blockDim.x) +
                             static_cast<INDEX_TYPE>(threadIdx.x);
    const INDEX_TYPE stride = static_cast<INDEX_TYPE>(blockDim.x) * static_cast<INDEX_TYPE>(coreNum);
    for (INDEX_TYPE valueIndex = first; valueIndex < static_cast<INDEX_TYPE>(numValues); valueIndex += stride) {
        const int64_t bin = static_cast<int64_t>(values[valueIndex]);
        if (bin < 0 || bin >= numBins) {
            continue;
        }
        const int64_t row = FindRaggedRow(splits, numRows, static_cast<int64_t>(valueIndex));
        if (row >= 0) {
            const int64_t outputOffset = row * numBins + bin;
            ScatterDispatch<PRIVATE, BINARY_OUTPUT, HAS_WEIGHTS>(output, histogram, outputOffset,
                                                                 static_cast<uint64_t>(valueIndex), weights);
        }
    }
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, uint32_t MAPPING_MODE, bool PRIVATE,
          bool BINARY_OUTPUT, bool HAS_WEIGHTS>
__aicore__ inline void LaunchScatter(const RaggedBinCountTilingData* tilingData, __gm__ int64_t* splitsGm,
                                     __gm__ VALUE_TYPE* valuesGm, __gm__ float* weightsGm, __gm__ float* outputGm,
                                     __ubuf__ float* histogram, uint32_t coreIdx, uint32_t coreNum)
{
    if constexpr (MAPPING_MODE == MAPPING_MODE_ROW) {
        asc_vf_call<ScatterByRow<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, PRIVATE, BINARY_OUTPUT, HAS_WEIGHTS>>(
            dim3(THREAD_NUM), coreIdx, coreNum, tilingData->numRows, tilingData->numValues, tilingData->numBins,
            splitsGm, valuesGm, weightsGm, outputGm, histogram);
    } else {
        asc_vf_call<ScatterByValue<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, PRIVATE, BINARY_OUTPUT, HAS_WEIGHTS>>(
            dim3(THREAD_NUM), coreIdx, coreNum, tilingData->numRows, tilingData->numValues, tilingData->numBins,
            splitsGm, valuesGm, weightsGm, outputGm, histogram);
    }
}

template <typename VALUE_TYPE, uint32_t THREAD_NUM>
__aicore__ inline bool TryDigitHistogram(const RaggedBinCountTilingData* tilingData, uint32_t launchCoreIdx,
                                         uint32_t usedCoreNum, __gm__ int64_t* splitsGm, __gm__ VALUE_TYPE* valuesGm,
                                         __gm__ float* weightsGm, __gm__ float* outputGm, __gm__ uint32_t* invalidFlag,
                                         __gm__ DeterministicPartial* deterministicPartials, TPipe* pipe)
{
    const bool partials = UseDeterministicPartials(tilingData->outputElements, tilingData->usedCoreNum);
    const uint32_t ubBytes = GetRuntimeUBSize();
    if (ubBytes < 2U * DETERMINISTIC_ZERO_BUFFER_BYTES ||
        UseDeterministicDirect(tilingData->numValues, tilingData->numRows) ||
        (partials && tilingData->numValues <= PRECISE_VALUE_MAX_WORK) ||
        (!partials && !UseDeterministicHistogram(tilingData->outputElements)) || tilingData->numValues > INT32_MAX ||
        tilingData->numBins > INT32_MAX || tilingData->numRows > INT32_MAX) {
        return false;
    }
    const bool participates = launchCoreIdx < usedCoreNum;
    TBuf<TPosition::VECCALC> scratch;
    const uint32_t available = ubBytes - DETERMINISTIC_ZERO_BUFFER_BYTES;
    const uint32_t scratchBytes = available < 128U * 1024U ? available : 128U * 1024U;
    if (participates) {
        pipe->InitBuffer(scratch, scratchBytes);
        auto warpFlags = scratch.Get<uint32_t>();
        asc_vf_call<InspectWeightDigits<VALUE_TYPE, THREAD_NUM>>(
            dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->numValues, tilingData->numBins, valuesGm,
            weightsGm, invalidFlag, (__ubuf__ uint32_t*)warpFlags.GetPhyAddr());
    }
    SyncAll();
    GlobalTensor<uint32_t> flagTensor;
    flagTensor.SetGlobalBuffer(invalidFlag);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(flagTensor);
    const uint32_t flags = *invalidFlag;
    if ((flags & NONFINITE_WEIGHT) != 0U) {
        return false;
    }
    uint32_t mask = flags >> DIGIT_MASK_SHIFT;
    if (mask == 0U) {
        return true;
    }
    uint32_t firstPlane = 0U;
    while ((mask & 1U) == 0U) {
        mask >>= 1U;
        ++firstPlane;
    }
    uint32_t planes = 0U;
    for (uint32_t remaining = mask; remaining != 0U; remaining >>= 1U) {
        ++planes;
    }
    if (planes > 4U) {
        return false;
    }
    const uint32_t tileBins = (scratchBytes / (sizeof(uint64_t) * planes)) & ~31U;
    auto sums = reinterpret_cast<__gm__ uint64_t*>(deterministicPartials);
    const uint64_t rowTiles = static_cast<uint64_t>(tilingData->numRows) *
                              (1U + (static_cast<uint32_t>(tilingData->numBins) - 1U) / tileBins);
    // Each shard writes whole cache lines. Account for base alignment
    // and row padding within the existing deterministic workspace.
    const uint64_t rowStride = (static_cast<uint64_t>(tilingData->numBins) * planes + 31U) & ~31ULL;
    const uint64_t slotsPerOutput = partials ? tilingData->usedCoreNum * (DETERMINISTIC_PARTIAL_BYTES / 8U) :
                                               DETERMINISTIC_HISTOGRAM_SLOT_BYTES / 8U;
    const uint64_t capacity = tilingData->outputElements * slotsPerOutput;
    const uintptr_t address = reinterpret_cast<uintptr_t>(sums);
    const uintptr_t aligned = (address + 255U) & ~static_cast<uintptr_t>(255U);
    const uint64_t padding = (aligned - address) / sizeof(uint64_t);
    const uint64_t fit = capacity > padding ? (capacity - padding) / (tilingData->numRows * rowStride) : 0;
    const uint32_t requested = rowTiles < usedCoreNum ? usedCoreNum / rowTiles : 1U;
    const uint32_t partitions = fit < requested ? (fit == 0U ? 1U : static_cast<uint32_t>(fit)) : requested;
    sums = reinterpret_cast<__gm__ uint64_t*>(aligned);
    if (participates) {
        auto local = scratch.Get<uint64_t>();
        asc_vf_call<ScatterDigits<VALUE_TYPE, THREAD_NUM>>(
            dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, static_cast<uint32_t>(tilingData->numRows),
            static_cast<uint32_t>(tilingData->numBins), firstPlane, planes, tileBins, partitions, rowStride, splitsGm,
            valuesGm, weightsGm, (__ubuf__ uint64_t*)local.GetPhyAddr(), sums, outputGm);
    }
    if (partitions == 1U) {
        return true;
    }
    SyncAll();
    if (participates) {
        asc_vf_call<FinalizeDigits<THREAD_NUM>>(
            dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->outputElements, firstPlane, planes,
            static_cast<uint32_t>(tilingData->numBins), partitions, rowStride, sums, outputGm);
    }
    return true;
}

template <typename VALUE_TYPE, typename INDEX_TYPE, uint32_t THREAD_NUM, uint32_t MAPPING_MODE, bool BINARY_OUTPUT,
          bool HAS_WEIGHTS>
__aicore__ inline void ProcessWithIndexType(GM_ADDR splits, GM_ADDR values, GM_ADDR weights, GM_ADDR output,
                                            GM_ADDR userWorkspace, const RaggedBinCountTilingData* tilingData,
                                            TPipe* pipe)
{
    __gm__ int64_t* splitsGm = reinterpret_cast<__gm__ int64_t*>(splits);
    __gm__ VALUE_TYPE* valuesGm = reinterpret_cast<__gm__ VALUE_TYPE*>(values);
    __gm__ float* weightsGm = reinterpret_cast<__gm__ float*>(weights);
    __gm__ float* outputGm = reinterpret_cast<__gm__ float*>(output);
    __gm__ uint32_t* invalidFlag = reinterpret_cast<__gm__ uint32_t*>(userWorkspace);
    __gm__ PreciseValuePartial* preciseValuePartials = reinterpret_cast<__gm__ PreciseValuePartial*>(
        userWorkspace + USER_WORKSPACE_HEADER_BYTES);
    auto deterministicPartials = reinterpret_cast<__gm__ DeterministicPartial*>(userWorkspace +
                                                                                USER_WORKSPACE_HEADER_BYTES);
    auto integerHistogram = reinterpret_cast<__gm__ IntegerHistogram*>(userWorkspace + USER_WORKSPACE_HEADER_BYTES);

    // Read the logical block identity in outer __aicore__ code and pass it into
    // the SIMT VF explicitly: blockIdx/gridDim inside a VF describe the VF grid,
    // not the kernel's outer work partition.
    const uint32_t launchCoreIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const uint32_t launchCoreNum = static_cast<uint32_t>(AscendC::GetBlockNum());
    const uint32_t usedCoreNum = tilingData->usedCoreNum < launchCoreNum ? tilingData->usedCoreNum : launchCoreNum;
    const bool participates = launchCoreIdx < usedCoreNum;

    if (participates) {
        asc_vf_call<InitializeOutputAndFlag<INDEX_TYPE, THREAD_NUM>>(dim3(THREAD_NUM), launchCoreIdx, usedCoreNum,
                                                                     tilingData->outputElements, outputGm, invalidFlag);
    }
    SyncAll();

    if (participates) {
        asc_vf_call<ValidateInputs<VALUE_TYPE, INDEX_TYPE, THREAD_NUM>>(
            dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->numSplits, tilingData->numValues, splitsGm,
            valuesGm, invalidFlag, tilingData->numBins);
    }
    SyncAll();
    if ((*invalidFlag & (INVALID_INPUT | HAS_BIN)) != HAS_BIN) {
        return;
    }

    if constexpr (MAPPING_MODE == MAPPING_MODE_DETERMINISTIC) {
        if constexpr (HAS_WEIGHTS) {
            if (TryDigitHistogram<VALUE_TYPE, THREAD_NUM>(tilingData, launchCoreIdx, usedCoreNum, splitsGm, valuesGm,
                                                          weightsGm, outputGm, invalidFlag, deterministicPartials,
                                                          pipe)) {
                return;
            }
        }
        const uint32_t flags = *invalidFlag;
        // Select the same workspace layout as the host, even if fewer blocks launch.
        if (UseDeterministicDirect(tilingData->numValues, tilingData->numRows)) {
            if (participates && (flags & LONG_ROW) == 0U && tilingData->numValues <= 8192 &&
                tilingData->numValues <= tilingData->outputElements / 32) {
                asc_vf_call<ComputeOccupiedBins<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, HAS_WEIGHTS>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->numValues, tilingData->numRows,
                    tilingData->numBins, splitsGm, valuesGm, weightsGm, outputGm);
            } else if (participates) {
                asc_vf_call<ComputeDeterministicOutputs<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, HAS_WEIGHTS>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->outputElements, tilingData->numBins,
                    splitsGm, valuesGm, weightsGm, outputGm);
            }
        } else if (UseDeterministicPartials(tilingData->outputElements, tilingData->usedCoreNum)) {
            if (participates) {
                asc_vf_call<BuildDeterministicPartials<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, HAS_WEIGHTS>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->numValues, tilingData->outputElements,
                    tilingData->numBins,
                    DeterministicPartitionsPerCore(tilingData->numValues, tilingData->outputElements,
                                                   tilingData->usedCoreNum, HAS_WEIGHTS),
                    splitsGm, valuesGm, weightsGm, deterministicPartials);
            }
            SyncAll();
            if (participates) {
                asc_vf_call<FinalizeDeterministicPartials<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, HAS_WEIGHTS>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->numValues, tilingData->outputElements,
                    tilingData->numBins,
                    DeterministicPartitionsPerCore(tilingData->numValues, tilingData->outputElements,
                                                   tilingData->usedCoreNum, HAS_WEIGHTS),
                    splitsGm, valuesGm, weightsGm, deterministicPartials, outputGm);
            }
        } else if (UseDeterministicHistogram(tilingData->outputElements)) {
            if (participates) {
                InitializeIntegerHistogram(launchCoreIdx, usedCoreNum, tilingData->outputElements, integerHistogram,
                                           pipe);
            }
            SyncAll();
            if (participates) {
                asc_vf_call<ScatterIntegerHistogram<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, HAS_WEIGHTS>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->numRows, tilingData->numValues,
                    tilingData->numBins, splitsGm, valuesGm, weightsGm, integerHistogram);
            }
            SyncAll();
            if (participates) {
                asc_vf_call<FinalizeIntegerHistogram<THREAD_NUM, HAS_WEIGHTS>>(dim3(THREAD_NUM), launchCoreIdx,
                                                                               usedCoreNum, tilingData->outputElements,
                                                                               integerHistogram, outputGm);
            }
        } else if (participates) {
            asc_vf_call<ComputeDeterministicOutputs<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, HAS_WEIGHTS>>(
                dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->outputElements, tilingData->numBins, splitsGm,
                valuesGm, weightsGm, outputGm);
        }
        return;
    }

    if constexpr (MAPPING_MODE == MAPPING_MODE_VALUE && HAS_WEIGHTS && !BINARY_OUTPUT) {
        if (UsePreciseValuePath(tilingData->numValues, tilingData->numBins)) {
            if (participates) {
                asc_vf_call<BuildPreciseValuePartials<VALUE_TYPE, INDEX_TYPE, THREAD_NUM>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->outputElements, tilingData->numBins,
                    splitsGm, valuesGm, weightsGm, preciseValuePartials);
            }
            SyncAll();
            if (participates) {
                asc_vf_call<FinalizePreciseValuePartials<VALUE_TYPE, INDEX_TYPE, THREAD_NUM>>(
                    dim3(THREAD_NUM), launchCoreIdx, usedCoreNum, tilingData->outputElements, tilingData->numBins,
                    splitsGm, valuesGm, weightsGm, preciseValuePartials, outputGm);
            }
            return;
        }
    }

    if (!participates) {
        return;
    }

    // The host privatises whenever the whole output fits in the dynamic UB budget and the extra
    // write-back is cheaper than the global atomics it removes. Both mapping modes qualify: ROW owns
    // each row outright, VALUE has every core touching every row, and a full-output private copy
    // serves both without the kernel having to know which.
    const int32_t privateHistElems = static_cast<int32_t>(tilingData->privateHistElems);
    if (privateHistElems > 0) {
        const uint32_t histogramBytes = static_cast<uint32_t>(privateHistElems) * static_cast<uint32_t>(sizeof(float));
        // Reserve whole 32-byte blocks so Duplicate's vectorised tail cannot run past the allocation;
        // the write-back below still copies exactly histogramBytes, and the host checked the same
        // rounded-up figure against the UB budget.
        const uint32_t histogramBufferBytes = ((histogramBytes + UB_BLOCK_BYTES - 1U) / UB_BLOCK_BYTES) *
                                              UB_BLOCK_BYTES;
        TQue<TPosition::VECOUT, 1> histogramQueue;
        pipe->InitBuffer(histogramQueue, 1, histogramBufferBytes);
        LocalTensor<float> histogram = histogramQueue.template AllocTensor<float>();
        Duplicate(histogram, 0.0F, privateHistElems);

        LaunchScatter<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, MAPPING_MODE, true, BINARY_OUTPUT, HAS_WEIGHTS>(
            tilingData, splitsGm, valuesGm, weightsGm, outputGm, (__ubuf__ float*)histogram.GetPhyAddr(), launchCoreIdx,
            usedCoreNum);

        // EnQue/DeQue is what orders the SIMT writes into UB against the DMA that reads them back out.
        histogramQueue.EnQue(histogram);
        histogram = histogramQueue.template DeQue<float>();

        // Every core folds its private copy into the already-zeroed output. Counting and weighting use
        // atomic add to implement sum reduction; weighted FP32 results can still depend on the order in
        // which cores merge. The binary path only ever stores 0.0F/1.0F, and atomic max is the OR of
        // those -- adding would yield 2.0F whenever two cores both saw a bin, which VALUE mapping makes
        // routine.
        if constexpr (BINARY_OUTPUT) {
            SetAtomicMax<float>();
        } else {
            SetAtomicAdd<float>();
        }
        GlobalTensor<float> outputGlobal;
        outputGlobal.SetGlobalBuffer(outputGm);
        const DataCopyExtParams copyParams{static_cast<uint16_t>(1), histogramBytes, 0U, 0U, 0U};
        DataCopyPad(outputGlobal, histogram, copyParams);
        SetAtomicNone();

        histogramQueue.FreeTensor(histogram);
    } else {
        LaunchScatter<VALUE_TYPE, INDEX_TYPE, THREAD_NUM, MAPPING_MODE, false, BINARY_OUTPUT, HAS_WEIGHTS>(
            tilingData, splitsGm, valuesGm, weightsGm, outputGm, (__ubuf__ float*)nullptr, launchCoreIdx, usedCoreNum);
    }
}

template <typename VALUE_TYPE, uint32_t MAPPING_MODE, bool BINARY_OUTPUT, bool HAS_WEIGHTS>
__aicore__ inline void Process(GM_ADDR splits, GM_ADDR values, GM_ADDR weights, GM_ADDR output, GM_ADDR userWorkspace,
                               const RaggedBinCountTilingData* tilingData, TPipe* pipe)
{
    // Every uint32 index path either steps by `blockDim.x * usedCoreNum` (InitializeOutputAndFlag,
    // ValidateInputs, ScatterByValue) or offsets by `threadIdx.x` off a split boundary (ScatterByRow),
    // so the bound must leave a full stride of headroom below 2^32 rather than running up to the type
    // limit. Without it, a count within one stride of 2^32 makes the accumulator wrap: the loop
    // condition becomes true again at a low index, so ScatterByRow re-attributes the leading values to
    // whichever row sits at the end. INDEX_HEADROOM is that stride's upper bound; anything above the
    // reduced limit falls to the uint64 path, which is correct at any size.
    constexpr uint64_t U32_MAX_VALUE = 0xFFFFFFFFULL;
    constexpr uint64_t MAX_SUPPORTED_CORES = 128ULL;
    constexpr uint64_t INDEX_HEADROOM = static_cast<uint64_t>(THREAD_NUM_U32) * MAX_SUPPORTED_CORES;
    constexpr uint64_t U32_INDEX_LIMIT = U32_MAX_VALUE - INDEX_HEADROOM;
    const bool useUint32Index = static_cast<uint64_t>(tilingData->numSplits) <= U32_INDEX_LIMIT &&
                                static_cast<uint64_t>(tilingData->numValues) <= U32_INDEX_LIMIT &&
                                static_cast<uint64_t>(tilingData->outputElements) <= U32_INDEX_LIMIT;

    if (useUint32Index) {
        ProcessWithIndexType<VALUE_TYPE, uint32_t, THREAD_NUM_U32, MAPPING_MODE, BINARY_OUTPUT, HAS_WEIGHTS>(
            splits, values, weights, output, userWorkspace, tilingData, pipe);
    } else {
        ProcessWithIndexType<VALUE_TYPE, uint64_t, THREAD_NUM_U64, MAPPING_MODE, BINARY_OUTPUT, HAS_WEIGHTS>(
            splits, values, weights, output, userWorkspace, tilingData, pipe);
    }
}

} // namespace NsRaggedBinCount

#endif // RAGGED_BIN_COUNT_SIMT_H
