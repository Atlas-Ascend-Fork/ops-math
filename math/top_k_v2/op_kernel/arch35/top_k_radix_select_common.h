/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_RADIX_SELECT_COMMON_H
#define TOP_K_RADIX_SELECT_COMMON_H
#include "kernel_operator.h"
#include "top_k_constant_var_simd.h"
#include <type_traits>

namespace topkV2::radix_select {
using namespace AscendC;
// 对已编码的排序键统计当前字节，两个累计直方图寄存器由调用方初始化并复用。
// 同时应用前缀掩码和有效元素掩码，排除填充项和前缀不匹配的元素。
template <typename Key>
__simd_callee__ inline void AccumulateDigit(Reg::RegTensor<Key>& key, Reg::RegTensor<Key>& prefixMask,
                                            Reg::RegTensor<Key>& prefix, Reg::MaskReg& active, int16_t shift,
                                            Reg::RegTensor<uint16_t>& h0, Reg::RegTensor<uint16_t>& h1)
{
    Reg::RegTensor<Key> masked;
    Reg::RegTensor<Key> digit;
    Reg::MaskReg selected;
    Reg::And(masked, key, prefixMask, active);
    Reg::Compare<Key, CMPMODE::EQ>(selected, masked, prefix, active);
    Reg::ShiftRights(digit, key, shift, selected);
    Reg::RegTensor<uint8_t> bytes;
    Reg::MaskReg byteMask;
    if constexpr (sizeof(Key) == 4) {
        Reg::RegTensor<uint16_t> half;
        Reg::MaskReg halfMask;
        Reg::Pack(half, digit);
        Reg::Pack(bytes, half);
        Reg::Pack(halfMask, selected);
        Reg::Pack(byteMask, halfMask);
    } else {
        Reg::Pack(bytes, digit);
        Reg::Pack(byteMask, selected);
    }
    Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(h0, bytes,
                                                                                                      byteMask);
    Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(h1, bytes,
                                                                                                      byteMask);
}

// 两个寄存器各保存 128 个累计计数，返回第一个达到目标排名的桶号。
__simd_callee__ inline void FindBucket16(Reg::RegTensor<uint16_t>& first, Reg::RegTensor<uint16_t>& second,
                                         Reg::RegTensor<uint16_t>& rank, Reg::RegTensor<uint16_t>& bucket)
{
    auto all = Reg::CreateMask<uint16_t>();
    Reg::RegTensor<uint16_t> lane;
    Reg::RegTensor<uint16_t> upperLane;
    Reg::RegTensor<uint16_t> invalid;
    Reg::RegTensor<uint16_t> firstHit;
    Reg::RegTensor<uint16_t> secondHit;
    Reg::Arange(reinterpret_cast<Reg::RegTensor<int16_t>&>(lane), int16_t(0));
    Reg::Adds(upperLane, lane, uint16_t(VECTOR_B16_LANES), all);
    Reg::Duplicate(invalid, uint16_t(-1), all);

    Reg::MaskReg hit;
    Reg::Compare<uint16_t, CMPMODE::GE>(hit, first, rank, all);
    Reg::Select(firstHit, lane, invalid, hit);
    Reg::Compare<uint16_t, CMPMODE::GE>(hit, second, rank, all);
    Reg::Select(secondHit, upperLane, invalid, hit);
    Reg::Min(bucket, firstHit, secondHit, all);
    Reg::Reduce<Reg::ReduceType::MIN>(bucket, bucket, all);
}

// 驻留行和分块筛选共用 16 位查桶。分页和多核采用 32 位计数，分四组扫描。
template <typename Count>
__simd_callee__ inline void FindBucketInVector(__ubuf__ Count* cdf, uint32_t rank, __ubuf__ uint32_t* result)
{
    auto all = Reg::CreateMask<Count>();
    Reg::RegTensor<uint32_t> bucket;
    if constexpr (sizeof(Count) == 2) {
        Reg::RegTensor<uint16_t> first;
        Reg::RegTensor<uint16_t> second;
        Reg::RegTensor<uint16_t> target;
        Reg::RegTensor<uint16_t> best;
        Reg::LoadAlign(first, cdf);
        Reg::LoadAlign(second, cdf + VECTOR_B16_LANES);
        Reg::Duplicate(target, uint16_t(rank), all);
        FindBucket16(first, second, target, best);
        Reg::UnPack(bucket, best);
    } else {
        Reg::RegTensor<uint32_t> lane;
        Reg::RegTensor<uint32_t> invalid;
        Reg::Arange(reinterpret_cast<Reg::RegTensor<int32_t>&>(lane), int32_t(0));
        Reg::Duplicate(invalid, UINT32_MAX, all);
        bucket = invalid;
        for (uint32_t off = 0; off < TOPK_DEEP_SELECT_RADIX_BINS; off += VECTOR_B32_LANES) {
            Reg::RegTensor<uint32_t> counts;
            Reg::RegTensor<uint32_t> indices;
            Reg::RegTensor<uint32_t> candidate;
            Reg::MaskReg found;
            Reg::LoadAlign(counts, cdf + off);
            Reg::Compares<uint32_t, CMPMODE::GE>(found, counts, rank, all);
            Reg::Adds(indices, lane, off, all);
            Reg::Select(candidate, indices, invalid, found);
            Reg::Min(bucket, bucket, candidate, all);
        }
        Reg::Reduce<Reg::ReduceType::MIN>(bucket, bucket, all);
    }
    auto first = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
    Reg::StoreAlign(result, bucket, first);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename Count>
__simd_vf__ inline void FindBucket(__ubuf__ Count* cdf, uint32_t rank, __ubuf__ uint32_t* result)
{
    FindBucketInVector(cdf, rank, result);
}

} // namespace topkV2::radix_select

namespace topkV2 {
using namespace AscendC;
using Reg::MaskReg;
using Reg::RegTensor;

// 基数统计的向量归约结果按 32 字节对齐，偏移量以 uint32_t 为单位。
inline constexpr uint32_t RADIX_STATE_STRIDE = 32 / sizeof(uint32_t);
inline constexpr uint32_t RADIX_TAKEN_OFFSET = RADIX_STATE_STRIDE;      // 本块已选取的边界同值项数。
inline constexpr uint32_t RADIX_BUCKET_OFFSET = 3 * RADIX_STATE_STRIDE; // 当前字节的目标桶。

// 基数选择和段内排序共用浮点比较键的类型判断。
template <typename T>
inline constexpr bool IsRadixFloat = std::is_same_v<T, float> || std::is_same_v<T, half> ||
                                     std::is_same_v<T, bfloat16_t>;

// 每次只有一个压缩流使用 AR。先执行 Finish，再由外层标量读取 Count，之后才能启动下一个流。
class CompactStream {
public:
    static __simd_callee__ inline void Init() { Reg::ClearSpr<SpecialPurposeReg::AR>(); }

    template <typename T>
    static __simd_callee__ inline void Append(CompactStream& self, __ubuf__ T* destination, RegTensor<T>& value,
                                              MaskReg& selected)
    {
        RegTensor<T> packed;
        Reg::Squeeze<T, Reg::GatherMaskMode::STORE_REG>(packed, value, selected);
        Reg::StoreUnAlign(destination, packed, self.unaligned_);
    }

    template <typename T>
    static __simd_callee__ inline void Finish(CompactStream& self, __ubuf__ T* destination)
    {
        Reg::StoreUnAlignPost(destination, self.unaligned_);
    }

    template <typename T>
    __aicore__ static inline uint32_t Count()
    {
        return static_cast<uint32_t>(Reg::GetSpr<SpecialPurposeReg::AR>()) / sizeof(T);
    }

private:
    Reg::UnalignRegForStore unaligned_;
};

// 相同键的序号包含当前位置并跨寄存器累加。Unsqueeze 用前缀计数填补空位，
// MERGING 保留非活跃通道，使最高通道始终携带下一轮的累计计数。
template <typename T>
class EqualQuota {
public:
    static __simd_callee__ inline void Init(EqualQuota& self, uint32_t quota)
    {
        auto all = Reg::CreateMask<T>();
        Reg::Duplicate(self.seen_, T(0), all);
        Reg::Duplicate(self.limit_, static_cast<T>(quota), all);
    }

    static __simd_callee__ inline void Init(EqualQuota& self, RegTensor<T>& quota)
    {
        auto all = Reg::CreateMask<T>();
        Reg::Duplicate(self.seen_, T(0), all);
        self.limit_ = quota;
    }

    template <bool AfterQuota = false>
    static __simd_callee__ inline MaskReg Select(EqualQuota& self, MaskReg& equal)
    {
        auto all = Reg::CreateMask<T>();
        RegTensor<T> prefix;
        RegTensor<T> one;
        Reg::Duplicate(prefix, T(0), all);
        Reg::Duplicate(one, T(1), all);
        Reg::Unsqueeze(prefix, equal);
        Reg::Add<T, Reg::MaskMergeMode::MERGING>(prefix, prefix, one, equal);
        // 先广播本轮同值数，再与历史计数相加，避免下一轮等待全局前缀的末通道。
        RegTensor<T> last;
        Reg::Duplicate<T, Reg::HighLowPart::HIGHEST>(last, prefix, all);
        Reg::Add(prefix, prefix, self.seen_, all);
        MaskReg selected;
        if constexpr (AfterQuota) {
            Reg::Compare<T, CMPMODE::GT>(selected, prefix, self.limit_, equal);
        } else {
            Reg::Compare<T, CMPMODE::GE>(selected, self.limit_, prefix, equal);
        }
        Reg::Add(self.seen_, self.seen_, last, all);
        return selected;
    }

    static __simd_callee__ inline void StoreTaken(EqualQuota& self, __ubuf__ uint32_t* destination)
    {
        auto all = Reg::CreateMask<T>();
        RegTensor<T> taken;
        Reg::Min(taken, self.seen_, self.limit_, all);
        auto first = Reg::CreateMask<uint32_t, Reg::MaskPattern::VL1>();
        if constexpr (sizeof(T) == sizeof(uint16_t)) {
            RegTensor<uint32_t> widened;
            Reg::UnPack(widened, taken);
            Reg::StoreAlign(destination, widened, first);
        } else {
            Reg::StoreAlign(destination, taken, first);
        }
    }

private:
    RegTensor<T> seen_;
    RegTensor<T> limit_;
};

template <typename T, typename Index>
struct TopKSelectRowArgs {
    __gm__ T* input;
    __gm__ T* values;
    __gm__ Index* indices;
    __ubuf__ uint8_t* ubBase;
    uint32_t axisSize;
    uint32_t k;
    uint64_t rowId;
};
} // namespace topkV2

namespace topkV2::typed16 {
// 8 位和 16 位值共用 16 位位置。按输入位宽打包，写入方式由调用方决定。
template <typename Raw>
__simd_callee__ inline void GatherNarrowValues(__ubuf__ Raw* input, RegTensor<uint16_t>& positions,
                                               RegTensor<Raw>& values, MaskReg& active)
{
    static_assert(sizeof(Raw) == 1 || sizeof(Raw) == 2);
    if constexpr (sizeof(Raw) == 1) {
        RegTensor<uint16_t> unpacked;
        Reg::Gather(unpacked, input, positions, active);
        Reg::Pack(values, unpacked);
    } else {
        Reg::Gather(values, input, positions, active);
    }
}

template <class I>
__simd_callee__ inline void WriteIndices(__ubuf__ I* output, RegTensor<uint32_t> positions, uint32_t base,
                                         uint32_t count);
} // namespace topkV2::typed16

namespace topkV2::typed_detail {
using namespace AscendC;

// 块内计数可用 16 位，整行累计直方图需要 32 位。
// 先读完所有旧桶，再写回更新后的计数。
__simd_callee__ inline void AccumulateHistogram(RegTensor<uint16_t>& h0, RegTensor<uint16_t>& h1,
                                                __ubuf__ uint32_t* cdf)
{
    auto all = Reg::CreateMask<uint32_t>();
    RegTensor<uint32_t> a;
    RegTensor<uint32_t> b;
    RegTensor<uint32_t> c;
    RegTensor<uint32_t> d;
    RegTensor<uint32_t> old0;
    RegTensor<uint32_t> old1;
    RegTensor<uint32_t> old2;
    RegTensor<uint32_t> old3;
    Reg::UnPack(a, h0);
    Reg::UnPack<Reg::DefaultType, Reg::DefaultType, Reg::HighLowPart::HIGHEST>(b, h0);
    Reg::UnPack(c, h1);
    Reg::UnPack<Reg::DefaultType, Reg::DefaultType, Reg::HighLowPart::HIGHEST>(d, h1);
    Reg::LoadAlign(old0, cdf);
    Reg::LoadAlign(old1, cdf + VECTOR_B32_LANES);
    Reg::LoadAlign(old2, cdf + 2 * ONE_TIMES_B32_NUM);
    Reg::LoadAlign(old3, cdf + 3 * ONE_TIMES_B32_NUM);
    Reg::Add(a, a, old0, all);
    Reg::Add(b, b, old1, all);
    Reg::Add(c, c, old2, all);
    Reg::Add(d, d, old3, all);
    Reg::StoreAlign(cdf, a, all);
    Reg::StoreAlign(cdf + VECTOR_B32_LANES, b, all);
    Reg::StoreAlign(cdf + 2 * ONE_TIMES_B32_NUM, c, all);
    Reg::StoreAlign(cdf + 3 * ONE_TIMES_B32_NUM, d, all);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename T>
__simd_callee__ inline void DeepSelectLoadKeys(__ubuf__ T* raw, uint32_t offset, RegTensor<uint32_t>& lo,
                                               RegTensor<uint32_t>& hi, bool smallest)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    RegTensor<uint32_t> sign;
    RegTensor<uint32_t> flip;
    Reg::Duplicate(hi, uint32_t(0), all);
    if constexpr (sizeof(T) == 8) {
        Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(
            lo, hi, reinterpret_cast<__ubuf__ uint32_t*>(raw) + offset * 2);
    } else if constexpr (sizeof(T) == 4) {
        Reg::LoadAlign(lo, reinterpret_cast<__ubuf__ uint32_t*>(raw) + offset);
    } else {
        RegTensor<uint16_t> half;
        if constexpr (sizeof(T) == 2) {
            Reg::LoadAlign(half, reinterpret_cast<__ubuf__ uint16_t*>(raw) + offset);
        } else {
            RegTensor<uint8_t> bytes;
            Reg::LoadAlign(bytes, reinterpret_cast<__ubuf__ uint8_t*>(raw) + offset);
            Reg::UnPack(half, bytes);
        }
        Reg::UnPack(lo, half);
    }
    if constexpr (IsRadixFloat<T>) {
        MaskReg negative;
        Reg::Compares<Reg::DefaultType, CMPMODE::GE>(negative, lo, uint32_t(1U << (sizeof(T) * 8 - 1)), all);
        Reg::Duplicate(sign, uint32_t(1U << (sizeof(T) * 8 - 1)), all);
        Reg::Duplicate(flip, uint32_t(sizeof(T) == 4 ? 0xffffffffU : 0xffffU), all);
        Reg::Select(flip, flip, sign, negative);
        if constexpr (std::is_same_v<T, float>) {
            // 左移去掉符号位，绝对值超过 Inf 的两种 NaN 在反转方向前都取最大键。
            RegTensor<uint32_t> magnitude;
            RegTensor<uint32_t> maxKey;
            MaskReg nan;
            Reg::ShiftLefts(magnitude, lo, int16_t(1), all);
            Reg::Compares<Reg::DefaultType, CMPMODE::GT>(nan, magnitude, 0xff000000U, all);
            Reg::Duplicate(maxKey, UINT32_MAX, all);
            Reg::Xor(lo, lo, flip, all);
            Reg::Select(lo, maxKey, lo, nan);
        } else {
            Reg::Xor(lo, lo, flip, all);
        }
    } else if constexpr (std::is_signed_v<T>) {
        Reg::Duplicate(sign, uint32_t(1U << (sizeof(T) == 8 ? 31 : sizeof(T) * 8 - 1)), all);
        if constexpr (sizeof(T) == 8) {
            Reg::Xor(hi, hi, sign, all);
        } else {
            Reg::Xor(lo, lo, sign, all);
        }
    }
    if (smallest) {
        Reg::Not(lo, lo, all);
        if constexpr (sizeof(T) < 4) {
            RegTensor<uint32_t> widthMask;
            Reg::Duplicate(widthMask, uint32_t((1U << (sizeof(T) * 8)) - 1U), all);
            Reg::And(lo, lo, widthMask, all);
        }
        if constexpr (sizeof(T) == 8) {
            Reg::Not(hi, hi, all);
        }
    }
}

// 阈值过滤和归并使用越大越优的比较键。按排名从前往后分桶或排序时，使用越小越优的键。
template <typename T, bool Largest>
__simd_callee__ inline void LoadSelectionKeys(__ubuf__ T* input, uint32_t offset, RegTensor<uint32_t>& low,
                                              RegTensor<uint32_t>& high)
{
    DeepSelectLoadKeys<T>(input, offset, low, high, !Largest);
}

template <typename T, bool Largest>
__simd_callee__ inline void LoadRankingKeys(__ubuf__ T* input, uint32_t offset, RegTensor<uint32_t>& low,
                                            RegTensor<uint32_t>& high)
{
    DeepSelectLoadKeys<T>(input, offset, low, high, Largest);
}

// 64 位键的高、低 32 位分别归约，拼出的上下界不一定是输入中的实际键。
// 只用于判定全等和跳过公共前缀。高半部不同时首个差异在高半部，相同时才比较低半部。
template <typename T, bool Largest>
__simd_vf__ inline void DeepSelectKeyBounds(__ubuf__ T* input, uint32_t count, __ubuf__ uint32_t* bounds)
{
    auto all = Reg::CreateMask<uint32_t>();
    RegTensor<uint32_t> lo;
    RegTensor<uint32_t> hi;
    RegTensor<uint32_t> masked;
    RegTensor<uint32_t> minLo;
    RegTensor<uint32_t> maxLo;
    RegTensor<uint32_t> minHi;
    RegTensor<uint32_t> maxHi;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> ones;
    Reg::Duplicate(zero, 0U, all);
    Reg::Duplicate(ones, UINT32_MAX, all);
    minLo = minHi = ones;
    maxLo = maxHi = zero;
    uint32_t remaining = count;
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B32_LANES) {
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        typed_detail::LoadSelectionKeys<T, Largest>(input, offset, lo, hi);
        Reg::Select(masked, lo, ones, active);
        Reg::Min(minLo, minLo, masked, all);
        Reg::Select(masked, lo, zero, active);
        Reg::Max(maxLo, maxLo, masked, all);
        if constexpr (sizeof(T) == 8) {
            Reg::Select(masked, hi, ones, active);
            Reg::Min(minHi, minHi, masked, all);
            Reg::Select(masked, hi, zero, active);
            Reg::Max(maxHi, maxHi, masked, all);
        }
    }
    Reg::ReduceMin<uint32_t>(lo, minLo, all);
    Reg::ReduceMax<uint32_t>(hi, maxLo, all);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(bounds, lo, all);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(bounds + RADIX_STATE_STRIDE, hi, all);
    if constexpr (sizeof(T) == 8) {
        Reg::ReduceMin<uint32_t>(lo, minHi, all);
        Reg::ReduceMax<uint32_t>(hi, maxHi, all);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(bounds + 2 * RADIX_STATE_STRIDE, lo, all);
        Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(bounds + 3 * RADIX_STATE_STRIDE, hi, all);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
}

// 单次收集最多 64 个宽类型值，位置可以来自块内的 16 位索引或整行的 32 位索引。
template <typename T, typename Position>
__simd_callee__ inline void GatherWideValues(__ubuf__ T* input, RegTensor<Position>& positions, __ubuf__ T* output,
                                             uint32_t count)
{
    uint32_t remaining = count;
    auto active = Reg::UpdateMask<uint32_t>(remaining);
    RegTensor<uint32_t> address;
    RegTensor<uint32_t> values;
    if constexpr (sizeof(Position) == 2) {
        Reg::UnPack(address, positions);
    } else {
        address = positions;
    }
    auto* source = reinterpret_cast<__ubuf__ uint32_t*>(input);
    auto* destination = reinterpret_cast<__ubuf__ uint32_t*>(output);
    if constexpr (sizeof(T) == 8) {
        RegTensor<uint32_t> upper;
        RegTensor<uint32_t> first;
        RegTensor<uint32_t> second;
        // 每个 64 位元素占用两个相邻的 32 位字，分别读取低位字和高位字。
        Reg::ShiftLefts(address, address, int16_t(1), active);
        Reg::Gather(values, source, address, active);
        Reg::Adds(address, address, 1U, active);
        Reg::Gather(upper, source, address, active);
        Reg::Interleave(first, second, values, upper);
        // 高低位字交错排列后，每个 64 通道寄存器最多容纳 32 个完整元素。
        Reg::Store(destination, first, min(2 * count, VECTOR_B32_LANES));
        if (count > 32) {
            Reg::Store(destination + VECTOR_B32_LANES, second, 2 * count - VECTOR_B32_LANES);
        }
    } else {
        Reg::Gather(values, source, address, active);
        // 整行位置对应对齐的局部值区，块内位置的追加起点可能不对齐。
        if constexpr (sizeof(Position) == 4) {
            Reg::StoreAlign(destination, values, active);
        } else {
            Reg::Store(destination, values, count);
        }
    }
}

template <typename T>
__simd_callee__ inline void DeepSelectGatherValues(__ubuf__ T* input, __ubuf__ uint32_t* positions, __ubuf__ T* output,
                                                   uint32_t count)
{
    // 入选位置已经连续，无需再次压缩。按位置寄存器的宽度分组写回。
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B32_LANES) {
        uint32_t valid = min(count - offset, VECTOR_B32_LANES);
        RegTensor<uint32_t> position;
        Reg::LoadAlign(position, positions + offset);
        if constexpr (sizeof(T) >= 4) {
            GatherWideValues(input, position, output + offset, valid);
        } else {
            using Raw = std::conditional_t<sizeof(T) == 1, uint8_t, uint16_t>;
            RegTensor<uint16_t> packed;
            RegTensor<Raw> values;
            Reg::Pack(packed, position);
            uint32_t remaining = valid;
            auto active = Reg::UpdateMask<uint16_t>(remaining);
            typed16::GatherNarrowValues(reinterpret_cast<__ubuf__ Raw*>(input), packed, values, active);
            Reg::Store(reinterpret_cast<__ubuf__ Raw*>(output + offset), values, valid);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename T>
__simd_vf__ inline void GatherValuesByPosition(__ubuf__ T* input, __ubuf__ uint32_t* positions, __ubuf__ T* output,
                                               uint32_t count)
{
    DeepSelectGatherValues(input, positions, output, count);
}

// 对齐写出和压缩写出共用行内位置编码。
// 轴长上限保证行内索引小于 2^31，INT64 输出可直接零扩展。输入值的排序键仍需保留完整位宽。
template <typename Index>
__simd_callee__ inline void EncodeRowIndices(RegTensor<uint32_t>& first, RegTensor<uint32_t>& second,
                                             RegTensor<uint32_t>& positions, uint32_t base)
{
    static_assert(TOPK_DEEP_SELECT_AXIS_LIMIT < (int64_t(1) << 31));
    static_assert(sizeof(Index) == 4 || sizeof(Index) == 8);
    auto all = Reg::CreateMask<uint32_t>();
    RegTensor<uint32_t> low;
    Reg::Adds(low, positions, base, all);
    if constexpr (sizeof(Index) == 8) {
        RegTensor<uint32_t> zero;
        Reg::Duplicate(zero, uint32_t(0), all);
        Reg::Interleave(first, second, low, zero);
    } else {
        first = low;
    }
}

template <typename Index, bool Generated, typename Position>
__simd_callee__ inline void DeepSelectGatherIndices(__ubuf__ uint32_t* inputIndices, __ubuf__ Position* positions,
                                                    __ubuf__ Index* outputIndices, uint32_t count, uint32_t base)
{
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B32_LANES) {
        uint32_t valid = min(count - offset, VECTOR_B32_LANES);
        uint32_t remaining = valid;
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> position;
        RegTensor<uint32_t> rowIndex;
        // 整行分片合并时位置与输出共用缓冲区，先完整读取本组位置，再按相同位宽写回。
        auto* wordsIn = reinterpret_cast<__ubuf__ uint32_t*>(positions + offset);
        if constexpr (sizeof(Position) == sizeof(uint64_t)) {
            // 候选位置都在 32 位范围内，仅取低字查表。
            RegTensor<uint32_t> upper;
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(position, upper, wordsIn);
        } else {
            Reg::LoadAlign(position, wordsIn);
        }
        if constexpr (Generated) {
            rowIndex = position;
        } else {
            Reg::Gather(rowIndex, inputIndices, position, active);
        }
        // 每组的输出数量已知，直接按有效通道写入对齐的索引区。
        typed16::WriteIndices(outputIndices + offset, rowIndex, base, valid);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

} // namespace topkV2::typed_detail

namespace topkV2::typed_detail {

__simd_vf__ inline void ClearBuffer(__ubuf__ uint32_t* data, uint32_t words)
{
    RegTensor<uint32_t> zero;
    auto activeMask1 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(zero, uint32_t(0), activeMask1);
    for (uint32_t i = 0; i < words; i += VECTOR_B32_LANES) {
        uint32_t left = words - i;
        uint32_t activeCount2 = left;
        auto activeMask2 = Reg::UpdateMask<uint32_t>(activeCount2);
        Reg::StoreAlign(data + i, zero, activeMask2);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 将前缀匹配的比较键按指定字节累计到两组寄存器中，调用方决定如何使用累计计数。
template <class T, bool Reverse>
__simd_callee__ inline void AccumulateKeyDigit(__ubuf__ T* input, uint32_t count, uint32_t byte,
                                               RegTensor<uint32_t>& prefix, RegTensor<uint32_t>& prefixHigh,
                                               RegTensor<uint32_t>& prefixMask, RegTensor<uint16_t>& first,
                                               RegTensor<uint16_t>& second)
{
    uint32_t remaining = count;
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B32_LANES) {
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> key;
        RegTensor<uint32_t> high;
        DeepSelectLoadKeys<T>(input, offset, key, high, Reverse);
        if constexpr (sizeof(T) == 8) {
            // 按高位到低位细分。统计高字时无需检查低字，统计低字时高字必须完全相等。
            if (byte >= 4) {
                radix_select::AccumulateDigit(high, prefixMask, prefixHigh, active, int16_t((byte - 4) * 8), first,
                                              second);
                continue;
            }
            MaskReg matchesHigh;
            Reg::Compare<uint32_t, CMPMODE::EQ>(matchesHigh, high, prefixHigh, active);
            active = matchesHigh;
        }
        radix_select::AccumulateDigit(key, prefixMask, prefix, active, int16_t(byte * 8), first, second);
    }
}

template <class T, bool Reverse, typename Count>
__simd_callee__ inline void BuildHistogramInVector(__ubuf__ T* raw, uint32_t n, __ubuf__ Count* cdf, uint32_t plo,
                                                   uint32_t phi, uint32_t mlo, uint32_t mhi, uint32_t byte)
{
    auto all = Reg::CreateMask<uint32_t>();
    auto all16 = Reg::CreateMask<uint16_t>();
    RegTensor<uint16_t> h0;
    RegTensor<uint16_t> h1;
    Reg::Duplicate(h0, uint16_t(0), all16);
    h1 = h0;
    RegTensor<uint32_t> prefixMask;
    RegTensor<uint32_t> pl;
    RegTensor<uint32_t> ph;
    Reg::Duplicate(prefixMask, byte >= 4 ? mhi : mlo, all);
    Reg::Duplicate(pl, plo, all);
    Reg::Duplicate(ph, phi, all);
    AccumulateKeyDigit<T, Reverse>(raw, n, byte, pl, ph, prefixMask, h0, h1);
    if constexpr (sizeof(Count) == 4) {
        AccumulateHistogram(h0, h1, cdf);
    } else {
        Reg::StoreAlign(cdf, h0, all16);
        Reg::StoreAlign(cdf + VECTOR_B16_LANES, h1, all16);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <class T, bool Reverse, typename Count>
__simd_vf__ inline void BuildHistogram(__ubuf__ T* raw, uint32_t n, __ubuf__ Count* cdf, uint32_t plo, uint32_t phi,
                                       uint32_t mlo, uint32_t mhi, uint32_t byte)
{
    BuildHistogramInVector<T, Reverse>(raw, n, cdf, plo, phi, mlo, mhi, byte);
}

__simd_callee__ inline void SelectPositions16(RegTensor<uint16_t> key, MaskReg active, RegTensor<uint16_t>& threshold,
                                              EqualQuota<uint16_t>& ties, RegTensor<uint16_t>& lane,
                                              __ubuf__ uint16_t*& output, CompactStream& stream)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    MaskReg better;
    MaskReg equal;
    MaskReg take_equal;
    MaskReg selected;
    Reg::Compare<Reg::DefaultType, CMPMODE::GT>(better, key, threshold, active);
    Reg::Compare<Reg::DefaultType, CMPMODE::EQ>(equal, key, threshold, active);
    take_equal = ties.Select(ties, equal);
    Reg::Or(selected, better, take_equal, active);

    stream.Append(stream, output, lane, selected);
    Reg::Adds(lane, lane, uint16_t(VECTOR_B16_LANES), all);
}

template <class T, bool Largest = true, typename Position = uint32_t, bool TrackQuota = true, bool Strict = false>
__simd_callee__ inline void SelectPositionsInVector(__ubuf__ T* raw, uint32_t n, uint32_t tl, uint32_t th,
                                                    uint32_t quota, __ubuf__ Position* out, __ubuf__ uint32_t* state)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    RegTensor<uint32_t> lane;
    EqualQuota<uint32_t> ties;
    if constexpr (!Strict) {
        ties.Init(ties, min(quota, n));
    }
    Reg::Arange(reinterpret_cast<RegTensor<int32_t>&>(lane), 0);
    CompactStream stream;
    stream.Init();
    for (uint32_t offset = 0; offset < n; offset += VECTOR_B32_LANES) {
        uint32_t left = min(n - offset, VECTOR_B32_LANES);
        auto active = Reg::UpdateMask<uint32_t>(left);
        RegTensor<uint32_t> lo;
        RegTensor<uint32_t> hi;
        RegTensor<uint32_t> p;
        DeepSelectLoadKeys<T>(raw, offset, lo, hi, !Largest);
        MaskReg better;
        MaskReg equal;
        MaskReg selected;
        Reg::Compares<Reg::DefaultType, CMPMODE::GT>(better, lo, tl, active);
        if constexpr (!Strict) {
            Reg::Compares<Reg::DefaultType, CMPMODE::EQ>(equal, lo, tl, active);
        }
        if constexpr (sizeof(T) == 8) {
            // 高 32 位相等时才使用低 32 位的比较结果。
            MaskReg greaterHigh;
            MaskReg equalHigh;
            Reg::Compares<Reg::DefaultType, CMPMODE::EQ>(equalHigh, hi, th, active);
            Reg::Compares<Reg::DefaultType, CMPMODE::GT>(greaterHigh, hi, th, active);
            Reg::And(better, equalHigh, better, active);
            Reg::Or(better, better, greaterHigh, active);
            if constexpr (!Strict) {
                Reg::And(equal, equalHigh, equal, active);
            }
        }
        selected = better;
        if constexpr (!Strict) {
            auto take = ties.Select(ties, equal);
            Reg::Or(selected, better, take, active);
        }
        Reg::Adds(p, lane, offset, all);

        if constexpr (sizeof(Position) == 2) {
            RegTensor<uint16_t> packed;
            MaskReg packedMask;
            Reg::Pack(packed, p);
            Reg::Pack(packedMask, selected);
            stream.Append(stream, out, packed, packedMask);
        } else {
            stream.Append(stream, out, p, selected);
        }
    }
    stream.Finish(stream, out);
    if constexpr (TrackQuota && !Strict) {
        ties.StoreTaken(ties, state + RADIX_TAKEN_OFFSET);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <class T, bool Largest = true, typename Position = uint32_t, bool TrackQuota = true, bool Strict = false>
__simd_vf__ inline void SelectPositions(__ubuf__ T* raw, uint32_t n, uint32_t tl, uint32_t th, uint32_t quota,
                                        __ubuf__ Position* out, __ubuf__ uint32_t* state)
{
    SelectPositionsInVector<T, Largest, Position, TrackQuota, Strict>(raw, n, tl, th, quota, out, state);
}

template <class T, class I>
__simd_vf__ inline void GatherWide(__ubuf__ T* raw, __ubuf__ uint32_t* p, __ubuf__ T* v, __ubuf__ I* i, uint32_t count,
                                   uint32_t base)
{
    DeepSelectGatherValues(raw, p, v, count);
    DeepSelectGatherIndices<I, true>(nullptr, p, i, count, base);
}

__aicore__ inline void SyncVectorToScalar(TPipe* pipe = GetTPipePtr())
{
    event_t eventIdVToS = static_cast<event_t>(pipe->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
}

__aicore__ inline void SyncScalarToVector(TPipe* pipe)
{
    const auto event = static_cast<event_t>(pipe->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
}

// DataCopyExtParams 的块长度以字节计，先验证元素数再进行 32 位乘法。
template <typename T>
__aicore__ inline uint32_t CopyBlockBytes(uint32_t count)
{
    constexpr uint32_t ELEMENT_BYTES = sizeof(T);
    if (count > UINT32_MAX / ELEMENT_BYTES) {
        ascendc_assert(false, "TopKV2 copy length exceeds uint32_t");
        return 0;
    }
    return count * ELEMENT_BYTES;
}

template <class T>
__aicore__ inline void CopyInTile(__ubuf__ T* raw, __gm__ T* src, uint32_t count)
{
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    AscendC::GlobalTensor<T> srcGm;
    srcGm.SetGlobalBuffer(src, count);
    AscendC::LocalTensor<T> dstLocal(AscendC::TPosition::VECCALC, reinterpret_cast<uintptr_t>(raw), count);
    AscendC::DataCopyExtParams copyParams{1, CopyBlockBytes<T>(count), 0, 0, 0};
    AscendC::DataCopyPad(dstLocal, srcGm, copyParams, AscendC::DataCopyPadExtParams<T>{});
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
}

template <typename T>
__aicore__ inline void DataCopyToGm(__gm__ T* dst, __ubuf__ T* src, uint32_t count)
{
    AscendC::GlobalTensor<T> dstGm;
    dstGm.SetGlobalBuffer(dst, count);
    dstGm.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_NORMAL);
    AscendC::LocalTensor<T> srcLocal(AscendC::TPosition::VECCALC, reinterpret_cast<uintptr_t>(src), count);
    AscendC::DataCopyExtParams copyParams{1, CopyBlockBytes<T>(count), 0, 0, 0};
    AscendC::DataCopyPad(dstGm, srcLocal, copyParams);
}

// 等待向量写入完成，MTE3 才能读取 UB。
__aicore__ inline void SyncVectorToMte3()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}

// 等待 MTE3 读完当前缓冲区，向量侧才可复用该区域。
__aicore__ inline void SyncMte3ToVector()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventId);
    WaitFlag<HardEvent::MTE3_V>(eventId);
}

template <typename T, typename I>
__aicore__ inline void CopyOutTopK(__gm__ T* valuesGm, __gm__ I* indicesGm, __ubuf__ T* valuesLocal,
                                   __ubuf__ I* indicesLocal, uint32_t count)
{
    SyncVectorToMte3();
    DataCopyToGm(valuesGm, valuesLocal, count);
    DataCopyToGm(indicesGm, indicesLocal, count);
    SyncMte3ToVector();
}
} // namespace topkV2::typed_detail

namespace topkV2::typed16 {
template <class I>
__simd_callee__ inline void WriteIndices(__ubuf__ I* output, RegTensor<uint32_t> positions, uint32_t base,
                                         uint32_t count)
{
    RegTensor<uint32_t> first;
    RegTensor<uint32_t> second;
    typed_detail::EncodeRowIndices<I>(first, second, positions, base);
    uint32_t words = count * (sizeof(I) / sizeof(uint32_t));
    auto* dst = reinterpret_cast<__ubuf__ uint32_t*>(output);
    auto active = Reg::UpdateMask<uint32_t>(words);
    Reg::StoreAlign(dst, first, active);
    if constexpr (sizeof(I) == 8) {
        if (count > 32) {
            active = Reg::UpdateMask<uint32_t>(words);
            Reg::StoreAlign(dst + VECTOR_B32_LANES, second, active);
        }
    }
}

// 输入已经是完整行内索引。64 位输出直接将低字与零高字交织写回。
template <class I>
__simd_vf__ inline void ConvertIndices(__ubuf__ uint32_t* input, __ubuf__ I* output, uint32_t count)
{
    static_assert(sizeof(I) == 4 || sizeof(I) == 8);
    uint32_t remaining = count;
    for (uint32_t off = 0; off < count; off += VECTOR_B32_LANES) {
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        RegTensor<uint32_t> low;
        Reg::LoadAlign(low, input + off);
        auto* words = reinterpret_cast<__ubuf__ uint32_t*>(output + off);
        if constexpr (sizeof(I) == sizeof(uint64_t)) {
            RegTensor<uint32_t> high;
            Reg::Duplicate(high, uint32_t(0), active);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_INTLV_B32>(words, low, high, active);
        } else {
            Reg::StoreAlign(words, low, active);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace topkV2::typed16

#endif // TOP_K_RADIX_SELECT_COMMON_H
