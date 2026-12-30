/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_COMMON_H
#define TOP_K_DEEP_SELECT_COMMON_H

#include "top_k_radix_select_common.h"
#include "adv_api/sort/sort.h"

namespace topkV2 {
template <typename Op>
__aicore__ inline void RunDeepSelectOp(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspace,
                                       const TopKV2TilingDataSimd& tilingData, TPipe& pipe)
{
    Op op;
    op.Init(x, values, indices, workspace, &tilingData, &pipe);
    op.Process();
}

// 模式 13、15 的单核模板共用行参数，每个核只申请一次 UB。
template <typename T, typename Index>
class DeepSelectRows {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspaceGm,
                                const TopKV2TilingDataSimd* tilingData, TPipe* pipe);

    const TopKV2TilingDataSimd* tiling = nullptr;
    GM_ADDR workspace = nullptr;
    TopKSelectRowArgs<T, Index> args{};

protected:
    TPipe* pipe_ = nullptr;

private:
    TBuf<TPosition::VECCALC> workTBuf_;
};

template <typename T, typename Index>
__aicore__ inline void DeepSelectRows<T, Index>::Init(GM_ADDR x, GM_ADDR values, GM_ADDR indices, GM_ADDR workspaceGm,
                                                      const TopKV2TilingDataSimd* tilingData, TPipe* pipe)
{
    tiling = tilingData;
    workspace = workspaceGm;
    pipe_ = pipe;
    pipe_->InitBuffer(workTBuf_, TOPK_DEEP_SELECT_UB_BYTES);
    args.input = reinterpret_cast<__gm__ T*>(x);
    args.values = reinterpret_cast<__gm__ T*>(values);
    args.indices = reinterpret_cast<__gm__ Index*>(indices);
    args.ubBase = reinterpret_cast<__ubuf__ uint8_t*>(workTBuf_.Get<uint8_t>().GetPhyAddr());
    args.axisSize = static_cast<uint32_t>(tiling->lastAxisNum);
    args.k = static_cast<uint32_t>(tiling->topKRealValue);
}

template <typename T_INDEX>
__simd_vf__ inline void WriteSequentialIndices(__ubuf__ T_INDEX* output, uint32_t n, uint32_t base)
{
    RegTensor<uint32_t> lane;
    Reg::Arange(reinterpret_cast<RegTensor<int32_t>&>(lane), 0);
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    for (uint32_t off = 0; off < n; off += VECTOR_B32_LANES) {
        RegTensor<uint32_t> p;
        Reg::Adds(p, lane, off, all);
        typed16::WriteIndices(output + off, p, base, min(n - off, VECTOR_B32_LANES));
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace topkV2

namespace topkV2::typed8 {
// 有符号数翻转符号位，取最小时再反转全部位。两次变换可合并为一次异或。
template <typename T, bool Reverse>
__simd_callee__ inline void LoadKey8(__ubuf__ uint8_t* input, RegTensor<uint8_t>& key)
{
    Reg::LoadAlign(key, input);
    constexpr uint8_t flip = (std::is_same_v<T, int8_t> ? 0x80U : 0U) ^ (Reverse ? 0xffU : 0U);
    if constexpr (flip != 0) {
        auto all = Reg::CreateMask<uint8_t>();
        RegTensor<uint8_t> mask;
        Reg::Duplicate(mask, flip, all);
        Reg::Xor(key, key, mask, all);
    }
}

template <typename T, bool REVERSE = false>
__simd_vf__ inline void BuildHistogram(__ubuf__ uint8_t* input, uint32_t count, __ubuf__ uint32_t* cdf)
{
    auto all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    RegTensor<uint16_t> h0;
    RegTensor<uint16_t> h1;
    Reg::Duplicate(h0, uint16_t(0), all16);
    h1 = h0;
    uint32_t remaining = count;
    for (uint32_t offset = 0; offset < count; offset += ONE_TIMES_B8_NUM) {
        RegTensor<uint8_t> key;
        LoadKey8<T, REVERSE>(input + offset, key);
        auto active = Reg::UpdateMask<uint8_t>(remaining);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(h0, key,
                                                                                                          active);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(h1, key,
                                                                                                          active);
    }
    typed_detail::AccumulateHistogram(h0, h1, cdf);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 每轮读取最多 256 个字节键，分两组筛选并输出页内偏移。
template <typename T, bool REVERSE = false>
__simd_vf__ inline void SelectPositions(__ubuf__ uint8_t* input, uint32_t count, uint8_t threshold, uint32_t quota,
                                        __ubuf__ uint16_t* output, __ubuf__ uint32_t* state)
{
    RegTensor<uint16_t> lane;
    RegTensor<uint16_t> cutoff;
    auto all = Reg::CreateMask<uint16_t>();
    Reg::Duplicate(cutoff, uint16_t(threshold), all);
    EqualQuota<uint16_t> ties;
    ties.Init(ties, min(quota, count));
    Reg::Arange(reinterpret_cast<RegTensor<int16_t>&>(lane), int16_t(0));
    CompactStream stream;
    stream.Init();
    uint32_t remaining = count;
    for (uint32_t offset = 0; offset < count; offset += ONE_TIMES_B8_NUM) {
        RegTensor<uint8_t> raw;
        LoadKey8<T, REVERSE>(input + offset, raw);
        RegTensor<uint16_t> low;
        RegTensor<uint16_t> high;
        Reg::UnPack(low, raw);
        Reg::UnPack<Reg::DefaultType, Reg::DefaultType, Reg::HighLowPart::HIGHEST>(high, raw);
        auto lowMask = Reg::UpdateMask<uint16_t>(remaining);
        typed_detail::SelectPositions16(low, lowMask, cutoff, ties, lane, output, stream);
        // 尾轮高半向量没有有效元素时，UpdateMask 返回空掩码。
        auto highMask = Reg::UpdateMask<uint16_t>(remaining);
        typed_detail::SelectPositions16(high, highMask, cutoff, ties, lane, output, stream);
    }
    stream.Finish(stream, output);
    ties.StoreTaken(ties, state + RADIX_TAKEN_OFFSET);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace topkV2::typed8

namespace topkV2::typed16 {
// FP16 和 BF16 共用可逆的符号位变换。
template <bool Decode, typename Word>
__simd_callee__ inline void TransformFloatKeyBits16(RegTensor<Word>& data, MaskReg& active)
{
    constexpr Word signBit = 0x8000U;
    RegTensor<Word> sign;
    RegTensor<Word> flip;
    Reg::Duplicate(sign, signBit, active);
    Reg::Duplicate(flip, Word(0xffffU), active);
    MaskReg invert;
    constexpr auto cmp = Decode ? CMPMODE::LT : CMPMODE::GE;
    Reg::Compares<Reg::DefaultType, cmp>(invert, data, signBit, active);
    Reg::Select(flip, flip, sign, invert);
    Reg::Xor(data, data, flip, active);
}

// 直接构造 16 位比较键。浮点输入保留原始位序。
template <typename T>
__simd_callee__ inline void BuildKey16(RegTensor<uint16_t> raw, RegTensor<uint16_t>& key, MaskReg active)
{
    key = raw;
    if constexpr (IsRadixFloat<T>) {
        TransformFloatKeyBits16<false>(key, active);
    } else if constexpr (std::is_same_v<T, int16_t>) {
        RegTensor<uint16_t> sign;
        Reg::Duplicate(sign, uint16_t(0x8000), active);
        Reg::Xor(key, raw, sign, active);
    }
}

// 直方图使用原始高半字。粗筛可将低半字非零的编码向上取整，NaN 始终映射到 0x7fff。
template <bool ROUND_UP = false>
__simd_callee__ inline void LoadFloatHighWord(__ubuf__ uint16_t* input, RegTensor<uint16_t>& high)
{
    RegTensor<uint16_t> low;
    RegTensor<uint16_t> magnitude;
    RegTensor<uint16_t> maxWord;
    RegTensor<uint16_t> one;
    Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_DINTLV_B16>(low, high, input);
    auto all = Reg::CreateMask<uint16_t>();
    Reg::ShiftLefts(magnitude, high, int16_t(1), all);
    MaskReg nan;
    Reg::Duplicate(one, uint16_t(1), all);
    Reg::Min(low, low, one, all);
    Reg::Or(magnitude, magnitude, low, all);
    Reg::Compares<Reg::DefaultType, CMPMODE::GT>(nan, magnitude, uint16_t(0xff00), all);
    if constexpr (ROUND_UP) {
        // low 已为 0 或 1。有限值取整最多到同符号的无穷，NaN 按原始编码判定并在下方覆盖。
        Reg::Add(high, high, low, all);
    }
    Reg::Duplicate(maxWord, uint16_t(0x7fff), all);
    Reg::Select(high, maxWord, high, nan);
}

template <typename T>
__simd_callee__ inline void LoadHistogramBytes(__ubuf__ uint16_t* values, uint32_t offset, RegTensor<uint8_t>& low,
                                               RegTensor<uint8_t>& high)
{
    if constexpr (std::is_same_v<T, float>) {
        // FP32 高半字与 BF16 的符号位和指数位布局相同。连续取两组高半字，再拆成两个字节向量。
        constexpr uint32_t wordsPerGroup = 2 * ONE_TIMES_B16_NUM;
        RegTensor<uint16_t> first;
        RegTensor<uint16_t> second;
        auto* input = values + 2 * offset;
        LoadFloatHighWord(input, first);
        LoadFloatHighWord(input + wordsPerGroup, second);
        Reg::DeInterleave(low, high, reinterpret_cast<RegTensor<uint8_t>&>(first),
                          reinterpret_cast<RegTensor<uint8_t>&>(second));
    } else {
        Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_DINTLV_B8>(low, high,
                                                               reinterpret_cast<__ubuf__ uint8_t*>(values + offset));
    }
}

template <typename T, bool HIGH_BYTE, bool Reverse>
__simd_callee__ inline void AccumulateHistogram(RegTensor<uint16_t>& h0, RegTensor<uint16_t>& h1,
                                                __ubuf__ uint16_t* values, uint32_t count, RegTensor<uint8_t> prefix,
                                                uint32_t begin = 0)
{
    auto all = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    RegTensor<uint8_t> signFlip;
    RegTensor<uint8_t> negativeFlip;
    Reg::Duplicate(signFlip, uint8_t(0x80), all);
    Reg::Duplicate(negativeFlip, uint8_t(0xff), all);
    // 增量统计从所在向量的起点加载，首轮屏蔽已计入直方图的元素，末轮屏蔽尾部。
    constexpr uint32_t lanes = ONE_TIMES_B8_NUM;
    const uint32_t start = begin / lanes * lanes;
    uint32_t remaining = count - start;
    uint32_t skip = begin - start;
    for (uint32_t offset = start; offset < count; offset += lanes) {
        RegTensor<uint8_t> low;
        RegTensor<uint8_t> high;
        LoadHistogramBytes<T>(values, offset, low, high);
        auto active = Reg::UpdateMask<uint8_t>(remaining);
        // skip 小于一轮向量宽度，首轮 UpdateMask 后自然归零。
        auto counted = Reg::UpdateMask<uint8_t>(skip);
        Reg::Not(active, counted, active);
        if constexpr (IsRadixFloat<T>) {
            MaskReg negative;
            RegTensor<uint8_t> flip;
            Reg::Compares<Reg::DefaultType, CMPMODE::LT>(negative, reinterpret_cast<RegTensor<int8_t>&>(high),
                                                         int8_t(0), active);
            Reg::Select(flip, negativeFlip, signFlip, negative);
            Reg::Xor(high, high, flip, all);
            RegTensor<uint8_t> flippedLow;
            Reg::Xor(flippedLow, low, negativeFlip, all);
            Reg::Select(low, flippedLow, low, negative);
        } else if constexpr (std::is_same_v<T, int16_t>) {
            Reg::Xor(high, high, signFlip, all);
        }
        if constexpr (Reverse) {
            Reg::Not(high, high, all);
            if constexpr (!HIGH_BYTE) {
                Reg::Not(low, low, all);
            }
        }
        RegTensor<uint8_t> digit = high;
        MaskReg selected = active;
        if constexpr (!HIGH_BYTE) {
            digit = low;
            Reg::Compare<Reg::DefaultType, CMPMODE::EQ>(selected, high, prefix, active);
        }
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN0, Reg::HistogramsType::ACCUMULATE>(h0, digit,
                                                                                                          selected);
        Reg::Histograms<uint8_t, uint16_t, Reg::HistogramsBinType::BIN1, Reg::HistogramsType::ACCUMULATE>(h1, digit,
                                                                                                          selected);
    }
}

// 页内累计计数用 16 位表示，跨页累加时再扩展到 32 位。
template <typename T, bool HIGH_BYTE, bool Reverse, typename Count>
__simd_vf__ inline void BuildNarrowHistogram(__ubuf__ uint16_t* input, uint32_t count, __ubuf__ Count* cdf,
                                             uint8_t highPrefix)
{
    auto all16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    RegTensor<uint16_t> h0;
    RegTensor<uint16_t> h1;
    Reg::Duplicate(h0, uint16_t(0), all16);
    h1 = h0;
    RegTensor<uint8_t> prefix;
    auto all8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(prefix, highPrefix, all8);
    AccumulateHistogram<T, HIGH_BYTE, Reverse>(h0, h1, input, count, prefix);
    if constexpr (sizeof(Count) == sizeof(uint32_t)) {
        typed_detail::AccumulateHistogram(h0, h1, cdf);
    } else {
        Reg::StoreAlign(cdf, h0, all16);
        Reg::StoreAlign(cdf + VECTOR_B16_LANES, h1, all16);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::SCALAR_LOAD>();
}

template <bool Append, typename Index>
__simd_callee__ inline void StoreCandidateIndices(__ubuf__ Index*& output, RegTensor<uint32_t> positions,
                                                  Reg::UnalignRegForStore& state, uint32_t offset, uint32_t base,
                                                  uint32_t count)
{
    if constexpr (Append) {
        static_assert(std::is_same_v<Index, uint32_t>);
        auto active = Reg::CreateMask<uint32_t>();
        Reg::Adds(positions, positions, base, active);
        Reg::StoreUnAlign(output, positions, state, count);
    } else {
        WriteIndices(output + offset, positions, base, count);
    }
}

// 页内位置已压缩，每组只需读取一次。跨页追加时值和索引各自维护写入状态，按有效项数推进地址。
template <bool Append = false, typename Raw, typename T_INDEX>
__simd_vf__ inline void GatherNarrowCandidates(__ubuf__ Raw* input, __ubuf__ uint16_t* pos, __ubuf__ Raw* outputValues,
                                               __ubuf__ T_INDEX* outputIndices, uint32_t count, uint32_t base)
{
    Reg::UnalignRegForStore valueState;
    Reg::UnalignRegForStore indexState;
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    RegTensor<uint16_t> zero;
    Reg::Duplicate(zero, uint16_t(0), all);
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B16_LANES) {
        uint32_t valid = min(count - offset, VECTOR_B16_LANES);
        RegTensor<uint16_t> p;
        Reg::LoadAlign(p, pos + offset);
        RegTensor<Raw> values;
        uint32_t remaining = valid;
        auto active = Reg::UpdateMask<uint16_t>(remaining);
        GatherNarrowValues(input, p, values, active);
        if constexpr (Append) {
            Reg::StoreUnAlign(outputValues, values, valueState, valid);
        } else {
            remaining = valid;
            auto valueMask = Reg::UpdateMask<Raw>(remaining);
            Reg::StoreAlign(outputValues + offset, values, valueMask);
        }
        RegTensor<uint16_t> a;
        RegTensor<uint16_t> b;
        Reg::Interleave(a, b, p, zero);
        StoreCandidateIndices<Append>(outputIndices, reinterpret_cast<RegTensor<uint32_t>&>(a), indexState, offset,
                                      base, min(valid, VECTOR_B32_LANES));
        if (valid > VECTOR_B32_LANES) {
            StoreCandidateIndices<Append>(outputIndices, reinterpret_cast<RegTensor<uint32_t>&>(b), indexState,
                                          offset + VECTOR_B32_LANES, base, valid - VECTOR_B32_LANES);
        }
    }
    if constexpr (Append) {
        Reg::StoreUnAlignPost(outputValues, valueState, 0);
        Reg::StoreUnAlignPost(outputIndices, indexState, 0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace topkV2::typed16

namespace topkV2::typed32 {
template <typename T_INDEX>
__simd_callee__ inline void GatherHalf(__ubuf__ uint32_t* input, RegTensor<uint32_t> pos, __ubuf__ uint32_t* values,
                                       __ubuf__ T_INDEX* indices, uint32_t count, uint32_t base)
{
    uint32_t remaining = count;
    auto active = Reg::UpdateMask<uint32_t>(remaining);
    RegTensor<uint32_t> raw;
    Reg::Gather(raw, input, pos, active);
    Reg::StoreAlign(values, raw, active);
    typed16::WriteIndices(indices, pos, base, count);
}

template <typename T_INDEX>
__simd_vf__ inline void GatherNative32(__ubuf__ uint32_t* input, __ubuf__ uint16_t* positions,
                                       __ubuf__ uint32_t* values, __ubuf__ T_INDEX* indices, uint32_t count,
                                       uint32_t base)
{
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B16_LANES) {
        uint32_t valid = min(count - offset, VECTOR_B16_LANES);
        RegTensor<uint16_t> p;
        Reg::LoadAlign(p, positions + offset);
        RegTensor<uint32_t> low;
        RegTensor<uint32_t> high;
        Reg::UnPack(low, p);
        Reg::UnPack<Reg::DefaultType, Reg::DefaultType, Reg::HighLowPart::HIGHEST>(high, p);
        GatherHalf(input, low, values + offset, indices + offset, min(valid, VECTOR_B32_LANES), base);
        if (valid > VECTOR_B32_LANES) {
            GatherHalf(input, high, values + offset + VECTOR_B32_LANES, indices + offset + VECTOR_B32_LANES,
                       valid - VECTOR_B32_LANES, base);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}
} // namespace topkV2::typed32

namespace topkV2 {
// 驻留行直接保存 16 位计数，分页和分片将当前块的直方图累加到 32 位计数。
template <typename T, bool IS_LARGEST, typename Count>
__aicore__ inline void BuildRadixHistogram(__ubuf__ T* input, uint32_t count, __ubuf__ Count* cdf, uint64_t prefix,
                                           uint64_t mask, uint32_t byte)
{
    if constexpr (sizeof(T) == 1 && sizeof(Count) == sizeof(uint32_t)) {
        typed8::BuildHistogram<T, !IS_LARGEST>(reinterpret_cast<__ubuf__ uint8_t*>(input), count, cdf);
    } else if constexpr (sizeof(T) == sizeof(uint16_t)) {
        // 高字节直接分桶，低字节只统计高字节命中边界桶的元素，避免将每个键扩展到 32 位。
        auto* raw = reinterpret_cast<__ubuf__ uint16_t*>(input);
        if (byte == 1) {
            typed16::BuildNarrowHistogram<T, true, !IS_LARGEST>(raw, count, cdf, 0);
        } else {
            typed16::BuildNarrowHistogram<T, false, !IS_LARGEST>(raw, count, cdf, uint8_t(prefix >> 8));
        }
    } else {
        typed_detail::BuildHistogram<T, !IS_LARGEST>(input, count, cdf, uint32_t(prefix), uint32_t(prefix >> 32),
                                                     uint32_t(mask), uint32_t(mask >> 32), byte);
    }
}

// before 和 through 分别是目标桶之前和包含目标桶的累计计数。
struct RadixBucketInfo {
    uint32_t bucket;
    uint32_t before;
    uint32_t through;
};

// 驻留行使用 16 位计数，分页和多核使用 32 位计数。调用方指定桶号的写入位置。
template <typename Count>
__aicore__ inline RadixBucketInfo FindRadixBucket(__ubuf__ Count* cdf, __ubuf__ uint32_t* result, uint32_t rank,
                                                  TPipe* pipe)
{
    radix_select::FindBucket(cdf, rank, result);
    typed_detail::SyncVectorToScalar(pipe);
    const uint32_t bucket = result[0];
    ascendc_assert(bucket < TOPK_DEEP_SELECT_RADIX_BINS, "row radix bucket overflow");
    return {bucket, bucket == 0 ? 0U : uint32_t(cdf[bucket - 1]), uint32_t(cdf[bucket])};
}

// 按当前字节细化前缀，并把排名更新为目标桶内的排名。
template <typename Count, typename Key>
__aicore__ inline RadixBucketInfo RefineRadixBucket(__ubuf__ Count* cdf, __ubuf__ uint32_t* result, int byte,
                                                    uint32_t& rank, Key& prefix, Key& mask, TPipe* pipe)
{
    const auto info = FindRadixBucket(cdf, result, rank, pipe);
    rank -= info.before;
    prefix |= Key(info.bucket) << (8 * byte);
    mask |= Key(255U) << (8 * byte);
    return info;
}

// 在下一次压缩操作前读取命中数。Host 准入保证 K 小于轴长。
template <typename T, bool IS_LARGEST, typename Position>
__aicore__ inline uint32_t SelectRadixPositions(__ubuf__ T* input, uint32_t count, uint64_t threshold, uint32_t& quota,
                                                __ubuf__ Position* positions, __ubuf__ uint32_t* state, TPipe* pipe)
{
    if constexpr (sizeof(T) == 1) {
        typed8::SelectPositions<T, !IS_LARGEST>(reinterpret_cast<__ubuf__ uint8_t*>(input), count, uint8_t(threshold),
                                                quota, positions, state);
    } else {
        typed_detail::SelectPositions<T, IS_LARGEST>(input, count, uint32_t(threshold), uint32_t(threshold >> 32),
                                                     quota, positions, state);
    }
    typed_detail::SyncVectorToScalar(pipe);
    const uint32_t selected = CompactStream::Count<Position>();
    quota -= state[RADIX_TAKEN_OFFSET];
    return selected;
}

template <bool IS_LARGEST>
inline constexpr AscendC::SortConfig CANDIDATE_SORT_CONFIG = {AscendC::SortType::RADIX_SORT, IS_LARGEST};

template <typename T_INDEX_TO, typename Position>
__simd_vf__ inline void MapSortedIndices(__ubuf__ uint32_t* positions, __ubuf__ Position* permutation,
                                         __ubuf__ T_INDEX_TO* indices, uint32_t k)
{
    typed_detail::DeepSelectGatherIndices<T_INDEX_TO, false>(positions, permutation, indices, k, 0);
}

// 排序方向针对传入的键。已经编码取值方向的组合键统一按升序排列。
// 排列索引之后的空间作为排序临时区。
template <typename T, bool IS_LARGEST, bool reuseSource = true>
__aicore__ inline void SortCandidateKeys(__ubuf__ T* selected, __ubuf__ T* output, __ubuf__ uint32_t* permutation,
                                         uint32_t slots, uint32_t count, TPipe* pipe = GetTPipePtr())
{
    auto* scratch = reinterpret_cast<__ubuf__ uint8_t*>(permutation + slots);
    const uint32_t scratchBytes = reuseSource ? DeepSelectResidentSortTemp(slots) :
                                                DeepSelectPagedSortTemp(slots, sizeof(T));
    LocalTensor<T> src(TPosition::VECCALC, reinterpret_cast<uintptr_t>(selected), slots);
    LocalTensor<T> dst(TPosition::VECCALC, reinterpret_cast<uintptr_t>(output), slots);
    LocalTensor<uint32_t> perm(TPosition::VECCALC, reinterpret_cast<uintptr_t>(permutation), slots);
    LocalTensor<uint8_t> temp(TPosition::VECCALC, reinterpret_cast<uintptr_t>(scratch), scratchBytes);
    typed_detail::SyncVectorToScalar(pipe);
    AscendC::Sort<T, reuseSource, CANDIDATE_SORT_CONFIG<IS_LARGEST>>(dst, perm, src, temp, count);
}

} // namespace topkV2

// 各模板共用 UB 内的候选排序，模式 12 和 13 还共用分段排序和写回。
namespace topkV2::deep_select_sort {
// GM 中的候选行和 UB 中的有序段均按相同位置存放值与索引。
template <typename T, typename Index>
struct Row {
    __gm__ T* values;
    __gm__ Index* indices;
};

template <typename T, typename Index>
struct LocalRun {
    __ubuf__ T* values;
    __ubuf__ Index* indices;
};

// 将同一区间的候选值和行内索引搬到 UB，保持两者一一对应。
template <typename T, typename Index>
__aicore__ inline void CopyInRun(Row<T, Index> src, uint32_t offset, LocalRun<T, Index> dst, uint32_t count)
{
    typed_detail::CopyInTile(dst.values, src.values + offset, count);
    typed_detail::CopyInTile(dst.indices, src.indices + offset, count);
}

// 页内位置的位宽决定 Gather 接口。加上块起点后，写出的索引均相对于整行。
template <typename T, typename Position, typename Index>
__aicore__ inline void GatherAndCopyOutCandidates(__ubuf__ T* input, __ubuf__ Position* positions,
                                                  LocalRun<T, Index> local, Row<T, Index> output, uint32_t count,
                                                  uint32_t base)
{
    if constexpr (sizeof(Position) == sizeof(uint32_t)) {
        typed_detail::GatherWide(input, positions, local.values, local.indices, count, base);
    } else if constexpr (sizeof(T) <= sizeof(uint16_t)) {
        using Raw = std::conditional_t<sizeof(T) == 1, uint8_t, uint16_t>;
        typed16::GatherNarrowCandidates(reinterpret_cast<__ubuf__ Raw*>(input), positions,
                                        reinterpret_cast<__ubuf__ Raw*>(local.values), local.indices, count, base);
    } else {
        static_assert(sizeof(T) == sizeof(uint32_t));
        typed32::GatherNative32(reinterpret_cast<__ubuf__ uint32_t*>(input), positions,
                                reinterpret_cast<__ubuf__ uint32_t*>(local.values), local.indices, count, base);
    }
    typed_detail::CopyOutTopK(output.values, output.indices, local.values, local.indices, count);
}

template <typename T, typename Index>
__aicore__ inline void SwapRows(Row<T, Index>& src, Row<T, Index>& dst)
{
    const auto tmp = src;
    src = dst;
    dst = tmp;
}

// 从最终输出区反推初始段位置，奇数轮归并时先写临时区。
template <typename T, typename Index>
__aicore__ inline void InitMergeBuffers(Row<T, Index>& src, Row<T, Index>& dst, uint32_t count, uint32_t runSize)
{
    for (uint32_t width = runSize; width < count; width *= 2) {
        SwapRows(src, dst);
    }
}

template <bool Decode>
__simd_vf__ inline void TransformFloatKeys16(__ubuf__ uint16_t* bits, uint32_t count)
{
    uint32_t remaining = count;
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B16_LANES) {
        auto active = Reg::UpdateMask<uint16_t>(remaining);
        RegTensor<uint16_t> data;
        Reg::LoadAlign(data, bits + offset);
        typed16::TransformFloatKeyBits16<Decode>(data, active);
        Reg::StoreAlign(bits + offset, data, active);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

template <typename T>
__simd_vf__ inline void BuildFloatKeys(__ubuf__ T* values, __ubuf__ uint32_t* keys, uint32_t count)
{
    uint32_t remaining = count;
    for (uint32_t off = 0; off < count; off += VECTOR_B32_LANES) {
        RegTensor<uint32_t> key;
        RegTensor<uint32_t> high;
        typed_detail::DeepSelectLoadKeys<T>(values, off, key, high, false);
        auto active = Reg::UpdateMask<uint32_t>(remaining);
        Reg::StoreAlign(keys + off, key, active);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// perm[i] 表示第 i 个排序结果在候选数组中的原位置。归并时可保留 16 位浮点排序键，写回时再解码。
template <typename T, bool Largest, bool KeepFloatKeys = false>
__aicore__ inline void SortValuesAndGetPermutation(__ubuf__ T* values, __ubuf__ T* sorted, __ubuf__ uint32_t* perm,
                                                   uint32_t slots, uint32_t length)
{
    constexpr bool floatKeys = IsRadixFloat<T>;
    if constexpr (floatKeys && sizeof(T) == sizeof(uint16_t)) {
        auto* keys = reinterpret_cast<__ubuf__ uint16_t*>(values);
        auto* sortedKeys = reinterpret_cast<__ubuf__ uint16_t*>(sorted);
        TransformFloatKeys16<false>(keys, length);
        SortCandidateKeys<uint16_t, Largest>(keys, sortedKeys, perm, slots, length);
        if constexpr (!KeepFloatKeys) {
            TransformFloatKeys16<true>(sortedKeys, length);
        }
    } else if constexpr (floatKeys) {
        auto* keys = reinterpret_cast<__ubuf__ uint32_t*>(reinterpret_cast<__ubuf__ uint8_t*>(perm + slots) +
                                                          DeepSelectResidentSortTemp(slots));
        BuildFloatKeys(values, keys, length);
        SortCandidateKeys<uint32_t, Largest>(keys, keys + slots, perm, slots, length);
        typed_detail::GatherValuesByPosition(values, perm, sorted, length);
    } else {
        SortCandidateKeys<T, Largest>(values, sorted, perm, slots, length);
    }
}

// UB 内候选稳定排序后，按排列索引恢复候选的原始行内位置。
template <typename T, typename T_INDEX_TO, bool IS_LARGEST>
__aicore__ inline void SortCandidateValues(__ubuf__ T* selected, __ubuf__ uint32_t* positions, __ubuf__ T* output,
                                           __ubuf__ T_INDEX_TO* indices, __ubuf__ uint32_t* permutation, uint32_t slots,
                                           uint32_t k)
{
    SortValuesAndGetPermutation<T, IS_LARGEST>(selected, output, permutation, slots, k);
    MapSortedIndices(positions, permutation, indices, k);
}

// 按排序生成的排列索引同步重排原始行内位置。
template <typename T, typename Index, bool Largest, uint32_t slots, bool NarrowMerge = false, typename Dest = Index>
__aicore__ inline LocalRun<T, Dest> LoadSortedRun(Row<T, Index> input, __ubuf__ uint8_t* ub, uint32_t offset,
                                                  uint32_t length)
{
    constexpr bool floatKeys = IsRadixFloat<T>;
    static_assert(!NarrowMerge || (sizeof(T) <= sizeof(uint16_t) && sizeof(Index) == sizeof(uint32_t)));
    static_assert(DeepSelectSortRunBytes(slots, sizeof(T), sizeof(Index), floatKeys, NarrowMerge) <=
                  TOPK_DEEP_SELECT_UB_BYTES);
    auto* values = reinterpret_cast<__ubuf__ T*>(ub);
    auto* sorted = values + slots;
    auto* scratch = sorted + slots;
    auto* perm = reinterpret_cast<__ubuf__ uint32_t*>(scratch) +
                 (NarrowMerge ? 0 : 2 * slots * sizeof(Index) / sizeof(uint32_t));
    auto* indices = NarrowMerge ? reinterpret_cast<__ubuf__ Index*>(perm + slots) :
                                  reinterpret_cast<__ubuf__ Index*>(scratch);
    if constexpr (NarrowMerge) {
        typed_detail::CopyInTile(values, input.values + offset, length);
    } else {
        CopyInRun(input, offset, {values, indices}, length);
    }
    if constexpr (sizeof(T) == sizeof(uint64_t)) {
        // GM 分段排序为 64 位值预留独立的临时区，驻留候选排序则复用源缓冲区。
        SortCandidateKeys<T, Largest, false>(values, sorted, perm, slots, length);
    } else {
        SortValuesAndGetPermutation<T, Largest, NarrowMerge>(values, sorted, perm, slots, length);
    }
    if constexpr (NarrowMerge) {
        // CopyInTile 内的 V_MTE2 事件确保排序结束后才复用临时区，MTE2_V 保证后续向量读取。
        typed_detail::CopyInTile(indices, input.indices + offset, length);
    }
    if constexpr (sizeof(Dest) > sizeof(Index)) {
        // FP32 单段直接在已释放的排序临时区按最终位宽恢复下标，省去分块扩展和多次写回。
        static_assert(!NarrowMerge && sizeof(Index) == sizeof(uint32_t));
        static_assert(slots * sizeof(Dest) <= DeepSelectResidentSortTemp(slots));
        auto* result = reinterpret_cast<__ubuf__ Dest*>(perm + slots);
        MapSortedIndices(indices, perm, result, length);
        return {sorted, result};
    } else {
        typed_detail::GatherValuesByPosition(indices, perm, indices + slots, length);
        return {sorted, reinterpret_cast<__ubuf__ Dest*>(indices + slots)};
    }
}

template <typename T, typename Index, bool Largest, uint32_t Slots, bool NarrowMerge = false, typename Dest = Index>
__aicore__ inline void SortAndWriteRunToGm(Row<T, Index> input, Row<T, Dest> output, __ubuf__ uint8_t* ub,
                                           uint32_t offset, uint32_t length)
{
    const auto sorted = LoadSortedRun<T, Index, Largest, Slots, NarrowMerge, Dest>(input, ub, offset, length);
    typed_detail::CopyOutTopK(output.values + offset, output.indices + offset, sorted.values, sorted.indices, length);
}

// MrgSort 按 FP32 键降序归并。打包和解包使用相同的异或掩码，恢复原始值或窄类型排序键。
template <typename T, bool Largest, bool Unpack>
__simd_vf__ inline void ConvertMergeRecords(__ubuf__ T* keys, __ubuf__ uint32_t* positions, __ubuf__ uint32_t* records,
                                            uint32_t count)
{
    auto all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    RegTensor<uint32_t> mask;
    if constexpr (std::is_same_v<T, float>) {
        // FP32 直接使用原始值，取最小时翻转符号位，使降序归并得到升序结果。
        Reg::Duplicate(mask, Largest ? 0U : 0x80000000U, all);
    } else {
        // 窄类型排序键放入 FP32 尾数，有符号整数还需翻转符号位。
        constexpr uint32_t bits = sizeof(T) * 8;
        constexpr uint32_t sign = std::is_signed_v<T> && !IsRadixFloat<T> ? 1U << (bits - 1) : 0U;
        constexpr uint32_t flip = Largest ? 0U : (1U << bits) - 1;
        Reg::Duplicate(mask, 0x3F800000U ^ sign ^ flip, all);
    }
    // 各区按整段预留，末轮可按 64 项读写。归并与写回只使用实际长度。
    for (uint32_t i = 0; i < count; i += VECTOR_B32_LANES) {
        RegTensor<uint32_t> key;
        RegTensor<uint32_t> index;
        RegTensor<uint16_t> narrow;
        if constexpr (Unpack) {
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(key, index, records + 2 * i);
            Reg::Xor(key, key, mask, all);
            if constexpr (std::is_same_v<T, float>) {
                Reg::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(keys + i), key, all);
            } else {
                Reg::Pack(narrow, key);
                uint32_t lanes = VECTOR_B32_LANES;
                if constexpr (sizeof(T) == 1) {
                    RegTensor<uint8_t> bytes;
                    Reg::Pack(bytes, narrow);
                    auto active = Reg::UpdateMask<uint8_t>(lanes);
                    Reg::StoreAlign(reinterpret_cast<__ubuf__ uint8_t*>(keys + i), bytes, active);
                } else {
                    auto active = Reg::UpdateMask<uint16_t>(lanes);
                    Reg::StoreAlign(reinterpret_cast<__ubuf__ uint16_t*>(keys + i), narrow, active);
                }
            }
            Reg::StoreAlign(positions + i, index, all);
        } else {
            if constexpr (std::is_same_v<T, float>) {
                Reg::LoadAlign(key, reinterpret_cast<__ubuf__ uint32_t*>(keys + i));
            } else {
                if constexpr (sizeof(T) == 1) {
                    RegTensor<uint8_t> bytes;
                    Reg::LoadAlign(bytes, reinterpret_cast<__ubuf__ uint8_t*>(keys + i));
                    Reg::UnPack(narrow, bytes);
                } else {
                    Reg::LoadAlign(narrow, reinterpret_cast<__ubuf__ uint16_t*>(keys + i));
                }
                Reg::UnPack(key, narrow);
            }
            Reg::Xor(key, key, mask, all);
            Reg::LoadAlign(index, positions + i);
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_INTLV_B32>(records + 2 * i, key, index, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 前两区接收输出，后两区依次保存右段和左段。相等键由先传入的左段优先输出。
template <typename T, bool Largest, uint32_t Tile, bool Suspend>
__aicore__ inline LocalRun<T, uint32_t> MergeRecords(__ubuf__ uint32_t* ub, uint32_t& left, uint32_t& right)
{
    static_assert(Tile <= UINT16_MAX);
    constexpr uint32_t words = 2 * Tile;
    LocalTensor<float> a(TPosition::VECCALC, reinterpret_cast<uintptr_t>(ub + 3 * words), words);
    LocalTensor<float> b(TPosition::VECCALC, reinterpret_cast<uintptr_t>(ub + 2 * words), words);
    LocalTensor<float> dst(TPosition::VECCALC, reinterpret_cast<uintptr_t>(ub), 2 * words);
    uint32_t consumed[4];
    MrgSortSrcList<float> lists(a, b, a, a);
    uint16_t lengths[4] = {static_cast<uint16_t>(left), static_cast<uint16_t>(right), 0, 0};
    MrgSort<float, Suspend>(dst, lists, lengths, consumed, 0b0011, 1);
    if constexpr (Suspend) {
        left = consumed[0];
        right = consumed[1];
    }
    // 已归并的记录位于前半区，复用后半区还原值与行内位置。
    auto* values = reinterpret_cast<__ubuf__ T*>(ub + 2 * words);
    auto* indices = reinterpret_cast<__ubuf__ uint32_t*>(values + words);
    ConvertMergeRecords<T, Largest, true>(values, indices, ub, left + right);
    return {values, indices};
}

// 分页归并时，两段相隔 Tile 个槽位。两侧同时到达段尾才一次归并完。
template <typename T, bool Largest, uint32_t Tile>
__aicore__ inline void MergeTileWithMrgSort(__ubuf__ uint8_t* ub, LocalRun<T, uint32_t> input, uint32_t& left,
                                            uint32_t& right, bool complete)
{
    auto* records = reinterpret_cast<__ubuf__ uint32_t*>(ub);
    ConvertMergeRecords<T, Largest, false>(input.values, input.indices, records + 6 * Tile, left);
    ConvertMergeRecords<T, Largest, false>(input.values + Tile, input.indices + Tile, records + 4 * Tile, right);
    if (complete) {
        MergeRecords<T, Largest, Tile, false>(records, left, right);
    } else {
        MergeRecords<T, Largest, Tile, true>(records, left, right);
    }
}
} // namespace topkV2::deep_select_sort

#endif // TOP_K_DEEP_SELECT_COMMON_H
