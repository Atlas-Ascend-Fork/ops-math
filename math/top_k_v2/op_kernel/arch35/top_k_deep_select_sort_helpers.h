/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TOP_K_DEEP_SELECT_SORT_HELPERS_H
#define TOP_K_DEEP_SELECT_SORT_HELPERS_H

namespace topkV2::deep_select_sort {

inline constexpr uint32_t SORT_TWO_FACTOR = 2U;
inline constexpr uint32_t SORT_THREE_FACTOR = 3U;
inline constexpr uint32_t SORT_FOUR_RECORDS = 4U;
inline constexpr uint32_t SORT_SIX_FACTOR = 6U;
inline constexpr uint32_t SORT_BYTE_BITS = 8U;
inline constexpr uint32_t SORT_BIT_BASE = 1U;
inline constexpr uint32_t SORT_FP32_SIGN_MASK = 0x80000000U;
inline constexpr uint32_t SORT_FP32_ONE_BITS = 0x3F800000U;
inline constexpr uint32_t SORT_MRG_SOURCE_MASK = 0b0011U;
inline constexpr uint32_t SORT_MRG_DIRECTION = 1U;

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
        using Raw = std::conditional_t<sizeof(T) == sizeof(uint8_t), uint8_t, uint16_t>;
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
    for (uint32_t width = runSize; width < count; width *= SORT_TWO_FACTOR) {
        SwapRows(src, dst);
    }
}

template <bool Decode>
__simd_vf__ inline void TransformFloatKeys16(__ubuf__ uint16_t* bits, uint32_t count)
{
    for (uint32_t offset = 0; offset < count; offset += VECTOR_B16_LANES) {
        uint32_t remaining = count - offset;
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
    for (uint32_t off = 0; off < count; off += VECTOR_B32_LANES) {
        uint32_t remaining = count - off;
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
                 (NarrowMerge ? 0 : SORT_TWO_FACTOR * slots * sizeof(Index) / sizeof(uint32_t));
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
        Reg::Duplicate(mask, Largest ? 0U : SORT_FP32_SIGN_MASK, all);
    } else {
        // 窄类型排序键放入 FP32 尾数，有符号整数还需翻转符号位。
        constexpr uint32_t bits = sizeof(T) * SORT_BYTE_BITS;
        constexpr uint32_t sign = std::is_signed_v<T> && !IsRadixFloat<T> ? SORT_BIT_BASE << (bits - SORT_BIT_BASE) :
                                                                            0U;
        constexpr uint32_t flip = Largest ? 0U :
                                            (bits == sizeof(uint32_t) * SORT_BYTE_BITS ?
                                                 UINT32_MAX :
                                                 (SORT_BIT_BASE << bits) - SORT_BIT_BASE);
        Reg::Duplicate(mask, SORT_FP32_ONE_BITS ^ sign ^ flip, all);
    }
    // 各区按整段预留，末轮可按 64 项读写。归并与写回只使用实际长度。
    for (uint32_t i = 0; i < count; i += VECTOR_B32_LANES) {
        RegTensor<uint32_t> key;
        RegTensor<uint32_t> index;
        RegTensor<uint16_t> narrow;
        if constexpr (Unpack) {
            Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_DINTLV_B32>(key, index, records + SORT_TWO_FACTOR * i);
            Reg::Xor(key, key, mask, all);
            if constexpr (std::is_same_v<T, float>) {
                Reg::StoreAlign(reinterpret_cast<__ubuf__ uint32_t*>(keys + i), key, all);
            } else {
                Reg::Pack(narrow, key);
                uint32_t lanes = VECTOR_B32_LANES;
                if constexpr (sizeof(T) == sizeof(uint8_t)) {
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
                if constexpr (sizeof(T) == sizeof(uint8_t)) {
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
            Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_INTLV_B32>(records + SORT_TWO_FACTOR * i, key, index, all);
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 前两区接收输出，后两区依次保存右段和左段。相等键由先传入的左段优先输出。
template <typename T, bool Largest, uint32_t Tile, bool Suspend>
__aicore__ inline LocalRun<T, uint32_t> MergeRecords(__ubuf__ uint32_t* ub, uint32_t& left, uint32_t& right)
{
    static_assert(Tile <= UINT16_MAX);
    constexpr uint32_t words = SORT_TWO_FACTOR * Tile;
    LocalTensor<float> a(TPosition::VECCALC, reinterpret_cast<uintptr_t>(ub + SORT_THREE_FACTOR * words), words);
    LocalTensor<float> b(TPosition::VECCALC, reinterpret_cast<uintptr_t>(ub + SORT_TWO_FACTOR * words), words);
    LocalTensor<float> dst(TPosition::VECCALC, reinterpret_cast<uintptr_t>(ub), SORT_TWO_FACTOR * words);
    uint32_t consumed[SORT_FOUR_RECORDS];
    MrgSortSrcList<float> lists(a, b, a, a);
    uint16_t lengths[SORT_FOUR_RECORDS] = {static_cast<uint16_t>(left), static_cast<uint16_t>(right), 0, 0};
    MrgSort<float, Suspend>(dst, lists, lengths, consumed, SORT_MRG_SOURCE_MASK, SORT_MRG_DIRECTION);
    if constexpr (Suspend) {
        left = consumed[0];
        right = consumed[1];
    }
    // 已归并的记录位于前半区，复用后半区还原值与行内位置。
    auto* values = reinterpret_cast<__ubuf__ T*>(ub + SORT_TWO_FACTOR * words);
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
    ConvertMergeRecords<T, Largest, false>(input.values, input.indices, records + SORT_SIX_FACTOR * Tile, left);
    ConvertMergeRecords<T, Largest, false>(input.values + Tile, input.indices + Tile,
                                           records + SORT_FOUR_RECORDS * Tile, right);
    if (complete) {
        MergeRecords<T, Largest, Tile, false>(records, left, right);
    } else {
        MergeRecords<T, Largest, Tile, true>(records, left, right);
    }
}

} // namespace topkV2::deep_select_sort

#endif // TOP_K_DEEP_SELECT_SORT_HELPERS_H
