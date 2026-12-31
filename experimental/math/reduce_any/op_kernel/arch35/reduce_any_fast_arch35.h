/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef REDUCE_ANY_FAST_ARCH35_H
#define REDUCE_ANY_FAST_ARCH35_H
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "reduce_any_tiling_key.h"

namespace NsReduceAny {
using namespace AscendC;

template <typename T, uint32_t Pattern>
class KernelReduceAny {
    static constexpr uint32_t BYTES = sizeof(T);
    static constexpr uint32_t BLOCK_BYTES = Ops::Base::GetUbBlockSize();
    static constexpr uint32_t VECTOR_BYTES = Ops::Base::GetVRegSize();
    static constexpr uint32_t WORD_BYTES = sizeof(uint32_t);
    static constexpr uint32_t VECTOR_WORDS = VECTOR_BYTES / WORD_BYTES;
    static constexpr uint32_t DUAL_VECTOR = 2;
    static constexpr uint32_t TRIPLE_VECTOR = 3;
    static constexpr uint32_t UNROLL = 4;
    static constexpr uint32_t OUTPUT_OFFSET = INPUT_BYTES + VECTOR_BYTES;
    static constexpr uint32_t OUTPUT_BYTES = INPUT_BYTES / BLOCK_BYTES;
    static constexpr MutexID TILE_MUTEX = 0;

    // OR distributes over the magnitude mask. Ignore both signs of zero,
    // preserving every nonzero magnitude including subnormals and NaNs.
    static constexpr uint32_t MAGNITUDE = MAGNITUDE_MASK<BYTES>;

    static __simd_vf__ inline void RowsVF(__ubuf__ uint32_t* src, __ubuf__ uint8_t* dst, uint16_t rows, uint32_t stride,
                                          uint16_t repeats, uint32_t tail)
    {
        Reg::RegTensor<uint32_t> acc;
        Reg::RegTensor<uint32_t> value;
        Reg::RegTensor<uint32_t> mask;
        Reg::RegTensor<uint32_t> result;
        Reg::RegTensor<uint32_t> one;
        Reg::MaskReg first = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL1>();
        Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg valid = Reg::UpdateMask<uint32_t>(tail);
        Reg::Duplicate(mask, MAGNITUDE);
        Reg::Duplicate(one, 1);
        for (uint16_t row = 0; row < rows; ++row) {
            Reg::LoadAlign(value, src + row * stride + repeats * VECTOR_WORDS);
            Reg::And<uint32_t, Reg::MaskMergeMode::ZEROING>(acc, value, mask, valid);
            if constexpr (Pattern != REDUCE_ANY_FAST_SMALL) {
                for (uint16_t j = 0; j < repeats; ++j) {
                    Reg::LoadAlign(value, src + row * stride + j * VECTOR_WORDS);
                    Reg::Or(acc, acc, value, all);
                }
                if constexpr (BYTES != 1) {
                    Reg::And(acc, acc, mask, all);
                }
            }
            Reg::Reduce<MicroAPI::ReduceType::MAX>(result, acc, all);
            Reg::Min(result, result, one, all);
            Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B8>(
                dst + row, reinterpret_cast<Reg::RegTensor<uint8_t>&>(result), first);
        }
    }

    __aicore__ inline void Rows(__ubuf__ uint32_t* src, __ubuf__ uint8_t* dst, uint16_t rows, uint32_t stride)
    {
        uint16_t repeats = (stride - 1) / VECTOR_WORDS;
        uint32_t tail = stride - repeats * VECTOR_WORDS;
        asc_vf_call<RowsVF>(src, dst, rows, stride, repeats, tail);
    }

    // Short bool rows share one DMA. Mask the next row's bytes before reducing.
    static __simd_vf__ inline void PackedVF(__ubuf__ uint8_t* src, __ubuf__ uint8_t* dst, uint16_t rows, uint32_t width)
    {
        uint32_t remaining = width;
        Reg::RegTensor<uint8_t> raw;
        Reg::RegTensor<uint8_t> zero;
        Reg::RegTensor<uint32_t> result;
        Reg::RegTensor<uint32_t> one;
        Reg::UnalignRegForLoad load;
        Reg::MaskReg valid = Reg::UpdateMask<uint8_t>(remaining);
        Reg::MaskReg first = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL1>();
        Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::Duplicate(zero, 0);
        Reg::Duplicate(one, 1);
        for (uint16_t row = 0; row < rows; ++row) {
            Reg::LoadUnAlignPre(load, src + row * width);
            Reg::LoadUnAlign(raw, load, src + row * width);
            Reg::Select(raw, raw, zero, valid);
            Reg::Reduce<MicroAPI::ReduceType::MAX>(result, reinterpret_cast<Reg::RegTensor<uint32_t>&>(raw), all);
            Reg::Min(result, result, one, all);
            Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B8>(
                dst + row, reinterpret_cast<Reg::RegTensor<uint8_t>&>(result), first);
        }
    }

    static __simd_vf__ inline void InnerVF(__ubuf__ uint32_t* src, __ubuf__ uint8_t* dst, uint16_t rows,
                                           uint32_t stride)
    {
        Reg::RegTensor<uint32_t> acc;
        Reg::RegTensor<uint32_t> value;
        Reg::RegTensor<uint32_t> mask;
        Reg::RegTensor<uint8_t> output;
        Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg bytes = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg nonzero;
        Reg::MaskReg packed;
        Reg::Duplicate(acc, 0);
        for (uint16_t j = 0; j < rows; ++j) {
            Reg::LoadAlign(value, src + j * stride);
            Reg::Or(acc, acc, value, all);
        }
        if constexpr (BYTES != 1) {
            Reg::Duplicate(mask, MAGNITUDE);
            Reg::And(acc, acc, mask, all);
        }
        if constexpr (BYTES == sizeof(uint32_t)) {
            Reg::Compares<uint32_t, CMPMODE::NE>(nonzero, acc, 0, all);
            Reg::Pack(packed, nonzero);
            Reg::Pack(nonzero, packed);
        } else if constexpr (BYTES == sizeof(uint16_t)) {
            Reg::Compares<uint16_t, CMPMODE::NE>(packed, reinterpret_cast<Reg::RegTensor<uint16_t>&>(acc), 0, bytes);
            Reg::Pack(nonzero, packed);
        } else {
            Reg::Compares<uint8_t, CMPMODE::NE>(nonzero, reinterpret_cast<Reg::RegTensor<uint8_t>&>(acc), 0, bytes);
        }
        Reg::Duplicate(output, 0);
        Reg::Duplicate(output, 1, nonzero);
        Reg::StoreAlign(dst, output, bytes);
    }

    // Pair neighboring words, keeping all 32 rows in registers. The last
    // fold duplicates the low half, so only its first 32 bytes are stored.
    template <uint32_t Width>
    static __simd_vf__ inline void ShortRowsVF(__ubuf__ uint32_t* src, __ubuf__ uint8_t* dst, uint16_t groups)
    {
        Reg::RegTensor<uint32_t> acc0;
        Reg::RegTensor<uint32_t> acc1;
        Reg::RegTensor<uint32_t> acc2;
        Reg::RegTensor<uint32_t> acc3;
        Reg::RegTensor<uint32_t> even;
        Reg::RegTensor<uint32_t> odd;
        Reg::RegTensor<uint32_t> mask;
        Reg::RegTensor<uint8_t> result;
        Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg nonzero;
        Reg::MaskReg packed;
        Reg::MaskReg bytes = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL32>();
        for (uint16_t group = 0; group < groups; ++group) {
            auto base = src + group * (ROW_GROUP * Width / WORD_BYTES);
            Reg::LoadAlign(acc0, base);
            Reg::LoadAlign(acc1, base + VECTOR_WORDS);
            if constexpr (Width == ALIGN_BYTES) {
                Reg::LoadAlign(acc2, base + DUAL_VECTOR * VECTOR_WORDS);
                Reg::LoadAlign(acc3, base + TRIPLE_VECTOR * VECTOR_WORDS);
                Reg::DeInterleave(even, odd, acc0, acc1);
                Reg::Or(acc0, even, odd, all);
                Reg::DeInterleave(even, odd, acc2, acc3);
                Reg::Or(acc1, even, odd, all);
            }
            Reg::DeInterleave(even, odd, acc0, acc1);
            Reg::Or(acc0, even, odd, all);
            Reg::DeInterleave(even, odd, acc0, acc0);
            Reg::Or(acc0, even, odd, all);
            if constexpr (BYTES != 1) {
                Reg::Duplicate(mask, MAGNITUDE);
                Reg::And(acc0, acc0, mask, all);
            }
            Reg::Compares<uint32_t, CMPMODE::NE>(nonzero, acc0, 0, all);
            Reg::Pack(packed, nonzero);
            Reg::Pack(nonzero, packed);
            Reg::Duplicate(result, 0);
            Reg::Duplicate(result, 1, nonzero);
            Reg::StoreAlign(dst + group * ROW_GROUP, result, bytes);
        }
    }

    // Complete vectors need no tail mask. Use four independent accumulators
    // to overlap register loads and ORs, applying the magnitude mask once.
    template <uint32_t Width>
    static __simd_vf__ inline void WideRowsVF(__ubuf__ uint32_t* src, __ubuf__ uint8_t* dst, uint16_t rows)
    {
        Reg::RegTensor<uint32_t> acc0;
        Reg::RegTensor<uint32_t> acc1;
        Reg::RegTensor<uint32_t> acc2;
        Reg::RegTensor<uint32_t> acc3;
        Reg::RegTensor<uint32_t> mask;
        Reg::RegTensor<uint32_t> one;
        Reg::RegTensor<uint32_t> result;
        Reg::MaskReg all = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg first = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL1>();
        Reg::Duplicate(mask, MAGNITUDE);
        Reg::Duplicate(one, 1);
        for (uint16_t row = 0; row < rows; ++row) {
            auto base = src + row * (Width / WORD_BYTES);
            Reg::LoadAlign(acc0, base);
            if constexpr (Width >= DUAL_VECTOR * VECTOR_BYTES) {
                Reg::LoadAlign(acc1, base + VECTOR_WORDS);
            }
            if constexpr (Width >= UNROLL * VECTOR_BYTES) {
                Reg::LoadAlign(acc2, base + DUAL_VECTOR * VECTOR_WORDS);
                Reg::LoadAlign(acc3, base + TRIPLE_VECTOR * VECTOR_WORDS);
                for (uint16_t j = 1; j < Width / (UNROLL * VECTOR_BYTES); ++j) {
                    Reg::RegTensor<uint32_t> x0;
                    Reg::RegTensor<uint32_t> x1;
                    Reg::RegTensor<uint32_t> x2;
                    Reg::RegTensor<uint32_t> x3;
                    Reg::LoadAlign(x0, base + j * UNROLL * VECTOR_WORDS);
                    Reg::LoadAlign(x1, base + j * UNROLL * VECTOR_WORDS + VECTOR_WORDS);
                    Reg::LoadAlign(x2, base + j * UNROLL * VECTOR_WORDS + DUAL_VECTOR * VECTOR_WORDS);
                    Reg::LoadAlign(x3, base + j * UNROLL * VECTOR_WORDS + TRIPLE_VECTOR * VECTOR_WORDS);
                    Reg::Or(acc0, acc0, x0, all);
                    Reg::Or(acc1, acc1, x1, all);
                    Reg::Or(acc2, acc2, x2, all);
                    Reg::Or(acc3, acc3, x3, all);
                }
                Reg::Or(acc0, acc0, acc2, all);
                Reg::Or(acc1, acc1, acc3, all);
            }
            if constexpr (Width >= DUAL_VECTOR * VECTOR_BYTES) {
                Reg::Or(acc0, acc0, acc1, all);
            }
            if constexpr (BYTES != 1) {
                Reg::And(acc0, acc0, mask, all);
            }
            Reg::Reduce<Reg::ReduceType::MAX>(result, acc0, all);
            Reg::Min(result, result, one, all);
            Reg::StoreAlign<uint8_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B8>(
                dst + row, reinterpret_cast<Reg::RegTensor<uint8_t>&>(result), first);
        }
    }

public:
    template <uint32_t Size>
    __aicore__ inline void ProcessFixed(GM_ADDR x, GM_ADDR y)
    {
        constexpr uint32_t width = Pattern == REDUCE_ANY_FAST_WORD ? Size : (1U << Size);
        constexpr uint32_t rows = Pattern == REDUCE_ANY_FAST_ALIGNED ? REDUCE_ANY_FAST_TILE(width) : 1;
        const uint64_t start = rows == 1 ? 0ULL : static_cast<uint64_t>(GetBlockIdx()) * rows;
        LocalTensor<uint8_t> xLocal(TPosition::VECIN, 0, INPUT_BYTES);
        LocalTensor<uint8_t> yLocal(TPosition::VECOUT, INPUT_BYTES, SHORT_TILE_ROWS);
        GlobalTensor<uint8_t> xGm;
        GlobalTensor<uint8_t> yGm;
        xGm.SetGlobalBuffer(x);
        yGm.SetGlobalBuffer(y);

        DataCopyExtParams copyIn{1, rows * width, 0, 0, 0};
        DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
        if constexpr (Pattern == REDUCE_ANY_FAST_WORD) {
            pad = {true, 0, static_cast<uint8_t>(BLOCK_BYTES - width), 0};
        }
        Mutex::Lock<PIPE_MTE2>(TILE_MUTEX);
        DataCopyPad(xLocal, xGm[start * width], copyIn, pad);
        Mutex::Unlock<PIPE_MTE2>(TILE_MUTEX);

        if constexpr (Pattern == REDUCE_ANY_FAST_WORD) {
            // Synchronize MTE2 -> Scalar UB read -> Scalar UB write -> MTE3 without PIPE_ALL.
            SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
            yLocal.SetValue(0, (xLocal.ReinterpretCast<uint32_t>().GetValue(0) & MAGNITUDE) != 0);
            SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        } else {
            auto src = reinterpret_cast<__ubuf__ uint32_t*>(xLocal.GetPhyAddr());
            auto dst = reinterpret_cast<__ubuf__ uint8_t*>(yLocal.GetPhyAddr());
            Mutex::Lock<PIPE_V>(TILE_MUTEX);
            if constexpr (rows >= ROW_GROUP && width <= ALIGN_BYTES) {
                asc_vf_call<ShortRowsVF<width>>(src, dst, static_cast<uint16_t>(rows / ROW_GROUP));
            } else if constexpr (width >= VECTOR_BYTES) {
                asc_vf_call<WideRowsVF<width>>(src, dst, static_cast<uint16_t>(rows));
            } else {
                Rows(src, dst, rows, width / WORD_BYTES);
            }
            Mutex::Unlock<PIPE_V>(TILE_MUTEX);
        }
        DataCopyExtParams copyOut{1, rows, 0, 0, 0};
        Mutex::Lock<PIPE_MTE3>(TILE_MUTEX);
        DataCopyPad(yGm[start], yLocal, copyOut);
        Mutex::Unlock<PIPE_MTE3>(TILE_MUTEX);
    }

    __aicore__ inline void Process(GM_ADDR x, GM_ADDR y, const ReduceAnyTilingData& data)
    {
        uint64_t start = Pattern == REDUCE_ANY_FAST_SMALL ? 0ULL : static_cast<uint64_t>(GetBlockIdx()) * data.tile;
        uint64_t offset = start * data.reduced;
        uint32_t len = data.reduced;
        uint32_t gap = 0;
        uint32_t count = Pattern == REDUCE_ANY_FAST_SMALL ? 1 :
                                                            min(data.tile, static_cast<uint32_t>(data.outer - start));
        uint16_t rows = count;
        if constexpr (Pattern == REDUCE_ANY_FAST_INNER) {
            uint32_t chunks = (data.inner - 1) / data.tile + 1;
            uint32_t batch = GetBlockIdx() / chunks;
            uint32_t col = (GetBlockIdx() % chunks) * data.tile;
            start = static_cast<uint64_t>(batch) * data.inner + col;
            offset = static_cast<uint64_t>(batch) * data.inner * data.reduced + col;
            count = min(data.tile, data.inner - col);
            len = count;
            gap = data.inner - count;
            rows = data.reduced;
        }
        uint32_t width = len * BYTES;
        uint32_t pitch = (width + BLOCK_BYTES - 1) / BLOCK_BYTES * BLOCK_BYTES;
        // Keep a spare vector after the last padded DMA block for tail loads.
        LocalTensor<uint8_t> xLocal(TPosition::VECIN, 0, OUTPUT_OFFSET);
        LocalTensor<uint8_t> yLocal(TPosition::VECOUT, OUTPUT_OFFSET, OUTPUT_BYTES);
        GlobalTensor<uint8_t> xGm;
        GlobalTensor<uint8_t> yGm;
        xGm.SetGlobalBuffer(x);
        yGm.SetGlobalBuffer(y);
        DataCopyExtParams copyIn{rows, width, gap * BYTES, 0, 0};
        if constexpr (Pattern == REDUCE_ANY_FAST_ROWS || Pattern == REDUCE_ANY_FAST_INNER) {
            // Aligned rows need no per-row DMA descriptors.
            if (pitch == width && gap == 0) {
                copyIn.blockCount = 1;
                copyIn.blockLen = rows * width;
            }
        }
        DataCopyPadExtParams<uint8_t> pad{true, 0, static_cast<uint8_t>(pitch - width), 0};
        if constexpr (Pattern == REDUCE_ANY_FAST_PACKED) {
            copyIn.blockCount = 1;
            copyIn.blockLen = rows * width;
            pad = {false, 0, 0, 0};
            if (width == SHORT_ROW_BYTES && (rows % ROW_GROUP) != 0) {
                // Zero the trailing partial 32-row group in UB before DMA fills its valid prefix.
                const uint32_t lastGroupOffset = (rows / ROW_GROUP) * ROW_GROUP * SHORT_ROW_BYTES;
                Mutex::Lock<PIPE_V>(TILE_MUTEX);
                Duplicate(xLocal[lastGroupOffset].ReinterpretCast<uint32_t>(), static_cast<uint32_t>(0),
                          static_cast<int32_t>(ROW_GROUP * SHORT_ROW_BYTES / WORD_BYTES));
                Mutex::Unlock<PIPE_V>(TILE_MUTEX);
            }
        }
        Mutex::Lock<PIPE_MTE2>(TILE_MUTEX);
        DataCopyPad(xLocal, xGm[offset * BYTES], copyIn, pad);
        Mutex::Unlock<PIPE_MTE2>(TILE_MUTEX);

        Mutex::Lock<PIPE_V>(TILE_MUTEX);
        auto src = reinterpret_cast<__ubuf__ uint32_t*>(xLocal.GetPhyAddr());
        auto dst = reinterpret_cast<__ubuf__ uint8_t*>(yLocal.GetPhyAddr());
        if constexpr (Pattern == REDUCE_ANY_FAST_INNER) {
            asc_vf_call<InnerVF>(src, dst, rows, pitch / WORD_BYTES);
        } else if constexpr (Pattern == REDUCE_ANY_FAST_PACKED) {
            if (width == SHORT_ROW_BYTES) {
                // The DMA is dense. Inactive rows in the final group stay in UB.
                uint16_t groups = (rows + ROW_GROUP - 1) / ROW_GROUP;
                asc_vf_call<ShortRowsVF<SHORT_ROW_BYTES>>(src, dst, groups);
            } else {
                asc_vf_call<PackedVF>(reinterpret_cast<__ubuf__ uint8_t*>(src), dst, rows, width);
            }
        } else {
            Rows(src, dst, rows, pitch / WORD_BYTES);
        }
        Mutex::Unlock<PIPE_V>(TILE_MUTEX);

        DataCopyExtParams copyOut{1, count, 0, 0, 0};
        Mutex::Lock<PIPE_MTE3>(TILE_MUTEX);
        DataCopyPad(yGm[start], yLocal, copyOut);
        Mutex::Unlock<PIPE_MTE3>(TILE_MUTEX);
    }
};
} // namespace NsReduceAny
#endif
#endif
