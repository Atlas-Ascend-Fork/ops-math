/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRIANGULAR_SOLVE_PANEL_H
#define TRIANGULAR_SOLVE_PANEL_H

namespace NsTriangularSolve {
constexpr int32_t WIDE_ROW_GROUP = 8;
constexpr int32_t UNIT_ROW_GROUP = 9;
constexpr int32_t NEGATE_ORDER_LIMIT = 96;
constexpr int32_t LARGE_SLAB_LIMIT = 256;
constexpr int32_t MEDIUM_SLAB_LIMIT = 384;
constexpr int32_t LARGE_SLAB_ROWS = 64;
constexpr int32_t MEDIUM_SLAB_ROWS = 32;
constexpr int32_t SMALL_SLAB_ROWS = 16;
constexpr int32_t SMALL_COEFF_CAPACITY = SMALL_SLAB_ROWS * MAX_PANEL_ORDER;
constexpr int32_t LARGE_COEFF_CAPACITY = LARGE_SLAB_ROWS * LARGE_SLAB_LIMIT;
constexpr int32_t PANEL_CAPACITY = LARGE_COEFF_CAPACITY + MEDIUM_SLAB_LIMIT * VECTOR_LANES;
constexpr int32_t DENSE_SLOTS = 2;

template <int Pivot, int Rows, bool Unit, bool PreNegate, typename Registers>
__simd_callee__ inline void ApplyRowPivot(Registers& acc, AscendC::MicroAPI::MaskReg& mask, __ubuf__ float* a,
                                          __ubuf__ float* b, __ubuf__ float* diagonal, int32_t aRow, int32_t aCol,
                                          int32_t bRow, int32_t offset, int32_t row)
{
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;

    if constexpr (!Unit) {
        Vec diag;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(diag,
                                                          diagonal + (offset + Pivot) * aRow + (row + Pivot) * aCol);
        Reg::Div(acc[Pivot], acc[Pivot], diag, mask);
    }
    Reg::DataCopy(b + (row + Pivot) * bRow, acc[Pivot], mask);
    Vec pivot = acc[Pivot];
    if constexpr (!PreNegate) {
        Reg::Neg(pivot, acc[Pivot], mask);
    }
#pragma unroll
    for (int r = Pivot + 1; r < Rows; ++r) {
        Vec scale;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale, a + (offset + r) * aRow + (row + Pivot) * aCol);
        Reg::MulAddDst(acc[r], pivot, scale, mask);
    }
    if constexpr (Pivot + 1 < Rows) {
        ApplyRowPivot<Pivot + 1, Rows, Unit, PreNegate>(acc, mask, a, b, diagonal, aRow, aCol, bRow, offset, row);
    }
}

// Rows in a slab follow substitution order. Signed strides let the same
// vector code consume either triangle, including a transposed coefficient tile.
template <int Rows, bool Unit, int Direction, bool Transpose, int FixedPitch = 0, int Width = VECTOR_LANES,
          bool DynamicNegate = false>
__simd_vf__ inline void SolveRows(__ubuf__ float* a, __ubuf__ float* b, int32_t pitch, uint16_t start, uint16_t groups)
{
    if constexpr (FixedPitch != 0) {
        static_assert(!Transpose && FixedPitch % Rows == 0);
        pitch = FixedPitch;
        start = 0;
        groups = FixedPitch / Rows;
    }
    const int32_t aRow = Direction * (Transpose ? 1 : pitch);
    const int32_t aCol = Direction * (Transpose ? pitch : 1);
    const int32_t bRow = Direction * Width;
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    auto mask = all;
    // Packed 32-column rows share a DMA transfer. Only RHS arithmetic
    // and stores use a partial mask. Each coefficient load spans two rows.
    if constexpr (Width < VECTOR_LANES) {
        uint32_t count = Width;
        mask = Reg::UpdateMask<float>(count);
    }
    // Keep the original tile for diagonal loads and the optional matrix
    // output. Small dense slots have room after the RHS for a negated
    // tile. The dynamic variant starts after a short leading group.
    static_assert(!DynamicNegate || (Direction == 1 && !Transpose && FixedPitch == 0));
    auto diagonal = a;
    constexpr bool preNegate = DynamicNegate || FixedPitch == FULL_ORDER || FixedPitch == HALF_ORDER;
    if constexpr (preNegate) {
        const int32_t n = DynamicNegate ? pitch : FixedPitch;
        auto negative = b + (Direction < 0 ? 1 : n) * VECTOR_LANES;
        // Copy from the aligned start, then resume at the original row.
        const int32_t offset = DynamicNegate ? start * pitch : (Direction < 0 ? FixedPitch * FixedPitch - 1 : 0);
        a -= offset;
        for (uint16_t i = 0; i < (n * n + VECTOR_LANES - 1) / VECTOR_LANES; ++i) {
            Vec row;
            Reg::DataCopy(row, a + i * VECTOR_LANES);
            Reg::Neg(row, row, all);
            Reg::DataCopy(negative + i * VECTOR_LANES, row, all);
        }
        a = negative + offset;
    }
    for (uint16_t group = 0; group < groups; ++group) {
        const int32_t offset = group * Rows;
        const int32_t row = start + offset;
        Vec acc[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            Reg::DataCopy(acc[r], b + (row + r) * bRow);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        for (uint16_t prev = 0; prev < row; ++prev) {
            Vec x;
            Reg::DataCopy(x, b + prev * bRow);
            if constexpr (!preNegate) {
                Reg::Neg(x, x, mask);
            }
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                Vec scale;
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale, a + (offset + r) * aRow + prev * aCol);
                Reg::MulAddDst(acc[r], x, scale, mask);
            }
        }
        ApplyRowPivot<0, Rows, Unit, preNegate>(acc, mask, a, b, diagonal, aRow, aCol, bRow, offset, row);
    }
}

template <int Pivot, bool Unit, typename Registers>
__simd_callee__ inline void ApplyPairPivot(Registers& acc, AscendC::MicroAPI::MaskReg& mask, __ubuf__ float* a,
                                           __ubuf__ float* b, __ubuf__ float* neg, uint16_t start)
{
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;
    constexpr int n = PAIR_ORDER;
    constexpr int rows = ROW_GROUP;
#pragma unroll
    for (int j = 0; j < PAIR_SIZE; ++j) {
        if constexpr (!Unit) {
            Vec diag;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(diag, a + j * n * n + (start + Pivot) * (n + 1));
            Reg::Div(acc[j][Pivot], acc[j][Pivot], diag, mask);
        }
        Reg::DataCopy(b + (j * n + start + Pivot) * n, acc[j][Pivot], mask);
#pragma unroll
        for (int r = Pivot + 1; r < rows; ++r) {
            Vec scale;
            Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale, neg + (j * n + start + r) * n + start + Pivot);
            Reg::MulAddDst(acc[j][r], acc[j][Pivot], scale, mask);
        }
    }
    if constexpr (Pivot + 1 < rows) {
        ApplyPairPivot<Pivot + 1, Unit>(acc, mask, a, b, neg, start);
    }
}

// Interleave two independent systems so each group can issue both
// diagonal divisions before consuming either result. Both input tiles
// are packed in memory with a 16-element row stride.
template <bool Unit>
__simd_vf__ inline void SolvePair(__ubuf__ float* a, __ubuf__ float* b)
{
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;
    constexpr int n = PAIR_ORDER;
    constexpr int rows = ROW_GROUP;
    uint32_t count = n;
    auto mask = Reg::UpdateMask<float>(count);
    // Negate the packed pair once. Diagonals still come from the raw tile.
    auto neg = b + PAIR_SIZE * n * n;
    auto all = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < PAIR_SIZE * n * n / VECTOR_LANES; ++i) {
        Vec v;
        Reg::DataCopy(v, a + i * VECTOR_LANES);
        Reg::Neg(v, v, all);
        Reg::DataCopy(neg + i * VECTOR_LANES, v, all);
    }
    for (uint16_t start = 0; start < n; start += rows) {
        Vec acc[PAIR_SIZE][rows];
#pragma unroll
        for (int j = 0; j < PAIR_SIZE; ++j) {
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                Reg::DataCopy(acc[j][r], b + (j * n + start + r) * n);
            }
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        for (uint16_t prev = 0; prev < start; ++prev) {
#pragma unroll
            for (int j = 0; j < PAIR_SIZE; ++j) {
                Vec x;
                Reg::DataCopy(x, b + (j * n + prev) * n);
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    Vec scale;
                    Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale, neg + (j * n + start + r) * n + prev);
                    Reg::MulAddDst(acc[j][r], x, scale, mask);
                }
            }
        }
        ApplyPairPivot<0, Unit>(acc, mask, a, b, neg, start);
    }
}

template <bool Unit, int Direction, bool Transpose>
__aicore__ inline void SolveOrderedSlab(__ubuf__ float* coeff, __ubuf__ float* rhs, int32_t order, int32_t start,
                                        int32_t rows, int32_t pitch)
{
    const int32_t rowStride = Transpose ? 1 : pitch;
    if constexpr (Direction < 0) {
        const int32_t colStride = Transpose ? pitch : 1;
        coeff += (rows - 1) * rowStride + (order - 1) * colStride;
        rhs += (order - 1) * VECTOR_LANES;
    }
    constexpr int group = ROW_GROUP;
    // Put the short group first, where it has the fewest solved rows to
    // reread. The longer inner loops then reuse each pivot across four rows.
    const int32_t leading = rows % group;
    if (leading != 0) {
        asc_vf_call<SolveRows<1, Unit, Direction, Transpose>>(coeff, rhs, pitch, start, leading);
    }
    if (rows >= group) {
        coeff += leading * Direction * rowStride;
        asc_vf_call<SolveRows<group, Unit, Direction, Transpose>>(coeff, rhs, pitch, start + leading, rows / group);
    }
}

template <bool Unit>
__aicore__ inline void SolveSlab(LocalTensor<float> a, LocalTensor<float> b, int32_t order, int32_t start, int32_t rows,
                                 int32_t pitch, bool trans, bool reverse)
{
    auto coeff = reinterpret_cast<__ubuf__ float*>(a.GetPhyAddr());
    auto rhs = reinterpret_cast<__ubuf__ float*>(b.GetPhyAddr());
    if (trans && reverse) {
        SolveOrderedSlab<Unit, -1, true>(coeff, rhs, order, start, rows, pitch);
    } else if (trans) {
        SolveOrderedSlab<Unit, 1, true>(coeff, rhs, order, start, rows, pitch);
    } else if (reverse) {
        SolveOrderedSlab<Unit, -1, false>(coeff, rhs, order, start, rows, pitch);
    } else {
        SolveOrderedSlab<Unit, 1, false>(coeff, rhs, order, start, rows, pitch);
    }
}

template <bool Unit, bool Packed>
__aicore__ inline void SolveDense(LocalTensor<float> a, LocalTensor<float> b, int32_t order, int32_t flags, bool paired)
{
    auto coeff = reinterpret_cast<__ubuf__ float*>(a.GetPhyAddr());
    auto rhs = reinterpret_cast<__ubuf__ float*>(b.GetPhyAddr());
    // Two order-96 tiles and 96 RHS vectors exactly fill a dense slot.
    // Keep the fixed-order kernels for the common aligned sizes.
    if (order <= NEGATE_ORDER_LIMIT && order % ROW_GROUP != 0 && !(flags & (FLAG_UPPER | FLAG_TRANSPOSE))) {
        const int32_t leading = order % ROW_GROUP;
        asc_vf_call<SolveRows<1, Unit, 1, false>>(coeff, rhs, order, 0, leading);
        if (order >= ROW_GROUP) {
            asc_vf_call<SolveRows<ROW_GROUP, Unit, 1, false, 0, VECTOR_LANES, true>>(coeff + leading * order, rhs,
                                                                                     order, leading, order / ROW_GROUP);
        }
    } else if (order % ROW_GROUP != 0 || (flags & FLAG_TRANSPOSE)) {
        const bool trans = (flags & FLAG_TRANSPOSE) != 0;
        SolveSlab<Unit>(a, b, order, 0, order, order, trans, ((flags & FLAG_UPPER) != 0) != trans);
    } else if (paired) {
        asc_vf_call<SolvePair<Unit>>(coeff, rhs);
    } else if (Packed) {
        if (flags & FLAG_UPPER) {
            coeff += HALF_ORDER * HALF_ORDER - 1;
            rhs += (HALF_ORDER - 1) * HALF_ORDER;
            asc_vf_call<SolveRows<ROW_GROUP, Unit, -1, false, HALF_ORDER, HALF_ORDER>>(coeff, rhs, HALF_ORDER, 0,
                                                                                       HALF_ORDER / ROW_GROUP);
        } else {
            asc_vf_call<SolveRows<WIDE_ROW_GROUP, Unit, 1, false, HALF_ORDER, HALF_ORDER>>(coeff, rhs, HALF_ORDER, 0,
                                                                                           HALF_ORDER / WIDE_ROW_GROUP);
        }
    } else if (flags & FLAG_UPPER) {
        coeff += order * order - 1;
        rhs += (order - 1) * VECTOR_LANES;
        if (order == FULL_ORDER) {
            asc_vf_call<SolveRows<ROW_GROUP, Unit, -1, false, FULL_ORDER>>(coeff, rhs, FULL_ORDER, 0,
                                                                           FULL_ORDER / ROW_GROUP);
        } else if (order == HALF_ORDER) {
            asc_vf_call<SolveRows<ROW_GROUP, Unit, -1, false, HALF_ORDER>>(coeff, rhs, HALF_ORDER, 0,
                                                                           HALF_ORDER / ROW_GROUP);
        } else {
            asc_vf_call<SolveRows<ROW_GROUP, Unit, -1, false>>(coeff, rhs, order, 0, order / ROW_GROUP);
        }
    } else if (order == PAIR_ORDER) {
        asc_vf_call<SolveRows<ROW_GROUP, Unit, 1, false, PAIR_ORDER>>(coeff, rhs, PAIR_ORDER, 0,
                                                                      PAIR_ORDER / ROW_GROUP);
    } else if (order == HALF_ORDER) {
        asc_vf_call<SolveRows<WIDE_ROW_GROUP, Unit, 1, false, HALF_ORDER>>(coeff, rhs, HALF_ORDER, 0,
                                                                           HALF_ORDER / WIDE_ROW_GROUP);
    } else if (order == MAX_DENSE_ORDER && Unit) {
        // The unit-lower first row is already solved. The second row
        // leaves exactly fourteen nine-row groups.
        constexpr int leadingRows = MAX_DENSE_ORDER % UNIT_ROW_GROUP;
        asc_vf_call<SolveRows<1, true, 1, false>>(coeff + MAX_DENSE_ORDER, rhs, MAX_DENSE_ORDER, 1, 1);
        asc_vf_call<SolveRows<UNIT_ROW_GROUP, true, 1, false>>(coeff + leadingRows * MAX_DENSE_ORDER, rhs,
                                                               MAX_DENSE_ORDER, leadingRows,
                                                               (MAX_DENSE_ORDER - leadingRows) / UNIT_ROW_GROUP);
    } else if (order == FULL_ORDER) {
        constexpr int rows = Unit ? WIDE_ROW_GROUP : ROW_GROUP;
        asc_vf_call<SolveRows<rows, Unit, 1, false, FULL_ORDER>>(coeff, rhs, FULL_ORDER, 0, FULL_ORDER / rows);
    } else {
        asc_vf_call<SolveRows<ROW_GROUP, Unit, 1, false>>(coeff, rhs, order, 0, order / ROW_GROUP);
    }
}

// Coefficient matrices up to order 128 fit twice
// in UB with their 64-column RHS panels. BF16 slots share an FP32 work tile.
template <typename T, bool SingleWave, int FixedOrder = 0, int FixedWidth = 0, int Mode = -1,
          typename Descriptor = TriangularSolveDenseData>
__aicore__ inline void RunDense(GM_ADDR matrix, GM_ADDR right, GM_ADDR result, GM_ADDR copy,
                                const __gm__ Descriptor* data)
{
    constexpr bool indexed = IsSameType<Descriptor, TriangularSolveTilingData>::value;
    constexpr bool fixed = FixedOrder != 0;
    static_assert(!fixed || SingleWave);
    static_assert(Mode < 0 || fixed);
    static_assert(!indexed || !SingleWave);
    static_assert(fixed == (FixedWidth != 0));
    constexpr bool packed = FixedOrder == HALF_ORDER && FixedWidth == HALF_ORDER;
    constexpr bool convert = sizeof(T) == sizeof(uint16_t);
    const int32_t order = fixed ? FixedOrder : data->order;
    const int32_t width = fixed ? FixedWidth : data->width;
    const int64_t tasks = SingleWave ? 0 : data->tasks;
    int32_t flags = fixed ? (FixedOrder == PAIR_ORDER ? FLAG_PAIRED : 0) : data->flags;
    constexpr int32_t alignment = DATA_BLOCK_BYTES / sizeof(T);
    constexpr int32_t capacity = MAX_DENSE_ORDER * (MAX_DENSE_ORDER + VECTOR_LANES);
    LocalTensor<float> storage(TPosition::VECCALC, 0, DENSE_SLOTS * capacity);
    auto pool = storage.ReinterpretCast<T>();
    GlobalTensor<T> a;
    GlobalTensor<T> b;
    GlobalTensor<T> x;
    GlobalTensor<T> m;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(matrix));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(right));
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(result));
    const bool paired = (flags & FLAG_PAIRED) != 0;
    const bool contiguous = packed || paired || width == VECTOR_LANES;
    // Keep the GM matrix stride exact. Only the start of the RHS in UB
    // needs padding, since coefficient broadcasts use scalar addresses.
    const int32_t matrixSize = paired ? PAIR_SIZE * PAIR_ORDER * PAIR_ORDER : order * order;
    const int32_t aSize = (matrixSize + alignment - 1) / alignment * alignment;
    const int32_t bSize = (packed || paired) ? aSize : order * VECTOR_LANES;
    const int64_t stride = paired ? aSize : static_cast<int64_t>(order) * width;
    const int32_t panels = 1 + (width - 1) / VECTOR_LANES;
    const int32_t shift = width > VECTOR_LANES ? 1 : 0;
    const int64_t step = GetBlockNum();
    // The single-wave key launches exactly one block per job. Otherwise
    // MTE2 may fill the other slot while V and MTE3 finish this one.
    int32_t slot = 0;
    for (int64_t job = GetBlockIdx(); SingleWave || job < tasks; job += step) {
        // Compact descriptors cover one or two panels with linear or
        // shared batch strides. Only the full descriptor needs division.
        const int64_t batch = indexed ? job / panels : job >> shift;
        const int32_t col = (indexed ? job % panels : job & shift) * VECTOR_LANES;
        int64_t aBatch = batch;
        int64_t bBatch = batch;
        if constexpr (indexed) {
            aBatch = InputBatch(batch, flags >> EXPAND_A, data->batchDims);
            bBatch = InputBatch(batch, flags >> EXPAND_B, data->batchDims);
        }
        const int32_t count = width - col < VECTOR_LANES ? width - col : VECTOR_LANES;
        const uint32_t bytes = count * sizeof(T);
        const uint32_t gmGap = (width - count) * sizeof(T);
        const uint32_t ubGap = (VECTOR_LANES - count) / alignment;
        const uint16_t n = order;
        const int64_t rhsOffset = (flags & FLAG_SHARED_B) ? col : bBatch * stride + col;
        auto tile = pool[slot * capacity];
        const MutexID workId = static_cast<MutexID>(slot);
        const MutexID copyId = static_cast<MutexID>(DENSE_SLOTS + slot);
        const int64_t matrixOffset = (flags & FLAG_SHARED_A) ? 0 : aBatch * matrixSize;
        const auto matrixTransfer = LinearTransfer<T>(matrixSize);
        const auto rhsTransfer = contiguous ? LinearTransfer<T>(bSize) : DataCopyExtParams{n, bytes, gmGap, ubGap, 0};
        if (!contiguous) {
            ClearPanelGaps(tile[aSize], bSize, ubGap, workId);
        }
        // Fixed jobs can submit both transfers before loading the solve flags.
        const bool signalCopy = fixed || ((flags & FLAG_COPY) && col == 0);
        if (signalCopy) {
            Mutex::Lock<PIPE_MTE2>(copyId);
        }
        Mutex::Lock<PIPE_MTE2>(workId);
        DataCopyPad(tile, a[matrixOffset], matrixTransfer, BlockPadding<T>(matrixSize));
        if (signalCopy) {
            Mutex::Unlock<PIPE_MTE2>(copyId);
        }
        DataCopyPad(tile[aSize], b[rhsOffset], rhsTransfer, BlockPadding<T>(contiguous ? bSize : count));
        Mutex::Unlock<PIPE_MTE2>(workId);
        if constexpr (Mode >= 0) {
            flags |= FLAG_COPY | Mode;
        } else if constexpr (fixed) {
            // Keep the scalar GM load after the two DMA submissions.
            const volatile __gm__ TriangularSolveDenseData* descriptor = data;
            flags |= descriptor->flags & (FLAG_COPY | FLAG_UPPER | FLAG_UNITRIANGULAR);
        }
        const bool save = (flags & FLAG_COPY) && col == 0;
        if (save) {
            m.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(copy));
            Mutex::Lock<PIPE_MTE3>(copyId);
            DataCopyPad(m[batch * matrixSize], tile, matrixTransfer);
            Mutex::Unlock<PIPE_MTE3>(copyId);
        }
        auto coeff = storage[convert ? capacity : slot * capacity];
        auto rhs = coeff[aSize];
        Mutex::Lock<PIPE_V>(workId);
        if constexpr (convert) {
            Cast(coeff, tile, RoundMode::CAST_NONE, aSize + bSize);
            PipeBarrier<PIPE_V>();
        }
        if constexpr (packed) {
            // The packed 32-column solve loads a full 64-lane vector for its
            // final 32-column row. Keep the guard lanes initialized for both
            // FLOAT and BF16 conversion paths.
            AscendC::Duplicate(rhs[bSize], 0.0f, static_cast<int32_t>(HALF_ORDER));
            PipeBarrier<PIPE_V>();
        }
        if (flags & FLAG_UNITRIANGULAR) {
            SolveDense<true, packed>(coeff, rhs, order, flags, paired);
        } else {
            SolveDense<false, packed>(coeff, rhs, order, flags, paired);
        }
        if constexpr (convert) {
            PipeBarrier<PIPE_V>();
            Cast(tile[aSize], rhs, RoundMode::CAST_RINT, bSize);
            PipeBarrier<PIPE_V>();
        }
        Mutex::Unlock<PIPE_V>(workId);
        Mutex::Lock<PIPE_MTE3>(workId);
        if (contiguous) {
            DataCopyPad(x[batch * stride], tile[aSize], rhsTransfer);
        } else {
            DataCopyPad(x[batch * stride + col], tile[aSize], DataCopyExtParams{n, bytes, ubGap, gmGap, 0});
        }
        Mutex::Unlock<PIPE_MTE3>(workId);
        if constexpr (SingleWave) {
            break;
        }
        slot = (slot + 1) % DENSE_SLOTS;
    }
}

// Keep all 64 RHS columns in UB and stream rows of A (columns for
// transpose). Through order 384 reserve 16K elements for coefficients and
// 24K for the RHS. Above that, use 8K and 32K. Even with BF16 staging
// the 40K elements require at most 240 KiB.
template <typename T>
__aicore__ inline void RunPanelSolve(GM_ADDR matrix, GM_ADDR right, GM_ADDR result, GM_ADDR copy, int32_t order,
                                     int64_t width, int64_t tasks, int32_t flags, const __gm__ int64_t* dims)
{
    constexpr int32_t capacity = PANEL_CAPACITY;
    const int32_t coeffCapacity = order <= MEDIUM_SLAB_LIMIT ? LARGE_COEFF_CAPACITY : SMALL_COEFF_CAPACITY;
    constexpr int32_t alignment = DATA_BLOCK_BYTES / sizeof(T);
    constexpr bool convert = sizeof(T) == sizeof(uint16_t);
    constexpr int32_t floatToElemRatio = static_cast<int32_t>(sizeof(float) / sizeof(T));
    constexpr int32_t words = capacity + (convert ? capacity / floatToElemRatio : 0);
    LocalTensor<float> coeff(TPosition::VECCALC, 0, words);
    auto rhs = coeff[coeffCapacity];
    auto raw = coeff.ReinterpretCast<T>();
    auto a = raw[convert ? floatToElemRatio * capacity : 0];
    auto b = a[coeffCapacity];
    GlobalTensor<T> coeffGm;
    GlobalTensor<T> rhsGm;
    GlobalTensor<T> outGm;
    GlobalTensor<T> matrixOut;
    coeffGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(matrix));
    rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(right));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(result));
    if (flags & FLAG_COPY) {
        matrixOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(copy));
    }
    const bool trans = (flags & FLAG_TRANSPOSE) != 0;
    const bool reverse = ((flags & FLAG_UPPER) != 0) != trans;
    const int32_t slab = order <= LARGE_SLAB_LIMIT ? LARGE_SLAB_ROWS :
                                                     (order <= MEDIUM_SLAB_LIMIT ? MEDIUM_SLAB_ROWS : SMALL_SLAB_ROWS);
    const int64_t panels = (width - 1) / VECTOR_LANES + 1;
    const MutexID workId = static_cast<MutexID>(0);
    const MutexID copyId = static_cast<MutexID>(1);
    for (int64_t job = GetBlockIdx(); job < tasks; job += GetBlockNum()) {
        const int64_t batch = job / panels;
        const int64_t col = (job % panels) * VECTOR_LANES;
        const bool saveMatrix = (flags & FLAG_COPY) && col == 0;
        const int32_t count = width - col < VECTOR_LANES ? width - col : VECTOR_LANES;
        const int64_t base = batch * order * width + col;
        const uint32_t gmGap = (width - count) * sizeof(T);
        const uint32_t ubGap = (VECTOR_LANES - count) / alignment;
        const uint32_t bytes = count * sizeof(T);
        const uint16_t n = static_cast<uint16_t>(order);
        const int64_t aBatch = (flags & FLAG_SHARED_A) ? 0 : InputBatch(batch, flags >> EXPAND_A, dims);
        const int64_t bBatch = (flags & FLAG_SHARED_B) ? 0 : InputBatch(batch, flags >> EXPAND_B, dims);
        ClearPanelGaps(b, order * VECTOR_LANES, ubGap, workId);
        Mutex::Lock<PIPE_MTE2>(workId);
        DataCopyPad(b, rhsGm[bBatch * order * width + col], DataCopyExtParams{n, bytes, gmGap, ubGap, 0},
                    BlockPadding<T>(count));
        Mutex::Unlock<PIPE_MTE2>(workId);
        for (int32_t start = 0; start < order; start += slab) {
            const int32_t rows = order - start < slab ? order - start : slab;
            const int32_t first = reverse ? order - start - rows : start;
            const int32_t cols = trans ? rows : order;
            const int32_t pitch = (cols + alignment - 1) / alignment * alignment;
            const uint16_t blocks = trans ? order : rows;
            const int64_t slabOffset = trans ? first : first * order;
            const int64_t offset = batch * order * order + slabOffset;
            const int64_t coeffOffset = aBatch * order * order + slabOffset;
            DataCopyExtParams load{blocks, static_cast<uint32_t>(cols * sizeof(T)),
                                   static_cast<uint32_t>((order - cols) * sizeof(T)), 0, 0};
            if (saveMatrix) {
                Mutex::Lock<PIPE_MTE2>(copyId);
            }
            Mutex::Lock<PIPE_MTE2>(workId);
            DataCopyPad(a, coeffGm[coeffOffset], load, BlockPadding<T>(cols));
            if (saveMatrix) {
                Mutex::Unlock<PIPE_MTE2>(copyId);
            }
            Mutex::Unlock<PIPE_MTE2>(workId);
            // The first RHS panel copies the untouched coefficient slab while V solves it.
            if (saveMatrix) {
                Mutex::Lock<PIPE_MTE3>(copyId);
                DataCopyPad(matrixOut[offset], a, DataCopyExtParams{blocks, load.blockLen, 0, load.srcStride, 0});
                Mutex::Unlock<PIPE_MTE3>(copyId);
            }
            Mutex::Lock<PIPE_V>(workId);
            if constexpr (convert) {
                if (start == 0) {
                    Cast(rhs, b, RoundMode::CAST_NONE, order * VECTOR_LANES);
                }
                Cast(coeff, a, RoundMode::CAST_NONE, blocks * pitch);
                PipeBarrier<PIPE_V>();
            }
            if (flags & FLAG_UNITRIANGULAR) {
                SolveSlab<true>(coeff, rhs, order, start, rows, pitch, trans, reverse);
            } else {
                SolveSlab<false>(coeff, rhs, order, start, rows, pitch, trans, reverse);
            }
            if constexpr (convert) {
                if (start + rows == order) {
                    PipeBarrier<PIPE_V>();
                    Cast(b, rhs, RoundMode::CAST_RINT, order * VECTOR_LANES);
                }
            }
            Mutex::Unlock<PIPE_V>(workId);
        }
        Mutex::Lock<PIPE_MTE3>(workId);
        DataCopyPad(outGm[base], b, DataCopyExtParams{n, bytes, ubGap, gmGap, 0});
        Mutex::Unlock<PIPE_MTE3>(workId);
    }
}
} // namespace NsTriangularSolve
#endif
