/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "triangular_solve_tiling_key.h"
#include "triangular_solve_tiling_data.h"

using namespace AscendC;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace NsTriangularSolve {
constexpr int32_t DATA_BLOCK_BYTES = Ops::Base::GetUbBlockSize();
constexpr int32_t PANEL_HALVES = PANEL_WIDTH / VECTOR_LANES;
constexpr int32_t ROW_GROUP = 4;
constexpr int32_t FULL_ROW_GROUP = 6;
constexpr int32_t CACHE_PHASE_STEP = 3;
constexpr int32_t CACHE_PHASE_MASK = 15;
constexpr int32_t CACHE_SHARE_NUMERATOR = 5;
constexpr int32_t CACHE_SHARE_DENOMINATOR = 8;
constexpr int32_t LIGHT_CACHE_PHASES = 11;
constexpr int32_t HEAVY_CACHE_PHASES = 6;

__aicore__ inline int64_t InputBatch(int64_t batch, int32_t mask, const __gm__ int64_t* dims)
{
    mask &= (1 << MAX_BATCH_DIMS) - 1;
    if (mask == 0) {
        return batch;
    }
    int64_t offset = 0;
    int64_t stride = 1;
    for (int32_t axis = 0; axis < MAX_BATCH_DIMS && batch > 0; ++axis) {
        const int64_t size = dims[axis];
        if ((mask & (1 << axis)) == 0) {
            offset += (batch % size) * stride;
            stride *= size;
        }
        batch /= size;
    }
    return offset;
}

template <int Pivot, int Rows, bool Unit, int Direction, bool Transpose, bool Raw, typename Registers>
__simd_callee__ inline void ApplyFullPivot(Registers& acc, AscendC::MicroAPI::MaskReg& mask, __ubuf__ float* right,
                                           __ubuf__ float* triangle, uint16_t row)
{
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;
    constexpr int rhsStride = Direction * PANEL_WIDTH;
    constexpr int rowStride = Transpose ? 1 : FULL_ORDER;
    constexpr int colStride = Transpose ? FULL_ORDER : 1;
    if constexpr (!Unit) {
        Vec diag;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(diag, triangle + (row + Pivot) * (rowStride + colStride));
        Reg::Muls(diag, diag, -1.0f, mask);
        Reg::Div(acc[Pivot][0], acc[Pivot][0], diag, mask);
        Reg::Div(acc[Pivot][1], acc[Pivot][1], diag, mask);
    }
#pragma unroll
    for (int j = 0; j < PANEL_HALVES; ++j) {
        Reg::DataCopy(right + (row + Pivot) * rhsStride + j * VECTOR_LANES, acc[Pivot][j], mask);
    }
#pragma unroll
    for (int r = Pivot + 1; r < Rows; ++r) {
        Vec scale;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale,
                                                          triangle + (row + r) * rowStride + (row + Pivot) * colStride);
        if constexpr (Raw) {
            Reg::Muls(scale, scale, -1.0f, mask);
        }
        Reg::MulAddDst(acc[r][0], acc[Pivot][0], scale, mask);
        Reg::MulAddDst(acc[r][1], acc[Pivot][1], scale, mask);
    }
    if constexpr (Pivot + 1 < Rows) {
        ApplyFullPivot<Pivot + 1, Rows, Unit, Direction, Transpose, Raw>(acc, mask, right, triangle, row);
    }
}

// Reuse each broadcast across both halves of the panel and keep the
// dependent rows in registers until all earlier pivots have been applied.
template <int Rows, int First, int Limit, bool Unit, int Direction, bool Transpose, bool Raw = false>
__simd_callee__ inline void SolveGroup(__ubuf__ float* right, __ubuf__ float* triangle)
{
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;
    Reg::MaskReg mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    constexpr int rhsStride = Direction * PANEL_WIDTH;
    constexpr int rowStride = Transpose ? 1 : FULL_ORDER;
    constexpr int colStride = Transpose ? FULL_ORDER : 1;
    static_assert((Limit - First) % Rows == 0);
    static_assert(!Raw || (Unit && First == 0 && Limit == Rows && Direction == 1 && !Transpose));
    for (uint16_t row = First; row < Limit; row += Rows) {
        Vec acc[Rows][PANEL_HALVES];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
#pragma unroll
            for (int j = 0; j < PANEL_HALVES; ++j) {
                Reg::DataCopy(acc[r][j], right + (row + r) * rhsStride + j * VECTOR_LANES);
            }
        }
        // The new RHS rows are independent. Fence only before reading
        // the negated triangle and the previous groups' solved rows.
        if constexpr (!Raw) {
            Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        }
        for (uint16_t prev = 0; prev < row; ++prev) {
            Vec x0;
            Vec x1;
            Reg::DataCopy(x0, right + prev * rhsStride);
            Reg::DataCopy(x1, right + prev * rhsStride + VECTOR_LANES);
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                Vec scale;
                Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(scale,
                                                                  triangle + (row + r) * rowStride + prev * colStride);
                Reg::MulAddDst(acc[r][0], x0, scale, mask);
                Reg::MulAddDst(acc[r][1], x1, scale, mask);
            }
        }
        ApplyFullPivot<0, Rows, Unit, Direction, Transpose, Raw>(acc, mask, right, triangle, row);
    }
}

template <bool Unit, int Direction, bool Transpose>
__simd_vf__ inline void SolveFullPanel(__ubuf__ float* matrix, __ubuf__ float* right, __ubuf__ float* triangle)
{
    namespace Reg = AscendC::MicroAPI;
    using Vec = Reg::RegTensor<float>;
    Reg::MaskReg mask = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    // Mirror both coefficient axes for reverse substitution. All pivot
    // broadcasts then use forward offsets into the negated matrix.
    Reg::RegTensor<uint32_t> reverse;
    if constexpr (Direction < 0) {
        Reg::RegTensor<int32_t> lanes;
        Reg::RegTensor<int32_t> last;
        Reg::Arange(lanes, 0);
        Reg::Duplicate(last, FULL_ORDER - 1, mask);
        Reg::Sub(reinterpret_cast<Reg::RegTensor<int32_t>&>(reverse), last, lanes, mask);
    }
    // The opening group of a unit lower solve reads the input directly.
    // It has no previous pivots and need not wait for the scratch stores.
    constexpr bool directStart = Unit && Direction == 1 && !Transpose;
    constexpr uint16_t rowsPerStep = 2;
    static_assert(FULL_ORDER % rowsPerStep == 0 && ROW_GROUP % rowsPerStep == 0);
    for (uint16_t base = directStart ? ROW_GROUP : 0; base < FULL_ORDER; base += rowsPerStep) {
#pragma unroll
        for (int offset = 0; offset < rowsPerStep; ++offset) {
            const uint16_t i = base + offset;
            Vec coeff;
            if constexpr (Direction < 0) {
                Vec row;
                Reg::DataCopy(row, matrix + i * VECTOR_LANES);
                Reg::Gather(coeff, row, reverse);
            } else {
                Reg::DataCopy(coeff, matrix + i * VECTOR_LANES);
            }
            Reg::Muls(coeff, coeff, -1.0f, mask);
            Reg::DataCopy(triangle + (Direction < 0 ? FULL_ORDER - 1 - i : i) * FULL_ORDER, coeff, mask);
        }
    }
    if constexpr (Direction < 0) {
        right += (FULL_ORDER - 1) * PANEL_WIDTH;
    }
    // Four initial pivots leave ten complete six-row groups.
    if constexpr (directStart) {
        SolveGroup<ROW_GROUP, 0, ROW_GROUP, Unit, Direction, Transpose, true>(right, matrix);
    } else {
        SolveGroup<ROW_GROUP, 0, ROW_GROUP, Unit, Direction, Transpose>(right, triangle);
    }
    SolveGroup<FULL_ROW_GROUP, ROW_GROUP, FULL_ORDER, Unit, Direction, Transpose>(right, triangle);
}

template <bool Unit, bool General>
__aicore__ inline void SolvePanel(__ubuf__ float* matrix, __ubuf__ float* right, __ubuf__ float* triangle,
                                  int32_t flags)
{
    if constexpr (!General) {
        asc_vf_call<SolveFullPanel<Unit, 1, false>>(matrix, right, triangle);
    } else if (flags & FLAG_TRANSPOSE) {
        if (flags & FLAG_UPPER) {
            asc_vf_call<SolveFullPanel<Unit, 1, true>>(matrix, right, triangle);
        } else {
            asc_vf_call<SolveFullPanel<Unit, -1, true>>(matrix, right, triangle);
        }
    } else if (flags & FLAG_UPPER) {
        asc_vf_call<SolveFullPanel<Unit, -1, false>>(matrix, right, triangle);
    } else {
        asc_vf_call<SolveFullPanel<Unit, 1, false>>(matrix, right, triangle);
    }
}

#include "arch35/triangular_solve_panel_io.h"

// In-place RHS substitution keeps the matrix intact. Four slots let MTE2
// fetch ahead while MTE3 drains the preceding result. For streams
// larger than L2, queue each load next to its solve so MTE3 has more
// time to release each slot before the next reuse.
template <typename T, bool General, bool Strided = false>
__aicore__ inline void RunFullPanels(GM_ADDR coeff, GM_ADDR values, GM_ADDR dest, GM_ADDR copy, int64_t batches,
                                     int32_t flags, uint64_t cacheBudget, const __gm__ int64_t* dims,
                                     int64_t width = PANEL_WIDTH)
{
    constexpr int matrixSize = FULL_ORDER * FULL_ORDER;
    constexpr int rhsSize = FULL_ORDER * PANEL_WIDTH;
    static_assert(!Strided || General);
    const int64_t panels = Strided ? (width + PANEL_WIDTH - 1) / PANEL_WIDTH : 1;
    const int64_t tasks = batches * panels;
    const int64_t rhsElements = Strided ? width * FULL_ORDER : rhsSize;
    const int64_t matrixStride = General && (flags & FLAG_SHARED_A) ? 0 : matrixSize;
    const int64_t rhsStride = General && (flags & FLAG_SHARED_B) ? 0 : rhsElements;
    constexpr int slotBytes = (matrixSize + rhsSize) * sizeof(T);
    GlobalTensor<T> matrix;
    GlobalTensor<T> rhs;
    GlobalTensor<T> out;
    GlobalTensor<T> original;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(coeff));
    rhs.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(values));
    out.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dest));
    if (copy != nullptr) {
        original.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(copy));
    }
    // Preserve locality of the smaller matrix output, limiting its L2
    // footprint when the combined input stream exceeds the cache budget.
    const uint64_t matrixBytes = batches * matrixSize * sizeof(T);
    const bool stream = cacheBudget != 0 && matrixBytes + batches * rhsElements * sizeof(T) > cacheBudget;
    const bool bypass = stream && matrixBytes > cacheBudget;
    const bool stripe = stream && !bypass;
    if (stream) {
        out.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        if (copy != nullptr && !stripe) {
            original.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        if (matrixStride != 0) {
            matrix.SetL2CacheHint(matrixBytes <= cacheBudget ? CacheMode::CACHE_MODE_PERSISTENT :
                                                               CacheMode::CACHE_MODE_DISABLE);
        }
        if (rhsStride != 0) {
            rhs.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
    }
    // Four slots and a negated FP32 triangle. BF16 also uses a shared
    // conversion tile for the current matrix and RHS.
    constexpr bool convert = sizeof(T) == sizeof(uint16_t);
    constexpr int slots = 4;
    // Mix short and long read queues on alternating streams. No
    // prefetch is needed for a single wave.
    const int64_t cores = GetBlockNum();
    const int64_t core = GetBlockIdx();
    constexpr int prefetchDepth = 2;
    const int ahead = tasks <= cores ? 0 : (bypass ? (core & 1) : prefetchDepth);
    constexpr int elements = matrixSize + rhsSize;
    constexpr int poolWords = slots * slotBytes / sizeof(float);
    constexpr int words = poolWords + matrixSize + (convert ? elements : 0);
    LocalTensor<float> buf(TPosition::VECCALC, 0, words);
    auto pool = buf.ReinterpretCast<T>();
    auto temp = buf[poolWords];
    auto scratch = reinterpret_cast<__ubuf__ float*>(temp.GetPhyAddr());
    const int64_t first = core * tasks / cores;
    const int64_t count = (core + 1) * tasks / cores - first;
    // Alternate adjacent streaming cores' traversal direction to offset
    // concurrent accesses to the same memory partitions.
    const bool backwards = !General && bypass && (core & 1);
    // Vary the first transfer within each pair of forward and reverse
    // streams so the two inputs do not issue in lockstep.
    constexpr int rhsFirstBit = 2;
    const bool rhsFirst = !General && bypass && (core & rhsFirstBit);
    const int64_t begin = backwards ? first + count - 1 : first;
    const int64_t step = backwards ? -1 : 1;
    const auto matrixTransfer = LinearTransfer<T>(matrixSize);
    const auto rhsTransfer = LinearTransfer<T>(rhsSize);
    const DataCopyPadExtParams<T> aligned{false, 0, 0, 0};
    for (int64_t i = 0; i < count + ahead; ++i) {
        if (i < count) {
            const auto slot = static_cast<int32_t>(i % slots);
            const int64_t job = begin + step * i;
            const MutexID workId = static_cast<MutexID>(slot);
            const MutexID copyId = static_cast<MutexID>(slots + slot);
            auto in = pool[slot * elements];
            const int64_t batch = job / panels;
            const int64_t col = (job % panels) * PANEL_WIDTH;
            const int64_t aBatch = General ? InputBatch(batch, flags >> EXPAND_A, dims) : batch;
            const int64_t bBatch = General ? InputBatch(batch, flags >> EXPAND_B, dims) : batch;
            const bool save = copy != nullptr && col == 0;
            if constexpr (Strided) {
                const auto transfer = PanelTransfer<T, false>(width, col);
                ClearPanelGaps(in[matrixSize], rhsSize, transfer.dstStride, workId);
            }
            // Separate the matrix reader from the solve. MTE3 finishes both
            // stores before the work slot can be loaded on the next turn.
            if (save) {
                Mutex::Lock<PIPE_MTE2>(copyId);
            }
            Mutex::Lock<PIPE_MTE2>(workId);
            if (rhsFirst) {
                DataCopyPad(in[matrixSize], rhs[bBatch * rhsStride], rhsTransfer, aligned);
            }
            DataCopyPad(in, matrix[aBatch * matrixStride], matrixTransfer, aligned);
            if (save) {
                Mutex::Unlock<PIPE_MTE2>(copyId);
            }
            if constexpr (Strided) {
                const auto transfer = PanelTransfer<T, false>(width, col);
                DataCopyPad(in[matrixSize], rhs[bBatch * rhsStride + col], transfer,
                            BlockPadding<T>(transfer.blockLen / sizeof(T)));
            } else if (!rhsFirst) {
                DataCopyPad(in[matrixSize], rhs[bBatch * rhsStride], rhsTransfer, aligned);
            }
            Mutex::Unlock<PIPE_MTE2>(workId);
        }
        if (i >= ahead) {
            const auto slot = static_cast<int32_t>((i - ahead) % slots);
            const int64_t job = begin + step * (i - ahead);
            const MutexID workId = static_cast<MutexID>(slot);
            const MutexID copyId = static_cast<MutexID>(slots + slot);
            auto panel = pool[slot * elements];
            auto src = reinterpret_cast<__ubuf__ float*>(panel.GetPhyAddr());
            const int64_t batch = job / panels;
            const int64_t col = (job % panels) * PANEL_WIDTH;
            if (copy != nullptr && col == 0) {
                if (stripe) {
                    // Spread writes across the cores. Above the target cache share, keep
                    // more of the cache available for coefficient reads.
                    const int64_t phase = (i - ahead + core * CACHE_PHASE_STEP) & CACHE_PHASE_MASK;
                    const bool cached = phase <
                                        (matrixBytes <= cacheBudget / CACHE_SHARE_DENOMINATOR * CACHE_SHARE_NUMERATOR ?
                                             LIGHT_CACHE_PHASES :
                                             HEAVY_CACHE_PHASES);
                    original.SetL2CacheHint(cached ? CacheMode::CACHE_MODE_NORMAL : CacheMode::CACHE_MODE_DISABLE);
                }
                Mutex::Lock<PIPE_MTE3>(copyId);
                DataCopyPad(original[batch * matrixSize], panel, matrixTransfer);
                Mutex::Unlock<PIPE_MTE3>(copyId);
            }
            Mutex::Lock<PIPE_V>(workId);
            if constexpr (convert) {
                Cast(temp[matrixSize], panel, RoundMode::CAST_NONE, elements);
                PipeBarrier<PIPE_V>();
                src = scratch + matrixSize;
            }
            if (flags & FLAG_UNITRIANGULAR) {
                SolvePanel<true, General>(src, src + matrixSize, scratch, flags);
            } else {
                SolvePanel<false, General>(src, src + matrixSize, scratch, flags);
            }
            if constexpr (convert) {
                PipeBarrier<PIPE_V>();
                Cast(panel[matrixSize], temp[PANEL_HALVES * matrixSize], RoundMode::CAST_RINT, rhsSize);
                PipeBarrier<PIPE_V>();
            }
            Mutex::Unlock<PIPE_V>(workId);
            Mutex::Lock<PIPE_MTE3>(workId);
            if constexpr (Strided) {
                DataCopyPad(out[batch * rhsElements + col], panel[matrixSize], PanelTransfer<T, true>(width, col));
            } else {
                DataCopyPad(out[job * rhsSize], panel[matrixSize], rhsTransfer);
            }
            Mutex::Unlock<PIPE_MTE3>(workId);
        }
    }
}

// Empty RHS inputs can reach the stream key in either storage type.
template <typename T>
__aicore__ inline void CopyMatrixOnly(GM_ADDR matrix, GM_ADDR copy, int64_t order, int64_t batches, int32_t flags,
                                      const __gm__ int64_t* dims)
{
    if ((flags & FLAG_COPY) == 0 || batches <= 0 || order <= 0) {
        return;
    }
    GlobalTensor<T> coeffGm;
    GlobalTensor<T> matrixOut;
    coeffGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(matrix));
    matrixOut.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(copy));
    LocalTensor<T> current(TPosition::VECCALC, 0, VECTOR_LANES);
    const MutexID rowId = static_cast<MutexID>(0);
    const int64_t matrixSize = order * order;
    for (int64_t batch = GetBlockIdx(); batch < batches; batch += GetBlockNum()) {
        const int64_t aBatch = (flags & FLAG_SHARED_A) ? 0 : InputBatch(batch, flags >> EXPAND_A, dims);
        for (int64_t offset = 0; offset < matrixSize; offset += VECTOR_LANES) {
            const int64_t remaining = matrixSize - offset;
            const auto chunk = LinearTransfer<T>(remaining < VECTOR_LANES ? remaining : VECTOR_LANES);
            Mutex::Lock<PIPE_MTE2>(rowId);
            DataCopyPad(current, coeffGm[aBatch * matrixSize + offset], chunk, DataCopyPadExtParams<T>{false, 0, 0, 0});
            Mutex::Unlock<PIPE_MTE2>(rowId);
            Mutex::Lock<PIPE_MTE3>(rowId);
            DataCopyPad(matrixOut[batch * matrixSize + offset], current, chunk);
            Mutex::Unlock<PIPE_MTE3>(rowId);
        }
    }
}

__aicore__ inline void RunStreamSolve(GM_ADDR matrix, GM_ADDR right, GM_ADDR result, GM_ADDR copy, int64_t order,
                                      int64_t width, int64_t tasks, int32_t flags, const __gm__ int64_t* dims)
{
    GlobalTensor<float> coeffGm;
    GlobalTensor<float> rhsGm;
    GlobalTensor<float> outGm;
    coeffGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
    rhsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
    outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));

    GlobalTensor<float> matrixOut;
    if (flags & FLAG_COPY) {
        matrixOut.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(copy));
    }
    constexpr int32_t bufferCount = 3;
    const MutexID rowId = static_cast<MutexID>(0);
    LocalTensor<float> current(TPosition::VECCALC, 0, bufferCount * VECTOR_LANES);
    auto solvedBuf = current[VECTOR_LANES];
    auto product = current[PANEL_HALVES * VECTOR_LANES];

    const bool upper = (flags & FLAG_UPPER) != 0;
    const bool trans = (flags & FLAG_TRANSPOSE) != 0;
    const bool unit = (flags & FLAG_UNITRIANGULAR) != 0;
    const bool effUpper = (upper != trans);
    const int64_t direction = effUpper ? -1 : 1;
    const int64_t first = effUpper ? (order - 1) : 0;
    const int64_t aRowStride = trans ? 1 : order;
    const int64_t aColStride = trans ? order : 1;
    const int64_t panels = 1 + (width - 1) / VECTOR_LANES;

    for (int64_t task = GetBlockIdx(); task < tasks; task += GetBlockNum()) {
        const int64_t batch = task / panels;
        const int64_t col = (task % panels) * VECTOR_LANES;
        const int32_t count = (width - col < VECTOR_LANES) ? static_cast<int32_t>(width - col) : VECTOR_LANES;
        const int64_t aBatch = (flags & FLAG_SHARED_A) ? 0 : InputBatch(batch, flags >> EXPAND_A, dims);
        const int64_t bBatch = (flags & FLAG_SHARED_B) ? 0 : InputBatch(batch, flags >> EXPAND_B, dims);
        const int64_t aBase = aBatch * order * order;
        const int64_t bBase = bBatch * order * width + col;
        const int64_t xBase = batch * order * width + col;
        // Direct tiling calls can request the original matrix even for streamed solves.
        if ((flags & FLAG_COPY) && col == 0) {
            for (int64_t offset = 0; offset < order * order; offset += VECTOR_LANES) {
                const int64_t remaining = order * order - offset;
                const auto chunk = LinearTransfer<float>(remaining < VECTOR_LANES ? remaining : VECTOR_LANES);
                Mutex::Lock<PIPE_MTE2>(rowId);
                DataCopyPad(current, coeffGm[aBase + offset], chunk, DataCopyPadExtParams<float>{false, 0, 0, 0});
                Mutex::Unlock<PIPE_MTE2>(rowId);
                Mutex::Lock<PIPE_MTE3>(rowId);
                DataCopyPad(matrixOut[batch * order * order + offset], current, chunk);
                Mutex::Unlock<PIPE_MTE3>(rowId);
            }
        }
        const auto transfer = LinearTransfer<float>(count);
        DataCopyPadExtParams<float> padding{false, 0, 0, 0};

        for (int64_t step = 0; step < order; ++step) {
            const int64_t row = first + direction * step;
            Mutex::Lock<PIPE_MTE2>(rowId);
            DataCopyPad(current, rhsGm[bBase + row * width], transfer, padding);
            Mutex::Unlock<PIPE_MTE2>(rowId);
            for (int64_t prior = 0; prior < step; ++prior) {
                const int64_t prev = first + direction * prior;
                const float factor = coeffGm.GetValue(aBase + row * aRowStride + prev * aColStride);
                Mutex::Lock<PIPE_MTE2>(rowId);
                DataCopyPad(solvedBuf, outGm[xBase + prev * width], transfer, padding);
                Mutex::Unlock<PIPE_MTE2>(rowId);
                Mutex::Lock<PIPE_V>(rowId);
                Muls(product, solvedBuf, factor, count);
                PipeBarrier<PIPE_V>();
                Sub(current, current, product, count);
                PipeBarrier<PIPE_V>();
                Mutex::Unlock<PIPE_V>(rowId);
            }
            if (!unit) {
                const float diag = coeffGm.GetValue(aBase + row * aRowStride + row * aColStride);
                Mutex::Lock<PIPE_V>(rowId);
                Duplicate(product, diag, count);
                PipeBarrier<PIPE_V>();
                Div(current, current, product, count);
                Mutex::Unlock<PIPE_V>(rowId);
            }
            Mutex::Lock<PIPE_MTE3>(rowId);
            DataCopyPad(outGm[xBase + row * width], current, transfer);
            Mutex::Unlock<PIPE_MTE3>(rowId);
        }
    }
}

} // namespace NsTriangularSolve

#include "triangular_solve_panel.h"

template <int Mode>
__global__ __aicore__ void triangular_solve(GM_ADDR a, GM_ADDR b, GM_ADDR x, GM_ADDR m, GM_ADDR workspace,
                                            GM_ADDR tiling)
{
    using namespace NsTriangularSolve;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_NONE_TILING;
    // Register the exact record size for each template-key instantiation while
    // retaining direct GM loads instead of copying tiling data into UB.
    if constexpr (Mode == KEY_DENSE || Mode == KEY_SINGLE_WAVE || Mode == KEY_UNIT_SQUARE64 ||
                  (Mode >= KEY_PAIR16 && Mode <= KEY_UPPER_HALF)) {
        GET_TILING_DATA_PTR_WITH_STRUCT(TriangularSolveDenseData, registeredTilingData, tiling);
        (void)registeredTilingData;
    } else {
        GET_TILING_DATA_PTR_WITH_STRUCT(TriangularSolveTilingData, registeredTilingData, tiling);
        (void)registeredTilingData;
    }
    // Scalar loads avoid staging the tiling record through UB. Only
    // partially broadcast inputs need to read the trailing batch dimensions.
    const auto* dense = reinterpret_cast<const __gm__ TriangularSolveDenseData*>(tiling);
    const auto& data = *reinterpret_cast<const __gm__ TriangularSolveTilingData*>(tiling);
    if constexpr (Mode == KEY_UNIT_SQUARE64) {
        RunDense<DTYPE_A, true, FULL_ORDER, VECTOR_LANES, FLAG_UNITRIANGULAR>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_LOWER_FULL_WAVE) {
        RunFullPanels<DTYPE_A, false>(a, b, x, m, GetBlockNum(), FLAG_COPY, data.l2Size, nullptr);
    } else if constexpr (Mode == KEY_LOWER_PAIR) {
        RunDense<DTYPE_A, true, PAIR_ORDER, PAIR_ORDER, 0>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_UNIT_PAIR) {
        RunDense<DTYPE_A, true, PAIR_ORDER, PAIR_ORDER, FLAG_UNITRIANGULAR>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_UNIT_SQUARE32) {
        RunDense<DTYPE_A, true, HALF_ORDER, HALF_ORDER, FLAG_UNITRIANGULAR>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_LOWER_HALF) {
        RunDense<DTYPE_A, true, HALF_ORDER, VECTOR_LANES, 0>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_UPPER_HALF) {
        RunDense<DTYPE_A, true, HALF_ORDER, VECTOR_LANES, FLAG_UPPER>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_PAIR16) {
        RunDense<DTYPE_A, true, PAIR_ORDER, PAIR_ORDER>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_SQUARE32) {
        RunDense<DTYPE_A, true, HALF_ORDER, HALF_ORDER>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_HALF_PANEL) {
        RunDense<DTYPE_A, true, HALF_ORDER, VECTOR_LANES>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_SQUARE64) {
        RunDense<DTYPE_A, true, FULL_ORDER, VECTOR_LANES>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_DOUBLE_PANEL) {
        RunDense<DTYPE_A, true, FULL_ORDER, PANEL_WIDTH>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_SQUARE128) {
        RunDense<DTYPE_A, true, MAX_DENSE_ORDER, PANEL_WIDTH>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_SINGLE_WAVE) {
        RunDense<DTYPE_A, true>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_DENSE) {
        RunDense<DTYPE_A, false>(a, b, x, m, dense);
    } else if constexpr (Mode == KEY_PANEL) {
        // A complete coefficient tile fits twice, including wide RHS
        // panels and partially broadcast batches with separate input indices.
        if (data.order <= MAX_DENSE_ORDER) {
            RunDense<DTYPE_A, false>(a, b, x, m, &data);
        } else {
            RunPanelSolve<DTYPE_A>(a, b, x, m, data.order, data.width, data.tasks, data.flags, data.batchDims);
        }
    } else if constexpr (Mode == KEY_RESIDENT) {
        RunFullPanels<DTYPE_A, false>(a, b, x, (data.flags & FLAG_COPY) ? m : nullptr, data.batches, data.flags,
                                      data.l2Size, nullptr);
    } else if constexpr (Mode == KEY_GENERAL_PANEL) {
        GM_ADDR copy = (data.flags & FLAG_COPY) ? m : nullptr;
        if (data.width != PANEL_WIDTH) {
            RunFullPanels<DTYPE_A, true, true>(a, b, x, copy, data.batches, data.flags, data.l2Size, data.batchDims,
                                               data.width);
        } else {
            RunFullPanels<DTYPE_A, true>(a, b, x, copy, data.batches, data.flags, data.l2Size, data.batchDims);
        }
    } else if constexpr (Mode == KEY_STREAM) {
        if (data.tasks == 0) {
            CopyMatrixOnly<DTYPE_A>(a, m, data.order, data.batches, data.flags, data.batchDims);
        } else {
            RunStreamSolve(a, b, x, m, data.order, data.width, data.tasks, data.flags, data.batchDims);
        }
    }
}
#endif
