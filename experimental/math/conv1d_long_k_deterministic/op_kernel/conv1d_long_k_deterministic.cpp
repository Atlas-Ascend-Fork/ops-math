/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * Conv1dLongKDeterministic -- a large-reduction 1D convolution as a tap-split
 * Cube GEMM with a bitwise-deterministic accumulation order.
 *
 *   acc[t, co] = sum_{tap=0..k-1} sum_{ci} x[t + tap - pad, ci] * w[tap, ci, co]
 *
 * Output is the **fp32 accumulator** acc[T, C_out]; the caller composes its
 * bias + fp16 (or any) epilogue afterwards.
 *
 * Why Cube (performance): the earlier pure-Vector version did O(K) width-C_out
 * vector ops and was ~16x slower than a GEMM. Here each tap is a full
 * ``[vM, C_in] @ [C_in, C_out]`` Cube GEMM, so the reduction runs on the Cube
 * unit at GEMM throughput.
 *
 * Why deterministic: K = taps*C_in is reduced as ``taps`` GEMMs evaluated in a
 * **fixed tap order**, each accumulating into the same fp32 accumulator;
 * rows are partitioned across cores so each output (row, col) has exactly one
 * writer. The fp32 accumulation order is therefore fixed -- independent of
 * blockDim, tile size, or core count -- so the result is bit-identical for any
 * tiling.
 *
 * Layouts (standard AscendC matmul convention):
 *   A = x window : [M, C_in] fp16 (transposeA=false)
 *   B = w_tap    : [C_in, C_out] fp16, row-major (transposeB=false). The binding
 *                  reorders weight to [taps, C_in, C_out] so each tap's block is
 *                  contiguous.
 *   C = acc      : fp32 [M, C_out] (the op's single output).
 *
 * Boundary zero-padding: a tap contributes to output row r only for
 * 0 <= r + (tap - pad) < T; rows outside keep their accumulated value (start 0).
 */

#include "kernel_operator.h"
#include "lib/matmul_intf.h"

using namespace AscendC;

using AType = MatmulType<TPosition::GM, CubeFormat::ND, half>;
using BType = MatmulType<TPosition::GM, CubeFormat::ND, half>; // B stored [K, N]
using CType = MatmulType<TPosition::GM, CubeFormat::ND, float>;
using BiasType = MatmulType<TPosition::GM, CubeFormat::ND, float>;

constexpr MatmulConfig MDL_CFG = GetMDLConfig(true, false, 0, false, false, false, true);

namespace {

struct Conv1dLongKDeterministicKernel {
    __aicore__ inline Conv1dLongKDeterministicKernel(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(__gm__ uint8_t* xRaw, __gm__ uint8_t* wRaw, __gm__ uint8_t* accRaw,
                                __gm__ uint8_t* wsRaw, const Conv1dLongKDeterministicTilingDataDef* td)
    {
        tokens_ = td->tokens;
        inChannels_ = td->inChannels;
        outChannels_ = td->outChannels;
        taps_ = td->taps;
        pad_ = td->pad;
        blockDim_ = td->blockDim;
        mTotalCnt_ = td->mTotalCnt;
        nTotalCnt_ = td->nTotalCnt;
        mBaseTail_ = td->mBaseTail;
        nBaseTail_ = td->nBaseTail;
        singleCoreM_ = td->cubeTiling.singleCoreM;
        singleCoreN_ = td->cubeTiling.singleCoreN;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(xRaw), static_cast<int64_t>(tokens_) * inChannels_);
        // weight reordered by the binding to [taps, C_in, C_out] (tap-major).
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(wRaw),
                             static_cast<int64_t>(taps_) * inChannels_ * outChannels_);
        accGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(accRaw), static_cast<int64_t>(tokens_) * outChannels_);
        aicCoreNum_ = blockDim_;
        (void)wsRaw;
    }

    __aicore__ inline void Process()
    {
        // This kernel is MIX (AIC + 2*AIV per cube core). Only sub-block 0 of each
        // AIV drives the matmul client: GetBlockIdx() is the AIV index
        // (2*aic + sub), so the AIC core index is /2, and sub-block 1 returns
        // immediately. The g_coreType guard makes the "AIV only" assumption
        // explicit instead of relying on the KFC server short-circuiting AIC.
        if (g_coreType != AIV || GetSubBlockIdx() != 0) {
            return;
        }
        const int32_t T = tokens_;
        const int32_t Cin = inChannels_;
        const int32_t Cout = outChannels_;
        const int32_t sM = singleCoreM_;
        const int32_t sN = singleCoreN_;

        const int32_t coreIdx = GetBlockIdx() / 2;
        const int32_t totalTiles = mTotalCnt_ * nTotalCnt_;
        if (coreIdx >= static_cast<int32_t>(aicCoreNum_) || coreIdx >= totalTiles) {
            return;
        }
        // matmul convention: mIdx inner (M), nIdx outer (N).
        const int32_t mIdx = coreIdx % mTotalCnt_;
        const int32_t nIdx = coreIdx / mTotalCnt_;
        const int32_t m0 = mIdx * sM;
        const int32_t n0 = nIdx * sN;
        const int32_t curM = (mIdx == mTotalCnt_ - 1) ? mBaseTail_ : sM;
        const int32_t curN = (nIdx == nTotalCnt_ - 1) ? nBaseTail_ : sN;

        // Taps in strictly increasing order -> fixed fp32 accumulation order.
        for (int32_t tap = 0; tap < taps_; ++tap) {
            const int32_t shift = tap - pad_;
            // Valid output rows for this tap: 0 <= r + shift < T.
            const int32_t gStart = (shift < 0) ? (-shift) : 0;
            int32_t gEnd = T - shift;
            if (gEnd > T) {
                gEnd = T;
            }
            if (gEnd <= gStart) {
                continue;
            }
            // Intersect with this core's output rows [m0, m0+curM).
            int32_t a0 = gStart - m0;
            if (a0 < 0) {
                a0 = 0;
            }
            int32_t a1 = gEnd - m0;
            if (a1 > curM) {
                a1 = curM;
            }
            if (a1 <= a0) {
                continue;
            }
            const int32_t vM = a1 - a0;

            // Per-tile GEMM: A row r maps to x[r + shift]; the core's first valid
            // output row is m0 + a0, so A starts at x[(m0 + a0) + shift].
            //
            // SetOrgShape takes the ORIGINAL (whole-GEMM) shape, not this tile's
            // shape. matmul derives the ND source row stride of B from orgN
            // (CopyCubeIn's GetOrgWidth() -> GetOrgN() for a non-transposed B) and
            // the ND row stride of C from GetOrgKc() != 0 ? GetOrgKc() : GetOrgN()
            // (CopyCubeOut's dimN; the 3-arg overload leaves orgKc at its 0 default,
            // so C also falls back to orgN). B is w[tap][Cin, C_out] and acc is
            // [T, C_out], both row-major with row stride C_out, so orgN must be C_out.
            // Passing curN here makes every tile read B with stride curN and write
            // acc with stride curN as soon as N is split into more than one tile.
            mm_.SetOrgShape(vM, Cout, Cin);
            mm_.SetSingleShape(vM, curN, Cin);
            mm_.SetTail(vM, curN, Cin);
            mm_.SetTensorA(xGm_[static_cast<int64_t>(m0 + a0 + shift) * Cin]);
            // B for this tap is w[tap][0..Cin, n0..n0+curN), row stride = Cout.
            mm_.SetTensorB(wGm_[static_cast<int64_t>(tap) * Cin * Cout + static_cast<int64_t>(n0)]);
            // Accumulate into the single fp32 [T, C_out]: sequential fp32 add in
            // fixed tap order over this core's private row range.
            mm_.IterateAll(accGm_[static_cast<int64_t>(m0 + a0) * Cout + n0],
                           /*enAtomic=*/1);
        }
        mm_.End();
    }

    TPipe* pipe_;
    matmul::Matmul<AType, BType, CType, BiasType, MDL_CFG> mm_;

    int32_t tokens_;
    int32_t inChannels_;
    int32_t outChannels_;
    int32_t taps_;
    int32_t pad_;
    int32_t blockDim_;
    int32_t mTotalCnt_;
    int32_t nTotalCnt_;
    int32_t mBaseTail_;
    int32_t nBaseTail_;
    int32_t singleCoreM_;
    int32_t singleCoreN_;
    int64_t aicCoreNum_;

    GlobalTensor<half> xGm_;
    GlobalTensor<half> wGm_;
    GlobalTensor<float> accGm_;
};

} // namespace

extern "C" __global__ __aicore__ void conv1d_long_k_deterministic(__gm__ uint8_t* x, __gm__ uint8_t* w,
                                                                  __gm__ uint8_t* bias, __gm__ uint8_t* acc,
                                                                  __gm__ uint8_t* workspace, __gm__ uint8_t* tiling)
{
    (void)bias; // consumed by the composed bias+fp16 epilogue, not the GEMM
    GET_TILING_DATA(tiling_data, tiling);
    const Conv1dLongKDeterministicTilingDataDef* __restrict tilingData = &tiling_data;

    GM_ADDR userWs = GetUserWorkspace(workspace);
    (void)userWs;

    TPipe pipe;
    Conv1dLongKDeterministicKernel op(&pipe);
    REGIST_MATMUL_OBJ(&pipe, GetSysWorkSpacePtr(), op.mm_, &tilingData->cubeTiling);
    op.Init(x, w, acc, userWs, tilingData);
    op.Process();
}
