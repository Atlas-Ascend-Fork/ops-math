/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file sinkhorn_arch35.h
 * \brief
 */
#ifndef SINKHORN_KERNEL_ARCH35_H_
#define SINKHORN_KERNEL_ARCH35_H_

#include "kernel_operator.h"

#ifndef __CCE_KT_TEST__
// 内核函数不支持"%e"
#define FLOAT_FMT "%f"
#else
#define FLOAT_FMT "%.10e"
#endif

#define OP_LOGD_0(fmt, ...)                                \
    do {                                                   \
        printf("[%d] " fmt "\n", blockIdx, ##__VA_ARGS__); \
    } while (0)

#define OP_LOGD_0_0(fmt, ...)          \
    if (blockIdx == 0) {               \
        OP_LOGD_0(fmt, ##__VA_ARGS__); \
    }

#define MAX_HALF_DUMP_NUM 64
#define ONE_DUMP_NUM 8
#define DUMP_LT_0(tensor, dataLen, fmt, ...)                                \
    do {                                                                    \
        printf("[%d] " fmt " " #tensor ": ", blockIdx, ##__VA_ARGS__);      \
        for (int i = 0; i < dataLen; i++) {                                 \
            if (i > 0 && (i % ONE_DUMP_NUM == 0)) {                         \
                printf("\n");                                               \
            }                                                               \
            if (i == MAX_HALF_DUMP_NUM) {                                   \
                i = dataLen - MAX_HALF_DUMP_NUM;                            \
                i = ((i + ONE_DUMP_NUM - 1) / ONE_DUMP_NUM) * ONE_DUMP_NUM; \
                if (i <= MAX_HALF_DUMP_NUM) {                               \
                    i = MAX_HALF_DUMP_NUM;                                  \
                } else {                                                    \
                    printf("...... %d\n", i);                               \
                }                                                           \
            }                                                               \
            printf(FLOAT_FMT " ", tensor.GetValue(i));                      \
        }                                                                   \
        printf("\n");                                                       \
    } while (0)

#define DUMP_LT_0_0(tensor, dataLen, fmt, ...)          \
    if (blockIdx == 0) {                                \
        DUMP_LT_0(tensor, dataLen, fmt, ##__VA_ARGS__); \
    }

constexpr int PRINT_LEVEL = 0;

#if PRINT_LEVEL == 0
#define OP_LOGD_1(fmt, ...)
#define OP_LOGD_2(fmt, ...)
#define OP_LOGD_3(fmt, ...)
#define OP_LOGD_0_1(fmt, ...)
#define OP_LOGD_0_2(fmt, ...)
#define OP_LOGD_0_3(fmt, ...)
#define DUMP_LT_1(tensor, dataLen, fmt, ...)
#define DUMP_LT_2(tensor, dataLen, fmt, ...)
#define DUMP_LT_3(tensor, dataLen, fmt, ...)
#define DUMP_LT_0_1(tensor, dataLen, fmt, ...)
#define DUMP_LT_0_2(tensor, dataLen, fmt, ...)
#define DUMP_LT_0_3(tensor, dataLen, fmt, ...)

#elif PRINT_LEVEL == 1
#define OP_LOGD_1 OP_LOGD_0
#define OP_LOGD_2(fmt, ...)
#define OP_LOGD_3(fmt, ...)
#define OP_LOGD_0_1 OP_LOGD_0_0
#define OP_LOGD_0_2(fmt, ...)
#define OP_LOGD_0_3(fmt, ...)
#define DUMP_LT_1 DUMP_LT_0
#define DUMP_LT_2(tensor, dataLen, fmt, ...)
#define DUMP_LT_3(tensor, dataLen, fmt, ...)
#define DUMP_LT_0_1 DUMP_LT_0_0
#define DUMP_LT_0_2(tensor, dataLen, fmt, ...)
#define DUMP_LT_0_3(tensor, dataLen, fmt, ...)

#elif PRINT_LEVEL == 2
#define OP_LOGD_1 OP_LOGD_0
#define OP_LOGD_2 OP_LOGD_0
#define OP_LOGD_3(fmt, ...)
#define OP_LOGD_0_1 OP_LOGD_0_0
#define OP_LOGD_0_2 OP_LOGD_0_0
#define OP_LOGD_0_3(fmt, ...)
#define DUMP_LT_1 DUMP_LT_0
#define DUMP_LT_2 DUMP_LT_0
#define DUMP_LT_3(tensor, dataLen, fmt, ...)
#define DUMP_LT_0_1 DUMP_LT_0_0
#define DUMP_LT_0_2 DUMP_LT_0_0
#define DUMP_LT_0_3(tensor, dataLen, fmt, ...)

#elif PRINT_LEVEL == 3
#define OP_LOGD_1 OP_LOGD_0
#define OP_LOGD_2 OP_LOGD_0
#define OP_LOGD_3 OP_LOGD_0
#define OP_LOGD_0_1 OP_LOGD_0_0
#define OP_LOGD_0_2 OP_LOGD_0_0
#define OP_LOGD_0_3 OP_LOGD_0_0
#define DUMP_LT_1 DUMP_LT_0
#define DUMP_LT_2 DUMP_LT_0
#define DUMP_LT_3 DUMP_LT_0
#define DUMP_LT_0_1 DUMP_LT_0_0
#define DUMP_LT_0_2 DUMP_LT_0_0
#define DUMP_LT_0_3 DUMP_LT_0_0
#endif

namespace AscendC {

#if __NPU_ARCH__ == 3510
static constexpr Reg::CastTrait SINKHORN_WIDEN_F16_TO_F32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                             Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait SINKHORN_NARROW_F32_TO_F16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                              Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
static constexpr Reg::CastTrait SINKHORN_NARROW_F32_TO_BF16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                               Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// 宽列（totalCol >= NARROW_COL_THRESHOLD）VF：tile 行主序驻留 UB，逐行寄存器链，无逐行屏障与标量归约。
// VF 的 UB 读写与经典向量指令之间不能靠 PipeBarrier<PIPE_V> 定序：累加器的读改写全部在 VF 内完成
// （函数末尾 LocalMemBar），VF 结果只在硬件事件（V_MTE3 等）之后被 MTE/标量消费。
//
// 组处理（一个 16 行组）：
//   阶段 A 逐行 d0 = (1/R) / (sum_c(p[r][c]*d1[c]*s) + eps*s)，沿列先 64 lane 内 Reduce 再跨块顺序累加，
//          溢出归 Inf 与基线一致；d0 逐行 scatter 到 UB 后整组读回一个寄存器
//   阶段 B 按列块 k 累加 acc_k = sum_r p[r][k]*d0[r]*s（寄存器常驻），组结束后 lvl1[k] += acc_k
template <typename T>
__simd_vf__ inline void SinkhornWideGroupVF(__ubuf__ T* tile, __ubuf__ T* d1, __ubuf__ T* d0Tile, __ubuf__ T* lvl1,
                                            uint32_t rows, uint32_t cols, uint32_t rowStride, T epsScaled, T invRow,
                                            T scale, T scaledMax)
{
    Reg::RegTensor<T> tReg, accReg, d1Reg, d0GrpReg, d0Reg, oneReg, maxReg, infReg, aReg, lReg;
    Reg::RegTensor<uint32_t> idxReg;
    Reg::MaskReg preg, lane0, gtReg, full;
    full = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    lane0 = Reg::CreateMask<T, Reg::MaskPattern::VL1>();
    Reg::Duplicate(maxReg, scaledMax);
    Reg::Duplicate(infReg, static_cast<T>(__builtin_inff()));
    Reg::Duplicate(oneReg, static_cast<T>(1.0f));
    const uint16_t colBlocks = static_cast<uint16_t>((cols + 63) / 64);

    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ T* rowPtr = tile + r * rowStride;
        Reg::Duplicate(accReg, static_cast<T>(0.0f));
        for (uint16_t k = 0; k < colBlocks; ++k) {
            uint32_t remain = cols - static_cast<uint32_t>(k) * 64;
            preg = Reg::UpdateMask<T>(remain);
            Reg::LoadAlign(d1Reg, d1 + k * 64);
            Reg::LoadAlign(tReg, rowPtr + k * 64);
            Reg::Mul(tReg, tReg, d1Reg, preg);
            Reg::Muls(tReg, tReg, scale, preg);
            // tReg 被 mask 的 lane 已为 0；跨列块累加必须用全 mask，否则 ZEROING 会清掉前面列块的贡献
            Reg::Add(accReg, accReg, tReg, full);
        }
        Reg::Reduce<ReduceType::SUM>(accReg, accReg, full);
        // 溢出保护与基线一致：sum > scaledMax 归 Inf（1/Inf = 0），其余 lane 由 ZEROING 清零
        Reg::Compare<T, CMPMODE::GT>(gtReg, accReg, maxReg, lane0);
        Reg::Select(accReg, infReg, accReg, gtReg);
        Reg::Adds(accReg, accReg, epsScaled, lane0);
        Reg::Div(accReg, oneReg, accReg, lane0);
        Reg::Muls(accReg, accReg, invRow, lane0);
        // 逐行 d0 以 scatter 写到 d0Tile[r]（任意 4B 对齐地址），避免非对齐 Load/Store
        Reg::Duplicate(idxReg, r);
        Reg::Scatter(d0Tile, accReg, idxReg, lane0);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
    Reg::LoadAlign(d0GrpReg, d0Tile);

    for (uint16_t k = 0; k < colBlocks; ++k) {
        uint32_t remain = cols - static_cast<uint32_t>(k) * 64;
        preg = Reg::UpdateMask<T>(remain);
        Reg::Duplicate(aReg, static_cast<T>(0.0f));
        for (uint32_t r = 0; r < rows; ++r) {
            Reg::Duplicate(idxReg, r);
            Reg::Gather(d0Reg, d0GrpReg, idxReg);
            Reg::LoadAlign(tReg, tile + r * rowStride + k * 64);
            Reg::Mul(tReg, tReg, d0Reg, preg);
            Reg::Muls(tReg, tReg, scale, preg);
            Reg::Add(aReg, aReg, tReg, preg);
        }
        Reg::LoadAlign(lReg, lvl1 + k * 64);
        Reg::Add(lReg, lReg, aReg, preg);
        Reg::StoreAlign(lvl1 + k * 64, lReg, preg);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// dst[c] += src[c]，随后 src 清零；用于 lvl1（16 组）→ accCore（每核）的级联折叠
template <typename T>
__simd_vf__ inline void SinkhornWideFoldVF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t cols)
{
    Reg::RegTensor<T> dReg, sReg, zReg;
    Reg::MaskReg preg;
    const uint16_t colBlocks = static_cast<uint16_t>((cols + 63) / 64);
    for (uint16_t k = 0; k < colBlocks; ++k) {
        uint32_t remain = cols - static_cast<uint32_t>(k) * 64;
        preg = Reg::UpdateMask<T>(remain);
        Reg::LoadAlign(dReg, dst + k * 64);
        Reg::LoadAlign(sReg, src + k * 64);
        Reg::Add(dReg, dReg, sReg, preg);
        Reg::StoreAlign(dst + k * 64, dReg, preg);
        Reg::Duplicate(zReg, static_cast<T>(0.0f), preg);
        Reg::StoreAlign(src + k * 64, zReg, preg);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// buf 清零
template <typename T>
__simd_vf__ inline void SinkhornWideZeroVF(__ubuf__ T* buf, uint32_t cols)
{
    Reg::RegTensor<T> zReg;
    Reg::MaskReg preg;
    const uint16_t colBlocks = static_cast<uint16_t>((cols + 63) / 64);
    for (uint16_t k = 0; k < colBlocks; ++k) {
        uint32_t remain = cols - static_cast<uint32_t>(k) * 64;
        preg = Reg::UpdateMask<T>(remain);
        Reg::Duplicate(zReg, static_cast<T>(0.0f), preg);
        Reg::StoreAlign(buf + k * 64, zReg, preg);
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 输出 out[r][c] = p[r][c] * d1[c] * s * d0[r]；FP32 直接写回行主序 tile，低精度在寄存器内 RINT 后打包写出到 16
// 位行缓冲
template <typename T, typename IT>
__simd_vf__ inline void SinkhornWideOutputVF(__ubuf__ T* tile, __ubuf__ T* d0Tile, __ubuf__ T* d1, __ubuf__ T* out,
                                             uint32_t rows, uint32_t cols, uint32_t rowStride, uint32_t outStride,
                                             T scale)
{
    Reg::RegTensor<T> tReg, d1Reg, d0Reg;
    Reg::RegTensor<IT> oReg;
    Reg::MaskReg preg, full;
    full = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    const uint16_t colBlocks = static_cast<uint16_t>((cols + 63) / 64);
    for (uint32_t r = 0; r < rows; ++r) {
        __ubuf__ T* rowPtr = tile + r * rowStride;
        Reg::Duplicate(d0Reg, d0Tile[r], full);
        for (uint16_t k = 0; k < colBlocks; ++k) {
            uint32_t remain = cols - static_cast<uint32_t>(k) * 64;
            preg = Reg::UpdateMask<T>(remain);
            Reg::LoadAlign(d1Reg, d1 + k * 64);
            Reg::LoadAlign(tReg, rowPtr + k * 64);
            Reg::Mul(tReg, tReg, d1Reg, preg);
            Reg::Muls(tReg, tReg, scale, preg);
            Reg::Mul(tReg, tReg, d0Reg, preg);
            if constexpr (IsSameType<IT, T>::value) {
                Reg::StoreAlign(out + r * rowStride + k * 64, tReg, preg);
            } else if constexpr (IsSameType<IT, half>::value) {
                Reg::Cast<IT, T, SINKHORN_NARROW_F32_TO_F16>(oReg, tReg, preg);
                Reg::StoreAlign<IT, Reg::StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ IT*>(out) + r * outStride + k * 64, oReg, preg);
            } else {
                Reg::Cast<IT, T, SINKHORN_NARROW_F32_TO_BF16>(oReg, tReg, preg);
                Reg::StoreAlign<IT, Reg::StoreDist::DIST_PACK_B32>(
                    reinterpret_cast<__ubuf__ IT*>(out) + r * outStride + k * 64, oReg, preg);
            }
        }
    }
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// 窄列（totalCol < NARROW_COL_THRESHOLD）VF：DAV_3510 没有 repeat-stride 向量单元，经典 repeat 形式 API
// 在 dav_3510 上是逐 repeat 的软件循环，因此逐行 Mul/ReduceSum 的开销无法用 repeat 合并。
// 这里把行主序 (rows, C) 经 vgather2 转成列主序 (C, rows)，让长轴 rows 占满 64 lane，
// 行和/列和/输出全部在寄存器内完成，输出再经 vscatter 转回行主序 pad（与 SDK
// confusion_transpose_3510_impl.h / philox_3510_impl.h 的索引寄存器用法同构：idx[l] = l * rowStride）。
// 窄列 VF 统一按 fp32 工作：低精度输入先经整块 Cast 进入 fp32 行主序 pad，输出再整块 Cast 回低精度。
// 行主序 pad 每行 rowStride 个 fp32（32B 对齐；16 位输入经 Cast 后每行为 16 个 fp32 = 64B）。
// 尾块处理：被 mask 的 lane 由 ZEROING 清零后按全 mask 写出，pT/d0 的尾块无未定义值，
// 下游按全 mask 计算，scatter 目标 pad 区按 64 行对齐分配。

// 行主序 pad → 列主序 pT，同时在寄存器内完成 exp(x/2)^2
template <typename T>
__simd_vf__ inline void SinkhornNarrowGatherExpVF(__ubuf__ T* pt, __ubuf__ T* pad, uint32_t rows, uint16_t cols,
                                                  uint32_t colStride, uint32_t rowStride)
{
    Reg::RegTensor<uint32_t> idxReg;
    Reg::RegTensor<T> vReg;
    Reg::MaskReg preg;
    Reg::MaskReg all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    const uint16_t chunks = static_cast<uint16_t>((rows + 63) / 64);
    // 索引寄存器一次构造：idx[l] = l * rowStride，之后只推进列基址
    Reg::Arange((Reg::RegTensor<int32_t>&)idxReg, static_cast<int32_t>(0));
    Reg::Muls(idxReg, idxReg, static_cast<uint32_t>(rowStride), all);
    for (uint16_t c = 0; c < cols; ++c) {
        __ubuf__ T* colBase = pad + c;
        __ubuf__ T* dstBase = pt + c * colStride;
        for (uint16_t k = 0; k < chunks; ++k) {
            uint32_t remain = rows - static_cast<uint32_t>(k) * 64;
            preg = Reg::UpdateMask<T>(remain);
            Reg::Gather(vReg, colBase + k * 64 * rowStride, idxReg, preg);
            Reg::Muls(vReg, vReg, static_cast<T>(0.5f), preg);
            Reg::Exp(vReg, vReg, preg);
            Reg::Mul(vReg, vReg, vReg, preg);
            // 尾块被 mask 的 lane 已由 ZEROING 清零，按全 mask 写出，使 pT 的尾块无未定义值
            Reg::StoreAlign(dstBase + k * 64, vReg, all);
        }
    }
}

// d0 = (1/totalRow) / (sum_c(pT[c] * d1[c]) * exp(-2) + eps*exp(-2))，同时保留 FP32 溢出归 Inf 的语义
// d1 广播用标量 UB 读 + Duplicate，不用 Gather（避免每列每块一次 vgather2）
template <typename T>
__simd_vf__ inline void SinkhornNarrowUpdateD0VF(__ubuf__ T* pt, __ubuf__ T* d1, __ubuf__ T* d0, uint32_t rows,
                                                 uint16_t cols, uint32_t colStride, T epsScaled, T invRow, T scale,
                                                 T scaledMax)
{
    Reg::RegTensor<T> accReg, tReg, d1Reg, oneReg, maxReg, infReg;
    Reg::MaskReg preg, gtReg;
    Reg::MaskReg all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::Duplicate(maxReg, scaledMax);
    Reg::Duplicate(infReg, static_cast<T>(__builtin_inff()));
    Reg::Duplicate(oneReg, static_cast<T>(1.0f));
    const uint16_t chunks = static_cast<uint16_t>((rows + 63) / 64);
    for (uint16_t k = 0; k < chunks; ++k) {
        uint32_t remain = rows - static_cast<uint32_t>(k) * 64;
        preg = Reg::UpdateMask<T>(remain);
        Reg::Duplicate(accReg, static_cast<T>(0.0f), preg);
        for (uint16_t c = 0; c < cols; ++c) {
            Reg::Duplicate(d1Reg, d1[c], preg);
            Reg::LoadAlign(tReg, pt + c * colStride + k * 64);
            Reg::Mul(tReg, tReg, d1Reg, preg);
            Reg::Muls(tReg, tReg, scale, preg);
            Reg::Add(accReg, accReg, tReg, preg);
        }
        Reg::Compare<T, CMPMODE::GT>(gtReg, accReg, maxReg, preg);
        Reg::Select(accReg, infReg, accReg, gtReg);
        Reg::Adds(accReg, accReg, epsScaled, preg);
        Reg::Div(accReg, oneReg, accReg, preg);
        Reg::Muls(accReg, accReg, invRow, preg);
        // 尾块被 mask 的 lane 已由 ZEROING 清零，按全 mask 写出，使 d0 的尾块无未定义值
        Reg::StoreAlign(d0 + k * 64, accReg, all);
    }
}

// 每列部分和 part[c] = sum_r(d0[r] * pT[c][r] * exp(-2))，结果写在 scratch[c*64] 的 lane0
template <typename T>
__simd_vf__ inline void SinkhornNarrowD1PartialsVF(__ubuf__ T* pt, __ubuf__ T* d0, __ubuf__ T* scratch, uint32_t rows,
                                                   uint16_t cols, uint32_t colStride, T scale)
{
    Reg::RegTensor<T> tReg, d0Reg, accReg, sumReg;
    Reg::MaskReg all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    const uint16_t chunks = static_cast<uint16_t>((rows + 63) / 64);
    for (uint16_t c = 0; c < cols; ++c) {
        Reg::Duplicate(accReg, static_cast<T>(0.0f));
        __ubuf__ T* colBase = pt + c * colStride;
        for (uint16_t k = 0; k < chunks; ++k) {
            // pT/d0 的尾块 lane 已清零，按全 mask 累加
            Reg::LoadAlign(tReg, colBase + k * 64);
            Reg::LoadAlign(d0Reg, d0 + k * 64);
            Reg::Mul(tReg, tReg, d0Reg, all);
            Reg::Muls(tReg, tReg, scale, all);
            Reg::Add(accReg, accReg, tReg, all);
        }
        Reg::Reduce<ReduceType::SUM>(sumReg, accReg, all);
        Reg::StoreAlign(scratch + c * 64, sumReg, all);
    }
}

// out[r][c] = pT[c][r] * d1[c] * exp(-2) * d0[r]，vscatter 回行主序 pad
template <typename T>
__simd_vf__ inline void SinkhornNarrowOutputVF(__ubuf__ T* pt, __ubuf__ T* d0, __ubuf__ T* d1, __ubuf__ T* outPad,
                                               uint32_t rows, uint16_t cols, uint32_t colStride, uint32_t rowStride,
                                               T scale)
{
    Reg::RegTensor<uint32_t> idxPad;
    Reg::RegTensor<T> tReg, d0Reg, d1Reg;
    Reg::MaskReg all = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    const uint16_t chunks = static_cast<uint16_t>((rows + 63) / 64);
    Reg::Arange((Reg::RegTensor<int32_t>&)idxPad, static_cast<int32_t>(0));
    Reg::Muls(idxPad, idxPad, static_cast<uint32_t>(rowStride), all);
    for (uint16_t k = 0; k < chunks; ++k) {
        Reg::LoadAlign(d0Reg, d0 + k * 64);
        __ubuf__ T* padBase = outPad + k * 64 * rowStride;
        for (uint16_t c = 0; c < cols; ++c) {
            Reg::Duplicate(d1Reg, d1[c], all);
            Reg::LoadAlign(tReg, pt + c * colStride + k * 64);
            Reg::Mul(tReg, tReg, d1Reg, all);
            Reg::Muls(tReg, tReg, scale, all);
            Reg::Mul(tReg, tReg, d0Reg, all);
            // d0 尾块 lane 为 0，输出尾块也为 0；pad 区按 64 行对齐分配，全 mask scatter 不越界
            Reg::Scatter(padBase + c, tReg, idxPad, all);
        }
    }
}

__simd_vf__ inline void SinkhornHalfToFloatVF(__ubuf__ float* dst, __ubuf__ half* src, uint32_t count)
{
    Reg::RegTensor<half> srcReg;
    Reg::RegTensor<float> dstReg;
    Reg::MaskReg mask;
    constexpr uint32_t elementsPerRepeat = 64;
    uint16_t repeatTimes = CeilDivision(count, elementsPerRepeat);
    for (uint16_t i = 0; i < repeatTimes; i++) {
        // 按剩余元素数更新掩码，防止尾块越界写
        uint32_t remain = count - i * elementsPerRepeat;
        mask = Reg::UpdateMask<float>(remain);
        Reg::LoadAlign<half, Reg::LoadDist::DIST_UNPACK_B16>(srcReg, src + i * elementsPerRepeat);
        Reg::Cast<float, half, SINKHORN_WIDEN_F16_TO_F32>(dstReg, srcReg, mask);
        Reg::StoreAlign<float>(dst + i * elementsPerRepeat, dstReg, mask);
    }
}

__simd_vf__ inline void SinkhornFloatToHalfVF(__ubuf__ half* dst, __ubuf__ float* src, uint32_t count)
{
    Reg::RegTensor<float> srcReg;
    Reg::RegTensor<half> dstReg;
    Reg::MaskReg mask;
    constexpr uint32_t elementsPerRepeat = 64;
    uint16_t repeatTimes = CeilDivision(count, elementsPerRepeat);
    for (uint16_t i = 0; i < repeatTimes; i++) {
        // 按剩余元素数更新掩码，防止尾块越界写
        uint32_t remain = count - i * elementsPerRepeat;
        mask = Reg::UpdateMask<float>(remain);
        Reg::LoadAlign<float>(srcReg, src + i * elementsPerRepeat);
        Reg::Cast<half, float, SINKHORN_NARROW_F32_TO_F16>(dstReg, srcReg, mask);
        Reg::StoreAlign<half, Reg::StoreDist::DIST_PACK_B32>(dst + i * elementsPerRepeat, dstReg, mask);
    }
}
#endif

// 为2会导致一个tiling数据量下降，对性能没有提升，不推荐
constexpr uint32_t COST_BUFFER_NUM = 1;

constexpr uint32_t HEADER_SIZE_IN_INT64 = 8;

constexpr uint64_t LOOP_FLAG_INDEX = 0;
constexpr uint32_t WIDE_GROUP_ROWS = 16;    // 宽列路径部分和的 16 行组
constexpr uint32_t WIDE_LEVEL1_GROUPS = 16; // 16 组（256 行）折叠一级
constexpr uint32_t MAX_SINKHORN_ITER = 10000;
// 窄列路径：与 host 侧 NARROW_COL_THRESHOLD 一致；VF 每 lane 组 64 个 fp32
constexpr uint32_t NARROW_COL_THRESHOLD = 16;
constexpr uint32_t VF_LANES = 64;
// 每核部分和在 workspace 中占独立的 64B 对齐槽（AlignUp(totalCol, 16) 个 fp32），与 host 侧 D1_PARTIAL_SLOT_ELEMS 一致
constexpr uint32_t D1_PARTIAL_SLOT_ELEMS = 16;

// T: 表示运算过程中的数据类型
// IT: 表示输入cost的数据类型
template <typename T, typename IT = T>
class KernelSinkhorn {
public:
    __aicore__ inline KernelSinkhorn() {}
    __aicore__ inline void Init(GM_ADDR cost, GM_ADDR p, GM_ADDR workspace, const SinkhornTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitWS(GM_ADDR workspace, bool isFormer, uint64_t formerNum, uint64_t formerRow,
                                  uint64_t tailRow);
    __aicore__ inline void InitUB();
    __aicore__ inline void InitWideUB();
    __aicore__ inline void InitD();
    __aicore__ inline void ExpCost();
    __aicore__ inline void CopyInForExp(uint32_t ind, uint32_t length);
    __aicore__ inline void ComputeForExp(uint32_t length);
    template <typename _IT>
    __aicore__ inline void CopyOutForExp(uint32_t ind, uint32_t length);
    __aicore__ inline void SetLoopFlag(uint64_t loop);
    __aicore__ inline uint64_t GetLoopFlag();
    // 宽列路径（totalCol >= NARROW_COL_THRESHOLD）：tile 行主序驻留 UB，逐行寄存器链
    __aicore__ inline void CopyInTile(uint32_t row, uint32_t tileIdx);
    __aicore__ inline void UpdateD0();
    __aicore__ inline void ReduceD1CorePartials();
    __aicore__ inline void UpdateD1();
    __aicore__ inline void ComputeResult();
    __aicore__ inline void DataCacheClean(GlobalTensor<T> global);
    // 窄列路径（totalCol < NARROW_COL_THRESHOLD）：p 列主序常驻 UB，迭代全程走寄存器链
    __aicore__ inline void InitNarrow();
    __aicore__ inline void NarrowSyncAll();
    __aicore__ inline void DataCacheCleanRange(GlobalTensor<T> global, uint64_t offsetElems, uint64_t elems);
    __aicore__ inline void CopyD1ToUb();
    __aicore__ inline void ExpCostNarrow();
    __aicore__ inline void InitD1Local();
    __aicore__ inline void UpdateD0Local();
    __aicore__ inline bool UpdateD1Local();
    __aicore__ inline void InitDNarrow();
    __aicore__ inline void UpdateD0Narrow();
    __aicore__ inline void UpdateD1Narrow();
    __aicore__ inline void ComputeResultNarrow();

private:
    // 输入
    GlobalTensor<IT> costGlobal; // Exp计算前使用，后期切勿再使用
    float tol = 0.0f;

    // 输出
    GlobalTensor<IT> pGlobal;

    // Workspace空间
    GlobalTensor<uint64_t> headerInWS; // 头，64B对齐，[0]: loopFlag, 控制是否退出循环，其他空间预留
    GlobalTensor<T> d0GlobalInWS;      // Global d0, 大小为totalRow
    GlobalTensor<T> d0BlockInWS;  // Block d0, 这个是前者+offset之后的地址，不额外占用workspace空间
    GlobalTensor<T> d1GlobalInWS; // Global d1, 大小为totalCol
    GlobalTensor<T> d1BlockInWS; // 每核 d1 部分和（宽列：每核一个 totalCol 向量；窄列：每核一个 64B 槽）
    GlobalTensor<T> pFloatGlobal;    // exp(cost)，低精度输入也始终按FP32保存
    GlobalTensor<T> pFloatAllGlobal; // 完整exp(cost)，用于按CPU行分组计算d1

    // 用于Vector计算，存放在UB中
    TPipe pipe;
    TQue<QuePosition::VECIN, COST_BUFFER_NUM> costInQueue;   // 存放输入，大小为tileRow*totalColAligned + 64
    TQue<QuePosition::VECOUT, COST_BUFFER_NUM> costOutQueue; // 存放输出，大小为tileRow*totalColAligned

    // d1空间（宽列路径 UpdateD1 复用），大小均为 totalColAligned + 64
    TQue<QuePosition::VECIN, 1> d1InQueue;
    TQue<QuePosition::VECIN, 1>
        d1OldInQueue; // 旧 d1 搬入空间（收敛判断用），专用 VECIN 以 EnQue/DeQue 提供 MTE2->V 同步
    TQue<QuePosition::VECOUT, 1> d1OutQueue, d1OutQueue2, d1OutQueue3; // d1临时输出空间

    // 宽列路径：当前 tile 的 d0、一级（16 组）/每核 d1 部分和累加器
    TBuf<QuePosition::VECCALC> d0TileBuf;
    TBuf<QuePosition::VECCALC> lvl1Buf;
    TBuf<QuePosition::VECCALC> accCoreBuf;
    uint32_t wideGroupCount = 0; // 本核已累计的 16 行组数
    uint64_t d1SlotElems = 16;   // 每核部分和槽长度（fp32 元素数，64B 对齐）

    // 窄列路径状态
    bool isNarrow = false;
    uint32_t narrowRows = 0;      // 本核持有的行数
    uint32_t narrowColStride = 0; // 列主序每列长度（64 对齐）
    uint32_t narrowRowStride = 0; // 行主序 pad 每行元素数（32B 对齐）
    uint32_t ptOff = 0;           // 以下偏移均为 T 元素，narrowLocal 内
    uint32_t d0Off = 0;
    uint32_t d1Off = 0;
    uint32_t padOff = 0;
    uint32_t scrOff = 0;
    uint32_t dwOff = 0;
    uint32_t stgOff = 0; // 低精度整块 Cast 中转区（仅 IT != T 时分配）
    TBuf<QuePosition::VECCALC> narrowBuf;
    LocalTensor<T> narrowLocal;

    uint32_t numBlocks;
    uint32_t blockIdx;

    uint32_t blockRow; // 当前Block的行数

    uint64_t tileNum;        // Tile的数量
    uint64_t lastTileRow;    // last Tile行数
    uint64_t lastTileLength; // last Tile长度

    uint64_t tileRow;    // Tile行数
    uint64_t tileLength; // Tile长度(非last)

    uint64_t totalRow;        // 总行数
    uint64_t totalCol;        // 总列数
    uint64_t totalColAligned; // 对齐后的列数

    uint32_t loopCount = 0; // 循环次数

    uint16_t rowLengthAligned;

    static constexpr float EPS = 0.00000001f;
    static constexpr float D0_SCALE_INV = 0.1353352832366127f; // exp(-2)
    static constexpr float D0_SCALED_FP32_MAX = 4.605220484e37f;
};

} // namespace AscendC

#include "sinkhorn_arch35.inc"
#include "sinkhorn_exp_arch35.inc"
#include "sinkhorn_update_arch35.inc"
#include "sinkhorn_narrow_arch35.inc"
#endif // SINKHORN_KERNEL_ARCH35_H_
