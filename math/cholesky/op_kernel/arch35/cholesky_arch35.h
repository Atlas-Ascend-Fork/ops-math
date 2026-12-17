/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CHOLESKY_H
#define CHOLESKY_H

#include "kernel_operator.h"
#include "../cholesky_shared_const.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#include "simt_api/common_functions.h"
#endif

using namespace AscendC;

namespace Cholesky {
// 单缓冲：当前流水为同步串行（搬运/计算逐级等待），双缓冲无重叠收益，仅保留 1 份 UB 分配
constexpr uint32_t BUFFER_NUM = 1;
// [general] 32B 对齐为 Ascend 通用约束
constexpr uint32_t BASIC_BLOCK = 32;
constexpr uint32_t DIAGONAL_SCAN_THREADS = 512;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
constexpr uint32_t CUBE_AIV_PER_AIC = 1U;
#else
constexpr uint32_t CUBE_AIV_PER_AIC = 2U;
#endif

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
__simt_vf__ __aicore__ __launch_bounds__(DIAGONAL_SCAN_THREADS) inline void CholeskyDiagonalVf(uint64_t elementCount,
                                                                                               uint32_t matrixSize,
                                                                                               __gm__ float* input,
                                                                                               __gm__ float* output)
{
    for (uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elementCount;
         index += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        output[index] = index / matrixSize == index % matrixSize ? sqrt(input[index]) : 0.0f;
    }
}

#endif
// 正定性检查上界：拦截 +inf（inf > 0 为真，需显式排除）；NaN 与任何比较均为假，天然被拦截
constexpr float MAX_FINITE_FLOAT = 3.402823466e+38f;
// 单矩阵面板宽度与批量协同阈值由 ../cholesky_shared_const.h 提供（host tiling 与本文件共享的 ABI）：
// CHOLESKY_PANEL_WIDTH(64) 为右看面板算法的串行段宽度，8 的倍数保证面板行 32B 对齐；
// CHOLESKY_BATCH_COOP_MIN_M(96) 为批量模式进入协同面板的矩阵维度阈值
// 批量模式点积 2D 搬运分块缓冲上限（与 InitBuffer 的 matRightQueue_ 容量一致）
constexpr uint64_t CHUNK_BUFFER_BYTES = 32UL * 1024UL;
// R4 尾随更新行块上限：UB 复用粒度（matA/matPivot 容量与 U 面板复用倍数的折中）
constexpr uint32_t R4_TRAILING_ROW_BLOCK = 16;
// Schur 更新列块宽度：仅用于并行尾随更新（面板分解仍按 tiling 的 blockSize_）。
// 实测 VEC 忙 69.6%/SCALAR 35.7%/MTE2 2.1% ⇒ 瓶颈是每 k 的 UB 往返 + 地址开销，
// 加宽列块把每 k 的开销摊到 512 个元素上。
constexpr uint32_t CHOLESKY_SCHUR_COLS = 512U;
// 批量驻留路径（TilingKey.resident）的 UB 预算与形态阈值：
//   整矩阵常驻（N <= RES_FULL_MAX_N）：分解全程不出 UB，仅首尾各一次 GM↔UB；
//   面板块常驻（RES_FULL_MAX_N < N <= CHOLESKY_RESIDENT_MAX_N）：64 行面板块 + RES_TRAIL_ROWS_MAX 以内
//   的尾随行块常驻，尾随行块按块经 GM 中转。预算与 host 申报的 LOCAL_MEMORY_SIZE(192KB) 一致。
constexpr uint32_t RES_FULL_MAX_N = 216U;
// 驻留路径下三角预置的单次搬入槽数：协同路径用 CUBE_UT_TILE_ELEMS/slot(512) 个 32B 槽(16KB)，
// 驻留路径 UB 预算紧，取 128 槽(4KB)，整矩阵常驻上限 216 时仍满足 192KB 预算
constexpr uint32_t RES_TX_SLOTS = 128U;
// 预置合批的最多行数：一次同步前同时挂起 G 行的读 / 写，把每行 2 次事件同步摊到 G 行
constexpr uint32_t RES_TX_GROUP_MAX = 8U;
constexpr uint32_t RES_TRAIL_ROWS_MAX = 64U;
constexpr uint64_t RES_UB_LIMIT_BYTES = 192UL * 1024UL;
// 补偿（Kahan）点积累加的启用上界：小矩阵的病态输入下，朴素 fp32 累加的舍入误差会在
// sqrt/除法路径被放大。M<=256 的矩阵经 host 路由走批量驻留路径，协同面板路径只接收
// N>640，故该补偿分支在协同路径上不生效（仅面板分解的 wide 分支保留）；尾随 Schur
// 更新已改为寄存器驻留 VF 链（MulAddDst 单次舍入），不做补偿。
constexpr uint32_t CHOLESKY_COMP_MAX_M = 256U;
// 补偿求和的临时区槽位数：accA / accB（乒乓）/ comp / dTmp
constexpr uint32_t CHOLESKY_COMP_SLOTS = 4U;
// ---------------------------------------------------------------------------
// Cube（AIC）Schur 更新参数：把 C[i,j] -= Σ_{k<64} U[k,i]·U[k,j] 做成一次
// Mmad(A=(-U)ᵀ, B=U)，K = 面板宽度 64 全部驻留 L0（singleCoreK=64，无 k-tail）。
//
// L0 容量建模（Ascend950PR_9599.ini [AICoreSpec]：l0_a_size=l0_b_size=65536、
// l0_c_size=262144、l1_size=524288；[DtypeMKN] DT_FLOAT=16,8,16 ⇒ m0=16、n0=8）：
//   baseK = min(singleCoreK, FloorAlign(l0aSize/2/sizeof(T)/max(baseM,baseN), align))
//         = min(64, FloorAlign(65536/2/4/128, 8)) = min(64, 64) = 64
//   ⇒ L0A = baseM×baseK×4 = 64×64×4  = 16 KiB（64 KiB 的 25%）
//      L0B = baseN×baseK×4 = 128×64×4 = 32 KiB（64 KiB 的 50%）
//      L0C = baseM×baseN×4 = 64×128×4 = 32 KiB（256 KiB 的 12.5%）
//   L1 只需容纳 A/B 两个 ND2NZ 块（16+32 = 48 KiB / 512 KiB）。
// baseN 取 128 而不是 256：MTE2 重复搬运系数 = (1/baseM + 1/baseN) 从 3/256 抬到
// 5/256，但换来 L0B 留出 32 KiB 给后续双缓冲（K=64 时单块已占满 L0A 无法 ping-pong）。
constexpr uint32_t CUBE_BASE_M = 64;
constexpr uint32_t CUBE_BASE_N = 128;
constexpr uint32_t CUBE_BASE_K = CHOLESKY_PANEL_WIDTH;
// 阶段 A 的列块宽度：与 Cube 的行块同宽，使 -Uᵀ 的转置块恒为 64×64 稠密块
constexpr uint32_t CUBE_PHASE_COLS = CUBE_BASE_M;
constexpr uint32_t CUBE_L1_A_ELEMS = CUBE_BASE_M * CUBE_BASE_K;
constexpr uint32_t CUBE_L1_B_ELEMS = CUBE_BASE_N * CUBE_BASE_K;
constexpr uint32_t CUBE_L0C_ELEMS = CUBE_BASE_M * CUBE_BASE_N;
constexpr uint32_t CUBE_UT_TILE_ELEMS = CUBE_PHASE_COLS * CUBE_BASE_K;
constexpr int32_t CUBE_EVENT_ID = 0;

// regbase(3510/9201/9202) 向量寄存器宽度：asc/impl/basic_api/utils/kernel_utils_constants.h:199 VECTOR_REG_WIDTH=256，
// 经 asc/include/basic_api/kernel_operator_sys_var_intf.h:76 GetVecLen() 暴露
constexpr uint32_t VEC_REG_BYTES = 256;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
// [RegBase-native] SIMT __launch_bounds__ 线程数约束，与 asc_vf_call(dim3(...)) 一致（DAV_3510/9201/9202）

// [RegBase-native] SIMT 路径（__simt_vf__ + asc_vf_call(dim3)），DAV_3510/9201/9202 生效

// [RegBase-native] 原地转置输出：上三角值搬移到下三角（L = U^T），上三角清零（对齐
// 旧 tril 路径只写下三角、golden 上三角为零的输出契约）。全核 grid-stride 并行，索引公式与
// grid-stride 写法：blockIdx.x*blockDim.x+threadIdx.x 起、blockDim.x*gridDim.x 跨步。
//
// 跨核无数据竞争的证明（grid-stride 把 [0, elementCount) 恰好划分给 gridDim.x*blockDim.x 个线程，
// 每个 index 被访问一次；守卫 row < col 使迭代集恰为严格上三角，不含对角线、不含下三角）：
// 线程处理 i=(r,c)（r<c）时只做三件事——① 读 mat[i]（上三角）；② 写 mat[(c,r)]（下三角）；
// ③ 写 mat[i]=0（上三角，即 ① 刚读过的同一地址）。
// · 读写冲突：全部读都落在上三角，而 ③ 的目标 i 与读它的是同一线程（同一 index 只属于一个线程）；
//   ② 的目标 (c,r) 落在下三角，不在任何线程的读集内 ⇒ 无跨线程读写冲突。
// · 写写冲突：两不同线程 i=(r,c)、i'=(r',c')（均 r<c、r'<c'）的写集 {(c,r),(r,c)} 与
//   {(c',r'),(r',c')} 相交要求 (c,r)==(c',r')（⇒ i==i'，矛盾）、(r,c)==(r',c')（⇒ i==i'，矛盾）
//   或 (c,r)==(r',c')（⇒ c==r' 且 r==c'，与 r<c、r'<c' 联立得 r<r，矛盾）⇒ 写集两两不相交。
// · 对角线：守卫 row<col 排除 r==c，故对角线既不读也不写，③ 不可能把对角线清零
//   （转置本就不改变对角线，其值由 FactorPanelTriu 的主元开方写入并原样保留）。
// 因此每个元素的最终值只由它自身决定、与线程/核的调度顺序无关 ⇒ 与单核版逐位相同（bit-exact），
// 纯数据搬移 + 常量清零，无算术、无归约、无舍入，不改变任何数值序。
// 原地清零严格下三角：upper 输出的非三角区必须逐位为 0（由 op_api MemSet 保证，kernel 不得写脏）。
// 尾随更新的对角行块按整块写出，会覆盖行 i0+r 的列 [i0, i0+r)；收尾统一清零，无逐块边界推断。
__simt_vf__ __aicore__ __launch_bounds__(DIAGONAL_SCAN_THREADS) inline void CholeskyZeroLowerVf(
    uint64_t elementCount, uint64_t elementsPerMatrix, uint32_t matrixSize, __gm__ float* mat)
{
    for (uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elementCount;
         index += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        const uint64_t local = index % elementsPerMatrix;
        if (local / matrixSize > local % matrixSize) {
            mat[index] = 0.0f;
        }
    }
}

__simt_vf__ __aicore__ __launch_bounds__(DIAGONAL_SCAN_THREADS) inline void CholeskyTransposeSwapVf(
    uint64_t elementCount, uint32_t matrixSize, __gm__ float* mat)
{
    for (uint64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < elementCount;
         index += static_cast<uint64_t>(blockDim.x) * gridDim.x) {
        uint64_t row = index / matrixSize;
        uint64_t col = index % matrixSize;
        if (row < col) {
            mat[col * matrixSize + row] = mat[index];
            mat[index] = 0.0f;
        }
    }
}

// 收尾转置 VF 的线程块：每个线程负责上三角一个 RES_VF_ROWS × RES_VF_COLS 的块，
// 一次性把块内全部元素读入寄存器后再写回镜像位置（本 VF 的瓶颈是 GM 访问延迟，
// 逐元素/小组「读-等-写」会把每次读延迟完整暴露；块越大每线程同时挂起的读越多）。
constexpr uint32_t RES_VF_ROWS = 8U;
constexpr uint32_t RES_VF_ROWS_LOG2 = 3U;
constexpr uint32_t RES_VF_COLS = 4U;
constexpr uint32_t RES_VF_COLS_LOG2 = 2U;

// 批量驻留路径的收尾转置：一次 VF 调用覆盖整批（逐矩阵 asc_vf_call 的启动开销随 B 线性放大）。
// 线程映射无除法：每矩阵分配 CeilDiv(n, 8) × (2^pitchLog2 / 4) 个线程槽
// （行基 = 槽 >> (pitchLog2-2) 后乘 8，列基 = (槽 & 掩码) << 2），每轮 group 个矩阵并行，
// 线程的 (组内矩阵号, 槽号) 只在入口算一次。
// 每个矩阵的元素划分与读写集证明同 CholeskyTransposeSwapVf（严格上三角 r<c 成对交换并清零原位）：
// 块内 (r, c) 读写集 {(c, r), (r, c)}，不同块的写集两两不相交，对角线不触碰。
__simt_vf__ __aicore__ __launch_bounds__(DIAGONAL_SCAN_THREADS) inline void CholeskyTransposeBatchVf(
    uint64_t matrixCount, uint32_t matrixSize, uint32_t rowShift, uint32_t slotsPerMatrix, uint32_t group,
    uint64_t elementsPerMatrix, __gm__ float* mat)
{
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint32_t local = static_cast<uint32_t>(tid % slotsPerMatrix);
    const uint32_t mLocal = static_cast<uint32_t>(tid / slotsPerMatrix);
    // 单矩阵槽位多于总线程数时（group==1），每个线程在矩阵内跨 total 步进处理多个槽位
    const uint32_t steps = group > 1U ? 1U : static_cast<uint32_t>((slotsPerMatrix + total - 1) / total);
    const uint32_t slotMask = (1U << rowShift) - 1U;
    if (mLocal >= group) {
        return;
    }
    for (uint32_t st = 0; st < steps; ++st) {
        const uint32_t slot = local + st * static_cast<uint32_t>(total);
        if (slot >= slotsPerMatrix) {
            break;
        }
        const uint32_t rowBase = (slot >> rowShift) << RES_VF_ROWS_LOG2;
        const uint32_t colBase = (slot & slotMask) << RES_VF_COLS_LOG2;
        // 块内有效行/列数：矩阵边缘的块不满（逐元素守卫，不得越界到下一行/列）
        const uint32_t rows = matrixSize - rowBase < RES_VF_ROWS ? matrixSize - rowBase : RES_VF_ROWS;
        const uint32_t cols = matrixSize - colBase < RES_VF_COLS ? matrixSize - colBase : RES_VF_COLS;
        // 块内不存在严格上三角元素（最小行 >= 最大列）时跳过
        if (colBase >= matrixSize || rowBase >= colBase + cols - 1U) {
            continue;
        }
        __gm__ float* cur = mat + static_cast<uint64_t>(mLocal) * elementsPerMatrix;
        for (uint64_t m = mLocal; m < matrixCount;
             m += group, cur += static_cast<uint64_t>(group) * elementsPerMatrix) {
            float v[RES_VF_ROWS][RES_VF_COLS];
#pragma unroll
            for (uint32_t r = 0; r < RES_VF_ROWS; ++r) {
#pragma unroll
                for (uint32_t k = 0; k < RES_VF_COLS; ++k) {
                    const bool act = r < rows && k < cols && rowBase + r < colBase + k;
                    v[r][k] = act ? cur[static_cast<uint64_t>(rowBase + r) * matrixSize + colBase + k] : 0.0f;
                }
            }
#pragma unroll
            for (uint32_t r = 0; r < RES_VF_ROWS; ++r) {
#pragma unroll
                for (uint32_t k = 0; k < RES_VF_COLS; ++k) {
                    const bool act = r < rows && k < cols && rowBase + r < colBase + k;
                    if (act) {
                        cur[static_cast<uint64_t>(colBase + k) * matrixSize + rowBase + r] = v[r][k];
                        cur[static_cast<uint64_t>(rowBase + r) * matrixSize + colBase + k] = 0.0f;
                    }
                }
            }
        }
    }
}

// ===========================================================================
// 批量驻留路径（TilingKey.resident）的寄存器驻留 VF。
// 行内 k 累加链全程在寄存器内完成：入口 LoadAlign 一次、MulAddDst 接力、出口 StoreAlign 一次；
// 主元（U[k][i]）经 DIST_BRC_B32 广播读入寄存器，VF 体内不做标量 UB 读。
// HWLoop 约束：k 循环 uint16_t 从 0 递增、步长 1，体内无运行期 if/break/continue；
// tile 维与行维为编译期常量循环并完全展开（寄存器数组不允许运行期下标）。
// 尾块 mask 按宽类型 float 生成，Store 带当拍 mask，Load 不带 mask（越界 lane 由 mask 屏蔽）。
// ===========================================================================
constexpr uint32_t RES_VEC_FLOATS = 64U; // 256B 寄存器 = 64 个 fp32
constexpr uint32_t RES_ALIGN = 8U;       // 32B / sizeof(float)
constexpr uint32_t RES_ROW_GROUP = 4U;   // 尾随更新的独立累加器路数
constexpr uint32_t RES_MAX_TILES = 10U;  // CHOLESKY_RESIDENT_MAX_N / RES_VEC_FLOATS 向上取整
// N=1 快路径每次搬入的元素数（32KB）：1×1 矩阵的分解即逐元素开方，按块做纯向量处理
constexpr uint32_t RES_N1_TILE = 8192U;
constexpr uint32_t RES_N1_REDUCE_TMP = 1024U; // 主元校验做全量归约所需的 fp32 临时区（同 select_top_k 的口径）

// 数值序：与原实现一致，先从 0 起累加 Σ U·U（MulAddDst 单次舍入，部分和量级小），再对输入行做
// 一次 Sub。不能改成「输入取反后累加」：那样每个乘加的舍入误差都与 |A| 同量级，N≈224 时
// 实测最大相对误差劣化约 4 倍，病态输入下还可能把主元舍入成负值。

// 面板行链 + 行缩放（累加器全程驻留寄存器）：
//   sum = Σ_{k<kNum} panel[k][segOff, +count) × panel[k][pivotOff]
//   row[segOff, +count) = (row[segOff, +count) - sum) / sqrt(row[pivotOff] - sum[pivotOff])
// 主元在 VF 内从刚写回的行上以 DIST_BRC_B32 广播读回（Store→Load 之间用 LocalMemBar 保序），
// 开方与倒数也在向量侧完成，每行不再需要 V→S 同步与标量运算；主元合法性由调用方在面板结束后统一校验。
template <uint16_t TILES>
__aicore__ inline void CholeskyResRowChainVF(__ubuf__ float* row, __ubuf__ float* panel, uint32_t pitch,
                                             uint32_t pivotOff, uint16_t kNum, uint32_t segOff, uint32_t count)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg masks[TILES];
        Reg::RegTensor<float> sum[TILES];
        Reg::RegTensor<float> acc[TILES];
        Reg::RegTensor<float> piv;
        Reg::RegTensor<float> src;
        Reg::RegTensor<float> root;
        Reg::RegTensor<float> scale;
        Reg::RegTensor<float> one;
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        uint32_t remaining = count;
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
            masks[t] = Reg::UpdateMask<float>(remaining);
            Reg::Duplicate(sum[t], 0.0f, masks[t]);
        }
        for (uint16_t k = 0; k < kNum; ++k) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(piv, panel + k * pitch + pivotOff);
#pragma unroll
            for (uint16_t t = 0; t < TILES; ++t) {
                Reg::LoadAlign(src, panel + k * pitch + segOff + t * RES_VEC_FLOATS);
                Reg::MulAddDst(sum[t], src, piv, masks[t]);
            }
        }
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
            Reg::LoadAlign(acc[t], row + segOff + t * RES_VEC_FLOATS);
            Reg::Sub(acc[t], acc[t], sum[t], masks[t]);
            Reg::StoreAlign(row + segOff + t * RES_VEC_FLOATS, acc[t], masks[t]);
        }
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(piv, row + pivotOff);
        Reg::Sqrt(root, piv, full);
        Reg::Duplicate(one, 1.0f, full);
        Reg::Div(scale, one, root, full);
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
            Reg::LoadAlign(acc[t], row + segOff + t * RES_VEC_FLOATS);
            Reg::Mul(acc[t], acc[t], scale, masks[t]);
            Reg::StoreAlign(row + segOff + t * RES_VEC_FLOATS, acc[t], masks[t]);
        }
    }
}

// 面板行链按 tile 数派发（count <= CHOLESKY_RESIDENT_MAX_N ⇒ tiles <= RES_MAX_TILES）
#define CHOLESKY_RES_ROW_CHAIN_CASE(T)                                                                     \
    case T:                                                                                                \
        CholeskyResRowChainVF<T>(row, panel, pitch, pivotOff, static_cast<uint16_t>(kNum), segOff, count); \
        break;
__aicore__ inline void CholeskyResRowChain(__ubuf__ float* row, __ubuf__ float* panel, uint32_t pitch,
                                           uint32_t pivotOff, uint32_t kNum, uint32_t segOff, uint32_t count)
{
    const uint32_t tiles = (count + RES_VEC_FLOATS - 1) / RES_VEC_FLOATS;
    switch (tiles) {
        CHOLESKY_RES_ROW_CHAIN_CASE(1)
        CHOLESKY_RES_ROW_CHAIN_CASE(2)
        CHOLESKY_RES_ROW_CHAIN_CASE(3)
        CHOLESKY_RES_ROW_CHAIN_CASE(4)
        CHOLESKY_RES_ROW_CHAIN_CASE(5)
        CHOLESKY_RES_ROW_CHAIN_CASE(6)
        CHOLESKY_RES_ROW_CHAIN_CASE(7)
        CHOLESKY_RES_ROW_CHAIN_CASE(8)
        CHOLESKY_RES_ROW_CHAIN_CASE(9)
        CHOLESKY_RES_ROW_CHAIN_CASE(10)
        default:
            break;
    }
}
#undef CHOLESKY_RES_ROW_CHAIN_CASE

// 尾随更新：ROWS 个独立行各持一份累加器（行间无依赖，互相填满 MulAddDst 的 L-1 拍空泡）。
// tb 与 pb 的列基同为矩阵列号 0，更新段起点 segOff（= align8(i)）对两者相同：
//   tb[r][segOff, +count) -= Σ_{k<kNum} pb[k][segOff, +count) × pb[k][pivotCol + r]
// 数值序同行链：sum 从 0 起累加，最后对尾随行做一次 Sub。
template <uint16_t ROWS, uint16_t TILES>
__aicore__ inline void CholeskyResTrailVF(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb, uint32_t pbPitch,
                                          uint32_t pivotCol, uint16_t kNum, uint32_t segOff, uint32_t count)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg masks[TILES];
        Reg::RegTensor<float> sum[ROWS][TILES];
        Reg::RegTensor<float> piv[ROWS];
        Reg::RegTensor<float> src;
        uint32_t remaining = count;
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
            masks[t] = Reg::UpdateMask<float>(remaining);
#pragma unroll
            for (uint16_t r = 0; r < ROWS; ++r) {
                Reg::Duplicate(sum[r][t], 0.0f, masks[t]);
            }
        }
        for (uint16_t k = 0; k < kNum; ++k) {
#pragma unroll
            for (uint16_t r = 0; r < ROWS; ++r) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(piv[r], pb + k * pbPitch + pivotCol + r);
            }
#pragma unroll
            for (uint16_t t = 0; t < TILES; ++t) {
                Reg::LoadAlign(src, pb + k * pbPitch + segOff + t * RES_VEC_FLOATS);
#pragma unroll
                for (uint16_t r = 0; r < ROWS; ++r) {
                    Reg::MulAddDst(sum[r][t], src, piv[r], masks[t]);
                }
            }
        }
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
#pragma unroll
            for (uint16_t r = 0; r < ROWS; ++r) {
                // 行寄存器只在「载入-相减-写回」期间活跃，逐个复用，不与全部 sum 同时占寄存器
                Reg::RegTensor<float> row;
                Reg::LoadAlign(row, tb + r * tbPitch + segOff + t * RES_VEC_FLOATS);
                Reg::Sub(row, row, sum[r][t], masks[t]);
                Reg::StoreAlign(tb + r * tbPitch + segOff + t * RES_VEC_FLOATS, row, masks[t]);
            }
        }
    }
}

// 尾随更新的 tile 派发：Impl 按模板递归把 tiles 值映射到独立实例化（先声明 Impl 再定义入口）
template <uint16_t ROWS, uint16_t MAX_TILES, uint16_t TILES>
__aicore__ inline void CholeskyResTrailTilesImpl(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb,
                                                 uint32_t pbPitch, uint32_t pivotCol, uint32_t kNum, uint32_t segOff,
                                                 uint32_t count, uint32_t tiles)
{
    if (tiles == TILES) {
        CholeskyResTrailVF<ROWS, TILES>(tb, tbPitch, pb, pbPitch, pivotCol, static_cast<uint16_t>(kNum), segOff, count);
        return;
    }
    if constexpr (TILES < MAX_TILES) {
        CholeskyResTrailTilesImpl<ROWS, MAX_TILES, TILES + 1>(tb, tbPitch, pb, pbPitch, pivotCol, kNum, segOff, count,
                                                              tiles);
    }
}

// 尾随更新的 tile 派发（count <= 5/9/10 个 tile 的三档，行组越大可用的 tile 越少）
template <uint16_t ROWS, uint16_t MAX_TILES>
__aicore__ inline void CholeskyResTrailTiles(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb, uint32_t pbPitch,
                                             uint32_t pivotCol, uint32_t kNum, uint32_t segOff, uint32_t count)
{
    uint32_t tiles = (count + RES_VEC_FLOATS - 1) / RES_VEC_FLOATS;
    if (tiles > MAX_TILES) {
        tiles = MAX_TILES;
    }
    // 模板递归派发：每个 tiles 值对应一个独立实例化，体内无运行期分支
    CholeskyResTrailTilesImpl<ROWS, MAX_TILES, 1>(tb, tbPitch, pb, pbPitch, pivotCol, kNum, segOff, count, tiles);
}

// 尾随更新派发：寄存器预算 = ROWS×TILES 份累加器 + ROWS 份主元寄存器，tile 越多行组越小
// （4 行 × 5 tile / 2 行 × 9 tile / 1 行 × 10 tile，均不超过 32 个活跃 RegTensor）。
// segOff：更新段起点（列 align8(i)），对 tb / pb 相同，均为 8 的倍数。
__aicore__ inline void CholeskyResTrail(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb, uint32_t pbPitch,
                                        uint32_t pivotCol, uint32_t kNum, uint32_t segOff, uint32_t count,
                                        uint32_t rows)
{
    // 超出单次派发上界的兜底：按 RES_MAX_TILES 个 tile 分段处理
    for (uint32_t base = 0; base < count; base += RES_MAX_TILES * RES_VEC_FLOATS) {
        const uint32_t rest = count - base;
        const uint32_t seg = rest > RES_MAX_TILES * RES_VEC_FLOATS ? RES_MAX_TILES * RES_VEC_FLOATS : rest;
        const uint32_t tiles = (seg + RES_VEC_FLOATS - 1) / RES_VEC_FLOATS;
        uint32_t group = RES_ROW_GROUP;
        if (tiles > 5U) {
            group = 2U;
        }
        if (tiles > 9U) {
            group = 1U;
        }
        // 同一行组内的行共享更新段（行组起点为 4 的倍数，必落在同一个 8 对齐块内）
        for (uint32_t r = 0; r < rows; r += group) {
            const uint32_t g = rows - r < group ? rows - r : group;
            const uint32_t off = r * tbPitch;
            const uint32_t piv = pivotCol + r;
            if (g == 4U) {
                CholeskyResTrailTiles<4, 5>(tb + off, tbPitch, pb, pbPitch, piv, kNum, segOff + base, seg);
            } else if (g == 3U) {
                CholeskyResTrailTiles<3, 5>(tb + off, tbPitch, pb, pbPitch, piv, kNum, segOff + base, seg);
            } else if (g == 2U) {
                CholeskyResTrailTiles<2, 9>(tb + off, tbPitch, pb, pbPitch, piv, kNum, segOff + base, seg);
            } else {
                CholeskyResTrailTiles<1, 10>(tb + off, tbPitch, pb, pbPitch, piv, kNum, segOff + base, seg);
            }
        }
    }
}
#endif

// UB 队列缓冲的物理尺寸：逻辑尺寸按 VEC_REG_BYTES 向上取整后再加一个寄存器尾护。
// regbase 的 Level-2 向量 API 每 repeat 以「无掩码整寄存器」装载源操作数：
// asc/impl/basic_api/dav_3510/kernel_operator_vec_binary_scalar_impl.h:38 的
// Reg::LoadAlign(srcReg, src + i * repeatStride) 命中 asc/include/basic_api/reg_compute/
// kernel_reg_compute_datacopy_intf.h:35 的无掩码重载（带掩码重载在同文件 :72），
// 装载宽度 repeatStride*sizeof(T) = GetVecLen()/sizeof(T)*REG_NUM*sizeof(T) = VEC_REG_BYTES
// （本算子仅实例化 T=float，走 RegTraitNumOne 即 REG_NUM=1）；计算(:39)与存储(:40)才带掩码。
// 故源缓冲必须容纳 (元素偏移字节 + AlignUp(count*sizeof(T), VEC_REG_BYTES))；
// 各调用点均满足 偏移字节+count*sizeof(T) <= 逻辑尺寸，尾护一个寄存器即覆盖该上界
__aicore__ inline uint64_t VecRegGuardedBytes(uint64_t logicalBytes)
{
    return (logicalBytes + VEC_REG_BYTES - 1) / VEC_REG_BYTES * VEC_REG_BYTES + VEC_REG_BYTES;
}

// count==1 同样走普通向量 Muls：源缓冲尺寸已由 VecRegGuardedBytes 保证容纳整寄存器无掩码装载
__aicore__ inline void ScaleCholesky(LocalTensor<float>& dst, float scale, uint32_t count)
{
    Muls(dst, dst, scale, count);
}

template <typename T>
class Cholesky {
public:
    __aicore__ inline Cholesky(){};
    __aicore__ inline void InitTril(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const CholeskyTilingData* tilingData,
                                    TPipe* pipe, bool cube = false, bool resident = false);
    __aicore__ inline void InitTriu(GM_ADDR self, GM_ADDR out, GM_ADDR workspace, const CholeskyTilingData* tilingData,
                                    TPipe* pipe, bool cube = false, bool resident = false);
    __aicore__ inline void ProcessTril();
    __aicore__ inline void ProcessTriu();
    // Cube（AIC Schur）路径：入口与实现只在 TilingKey.cube==true 的实例化里被调用
    __aicore__ inline void ProcessTriuCube();
    __aicore__ inline void ProcessTrilCube();

private:
    __aicore__ inline void SyncPipeVToS();
    __aicore__ inline void SyncPipeSToV();
    __aicore__ inline void SyncPipeMte2ToV();
    __aicore__ inline void SyncPipeMte2ToS();
    __aicore__ inline void SyncPipeMte3ToS();
    __aicore__ inline void SyncPipeVToMte3();
    __aicore__ inline void GetTilingData(const CholeskyTilingData* tilingData);
    __aicore__ inline void GetGroupGeometry(uint64_t remaining);
    __aicore__ inline void FirstColumn(uint64_t offset);
    __aicore__ inline void SecondToNColumn(uint32_t index, uint64_t offset);
    __aicore__ inline void FirstRow(uint64_t offset);
    __aicore__ inline void SecondToNRow(uint32_t index, uint64_t offset);
    __aicore__ inline void FactorPanelTriu(uint32_t panelStart, uint32_t panelEnd, bool firstPanel, bool narrow);
    __aicore__ inline void UpdatePanelRowTrailing(uint32_t panelStart, uint32_t panelEnd, bool firstPanel, bool active);
    __aicore__ inline void UpdateTrailingTriu(uint32_t panelStart, uint32_t panelEnd, bool firstPanel, bool active,
                                              bool narrow);
    // 协同面板路径非末面板的 64×64 面板块分解（寄存器驻留 VF 行链，FactorPanelTriu 的 narrow 路径）
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    __aicore__ inline void FactorPanelBlockVF(uint32_t panelStart, uint32_t panelEnd);
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    __aicore__ inline bool ProcessDiagonalMatrix();
    __aicore__ inline void RunUpperPanels(bool active);
    __aicore__ inline void TransposeAllMatrices();
    __aicore__ inline void TransposeUpperToLowerTiles();
    __aicore__ inline void ZeroLowerTriangles(bool needed);
    __aicore__ inline void RunUpperPanelsCube();
    __aicore__ inline void InitUpperTriangleFromInput();
    // upper=false 的源语义：out 上三角 = 输入下三角的转置（torch 只读下三角）
    __aicore__ inline void InitTrilInputFromLower();
    // 行组预置（协同路径与批量驻留路径共用）：对连续的 rows 个输出行 [row0, row0+rows)，
    // 把输入第 row 列转置写到 out 第 row 行的 [row, N)。rows 须不超过 CHUNK。
    template <uint32_t CHUNK>
    __aicore__ inline void InitTrilRowsFromLower(uint64_t matBase, uint32_t row0, uint32_t rows,
                                                 const LocalTensor<T>& buf);
    __aicore__ inline void InitUtTransposeIndex();
    __aicore__ inline void UpdatePanelRowTrailingCube(uint32_t panelStart, uint32_t panelEnd, bool firstPanel);
    __aicore__ inline void CubeSchurPanel(uint32_t panelStart, uint32_t panelEnd);
    __aicore__ inline void InitCubeBuffers(TPipe* pipe);
    __aicore__ inline void CubeUtCopyIn(const GlobalTensor<T>& src, uint32_t rowOffset, uint32_t rows,
                                        const LocalTensor<T>& l1Dst);
    __aicore__ inline void CubeLoadA(const LocalTensor<T>& l1Src, uint32_t mExt, const LocalTensor<T>& l0Dst);
    __aicore__ inline void CubeLoadB(const LocalTensor<T>& l1Src, uint32_t nExt, const LocalTensor<T>& l0Dst);
    // 批量驻留路径（TilingKey.resident）：每核独立完成整矩阵分解，核间无 SyncAll
    __aicore__ inline void InitResident(TPipe* pipe, bool lower);
    // N=1 的批量驻留路径：逐元素开方，不逐矩阵循环
    __aicore__ inline void SqrtBatchResident();
    template <bool upper>
    __aicore__ inline void ProcessResident();
    template <bool upper>
    __aicore__ inline void ResFactorMatrix(uint64_t offset);
    template <bool upper>
    __aicore__ inline void ResUpdateTrailing(uint64_t offset, uint32_t panelStart, uint32_t panelEnd,
                                             uint64_t panelOff);
    __aicore__ inline void TransposeBatchResident();
#endif

    template <typename T1, typename T2>
    __aicore__ inline T1 CeilDiv(T1 a, T2 b)
    {
        return b == 0 ? a : (a + b - 1) / b;
    }

    __aicore__ inline uint32_t AlignToSlot(uint32_t elements)
    {
        constexpr uint32_t SLOT = BASIC_BLOCK / sizeof(float);
        return (elements + SLOT - 1) / SLOT * SLOT;
    }

private:
    uint32_t blockIdx_ = 0;
    uint32_t blockDim_ = 0;
    // 批量分组调度（仅 cooperative_）：每个矩阵由 groupCores_ 个核协同（lane_ 为组内序号），
    // 全核被切成 groupNum_ 个组，组 g 处理矩阵 {g, g+groupNum_, ...}。groupCores_==1 时
    // 退化为「每核一矩阵」，groupCores_==blockDim_ 时退化为「全核逐矩阵串行」（原行为）。
    uint32_t groupCores_ = 1;
    uint32_t groupNum_ = 1;
    uint32_t lane_ = 0;
    uint32_t group_ = 0;
    uint32_t matSizeN_ = 0;
    uint64_t matrixNumCount_ = 0;
    uint32_t blockSize_ = 0;
    // 协同面板模式（regbase 三架构走协同面板；非 regbase 不进入该分支）
    bool cooperative_ = false;
    // 小矩阵（M<=256）启用 Kahan 补偿点积，抑制病态输入下的 fp32 累积舍入
    bool useCompensated_ = false;
    // upper=false 时源矩阵已（按 torch 下三角语义）预置到 out 的上三角，全流程从 out 取源
    bool inputInOut_ = false;
    __gm__ T* selfBase_ = nullptr;
    __gm__ T* outBase_ = nullptr;
    T invSqrtA11_ = 0.0f; // 存储首主元缩放因子，避免重复计算和直接访问GM内存
    T zero_ = 0.0f;
    T one_ = 1.0f;

    TQue<QuePosition::VECIN, BUFFER_NUM> matAQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> matLeftQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> matRightQueue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> matResultQueue_;
    // Kahan 补偿点积的累加器/补偿/临时区（仅 useCompensated_ 时访问）
    TBuf<TPosition::VECCALC> compensatedBuf_;

    // Cube 路径：-Uᵀ / Uᵀ workspace 与 AIC 侧 L1/L0 缓冲
    GlobalTensor<T> cubeUtNegGm_;
    GlobalTensor<T> cubeUtGm_;
    bool cubeActive_ = false;
    uint32_t cubeNum_ = 0;
    uint32_t cubeIdx_ = 0;
    TBuf<TPosition::A1> cubeL1ABuf_;
    TBuf<TPosition::B1> cubeL1BBuf_;
    TBuf<TPosition::A2> cubeL0ABuf_;
    TBuf<TPosition::B2> cubeL0BBuf_;
    TBuf<TPosition::CO1> cubeL0CBuf_;
    TBuf<TPosition::VECCALC> cubeUtBuf0_;
    TBuf<TPosition::VECCALC> cubeUtBuf1_;
    TBuf<TPosition::VECCALC> cubeUtIdxBuf_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> matLQueue_;

    // 批量驻留路径：resBuf_ 按 pitch 对齐的行距切分为整矩阵（full）/ 面板块 + 尾随行块（流式）
    bool resident_ = false;
    bool residentFull_ = false;
    uint32_t resPitch_ = 0;
    uint32_t resTrailRows_ = 0;
    TBuf<TPosition::VECCALC> resBuf_;
    LocalTensor<T> resMatT_;
    LocalTensor<T> resTrailT_;
    // 批量驻留路径 upper=false 的下三角预置缓冲（RES_TX_SLOTS 个 32B 槽，仅 InitTril 分配）
    TBuf<TPosition::VECCALC> resTxBuf_;
    uint32_t resTxGroup_ = 1; // 预置合批行数（受 UB 预算约束，[1, RES_TX_GROUP_MAX]）

    GlobalTensor<T> matAGM_;
    GlobalTensor<T> outGM_;
    GlobalTensor<T> workspaceFlagGM_;
    // 面板分解（串行段）→ 并行阶段 A 的通道：每面板每行一个 1/U[i,i]，按组隔离
    GlobalTensor<T> workspaceScaleGM_;

    // 辅助函数声明
    __aicore__ inline void ProcessColumnDotProduct(LocalTensor<T>& matLLocal, LocalTensor<T>& matLeftLocal,
                                                   LocalTensor<T>& matRightLocal, LocalTensor<T>& matResultLocal,
                                                   uint32_t index, uint64_t offset, uint32_t blockStart,
                                                   uint32_t count);

    __aicore__ inline void ProcessRowDotProduct(LocalTensor<T>& matLLocal, LocalTensor<T>& matLeftLocal,
                                                LocalTensor<T>& matRightLocal, LocalTensor<T>& matResultLocal,
                                                uint32_t index, uint64_t offset, uint32_t blockStart, uint32_t count);

    __aicore__ inline T ComputeScaleFactor(const LocalTensor<T>& matLLocal);
    // 小矩阵补偿点积：dst = Σ_k pivot[pivotBase + k*pivotStride] * src[k*srcStride]，
    // 使用 Kahan 补偿求和。调用前必须保证 useCompensated_ 为真（compensatedBuf_ 已初始化）。
    __aicore__ inline void CompensatedMulAccum(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t srcStride,
                                               const LocalTensor<T>& pivot, uint32_t pivotBase, uint32_t pivotStride,
                                               uint32_t width, uint32_t cols);
    __aicore__ inline void SyncSingleMatrix();
};

template <typename T>
__aicore__ inline void Cholesky<T>::SyncPipeVToS()
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SyncPipeSToV()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SyncPipeMte2ToV()
{
    event_t eventIDMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SyncPipeMte2ToS()
{
    event_t eventIDMTE2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIDMTE2ToS);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SyncPipeMte3ToS()
{
    event_t eventIDMTE3ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
    WaitFlag<HardEvent::MTE3_S>(eventIDMTE3ToS);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SyncPipeVToMte3()
{
    event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
}

template <typename T>
__aicore__ inline void Cholesky<T>::GetTilingData(const CholeskyTilingData* tilingData)
{
    matSizeN_ = tilingData->matSizeN;
    matrixNumCount_ = tilingData->matrixNumCount;
    blockSize_ = tilingData->blockSize;
    useCompensated_ = matSizeN_ > 0 && matSizeN_ <= CHOLESKY_COMP_MAX_M;
}

// 分组几何：C = max(1, blockDim / B)，G = blockDim / C。
// B >= blockDim 时 C=1（每核一矩阵、ceil(B/blockDim) 波）；B < blockDim 时 G*C <= blockDim 且
// G >= B（一批内所有矩阵同时推进，剩余核作为空组只参与 SyncAll）。
template <typename T>
__aicore__ inline void Cholesky<T>::GetGroupGeometry(uint64_t remaining)
{
    if (remaining == 0 || blockDim_ == 0) {
        groupCores_ = 1;
        groupNum_ = 1;
        lane_ = blockIdx_;
        group_ = 0;
        return;
    }
    uint32_t cores = remaining >= blockDim_ ? 1U : blockDim_ / static_cast<uint32_t>(remaining);
    groupCores_ = cores == 0 ? 1 : cores;
    groupNum_ = blockDim_ / groupCores_;
    lane_ = blockIdx_ % groupCores_;
    group_ = blockIdx_ / groupCores_;
}

template <typename T>
__aicore__ inline void Cholesky<T>::SyncSingleMatrix()
{
    // 原版语义：仅单矩阵（逐列路径）跨核同步；批量每核独立禁止 SyncAll（到达数不匹配会死锁）
    if (matrixNumCount_ == 1) {
        AscendC::SyncAll();
    }
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
template <typename T>
__aicore__ inline bool Cholesky<T>::ProcessDiagonalMatrix()
{
    if (matrixNumCount_ != 1) {
        return false;
    }
    bool allPositiveDiagonal = true;
    if ASCEND_IS_AIV {
        bool localPositiveDiagonal = true;
        LocalTensor<T> scanLocal = matAQueue_.AllocTensor<T>();
        for (uint32_t row = blockIdx_; row < matSizeN_ && localPositiveDiagonal; row += blockDim_) {
            for (uint32_t column = 0; column < matSizeN_ && localPositiveDiagonal; column += blockSize_) {
                uint32_t count = matSizeN_ - column > blockSize_ ? blockSize_ : matSizeN_ - column;
                DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                DataCopyPad(scanLocal, matAGM_[static_cast<uint64_t>(row) * matSizeN_ + column], copyParams, padParams);
                SyncPipeMte2ToS();
                for (uint32_t offset = 0; offset < count; ++offset) {
                    const T value = scanLocal.GetValue(offset);
                    const bool valid = column + offset == row ? (value > zero_ && value <= MAX_FINITE_FLOAT) :
                                                                value == zero_;
                    if (!valid) {
                        localPositiveDiagonal = false;
                        break;
                    }
                }
            }
        }
        matAQueue_.FreeTensor(scanLocal);
        LocalTensor<T> flagLocal = matAQueue_.AllocTensor<T>();
        Duplicate(flagLocal, localPositiveDiagonal ? zero_ : one_, 1);
        SyncPipeVToMte3();
        DataCopyExtParams flagCopyParams{1, sizeof(T), 0, 0, 0};
        DataCopyPad(workspaceFlagGM_[blockIdx_], flagLocal, flagCopyParams);
        SyncPipeMte3ToS();
        matAQueue_.FreeTensor(flagLocal);
    }
    // MIX launches include AIC participants in the same vote and early-return decision.
    if (cubeActive_) {
        AscendC::SyncAll<false>();
    } else {
        SyncSingleMatrix();
    }
    if ASCEND_IS_AIV {
        LocalTensor<T> flagLocal = matAQueue_.AllocTensor<T>();
        DataCopyExtParams oneVoteParams{1, sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> oneVotePadParams{false, 0, 0, 0};
        for (uint32_t core = 0; core < blockDim_; ++core) {
            DataCopyPad(flagLocal, workspaceFlagGM_[core], oneVoteParams, oneVotePadParams);
            SyncPipeMte2ToS();
            if (flagLocal.GetValue(0) != zero_) {
                allPositiveDiagonal = false;
                break;
            }
        }
        matAQueue_.FreeTensor(flagLocal);
    }
    if ASCEND_IS_AIC {
        for (uint32_t core = 0; core < blockDim_; ++core) {
            if (workspaceFlagGM_.GetValue(core) != zero_) {
                allPositiveDiagonal = false;
                break;
            }
        }
    }
    if (!allPositiveDiagonal) {
        return false;
    }
    if ASCEND_IS_AIV {
        const uint64_t elementCount = static_cast<uint64_t>(matSizeN_) * matSizeN_;
        asc_vf_call<CholeskyDiagonalVf>(dim3(DIAGONAL_SCAN_THREADS), elementCount, matSizeN_,
                                        (__gm__ float*)matAGM_.GetPhyAddr(), (__gm__ float*)outGM_.GetPhyAddr());
    }
    if (cubeActive_) {
        AscendC::SyncAll<false>();
    }
    return true;
}
#endif

template <typename T>
__aicore__ inline void Cholesky<T>::InitTril(GM_ADDR self, GM_ADDR out, GM_ADDR workspace,
                                             const CholeskyTilingData* tilingData, TPipe* pipe, bool cube,
                                             bool resident)
{
    blockIdx_ = GetBlockIdx();
    blockDim_ = GetBlockNum();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // MIX 下发时 GetBlockNum() 返回 AIC 数，AIV 的 BlockIdx 空间是 aicNum * CUBE_AIV_PER_AIC；
    // cube 键 2/3 要求 MIX(AIC:AIV = 1:2)，9201/9202 上为 MIX(AIC:AIV = 1:1)；AIV_ONLY 不属于其支持的启动配置。
    // 此处按实际 task ratio 设置资源，不提供 AIV_ONLY 的 Cube 计算降级路径。
    bool mixLaunch = true;
    if ASCEND_IS_AIV {
        mixLaunch = GetTaskRatio() == CUBE_AIV_PER_AIC; // AIV 的 GetTaskRatio() 即每个 AIC 配备的 AIV 数
    }
    cubeActive_ = cube && mixLaunch;
    if (cubeActive_) {
        // GetBlockNum() 是 AIC 数，AIV 数为 CUBE_AIV_PER_AIC 倍（GetBlockIdx 在 AIV 上即 0..AIV 数-1）
        blockDim_ = static_cast<uint32_t>(GetBlockNum()) * CUBE_AIV_PER_AIC;
        cubeNum_ = static_cast<uint32_t>(GetBlockNum());
        cubeIdx_ = static_cast<uint32_t>(GetBlockIdx());
    }
#endif
    GetTilingData(tilingData);
    // regbase（3510/9201/9202）：面板算法是唯一路径（批量也走分组并行面板），旧逐列算法仅保留给非 regbase 代际（如
    // arch22）
    cooperative_ = true;
    selfBase_ = (__gm__ T*)self;
    outBase_ = (__gm__ T*)out;

    matAGM_.SetGlobalBuffer(selfBase_, matSizeN_ * matSizeN_ * matrixNumCount_);
    outGM_.SetGlobalBuffer(outBase_, matSizeN_ * matSizeN_ * matrixNumCount_);
    // kernel 入参 workspace 是整块 workspace 基址，前 RESERVED_WORKSPACE(16MB) 为系统/lib-API
    // 保留区，必须经 GetUserWorkspace() 偏移后才能放算子私有数据；Host 侧申报 保留区+用户区
    // （blockDim 个 float，32B 对齐）。CPU 仿真下 GetUserWorkspace() 原样返回，故 UT 无法暴露漏偏移。
    workspaceFlagGM_.SetGlobalBuffer((__gm__ T*)GetUserWorkspace(workspace), blockDim_);
    // 用户区布局：[0, blockDim) 保留 | [blockDim, blockDim + blockDim*PANEL_WIDTH) 面板缩放因子
    // 下标 = group_ * CHOLESKY_PANEL_WIDTH + (行在面板内的序号)；host 侧按同一公式申报
    workspaceScaleGM_.SetGlobalBuffer((__gm__ T*)GetUserWorkspace(workspace) + AlignToSlot(blockDim_),
                                      static_cast<uint64_t>(blockDim_) * CHOLESKY_PANEL_WIDTH);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // 批量驻留路径：不使用协同/cube 的 TQue 缓冲，单独按 pitch 布局分配 UB 后直接返回
    if (resident) {
        InitResident(pipe, true);
        return;
    }
    if (cubeActive_) {
        // Cube 路径 UB：阶段 A 列块固定 CUBE_PHASE_COLS(64)，accTile / 转置块恒为 64×64；
        // 相位 B（UpdateTrailingTriu）不再调用，故 matRight 从 512 列的 128 KiB 降到 16 KiB。
        const uint64_t cubeTileBytes = static_cast<uint64_t>(CUBE_UT_TILE_ELEMS) * sizeof(T);
        const uint64_t cubeSlotBytes = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH + 1U) * BASIC_BLOCK;
        const uint64_t cubePanelBytes = cubeSlotBytes > cubeTileBytes ? cubeSlotBytes : cubeTileBytes;
        const uint64_t cubeTmpBytes = static_cast<uint64_t>(CUBE_PHASE_COLS) * sizeof(T);
        pipe->InitBuffer(matAQueue_, BUFFER_NUM, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(matLQueue_, BUFFER_NUM, VecRegGuardedBytes(cubePanelBytes));
        pipe->InitBuffer(matLeftQueue_, BUFFER_NUM, VecRegGuardedBytes(cubePanelBytes));
        pipe->InitBuffer(matRightQueue_, BUFFER_NUM, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(matResultQueue_, BUFFER_NUM, VecRegGuardedBytes(cubeTmpBytes));
        pipe->InitBuffer(cubeUtBuf0_, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(cubeUtBuf1_, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(cubeUtIdxBuf_, static_cast<uint64_t>(CUBE_UT_TILE_ELEMS) * sizeof(uint32_t));
        if ASCEND_IS_AIC {
            InitCubeBuffers(pipe);
        }
        // 用户区尾部：[.. , +64*M) 为 -Uᵀ，[+64*M, +128*M) 为 Uᵀ（host 按同一公式申报）
        const uint64_t utElems = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH) * matSizeN_;
        __gm__ T* userBase = (__gm__ T*)GetUserWorkspace(workspace);
        const uint64_t utOff = AlignToSlot(blockDim_) + static_cast<uint64_t>(blockDim_) * CHOLESKY_PANEL_WIDTH;
        cubeUtGm_.SetGlobalBuffer(userBase + utOff, utElems);
        cubeUtNegGm_.SetGlobalBuffer(userBase + utOff + utElems, utElems);
        return;
    }
    if (cooperative_) {
        // 协同面板路径（regbase）：Schur 补驻留 outGM 尾部区域，2D 面板块需要
        // 更大搬运缓冲。matLeft 需容纳面板 slotted 主元拷贝（CHOLESKY_PANEL_WIDTH × slot 元素）。
        // 非 regbase 走原版逐列路径，保持原版批量缓冲布局（matLeft/matResult = columnBufferSize）
        // 字节口径：matA 需容纳 R4_TRAILING_ROW_BLOCK 行 × blockSize 列；matL(matPivot) 需容纳
        // 面板列槽位((P+1)*slot) 或 U 面板列块(P × R4_TRAILING_ROW_BLOCK)，取大者
        const uint64_t aBufferSize = static_cast<uint64_t>(R4_TRAILING_ROW_BLOCK) * CHOLESKY_SCHUR_COLS * sizeof(T);
        const uint64_t panelSlotBytes = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH + 1U) * BASIC_BLOCK;
        const uint64_t panelTileBytes = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH) * R4_TRAILING_ROW_BLOCK * sizeof(T);
        const uint64_t panelBufferSize = panelSlotBytes > panelTileBytes ? panelSlotBytes : panelTileBytes;
        const uint64_t rightBufferSize = static_cast<uint64_t>(CHOLESKY_SCHUR_COLS) * CHOLESKY_PANEL_WIDTH * sizeof(T);
        const uint64_t tmpBufferSize = static_cast<uint64_t>(CHOLESKY_SCHUR_COLS) * sizeof(T);
        pipe->InitBuffer(matAQueue_, BUFFER_NUM, VecRegGuardedBytes(aBufferSize));
        pipe->InitBuffer(matLQueue_, BUFFER_NUM, VecRegGuardedBytes(panelBufferSize));
        pipe->InitBuffer(matLeftQueue_, BUFFER_NUM, VecRegGuardedBytes(panelBufferSize));
        pipe->InitBuffer(matRightQueue_, BUFFER_NUM, VecRegGuardedBytes(rightBufferSize));
        pipe->InitBuffer(matResultQueue_, BUFFER_NUM, VecRegGuardedBytes(tmpBufferSize));
        if (useCompensated_) {
            pipe->InitBuffer(compensatedBuf_, VecRegGuardedBytes(static_cast<uint64_t>(CHOLESKY_COMP_SLOTS) *
                                                                 CHOLESKY_COMP_MAX_M * sizeof(T)));
        }
        return;
    }
#endif

    // 使用分块大小计算buffer，减少UB内存使用
    uint64_t columnBufferSize = VecRegGuardedBytes(blockSize_ * BASIC_BLOCK);
    uint64_t rowBufferSize = VecRegGuardedBytes(CeilDiv(blockSize_ * sizeof(T), BASIC_BLOCK) * BASIC_BLOCK);

    pipe->InitBuffer(matAQueue_, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matLQueue_, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matLeftQueue_, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matRightQueue_, BUFFER_NUM, VecRegGuardedBytes(CHUNK_BUFFER_BYTES));
    pipe->InitBuffer(matResultQueue_, BUFFER_NUM, rowBufferSize);
}

// 协同模式：对 base 偏移处的单个矩阵执行上三角右看面板算法
// 协同模式：对 base 偏移处的单个矩阵执行上三角右看面板算法（regbase）。
// 面板间同步无条件 SyncAll：调用方保证所有核执行同一矩阵序列（单矩阵或协同批量）
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
template <typename T>
__aicore__ inline void Cholesky<T>::RunUpperPanels(bool active)
{
    for (uint32_t panelStart = 0; panelStart < matSizeN_; panelStart += CHOLESKY_PANEL_WIDTH) {
        const uint32_t panelEnd = panelStart + CHOLESKY_PANEL_WIDTH < matSizeN_ ? panelStart + CHOLESKY_PANEL_WIDTH :
                                                                                  matSizeN_;
        const bool firstPanel = panelStart == 0;
        // 窄化前提：组内至少 2 核（否则面板行段拆并行无收益，只多付 1 次屏障 + 主元重算）。
        // 不再看尾随宽度：三个面板阶段均为寄存器驻留 VF 链，多核组的非末面板恒走 narrow，
        // 属主不再为它们跑整行尾随的 Level-2 分解；单核组保持原 wide 路径
        const bool narrow = groupCores_ >= 2U;
        // 面板属主 = 组内轮转（原实现为全体核轮转，等价于 groupCores_==blockDim_ 且单组）
        if (active && lane_ == (panelStart / CHOLESKY_PANEL_WIDTH) % groupCores_) {
            FactorPanelTriu(panelStart, panelEnd, firstPanel, narrow);
        }
        // SyncAll 是全体核屏障：所有核（含空组）都必须无条件到达，次数只由 matSizeN_ 决定
        AscendC::SyncAll();
        if (panelEnd < matSizeN_) {
            if (narrow) {
                // 阶段 A 的 U 尾随段是阶段 B 的输入 ⇒ 必须再插一次全核屏障
                if (active) {
                    UpdatePanelRowTrailing(panelStart, panelEnd, firstPanel, active);
                }
                AscendC::SyncAll();
            }
            if (active) {
                UpdateTrailingTriu(panelStart, panelEnd, firstPanel, active, narrow);
            }
            AscendC::SyncAll();
        }
    }
}

// 全部矩阵的原地转置（一次性、全核共享）。VF 的 grid-stride 由 gridDim.x = 本次 launch 核数
// 决定，无法按组裁剪，故把转置从「每矩阵紧跟面板」改为「全部分解完成后统一执行」；
// 各矩阵区域互不相交，任意核数/任意顺序都写出同一结果（与逐矩阵版本逐位相同）。
template <typename T>
__aicore__ inline void Cholesky<T>::ZeroLowerTriangles(bool needed)
{
    if (!needed) {
        return;
    }
    // 一次调用覆盖整批（逐矩阵多次 asc_vf_call 的启动开销对小批量 upT 用例有 3–11% 回退）
    const uint64_t elementsPerMatrix = static_cast<uint64_t>(matSizeN_) * matSizeN_;
    const uint64_t total = elementsPerMatrix * matrixNumCount_;
    if (total > 0) {
        asc_vf_call<CholeskyZeroLowerVf>(dim3(DIAGONAL_SCAN_THREADS), total, elementsPerMatrix, matSizeN_,
                                         (__gm__ float*)outBase_);
    }
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    AscendC::SyncAll();
}

// Cube 路径的下三角输出：按 64×64 tile 做「上三角→下三角」成对搬运。
// 不能用 TransposeAllMatrices 的 SIMT VF：MIX launch 下 AIC 的 Fixpipe 原子加写入不经过 AIV 的
// D-cache，VF 的普通 global load 实测读到 0（导致下三角 93% 为 0；对照：同 seed 的 upper=True
// 输出逐位正确、且跳过转置时 upper 输出与 upper=True 逐位相同 ⇒ 计算无误，只有 VF 读失效）。
// MTE2 的 GM→UB 读路径与 AIC 写入是一致的（阶段 A 就靠它读上一面板的 Schur 结果），故改为
// MTE2 读 tile → UB 标量转置 → MTE3 写回下三角 tile + 清零上三角 tile。
// 前提：cube 路径由 host tiling 保证 M % 64 == 0（cholesky_tiling_arch35.cpp CUBE_MIN_MATRIX_SIZE 段）。
template <typename T>
__aicore__ inline void Cholesky<T>::TransposeUpperToLowerTiles()
{
    if (matrixNumCount_ == 0 || matSizeN_ % CUBE_BASE_M != 0) {
        return;
    }
    const uint32_t nBlk = matSizeN_ / CUBE_BASE_M;
    const uint64_t tilesPerMatrix = static_cast<uint64_t>(nBlk) * (nBlk + 1U) / 2U;
    const uint64_t totalTiles = tilesPerMatrix * matrixNumCount_;
    LocalTensor<T> srcTile = cubeUtBuf0_.GetWithOffset<T>(CUBE_UT_TILE_ELEMS, 0);
    LocalTensor<T> dstTile = cubeUtBuf1_.GetWithOffset<T>(CUBE_UT_TILE_ELEMS, 0);
    const uint32_t rowGapBytes = static_cast<uint32_t>((matSizeN_ - CUBE_BASE_M) * sizeof(T));
    uint64_t idx = 0;
    for (uint64_t mat = 0; mat < matrixNumCount_; ++mat) {
        const uint64_t matBase = mat * static_cast<uint64_t>(matSizeN_) * matSizeN_;
        for (uint32_t bi = 0; bi < nBlk; ++bi) {
            for (uint32_t bj = bi; bj < nBlk; ++bj, ++idx) {
                if (idx % static_cast<uint64_t>(blockDim_) != static_cast<uint64_t>(blockIdx_)) {
                    continue;
                }
                const uint64_t upOff = matBase + static_cast<uint64_t>(bi * CUBE_BASE_M) * matSizeN_ +
                                       static_cast<uint64_t>(bj) * CUBE_BASE_M;
                const uint64_t loOff = matBase + static_cast<uint64_t>(bj * CUBE_BASE_M) * matSizeN_ +
                                       static_cast<uint64_t>(bi) * CUBE_BASE_M;
                DataCopyExtParams readCp{CUBE_BASE_M, static_cast<uint32_t>(CUBE_BASE_M * sizeof(T)), rowGapBytes, 0,
                                         0};
                DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
                DataCopyPad(srcTile, outGM_[upOff], readCp, padParams);
                SyncPipeMte2ToS();
                for (uint32_t r = 0; r < CUBE_BASE_M; ++r) {
                    for (uint32_t c = 0; c < CUBE_BASE_M; ++c) {
                        // dstTile[r][c] = srcTile[c][r]；对角 tile 的严格上三角（r<c）清零
                        T v = (bi == bj && r < c) ? T(0) : srcTile.GetValue(c * CUBE_BASE_M + r);
                        dstTile.SetValue(r * CUBE_BASE_M + c, v);
                    }
                }
                SetFlag<HardEvent::S_MTE3>(CUBE_EVENT_ID);
                WaitFlag<HardEvent::S_MTE3>(CUBE_EVENT_ID);
                if (bi != bj) {
                    SetFlag<HardEvent::S_V>(CUBE_EVENT_ID);
                    WaitFlag<HardEvent::S_V>(CUBE_EVENT_ID);
                    Duplicate(srcTile, T(0), CUBE_UT_TILE_ELEMS);
                    SyncPipeVToMte3();
                }
                DataCopyExtParams writeCp{CUBE_BASE_M, static_cast<uint32_t>(CUBE_BASE_M * sizeof(T)), 0, rowGapBytes,
                                          0};
                if (bi == bj) {
                    DataCopyPad(outGM_[upOff], dstTile, writeCp);
                } else {
                    DataCopyPad(outGM_[loOff], dstTile, writeCp);
                    DataCopyPad(outGM_[upOff], srcTile, writeCp);
                }
                SyncPipeMte3ToS();
            }
        }
    }
}

template <typename T>
__aicore__ inline void Cholesky<T>::TransposeAllMatrices()
{
    const uint64_t elementsPerMatrix = static_cast<uint64_t>(matSizeN_) * matSizeN_;
    for (uint64_t m = 0; m < matrixNumCount_; ++m) {
        asc_vf_call<CholeskyTransposeSwapVf>(dim3(DIAGONAL_SCAN_THREADS), elementsPerMatrix, matSizeN_,
                                             (__gm__ float*)(outBase_ + m * elementsPerMatrix));
    }
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
    AscendC::SyncAll();
}
#endif

template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTril()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    if (resident_) {
        ProcessResident<false>();
        return;
    }
    if (ProcessDiagonalMatrix()) {
        return;
    }
    if (cooperative_) {
        // 协同模式（单矩阵或大维度批量）：upper=false 时只读输入下三角（与 torch.linalg.cholesky
        // 一致）。先把下三角转置写进 out 上三角，再以 out 为源做上三角分解，最后把 U 转置回 L。
        // 批量为 0（空 batch）时整段跳过，不产生任何 SyncAll。
        if (matrixNumCount_ == 0) {
            return;
        }
        inputInOut_ = true;
        InitTrilInputFromLower();
        AscendC::SyncAll();
        uint64_t done = 0;
        while (done < matrixNumCount_) {
            GetGroupGeometry(matrixNumCount_ - done);
            const uint64_t m = static_cast<uint64_t>(group_) + done;
            done += groupNum_;
            const bool active = group_ < groupNum_ && m < matrixNumCount_;
            if (active) {
                const uint64_t offset = m * matSizeN_ * matSizeN_;
                matAGM_.SetGlobalBuffer(selfBase_ + offset, matSizeN_ * matSizeN_);
                outGM_.SetGlobalBuffer(outBase_ + offset, matSizeN_ * matSizeN_);
            }
            RunUpperPanels(active);
        }
        TransposeAllMatrices();
        return;
    }
#endif
    // 非 regbase / 非协同批量：原版每核一矩阵（单矩阵 offsetPrefix=0），单矩阵逐列 SyncAll
    if (blockIdx_ < blockDim_) {
        auto loopTimes = matrixNumCount_ == 1 ? 0 : matrixNumCount_ / blockDim_;
        for (uint64_t loopIndex = 0; loopIndex <= loopTimes; loopIndex++) {
            uint64_t offsetPrefix = matrixNumCount_ == 1 ? 0 : blockIdx_ + blockDim_ * loopIndex;
            if (offsetPrefix < matrixNumCount_) {
                uint64_t offset = offsetPrefix * matSizeN_ * matSizeN_;
                FirstColumn(offset);
                SyncSingleMatrix();
                for (uint32_t index = 1; index < matSizeN_; index++) {
                    SecondToNColumn(index, offset);
                    SyncSingleMatrix();
                }
            }
        }
    }
}

template <typename T>
__aicore__ inline void Cholesky<T>::FirstColumn(uint64_t offset)
{
    LocalTensor<T> matALocal = matAQueue_.AllocTensor<T>();
    if (matrixNumCount_ == 1) {
        // 单元素 DataCopyPad 搬入首主元后经 MTE2_S 同步再标量读取，避免逐元素 GM 访问
        DataCopyExtParams pivotCopyParams{1, sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> pivotPadParams{false, 0, 0, 0};
        DataCopyPad(matALocal, matAGM_[offset], pivotCopyParams, pivotPadParams);
        SyncPipeMte2ToS();
        T a11 = matALocal.GetValue(0);
        ascendc_assert(a11 > 0.0f && a11 <= MAX_FINITE_FLOAT,
                       "The factorization could not be completed because the input is not positive-definite.");
        invSqrtA11_ = T(1 / sqrt(a11));
    }

    // 核内分块处理，每次处理blockSize大小的数据
    for (uint32_t blockStart = 0; blockStart < matSizeN_; blockStart += blockSize_) {
        if (matrixNumCount_ == 1 && (blockStart / blockSize_) % blockDim_ != blockIdx_) {
            continue;
        }
        uint32_t count = (matSizeN_ - blockStart) > blockSize_ ? blockSize_ : (matSizeN_ - blockStart);

        DataCopyExtParams copyParamsMatALocal{static_cast<uint16_t>(count), sizeof(T),
                                              static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padParamsMatALocal{true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
        DataCopyPad(matALocal, matAGM_[offset + static_cast<uint64_t>(blockStart) * matSizeN_], copyParamsMatALocal,
                    padParamsMatALocal);
        SyncPipeMte2ToV();

        // 只在处理第一个元素时计算平方根并存储缩放因子
        if (blockStart == 0 && matrixNumCount_ > 1) {
            SyncPipeMte2ToS();
            T a11 = matALocal.GetValue(0);
            ascendc_assert(a11 > 0.0f && a11 <= MAX_FINITE_FLOAT,
                           "The factorization could not be completed because the input is not positive-definite.");
            invSqrtA11_ = T(1 / sqrt(a11));
        }
        ScaleCholesky(matALocal, static_cast<float>(invSqrtA11_), count * BASIC_BLOCK / sizeof(T));

        SyncPipeVToMte3();
        DataCopyExtParams dataCopyOutParams{static_cast<uint16_t>(count), sizeof(T), 0,
                                            static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0};
        DataCopyPad(outGM_[offset + static_cast<uint64_t>(blockStart) * matSizeN_], matALocal, dataCopyOutParams);
        SyncPipeMte3ToS();
    }

    matAQueue_.FreeTensor(matALocal);
}

// 辅助函数：批量模式列点积（行块 2D 分块搬运 + 批量同步，消除逐行 MTE2→V/V→S 同步）
template <typename T>
__aicore__ inline void Cholesky<T>::ProcessColumnDotProduct(LocalTensor<T>& matLLocal, LocalTensor<T>& matLeftLocal,
                                                            LocalTensor<T>& matRightLocal,
                                                            LocalTensor<T>& matResultLocal, uint32_t index,
                                                            uint64_t offset, uint32_t blockStart, uint32_t count)
{
    const uint32_t slot = BASIC_BLOCK / sizeof(T);
    const uint32_t leftBlockNum = (index + blockSize_ - 1) / blockSize_;

    for (uint32_t leftBlockIdx = 0; leftBlockIdx < leftBlockNum; leftBlockIdx++) {
        const uint32_t leftBlockStart = leftBlockIdx * blockSize_;
        const uint32_t leftBlockSize = (index - leftBlockStart) > blockSize_ ? blockSize_ : (index - leftBlockStart);
        const uint32_t leftPad = AlignToSlot(leftBlockSize);

        // 主元行段 L[index, leftBlockStart..+leftBlockSize)
        DataCopyExtParams copyLeft{1, static_cast<uint32_t>(leftBlockSize * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padLeft{false, 0, 0, 0};
        DataCopyPad(matLeftLocal, outGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + leftBlockStart], copyLeft,
                    padLeft);

        uint32_t chunkRows = static_cast<uint32_t>(CHUNK_BUFFER_BYTES / (leftPad * sizeof(T)));
        if (chunkRows == 0) {
            chunkRows = 1;
        }
        for (uint32_t rowBase = 0; rowBase < count; rowBase += chunkRows) {
            const uint32_t rows = count - rowBase > chunkRows ? chunkRows : count - rowBase;
            // 行块 [blockStart+rowBase, +rows) × [leftBlockStart, +leftBlockSize)：一次 2D 搬入
            // （padTail 扩展行距，dstStride=0，禁止叠加）
            DataCopyExtParams copyRight{static_cast<uint16_t>(rows), static_cast<uint32_t>(leftBlockSize * sizeof(T)),
                                        static_cast<uint32_t>((matSizeN_ - leftBlockSize) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padRight{true, 0, static_cast<uint8_t>(leftPad - leftBlockSize), 0};
            DataCopyPad(
                matRightLocal,
                outGM_[offset + static_cast<uint64_t>(index + blockStart + rowBase) * matSizeN_ + leftBlockStart],
                copyRight, padRight);
            SyncPipeMte2ToV();
            for (uint32_t r = 0; r < rows; ++r) {
                Mul(matResultLocal, matLeftLocal, matRightLocal[r * leftPad], leftBlockSize);
                ReduceSum<T>(matResultLocal, matResultLocal, matRightLocal[r * leftPad], leftBlockSize);
                Add(matLLocal[(rowBase + r) * slot], matLLocal[(rowBase + r) * slot], matResultLocal, slot);
            }
        }
    }
}

// 检查主元后计算缩放因子。
template <typename T>
__aicore__ inline T Cholesky<T>::ComputeScaleFactor(const LocalTensor<T>& matLLocal)
{
    // 调用方 Sub（V 写）与本次标量读取之间同步
    SyncPipeVToS();
    T b1 = matLLocal.GetValue(0);
    ascendc_assert(b1 > 0.0f && b1 <= MAX_FINITE_FLOAT,
                   "The factorization could not be completed because the input is not positive-definite.");
    return T(1 / sqrt(b1));
}

template <typename T>
__aicore__ inline void Cholesky<T>::CompensatedMulAccum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                                                        uint32_t srcStride, const LocalTensor<T>& pivot,
                                                        uint32_t pivotBase, uint32_t pivotStride, uint32_t width,
                                                        uint32_t cols)
{
    if (width == 0 || cols == 0) {
        Duplicate(dst, zero_, cols);
        return;
    }
    constexpr uint32_t compSpan = CHOLESKY_COMP_MAX_M;
    LocalTensor<T> accA = compensatedBuf_.GetWithOffset<T>(compSpan, 0);
    LocalTensor<T> accB = compensatedBuf_.GetWithOffset<T>(compSpan, compSpan * sizeof(T));
    LocalTensor<T> comp = compensatedBuf_.GetWithOffset<T>(compSpan, 2U * compSpan * sizeof(T));
    LocalTensor<T> dTmp = compensatedBuf_.GetWithOffset<T>(compSpan, 3U * compSpan * sizeof(T));
    Duplicate(accA, zero_, cols);
    Duplicate(comp, zero_, cols);
    for (uint32_t k = 0; k < width; ++k) {
        const T pivotValue = pivot.GetValue(pivotBase + k * pivotStride);
        // y = src[k]*pivot - comp（dst 先作乘积、再原地变为 y）
        Muls(dst, src[k * srcStride], static_cast<float>(pivotValue), cols);
        Sub(dst, dst, comp, cols);
        if ((k & 1U) == 0U) {
            Add(accB, accA, dst, cols);  // t = sum + y
            Sub(dTmp, accB, accA, cols); // d = t - sum
            Sub(comp, dTmp, dst, cols);  // c = d - y
        } else {
            Add(accA, accB, dst, cols);
            Sub(dTmp, accA, accB, cols);
            Sub(comp, dTmp, dst, cols);
        }
    }
    // 最终和 ≈ sum - comp；width 为偶数时结果落在 accA，奇数时落在 accB
    if ((width & 1U) == 0U) {
        Sub(accA, accA, comp, cols);
        Adds(dst, accA, zero_, cols);
    } else {
        Sub(accB, accB, comp, cols);
        Adds(dst, accB, zero_, cols);
    }
}

// 辅助函数：批量模式行点积。保持逐列 Mul+ReduceSum 树归约的原始数值序（Add 链在病态
// 输入下累积舍入会使主元变负触发正定性断言），仅将同步从 PipeBarrier 收敛为事件同步
template <typename T>
__aicore__ inline void Cholesky<T>::ProcessRowDotProduct(LocalTensor<T>& matLLocal, LocalTensor<T>& matLeftLocal,
                                                         LocalTensor<T>& matRightLocal, LocalTensor<T>& matResultLocal,
                                                         uint32_t index, uint64_t offset, uint32_t blockStart,
                                                         uint32_t count)
{
    const uint32_t leftBlockNum = (index + blockSize_ - 1) / blockSize_;

    for (uint32_t leftBlockIdx = 0; leftBlockIdx < leftBlockNum; leftBlockIdx++) {
        const uint32_t leftBlockStart = leftBlockIdx * blockSize_;
        const uint32_t leftBlockSize = (index - leftBlockStart) > blockSize_ ? blockSize_ : (index - leftBlockStart);

        // 搬运当前块的matLeftLocal数据（槽位布局，padding×padding=0 保证槽位乘积可整体归约）
        DataCopyExtParams copyParamsLeftLocal{static_cast<uint16_t>(leftBlockSize), sizeof(T),
                                              static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padParamsLeftLocal{true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
        DataCopyPad(matLeftLocal, outGM_[offset + index + static_cast<uint64_t>(leftBlockStart) * matSizeN_],
                    copyParamsLeftLocal, padParamsLeftLocal);

        // 对当前块中的每一列，分块搬运matRightLocal并计算
        for (uint32_t colInBlock = 0; colInBlock < count; colInBlock++) {
            uint32_t columnRightPivot = blockStart + colInBlock;

            // 搬运当前列的matRightLocal数据
            DataCopyPad(matRightLocal,
                        outGM_[offset + (index + columnRightPivot) + static_cast<uint64_t>(leftBlockStart) * matSizeN_],
                        copyParamsLeftLocal, padParamsLeftLocal);
            SyncPipeMte2ToV();

            Mul(matResultLocal, matLeftLocal, matRightLocal, leftBlockSize * BASIC_BLOCK / sizeof(T));
            ReduceSum<T>(matResultLocal, matResultLocal, matRightLocal, leftBlockSize * BASIC_BLOCK / sizeof(T));
            // V 写与 S 读之间同步：先等向量归约完成，再标量读取累加
            SyncPipeVToS();
            T currentSum = matResultLocal.GetValue(0);
            T existingSum = matLLocal.GetValue(colInBlock);
            matLLocal.SetValue(colInBlock, existingSum + currentSum);
        }
    }
    // S→V 事件同步：标量 SetValue 累加落 UB 后，调用方的向量 Sub/复用才可读取
    SyncPipeSToV();
}

template <typename T>
__aicore__ inline void Cholesky<T>::SecondToNColumn(uint32_t index, uint64_t offset)
{
    LocalTensor<T> matALocal = matAQueue_.AllocTensor<T>();
    LocalTensor<T> matLLocal = matLQueue_.AllocTensor<T>();
    LocalTensor<T> matLeftLocal = matLeftQueue_.AllocTensor<T>();
    LocalTensor<T> matRightLocal = matRightQueue_.AllocTensor<T>();
    LocalTensor<T> matResultLocal = matResultQueue_.AllocTensor<T>();

    // 存储当前列的缩放因子，所有分块共享同一个缩放因子
    T columnScaleFactor = 0.0f;
    if (matrixNumCount_ == 1) {
        DataCopyExtParams pivotCopyParams{1, sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> pivotPadParams{false, 0, 0, 0};
        DataCopyPad(matALocal, matAGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + index], pivotCopyParams,
                    pivotPadParams);
        SyncPipeMte2ToV();
        Duplicate(matLLocal, zero_, BASIC_BLOCK / sizeof(T));
        ProcessColumnDotProduct(matLLocal, matLeftLocal, matRightLocal, matResultLocal, index, offset, 0, 1);
        Sub(matLLocal, matALocal, matLLocal, BASIC_BLOCK / sizeof(T));
        columnScaleFactor = ComputeScaleFactor(matLLocal);
    }

    // 对当前列的所有元素进行分块处理
    for (uint32_t blockStart = 0; blockStart < (matSizeN_ - index); blockStart += blockSize_) {
        if (matrixNumCount_ == 1 && (blockStart / blockSize_) % blockDim_ != blockIdx_) {
            continue;
        }
        // 计算当前块的大小
        uint32_t count = (matSizeN_ - index - blockStart) > blockSize_ ? blockSize_ : (matSizeN_ - index - blockStart);

        // 搬运当前块的count个A元素
        DataCopyExtParams copyParamsMatALocal{static_cast<uint16_t>(count), sizeof(T),
                                              static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padParamsMatALocal{true, 0, BASIC_BLOCK / sizeof(T) - 1, 0};
        DataCopyPad(matALocal,
                    matAGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + index +
                            static_cast<uint64_t>(blockStart) * matSizeN_],
                    copyParamsMatALocal, padParamsMatALocal);
        SyncPipeMte2ToV();

        // 初始化当前块的L结果为0
        Duplicate(matLLocal, zero_, count * BASIC_BLOCK / sizeof(T));

        // 调用辅助函数处理点积计算
        ProcessColumnDotProduct(matLLocal, matLeftLocal, matRightLocal, matResultLocal, index, offset, blockStart,
                                count);

        // 执行计算操作
        Sub(matLLocal, matALocal, matLLocal, count * BASIC_BLOCK / sizeof(T));

        // 只在第一次分块时计算缩放因子
        if (blockStart == 0 && matrixNumCount_ > 1) {
            columnScaleFactor = ComputeScaleFactor(matLLocal);
        }

        // 对当前块的所有元素应用同一个缩放因子
        ScaleCholesky(matLLocal, static_cast<float>(columnScaleFactor), count * BASIC_BLOCK / sizeof(T));

        // 得到count个L元素并搬出
        SyncPipeVToMte3();
        DataCopyExtParams dataCopyOutParams{static_cast<uint16_t>(count), sizeof(T), 0,
                                            static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0};
        DataCopyPad(outGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + index +
                           static_cast<uint64_t>(blockStart) * matSizeN_],
                    matLLocal, dataCopyOutParams);
        SyncPipeMte3ToS();
    }

    // 释放张量资源
    matResultQueue_.FreeTensor(matResultLocal);
    matRightQueue_.FreeTensor(matRightLocal);
    matLeftQueue_.FreeTensor(matLeftLocal);
    matLQueue_.FreeTensor(matLLocal);
    matAQueue_.FreeTensor(matALocal);
}

template <typename T>
__aicore__ inline void Cholesky<T>::InitTriu(GM_ADDR self, GM_ADDR out, GM_ADDR workspace,
                                             const CholeskyTilingData* tilingData, TPipe* pipe, bool cube,
                                             bool resident)
{
    blockIdx_ = GetBlockIdx();
    blockDim_ = GetBlockNum();
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    bool mixLaunch = true;
    if ASCEND_IS_AIV {
        mixLaunch = GetTaskRatio() == CUBE_AIV_PER_AIC; // AIV 的 GetTaskRatio() 即每个 AIC 配备的 AIV 数
    }
    cubeActive_ = cube && mixLaunch;
    if (cubeActive_) {
        // GetBlockNum() 是 AIC 数，AIV 数为 CUBE_AIV_PER_AIC 倍（GetBlockIdx 在 AIV 上即 0..AIV 数-1）
        blockDim_ = static_cast<uint32_t>(GetBlockNum()) * CUBE_AIV_PER_AIC;
        cubeNum_ = static_cast<uint32_t>(GetBlockNum());
        cubeIdx_ = static_cast<uint32_t>(GetBlockIdx());
    }
#endif
    GetTilingData(tilingData);
    // regbase（3510/9201/9202）：面板算法是唯一路径（批量也走分组并行面板），旧逐列算法仅保留给非 regbase 代际（如
    // arch22）
    cooperative_ = true;
    selfBase_ = (__gm__ T*)self;
    outBase_ = (__gm__ T*)out;

    matAGM_.SetGlobalBuffer(selfBase_, matSizeN_ * matSizeN_ * matrixNumCount_);
    outGM_.SetGlobalBuffer(outBase_, matSizeN_ * matSizeN_ * matrixNumCount_);
    // kernel 入参 workspace 是整块 workspace 基址，前 RESERVED_WORKSPACE(16MB) 为系统/lib-API
    // 保留区，必须经 GetUserWorkspace() 偏移后才能放算子私有数据；Host 侧申报 保留区+用户区
    // （blockDim 个 float，32B 对齐）。CPU 仿真下 GetUserWorkspace() 原样返回，故 UT 无法暴露漏偏移。
    workspaceFlagGM_.SetGlobalBuffer((__gm__ T*)GetUserWorkspace(workspace), blockDim_);
    // 用户区布局：[0, blockDim) 保留 | [blockDim, blockDim + blockDim*PANEL_WIDTH) 面板缩放因子
    // 下标 = group_ * CHOLESKY_PANEL_WIDTH + (行在面板内的序号)；host 侧按同一公式申报
    workspaceScaleGM_.SetGlobalBuffer((__gm__ T*)GetUserWorkspace(workspace) + AlignToSlot(blockDim_),
                                      static_cast<uint64_t>(blockDim_) * CHOLESKY_PANEL_WIDTH);

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    // 批量驻留路径：不使用协同/cube 的 TQue 缓冲，单独按 pitch 布局分配 UB 后直接返回
    if (resident) {
        InitResident(pipe, false);
        return;
    }
    if (cubeActive_) {
        // Cube 路径 UB（与 InitTril 相同）：阶段 A 列块固定 CUBE_PHASE_COLS(64)
        const uint64_t cubeTileBytes = static_cast<uint64_t>(CUBE_UT_TILE_ELEMS) * sizeof(T);
        const uint64_t cubeSlotBytes = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH + 1U) * BASIC_BLOCK;
        const uint64_t cubePanelBytes = cubeSlotBytes > cubeTileBytes ? cubeSlotBytes : cubeTileBytes;
        const uint64_t cubeTmpBytes = static_cast<uint64_t>(CUBE_PHASE_COLS) * sizeof(T);
        pipe->InitBuffer(matAQueue_, BUFFER_NUM, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(matLQueue_, BUFFER_NUM, VecRegGuardedBytes(cubePanelBytes));
        pipe->InitBuffer(matLeftQueue_, BUFFER_NUM, VecRegGuardedBytes(cubePanelBytes));
        pipe->InitBuffer(matRightQueue_, BUFFER_NUM, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(matResultQueue_, BUFFER_NUM, VecRegGuardedBytes(cubeTmpBytes));
        pipe->InitBuffer(cubeUtBuf0_, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(cubeUtBuf1_, VecRegGuardedBytes(cubeTileBytes));
        pipe->InitBuffer(cubeUtIdxBuf_, static_cast<uint64_t>(CUBE_UT_TILE_ELEMS) * sizeof(uint32_t));
        if ASCEND_IS_AIC {
            InitCubeBuffers(pipe);
        }
        const uint64_t utElems = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH) * matSizeN_;
        __gm__ T* userBase = (__gm__ T*)GetUserWorkspace(workspace);
        const uint64_t utOff = AlignToSlot(blockDim_) + static_cast<uint64_t>(blockDim_) * CHOLESKY_PANEL_WIDTH;
        cubeUtGm_.SetGlobalBuffer(userBase + utOff, utElems);
        cubeUtNegGm_.SetGlobalBuffer(userBase + utOff + utElems, utElems);
        return;
    }
    if (cooperative_) {
        // 协同面板路径（regbase）：与 InitTril 相同的面板缓冲布局（tril/triu 仅
        // GM 索引不同）。matLeft 需容纳面板 slotted 主元拷贝（CHOLESKY_PANEL_WIDTH × slot 元素）。
        // 非 regbase 走原版逐列路径，保持原版批量缓冲布局
        // 字节口径：matA 需容纳 R4_TRAILING_ROW_BLOCK 行 × blockSize 列；matL(matPivot) 需容纳
        // 面板列槽位((P+1)*slot) 或 U 面板列块(P × R4_TRAILING_ROW_BLOCK)，取大者
        const uint64_t aBufferSize = static_cast<uint64_t>(R4_TRAILING_ROW_BLOCK) * CHOLESKY_SCHUR_COLS * sizeof(T);
        const uint64_t panelSlotBytes = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH + 1U) * BASIC_BLOCK;
        const uint64_t panelTileBytes = static_cast<uint64_t>(CHOLESKY_PANEL_WIDTH) * R4_TRAILING_ROW_BLOCK * sizeof(T);
        const uint64_t panelBufferSize = panelSlotBytes > panelTileBytes ? panelSlotBytes : panelTileBytes;
        const uint64_t rightBufferSize = static_cast<uint64_t>(CHOLESKY_SCHUR_COLS) * CHOLESKY_PANEL_WIDTH * sizeof(T);
        const uint64_t tmpBufferSize = static_cast<uint64_t>(CHOLESKY_SCHUR_COLS) * sizeof(T);
        pipe->InitBuffer(matAQueue_, BUFFER_NUM, VecRegGuardedBytes(aBufferSize));
        pipe->InitBuffer(matLQueue_, BUFFER_NUM, VecRegGuardedBytes(panelBufferSize));
        pipe->InitBuffer(matLeftQueue_, BUFFER_NUM, VecRegGuardedBytes(panelBufferSize));
        pipe->InitBuffer(matRightQueue_, BUFFER_NUM, VecRegGuardedBytes(rightBufferSize));
        pipe->InitBuffer(matResultQueue_, BUFFER_NUM, VecRegGuardedBytes(tmpBufferSize));
        if (useCompensated_) {
            pipe->InitBuffer(compensatedBuf_, VecRegGuardedBytes(static_cast<uint64_t>(CHOLESKY_COMP_SLOTS) *
                                                                 CHOLESKY_COMP_MAX_M * sizeof(T)));
        }
        return;
    }
#endif

    // 使用分块大小计算buffer，减少UB内存使用。
    // matLeft/matResult 需容纳逐列槽位乘加（leftBlockSize × slot 元素，原版行点积数值序）
    uint64_t columnBufferSize = VecRegGuardedBytes(blockSize_ * BASIC_BLOCK);
    uint64_t rowBufferSize = VecRegGuardedBytes(CeilDiv(blockSize_ * sizeof(T), BASIC_BLOCK) * BASIC_BLOCK);

    pipe->InitBuffer(matAQueue_, BUFFER_NUM, rowBufferSize);
    pipe->InitBuffer(matLQueue_, BUFFER_NUM, rowBufferSize);
    pipe->InitBuffer(matLeftQueue_, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matRightQueue_, BUFFER_NUM, columnBufferSize);
    pipe->InitBuffer(matResultQueue_, BUFFER_NUM, columnBufferSize);
}

template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTriu()
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    if (resident_) {
        ProcessResident<true>();
        return;
    }
    if (ProcessDiagonalMatrix()) {
        return;
    }
    if (cooperative_) {
        // 协同模式（单矩阵或大维度批量）：上三角右看面板算法，面板间多核并行更新 Schur 补，
        // SyncAll 次数从逐列 M 次降为逐面板 2*ceil(M/CHOLESKY_PANEL_WIDTH) 次。
        // 批量为 0（空 batch）时整段跳过，不产生任何 SyncAll。
        if (matrixNumCount_ == 0) {
            return;
        }
        uint64_t done = 0;
        bool zeroNeeded = false;
        while (done < matrixNumCount_) {
            GetGroupGeometry(matrixNumCount_ - done);
            const uint64_t m = static_cast<uint64_t>(group_) + done;
            done += groupNum_;
            const bool active = group_ < groupNum_ && m < matrixNumCount_;
            if (active) {
                const uint64_t offset = m * matSizeN_ * matSizeN_;
                matAGM_.SetGlobalBuffer(selfBase_ + offset, matSizeN_ * matSizeN_);
                outGM_.SetGlobalBuffer(outBase_ + offset, matSizeN_ * matSizeN_);
            }
            // 仅当某个面板的尾随行块可能出现 rows>=2（对角块整块写出会覆盖严格下三角）时才需要收尾清零；
            // ib = (M-panelEnd)/(groupCores*4) 在首面板取最大，故按 (M-64)/(groupCores*4) >= 2 判定
            if (matSizeN_ > CHOLESKY_PANEL_WIDTH && (matSizeN_ - CHOLESKY_PANEL_WIDTH) / (groupCores_ * 4U) >= 2U) {
                zeroNeeded = true;
            }
            RunUpperPanels(active);
        }
        ZeroLowerTriangles(zeroNeeded);
        return;
    }
#endif
    // 非 regbase / 非协同批量：原版每核一矩阵（单矩阵 offsetPrefix=0），单矩阵逐列 SyncAll
    if (blockIdx_ < blockDim_) {
        auto loopTimes = matrixNumCount_ == 1 ? 0 : matrixNumCount_ / blockDim_;
        for (uint64_t loopIndex = 0; loopIndex <= loopTimes; loopIndex++) {
            uint64_t offsetPrefix = matrixNumCount_ == 1 ? 0 : blockIdx_ + blockDim_ * loopIndex;
            if (offsetPrefix < matrixNumCount_) {
                uint64_t offset = offsetPrefix * matSizeN_ * matSizeN_;
                FirstRow(offset);
                SyncSingleMatrix();
                for (uint32_t index = 1; index < matSizeN_; index++) {
                    SecondToNRow(index, offset);
                    SyncSingleMatrix();
                }
            }
        }
    }
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
// ===========================================================================
// 协同面板路径三阶段的寄存器驻留 VF 链。构件与批量驻留路径相同（__VEC_SCOPE__ 直呼、
// DIST_BRC_B32 广播主元、MulAddDst 接力），但主元来自独立的 64×64 面板块 / matPivot 缓冲，
// 布局不同，故单独定义，不与驻留路径或 Cube 路径共享代码。
// HWLoop 约束同驻留路径：k 循环 uint16_t 从 0 递增、步长 1，体内无运行期 if/break/continue；
// 行/tile 维为编译期常量循环并完全展开；数据 Load/Store 的地址 32B 对齐（行距为 8 的倍数），
// 尾 tile 的 Load 不带 mask（越界 lane 由 mask 屏蔽）、Store 带当拍 mask。
// ===========================================================================
constexpr uint32_t COOP_VF_FLOATS = RES_VEC_FLOATS; // 256B 寄存器 = 64 个 fp32
constexpr uint32_t COOP_TRAIL_ROWS = 4U;            // 尾随链每次调用的最大行组
constexpr uint32_t COOP_TRAIL_TILES = 5U; // 尾随链每次调用的最大 tile 数（4×5 份累加器 + 4 主元 + 2 暂存 = 26）

// 尾随链：tb 的 ROWS 行 [0, ROWS) 各持 TILES 份累加器，k 升序累加后对每行做一次 Sub
//   tb[r][segOff, +count) = tb[r][segOff, +count) - Σ_{k<kNum} pb[k][segOff, +count) × pivBuf[k*pivPitch + pivotCol +
//   r]
// SCALED 时再乘 scaleBuf[scaleOff] 广播的行缩放（阶段 A 的 1/U[i,i]），每行只乘一次。
// 数值序同驻留路径：sum 从 0 起累加，最后对输入行做一次 Sub。
template <uint16_t ROWS, uint16_t TILES, bool SCALED>
__aicore__ inline void CholeskyCoopTrailVF(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb, uint32_t pbPitch,
                                           __ubuf__ float* pivBuf, uint32_t pivPitch, uint32_t pivotCol, uint16_t kNum,
                                           uint32_t segOff, uint32_t count, __ubuf__ float* scaleBuf, uint32_t scaleOff)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg masks[TILES];
        Reg::RegTensor<float> sum[ROWS][TILES];
        Reg::RegTensor<float> piv[ROWS];
        Reg::RegTensor<float> src;
        Reg::RegTensor<float> scale;
        uint32_t remaining = count;
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
            masks[t] = Reg::UpdateMask<float>(remaining);
#pragma unroll
            for (uint16_t r = 0; r < ROWS; ++r) {
                Reg::Duplicate(sum[r][t], 0.0f, masks[t]);
            }
        }
        if constexpr (SCALED) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(scale, scaleBuf + scaleOff);
        }
        for (uint16_t k = 0; k < kNum; ++k) {
#pragma unroll
            for (uint16_t r = 0; r < ROWS; ++r) {
                Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(piv[r], pivBuf + k * pivPitch + pivotCol + r);
            }
#pragma unroll
            for (uint16_t t = 0; t < TILES; ++t) {
                Reg::LoadAlign(src, pb + k * pbPitch + segOff + t * COOP_VF_FLOATS);
#pragma unroll
                for (uint16_t r = 0; r < ROWS; ++r) {
                    Reg::MulAddDst(sum[r][t], src, piv[r], masks[t]);
                }
            }
        }
#pragma unroll
        for (uint16_t t = 0; t < TILES; ++t) {
#pragma unroll
            for (uint16_t r = 0; r < ROWS; ++r) {
                // 行寄存器只在「载入-相减-写回」期间活跃，逐个复用，不与全部 sum 同时占寄存器
                Reg::RegTensor<float> row;
                Reg::LoadAlign(row, tb + r * tbPitch + segOff + t * COOP_VF_FLOATS);
                Reg::Sub(row, row, sum[r][t], masks[t]);
                if constexpr (SCALED) {
                    Reg::Mul(row, row, scale, masks[t]);
                }
                Reg::StoreAlign(tb + r * tbPitch + segOff + t * COOP_VF_FLOATS, row, masks[t]);
            }
        }
    }
}

// 尾随链的 tile 派发：模板递归把运行期 tiles（≤ MAX_TILES，调用方保证）映射到独立实例化
template <uint16_t ROWS, uint16_t MAX_TILES, bool SCALED, uint16_t TILES>
__aicore__ inline void CholeskyCoopTrailTilesImpl(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb,
                                                  uint32_t pbPitch, __ubuf__ float* pivBuf, uint32_t pivPitch,
                                                  uint32_t pivotCol, uint16_t kNum, uint32_t segOff, uint32_t count,
                                                  __ubuf__ float* scaleBuf, uint32_t scaleOff, uint32_t tiles)
{
    if (tiles == TILES) {
        CholeskyCoopTrailVF<ROWS, TILES, SCALED>(tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol, kNum, segOff,
                                                 count, scaleBuf, scaleOff);
        return;
    }
    if constexpr (TILES < MAX_TILES) {
        CholeskyCoopTrailTilesImpl<ROWS, MAX_TILES, SCALED, TILES + 1>(
            tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol, kNum, segOff, count, scaleBuf, scaleOff, tiles);
    }
}

template <uint16_t ROWS, uint16_t MAX_TILES, bool SCALED>
__aicore__ inline void CholeskyCoopTrailTiles(__ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb,
                                              uint32_t pbPitch, __ubuf__ float* pivBuf, uint32_t pivPitch,
                                              uint32_t pivotCol, uint32_t kNum, uint32_t segOff, uint32_t count,
                                              __ubuf__ float* scaleBuf, uint32_t scaleOff)
{
    const uint32_t tiles = (count + COOP_VF_FLOATS - 1) / COOP_VF_FLOATS;
    CholeskyCoopTrailTilesImpl<ROWS, MAX_TILES, SCALED, 1>(tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol,
                                                           static_cast<uint16_t>(kNum), segOff, count, scaleBuf,
                                                           scaleOff, tiles);
}

// 阶段 B 的行组派发：行组起点为 4 的倍数，块尾不足 4 行的余量 g ∈ {1,2,3} 各走独立实例化
__aicore__ inline void CholeskyCoopTrailRows(uint32_t rows, __ubuf__ float* tb, uint32_t tbPitch, __ubuf__ float* pb,
                                             uint32_t pbPitch, __ubuf__ float* pivBuf, uint32_t pivPitch,
                                             uint32_t pivotCol, uint32_t kNum, uint32_t segOff, uint32_t count)
{
    if (rows == 4U) {
        CholeskyCoopTrailTiles<4, COOP_TRAIL_TILES, false>(tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol, kNum,
                                                           segOff, count, nullptr, 0);
    } else if (rows == 3U) {
        CholeskyCoopTrailTiles<3, COOP_TRAIL_TILES, false>(tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol, kNum,
                                                           segOff, count, nullptr, 0);
    } else if (rows == 2U) {
        CholeskyCoopTrailTiles<2, COOP_TRAIL_TILES, false>(tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol, kNum,
                                                           segOff, count, nullptr, 0);
    } else {
        CholeskyCoopTrailTiles<1, COOP_TRAIL_TILES, false>(tb, tbPitch, pb, pbPitch, pivBuf, pivPitch, pivotCol, kNum,
                                                           segOff, count, nullptr, 0);
    }
}

// 面板块行链 + 行缩放（64 宽面板块，单 tile）：
//   row[segOff, +count) = (row[segOff, +count) - Σ_{k<kNum} panel[k][segOff, +count) × panel[k][pivotOff]) / sqrt(主元)
// 主元在 VF 内从刚写回的行上以 DIST_BRC_B32 广播读回（Store→Load 之间用 LocalMemBar 保序），
// 开方与倒数在向量侧完成；原始主元与行缩放因子各以 1 lane 掩码写回 UB，供调用方校验 / 导出，
// 导出的缩放因子就是本次缩放该行所用的值。
__aicore__ inline void CholeskyCoopFactorRowVF(__ubuf__ float* row, __ubuf__ float* panel, uint32_t pitch,
                                               uint32_t pivotOff, uint16_t kNum, uint32_t segOff, uint32_t count,
                                               __ubuf__ float* scaleOut, __ubuf__ float* pivotOut)
{
    __VEC_SCOPE__
    {
        uint32_t remaining = count;
        uint32_t oneLane = 1;
        Reg::MaskReg mask = Reg::UpdateMask<float>(remaining);
        Reg::MaskReg single = Reg::UpdateMask<float>(oneLane);
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> sum;
        Reg::RegTensor<float> acc;
        Reg::RegTensor<float> piv;
        Reg::RegTensor<float> src;
        Reg::RegTensor<float> root;
        Reg::RegTensor<float> scale;
        Reg::RegTensor<float> one;
        Reg::Duplicate(sum, 0.0f, mask);
        for (uint16_t k = 0; k < kNum; ++k) {
            Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(piv, panel + k * pitch + pivotOff);
            Reg::LoadAlign(src, panel + k * pitch + segOff);
            Reg::MulAddDst(sum, src, piv, mask);
        }
        Reg::LoadAlign(acc, row + segOff);
        Reg::Sub(acc, acc, sum, mask);
        Reg::StoreAlign(row + segOff, acc, mask);
        Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
        Reg::LoadAlign<float, Reg::LoadDist::DIST_BRC_B32>(piv, row + pivotOff);
        Reg::StoreAlign(pivotOut, piv, single);
        Reg::Sqrt(root, piv, full);
        Reg::Duplicate(one, 1.0f, full);
        Reg::Div(scale, one, root, full);
        Reg::StoreAlign(scaleOut, scale, single);
        Reg::LoadAlign(acc, row + segOff);
        Reg::Mul(acc, acc, scale, mask);
        Reg::StoreAlign(row + segOff, acc, mask);
    }
}

// 64×64 tile 的严格下三角清零：行 k 的前 k 个 lane 写 0（编译期展开的掩码 Store）。
// 行链以 8 对齐的段起点 [align8(j), 64) 整段写出，严格下三角 lane 是不参与有效计算的中间值，
// 写回 GM 前必须清零（upper 输出的下三角须为 0；阶段 A 的面板块只读 k<r 的主元）
__aicore__ inline void CholeskyCoopZeroLowerVF(__ubuf__ float* tile, uint32_t pitch)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg full = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::RegTensor<float> zero;
        Reg::Duplicate(zero, 0.0f, full);
#pragma unroll
        for (uint16_t k = 1; k < CHOLESKY_PANEL_WIDTH; ++k) {
            uint32_t leading = k;
            Reg::MaskReg mask = Reg::UpdateMask<float>(leading);
            Reg::StoreAlign(tile + k * pitch, zero, mask);
        }
    }
}

// 非末面板的窄路径（width == CHOLESKY_PANEL_WIDTH）：64×64 面板块搬入 UB 后逐行 VF 链分解，
// 整块一次写回；每行的原始主元在校验通过前不会被后续行消费
template <typename T>
__aicore__ inline void Cholesky<T>::FactorPanelBlockVF(uint32_t panelStart, uint32_t panelEnd)
{
    const GlobalTensor<T>& srcGM = (panelStart == 0 && !inputInOut_) ? matAGM_ : outGM_;
    LocalTensor<T> matA = matAQueue_.AllocTensor<T>();
    LocalTensor<T> matScale = matLeftQueue_.AllocTensor<T>(); // 本面板各行 1/U[i,i]，逐位导出给阶段 A
    constexpr uint32_t PITCH = CHOLESKY_PANEL_WIDTH;          // 行距 64 fp32 = 256B
    constexpr uint32_t PIVOT_SLOT_BASE = CHOLESKY_PANEL_WIDTH; // 原始主元的落位区（matScale 的第 [64,128) 槽）
    const uint32_t slot = BASIC_BLOCK / sizeof(T);
    __ubuf__ float* block = (__ubuf__ float*)matA.GetPhyAddr();
    __ubuf__ float* scale = (__ubuf__ float*)matScale.GetPhyAddr();

    DataCopyExtParams copyIn{static_cast<uint16_t>(PITCH), static_cast<uint32_t>(PITCH * sizeof(T)),
                             static_cast<uint32_t>((matSizeN_ - PITCH) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> padIn{false, 0, 0, 0};
    DataCopyPad(matA, srcGM[static_cast<uint64_t>(panelStart) * matSizeN_ + panelStart], copyIn, padIn);
    SyncPipeMte2ToV();
    for (uint32_t j = 0; j < PITCH; ++j) {
        const uint32_t segOff = j / RES_ALIGN * RES_ALIGN;
        CholeskyCoopFactorRowVF(block + j * PITCH, block, PITCH, j, static_cast<uint16_t>(j), segOff, PITCH - segOff,
                                scale + j * slot, scale + (PIVOT_SLOT_BASE + j) * slot);
        SyncPipeVToS();
        T pivot = matScale.GetValue((PIVOT_SLOT_BASE + j) * slot);
        ascendc_assert(pivot > 0.0f && pivot <= MAX_FINITE_FLOAT,
                       "The factorization could not be completed because the input is not positive-definite.");
    }
    CholeskyCoopZeroLowerVF(block, PITCH);
    SyncPipeVToMte3();
    DataCopyExtParams copyOut{static_cast<uint16_t>(PITCH), static_cast<uint32_t>(PITCH * sizeof(T)), 0,
                              static_cast<uint32_t>((matSizeN_ - PITCH) * sizeof(T)), 0};
    DataCopyPad(outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + panelStart], matA, copyOut);
    // UB→GM 的 srcStride 以 32B 为单位且 srcStride*32+blockLen 再向上对齐 32B ⇒ blockLen=4B 时
    // 传 0 恰好得到 32B 间距（= slot），与 matScale 的 slot 落位一致；dstStride=0 ⇒ GM 侧连续
    DataCopyExtParams scaleCopy{static_cast<uint16_t>(PITCH), sizeof(T), 0, 0, 0};
    DataCopyPad(workspaceScaleGM_[static_cast<uint64_t>(group_) * CHOLESKY_PANEL_WIDTH], matScale, scaleCopy);
    SyncPipeMte3ToS();
    matLeftQueue_.FreeTensor(matScale);
    matAQueue_.FreeTensor(matA);
}
#endif

// 单矩阵面板分解（上三角）：面板行 [panelStart, panelEnd) 由属主核串行分解，
// 行 j 的点积仅覆盖面板内列 [panelStart, j)，按 k 广播乘加（连续向量运算）
// 只写面板自身列 [j, panelEnd)：尾随段 [panelEnd, matSizeN) 由 UpdatePanelRowTrailing（并行）
// + UpdateTrailingTriu（并行）完成，串行段由 O(P*M) 降为 O(P^2)。
// narrow 的非末面板走 FactorPanelBlockVF（64×64 面板块的寄存器驻留 VF 行链）；
// 末面板与单核组（narrow 为假）保持下面的 wide 路径：整行尾随的 Level-2 逐 k 分解
template <typename T>
__aicore__ inline void Cholesky<T>::FactorPanelTriu(uint32_t panelStart, uint32_t panelEnd, bool firstPanel,
                                                    bool narrow)
{
    if (narrow && panelEnd < matSizeN_) {
        FactorPanelBlockVF(panelStart, panelEnd);
        return;
    }
    const GlobalTensor<T>& srcGM = (firstPanel && !inputInOut_) ? matAGM_ : outGM_;
    LocalTensor<T> matPivot = matLQueue_.AllocTensor<T>();
    LocalTensor<T> matA = matAQueue_.AllocTensor<T>();
    LocalTensor<T> matRight = matRightQueue_.AllocTensor<T>();
    LocalTensor<T> matTmp = matResultQueue_.AllocTensor<T>();
    LocalTensor<T> matScale = matLeftQueue_.AllocTensor<T>(); // 本面板各行 1/U[i,i]（narrow 时导出给阶段 A）
    const uint32_t slot = BASIC_BLOCK / sizeof(T);

    for (uint32_t j = panelStart; j < panelEnd; ++j) {
        const uint32_t width = j - panelStart;
        if (width > 0) {
            // 主元列 out[panelStart..j, j) → 槽位（S 侧逐 k 标量读取）
            DataCopyExtParams pivotCopy{static_cast<uint16_t>(width), sizeof(T),
                                        static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> pivotPad{true, 0, static_cast<uint8_t>(slot - 1), 0};
            DataCopyPad(matPivot, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + j], pivotCopy, pivotPad);
            SyncPipeMte2ToS();
        }
        T scaleFactor = one_;
        // narrow: 只算面板自身列（尾随段交给两个全核阶段）；否则保持原「整行尾随」语义
        const uint32_t colLimit = narrow && panelEnd < matSizeN_ ? panelEnd : matSizeN_;
        for (uint32_t colStart = j; colStart < colLimit; colStart += blockSize_) {
            // cols 必须以 colLimit 为界：narrow 下若按 matSizeN_ 取块，会把 [panelEnd, j+blockSize) 一并写掉，
            // 而那些列随后由阶段 A 再乘一次 1/U[i,i]（panel>=1 的 srcGM 就是 outGM）⇒ 重复缩放
            const uint32_t cols = colLimit - colStart > blockSize_ ? blockSize_ : colLimit - colStart;
            const uint32_t colsPad = AlignToSlot(cols);
            // A 行段（连续）→ matA
            DataCopyExtParams copyA{1, static_cast<uint32_t>(cols * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padA{false, 0, 0, 0};
            DataCopyPad(matA, srcGM[static_cast<uint64_t>(j) * matSizeN_ + colStart], copyA, padA);
            if (width > 0) {
                // out[panelStart..j, colStart..+cols)：k 行 × cols 列 2D 搬入（padTail 扩展行距，dstStride=0）
                DataCopyExtParams copyRight{static_cast<uint16_t>(width), static_cast<uint32_t>(cols * sizeof(T)),
                                            static_cast<uint32_t>((matSizeN_ - cols) * sizeof(T)), 0, 0};
                DataCopyPadExtParams<T> padRight{true, 0, static_cast<uint8_t>(colsPad - cols), 0};
                DataCopyPad(matRight, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + colStart], copyRight,
                            padRight);
                SyncPipeMte2ToV();
                if (useCompensated_) {
                    // 小矩阵病态输入下，朴素 fp32 点积的累积舍入会被 sqrt/缩放路径放大，
                    // 改走 Kahan 补偿求和，结果落 matTmp 后统一做一次 Sub。
                    CompensatedMulAccum(matTmp, matRight, colsPad, matPivot, 0, slot, width, cols);
                    Sub(matA, matA, matTmp, cols);
                } else {
                    Duplicate(matTmp, zero_, cols);
                    for (uint32_t k = 0; k < width; ++k) {
                        // 主元列拷贝为 4B 块 × padTail 的 2D 布局，每块落位 32B 槽距，需按 slot 距读取
                        T pivotValue = matPivot.GetValue(k * slot);
                        Muls(matRight[k * colsPad], matRight[k * colsPad], static_cast<float>(pivotValue), cols);
                        Add(matTmp, matTmp, matRight[k * colsPad], cols);
                    }
                    Sub(matA, matA, matTmp, cols);
                }
            } else {
                SyncPipeMte2ToV();
            }
            if (colStart == j) {
                if (width > 0) {
                    SyncPipeVToS();
                } else {
                    SyncPipeMte2ToS();
                }
                T pivot = matA.GetValue(0);
                ascendc_assert(pivot > 0.0f && pivot <= MAX_FINITE_FLOAT,
                               "The factorization could not be completed because the input is not positive-definite.");
                scaleFactor = T(1 / sqrt(pivot));
                if (narrow) {
                    // 逐位导出给阶段 A：那里不再重算 1/sqrt(A[i,i]-Σ)，避免与本次结果差 1 ulp
                    Duplicate(matScale[(j - panelStart) * slot], scaleFactor, 1);
                }
            }
            Muls(matA, matA, static_cast<float>(scaleFactor), cols);
            SyncPipeVToMte3();
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(cols * sizeof(T)), 0, 0, 0};
            DataCopyPad(outGM_[static_cast<uint64_t>(j) * matSizeN_ + colStart], matA, copyOut);
            SyncPipeMte3ToS();
        }
    }

    if (narrow && panelEnd < matSizeN_) {
        // UB→GM 的 srcStride 以 32B 为单位且 srcStride*32+blockLen 再向上对齐 32B ⇒ blockLen=4B 时
        // 传 0 恰好得到 32B 间距（= slot），与 matScale 的 slot 落位一致；dstStride=0 ⇒ GM 侧连续
        SyncPipeVToMte3();
        DataCopyExtParams scaleCopy{static_cast<uint16_t>(panelEnd - panelStart), sizeof(T), 0, 0, 0};
        DataCopyPad(workspaceScaleGM_[static_cast<uint64_t>(group_) * CHOLESKY_PANEL_WIDTH], matScale, scaleCopy);
        SyncPipeMte3ToS();
    }
    matLeftQueue_.FreeTensor(matScale);
    matResultQueue_.FreeTensor(matTmp);
    matRightQueue_.FreeTensor(matRight);
    matAQueue_.FreeTensor(matA);
    matLQueue_.FreeTensor(matPivot);
}

// 阶段 A：面板自身行 i∈[panelStart,panelEnd) 的尾随段 [panelEnd, M)。
// 行方向存在三角依赖（行 i 的 k 累积需要 U[k<i, j]，原实现靠单核升序天然满足），故按「列块」并行：
// 每核认领一个列块，块内对 width 行按 i 升序做一次 64×jc 的三角求解，U[k, j] 直接取自已就地改写的
// ACC 行（不重搬 GM）。列块之间彼此独立，行链长度 = 面板宽度（与 M 无关）。
// 每行的 k 累积是寄存器驻留的 VF 尾随链（MulAddDst、k 升序、单次 Sub），主元 U[k,i] 取自 64×64
// 面板对角块；随后把面板分解经 workspace 逐位导出的 1/U[i,i] 乘一次。
template <typename T>
__aicore__ inline void Cholesky<T>::UpdatePanelRowTrailing(uint32_t panelStart, uint32_t panelEnd, bool firstPanel,
                                                           bool active)
{
    if (panelEnd >= matSizeN_) {
        return;
    }
    const GlobalTensor<T>& srcGM = (firstPanel && !inputInOut_) ? matAGM_ : outGM_;
    LocalTensor<T> matScale = matLQueue_.AllocTensor<T>();
    LocalTensor<T> matBuf = matRightQueue_.AllocTensor<T>();
    const uint32_t width = panelEnd - panelStart;
    const uint32_t panelColsPad = AlignToSlot(width);
    // 阶段 A 列块宽：UB 上界 = 64 行 × 256 列（64KB），单行列块的 tile 数 ≤ 4
    constexpr uint32_t PHASE_A_COLS = 256U;
    constexpr uint32_t PHASE_A_MAX_TILES = PHASE_A_COLS / COOP_VF_FLOATS;
    LocalTensor<T> accTile = matBuf;
    LocalTensor<T> panelTile = matAQueue_.AllocTensor<T>(); // 面板对角块（64×64）单独占 matA，ACC 独占 matBuf
    __ubuf__ float* accPhy = (__ubuf__ float*)accTile.GetPhyAddr();
    __ubuf__ float* panelPhy = (__ubuf__ float*)panelTile.GetPhyAddr();
    __ubuf__ float* scalePhy = (__ubuf__ float*)matScale.GetPhyAddr();

    // 本面板各行缩放因子 + 面板对角块（各列块共享，只搬一次）
    DataCopyExtParams scaleCopy{1, static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> scalePad{false, 0, 0, 0};
    DataCopyPad(matScale, workspaceScaleGM_[static_cast<uint64_t>(group_) * CHOLESKY_PANEL_WIDTH], scaleCopy, scalePad);
    DataCopyExtParams panelCopy{static_cast<uint16_t>(width), static_cast<uint32_t>(width * sizeof(T)),
                                static_cast<uint32_t>((matSizeN_ - width) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> panelPad{true, 0, static_cast<uint8_t>(panelColsPad - width), 0};
    DataCopyPad(panelTile, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + panelStart], panelCopy, panelPad);
    SyncPipeMte2ToV();
    // 链只读 k<r 的上三角主元，面板块的严格下三角在 UB 内先清零
    CholeskyCoopZeroLowerVF(panelPhy, panelColsPad);

    const uint32_t nColBlocks = (matSizeN_ - panelEnd + PHASE_A_COLS - 1) / PHASE_A_COLS;
    for (uint32_t jb = lane_; jb < nColBlocks; jb += groupCores_) {
        const uint32_t j0 = panelEnd + jb * PHASE_A_COLS;
        const uint32_t jc = matSizeN_ - j0 > PHASE_A_COLS ? PHASE_A_COLS : matSizeN_ - j0;
        const uint32_t colsPad = AlignToSlot(jc);
        // A 列块 [panelStart..panelEnd) × [j0..j0+jc)：一次 2D 搬入，随后就地改写为 U
        DataCopyExtParams copyA{static_cast<uint16_t>(width), static_cast<uint32_t>(jc * sizeof(T)),
                                static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padA{true, 0, static_cast<uint8_t>(colsPad - jc), 0};
        DataCopyPad(accTile, srcGM[static_cast<uint64_t>(panelStart) * matSizeN_ + j0], copyA, padA);
        SyncPipeMte2ToV();
        for (uint32_t r = 0; r < width; ++r) {
            // 行 i = panelStart + r：acc = Σ_{k<r} U[k,i]·U[k,j]，k 升序、单次 Sub、再乘 1/U[i,i]
            CholeskyCoopTrailTiles<1, PHASE_A_MAX_TILES, true>(accPhy + r * colsPad, colsPad, accPhy, colsPad, panelPhy,
                                                               panelColsPad, r, r, 0, jc, scalePhy, r);
        }
        SyncPipeVToMte3();
        if (colsPad == jc) {
            // UB 侧连续（srcStride=0）；GM 侧行距必须是矩阵行距，dstStride=(M-jc)*sizeof(T)
            // （dstStride=0 会退化成 burstLength 行距，把 64 行写到连续地址上）
            DataCopyExtParams copyOut{static_cast<uint16_t>(width), static_cast<uint32_t>(jc * sizeof(T)), 0,
                                      static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0};
            DataCopyPad(outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + j0], accTile, copyOut);
        } else {
            for (uint32_t r = 0; r < width; ++r) {
                DataCopyExtParams copyOut{1, static_cast<uint32_t>(jc * sizeof(T)), 0, 0, 0};
                DataCopyPad(outGM_[static_cast<uint64_t>(panelStart + r) * matSizeN_ + j0], accTile[r * colsPad],
                            copyOut);
            }
        }
        SyncPipeMte3ToS();
    }
    matAQueue_.FreeTensor(panelTile);
    matRightQueue_.FreeTensor(matBuf);
    matLQueue_.FreeTensor(matScale);
}

// 阶段 B：尾随行 i∈[panelEnd, matSizeN) 的 Schur 更新（上三角镜像）
// A[i, j] -= Σ_{k∈面板} out[i, k]·out[j, k]（i <= j）
// B0 对角行块逐行（j0 从 i 起，绝不写下三角）；B1 其余行块按 IB 行分块，块内复用 U 面板行块，
// 把原逐行实现的 MTE2 放大（每行重搬 width×jc）降为 1/IB。
// 每行的 k 累积是寄存器驻留的 VF 尾随链（MulAddDst、k 升序、单次 Sub）：行组 ≤ 4 行、每次调用
// ≤ 5 个 tile，主元 U[k][i0+r] 以 DIST_BRC_B32 取自 matPivot；UB 侧行连续时整块一次 2D 写回。
template <typename T>
__aicore__ inline void Cholesky<T>::UpdateTrailingTriu(uint32_t panelStart, uint32_t panelEnd, bool firstPanel,
                                                       bool active, bool narrow)
{
    if (panelEnd >= matSizeN_) {
        return;
    }
    // A 行取未更新的 srcGM；U 面板行块取 outGM（阶段 A 刚补齐全部尾随段）
    const GlobalTensor<T>& srcGM = (firstPanel && !inputInOut_) ? matAGM_ : outGM_;
    LocalTensor<T> matPivot = matLQueue_.AllocTensor<T>();
    LocalTensor<T> matA = matAQueue_.AllocTensor<T>();
    LocalTensor<T> matRight = matRightQueue_.AllocTensor<T>();
    __ubuf__ float* pivotPhy = (__ubuf__ float*)matPivot.GetPhyAddr();
    __ubuf__ float* aPhy = (__ubuf__ float*)matA.GetPhyAddr();
    __ubuf__ float* rightPhy = (__ubuf__ float*)matRight.GetPhyAddr();
    const uint32_t slot = BASIC_BLOCK / sizeof(T);
    const uint32_t width = panelEnd - panelStart;
    (void)narrow; // 面板行段由调用方按同一 narrow 判据决定是否已由阶段 A 完成
    constexpr uint32_t SEG_COLS = COOP_TRAIL_TILES * COOP_VF_FLOATS; // 尾随链单次调用的最大列段（320）

    uint32_t ib = (matSizeN_ - panelEnd) / (groupCores_ * 4U);
    if (ib > R4_TRAILING_ROW_BLOCK) {
        ib = R4_TRAILING_ROW_BLOCK;
    }
    if (ib < 1U) {
        ib = 1U;
    }

    // ---- B0 对角行块 [panelEnd, panelEnd+ib)：逐行，j0 从 i 起（UB 侧始终 32B 对齐）----
    // B0 只覆盖尾随区的对角行块（逐行、j0 从 i 起，绝不写下三角），与 wide/narrow 无关；
    // 面板行 [panelStart,panelEnd) 的尾随段在 narrow 由阶段 A、在 wide 由面板分解完成，两者都不在此更新
    const uint32_t diagEnd = panelEnd + ib < matSizeN_ ? panelEnd + ib : matSizeN_;
    for (uint32_t i = panelEnd; i < diagEnd; ++i) {
        if (!active || (i - panelEnd) % groupCores_ != lane_) {
            continue;
        }
        DataCopyExtParams pivotCopy{static_cast<uint16_t>(width), sizeof(T),
                                    static_cast<uint32_t>((matSizeN_ - 1) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> pivotPad{true, 0, static_cast<uint8_t>(slot - 1), 0};
        DataCopyPad(matPivot, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + i], pivotCopy, pivotPad);
        for (uint32_t j0 = i; j0 < matSizeN_; j0 += CHOLESKY_SCHUR_COLS) {
            const uint32_t jc = matSizeN_ - j0 > CHOLESKY_SCHUR_COLS ? CHOLESKY_SCHUR_COLS : matSizeN_ - j0;
            const uint32_t colsPad = AlignToSlot(jc);
            DataCopyExtParams copyA{1, static_cast<uint32_t>(jc * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padA{false, 0, 0, 0};
            DataCopyPad(matA, srcGM[static_cast<uint64_t>(i) * matSizeN_ + j0], copyA, padA);
            DataCopyExtParams copyRight{static_cast<uint16_t>(width), static_cast<uint32_t>(jc * sizeof(T)),
                                        static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padRight{true, 0, static_cast<uint8_t>(colsPad - jc), 0};
            DataCopyPad(matRight, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + j0], copyRight, padRight);
            SyncPipeMte2ToV();
            for (uint32_t seg = 0; seg < jc; seg += SEG_COLS) {
                const uint32_t sc = jc - seg > SEG_COLS ? SEG_COLS : jc - seg;
                CholeskyCoopTrailTiles<1, COOP_TRAIL_TILES, false>(aPhy, colsPad, rightPhy, colsPad, pivotPhy, slot, 0,
                                                                   width, seg, sc, nullptr, 0);
            }
            SyncPipeVToMte3();
            DataCopyExtParams copyOut{1, static_cast<uint32_t>(jc * sizeof(T)), 0, 0, 0};
            DataCopyPad(outGM_[static_cast<uint64_t>(i) * matSizeN_ + j0], matA, copyOut);
            SyncPipeMte3ToS();
        }
    }

    // ---- B1 其余尾随行：IB 行块，U 面板行块块内复用 ----
    const uint32_t nBlocks = diagEnd < matSizeN_ ? (matSizeN_ - diagEnd + ib - 1) / ib : 0;
    for (uint32_t blk = 0; blk < nBlocks; ++blk) {
        if (!active || blk % groupCores_ != lane_) {
            continue;
        }
        const uint32_t i0 = diagEnd + blk * ib;
        const uint32_t rows = matSizeN_ - i0 > ib ? ib : matSizeN_ - i0;
        const uint32_t rowsPad = AlignToSlot(rows);
        DataCopyExtParams uiCopy{static_cast<uint16_t>(width), static_cast<uint32_t>(rows * sizeof(T)),
                                 static_cast<uint32_t>((matSizeN_ - rows) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> uiPad{true, 0, static_cast<uint8_t>(rowsPad - rows), 0};
        DataCopyPad(matPivot, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + i0], uiCopy, uiPad);
        for (uint32_t j0 = i0; j0 < matSizeN_; j0 += CHOLESKY_SCHUR_COLS) {
            const uint32_t jc = matSizeN_ - j0 > CHOLESKY_SCHUR_COLS ? CHOLESKY_SCHUR_COLS : matSizeN_ - j0;
            const uint32_t colsPad = AlignToSlot(jc);
            DataCopyExtParams copyA{static_cast<uint16_t>(rows), static_cast<uint32_t>(jc * sizeof(T)),
                                    static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padA{true, 0, static_cast<uint8_t>(colsPad - jc), 0};
            DataCopyPad(matA, srcGM[static_cast<uint64_t>(i0) * matSizeN_ + j0], copyA, padA);
            DataCopyExtParams copyRight{static_cast<uint16_t>(width), static_cast<uint32_t>(jc * sizeof(T)),
                                        static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padRight{true, 0, static_cast<uint8_t>(colsPad - jc), 0};
            DataCopyPad(matRight, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + j0], copyRight, padRight);
            SyncPipeMte2ToV();
            for (uint32_t seg = 0; seg < jc; seg += SEG_COLS) {
                const uint32_t sc = jc - seg > SEG_COLS ? SEG_COLS : jc - seg;
                for (uint32_t r = 0; r < rows; r += COOP_TRAIL_ROWS) {
                    const uint32_t g = rows - r < COOP_TRAIL_ROWS ? rows - r : COOP_TRAIL_ROWS;
                    CholeskyCoopTrailRows(g, aPhy + r * colsPad, colsPad, rightPhy, colsPad, pivotPhy, rowsPad, r,
                                          width, seg, sc);
                }
            }
            SyncPipeVToMte3();
            if (colsPad == jc) {
                // UB 侧按行连续（srcStride=0），整列块一次写回；GM 侧行距为矩阵行距
                DataCopyExtParams copyOut{static_cast<uint16_t>(rows), static_cast<uint32_t>(jc * sizeof(T)), 0,
                                          static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0};
                DataCopyPad(outGM_[static_cast<uint64_t>(i0) * matSizeN_ + j0], matA, copyOut);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    DataCopyExtParams copyOut{1, static_cast<uint32_t>(jc * sizeof(T)), 0, 0, 0};
                    DataCopyPad(outGM_[static_cast<uint64_t>(i0 + r) * matSizeN_ + j0], matA[r * colsPad], copyOut);
                }
            }
            SyncPipeMte3ToS();
        }
    }

    matRightQueue_.FreeTensor(matRight);
    matAQueue_.FreeTensor(matA);
    matLQueue_.FreeTensor(matPivot);
}

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
// ===========================================================================
// Cube（AIC）Schur 更新：out[i,j] -= Σ_{k<64} U[k,i]·U[k,j]（i <= j，i,j ∈ [panelEnd, M)）
//
// 数据流：
//   阶段 A（AIV，列块 64）已把 U 面板行写回 outGM，并就地转置出
//     UT[j][k]  =  U[k,j]        （UT  workspace，稠密 L×64）
//     UTn[j][k] = -U[k,j]        （UTn workspace，供 A 侧做减法：atomic add 只能加）
//   AIC：A = UTn 行块 [i0, i0+64)，B = UT 行块 [j0, j0+nc)
//        ⇒ C' = A·Bᵀ = Σ_k (-U[k,i])·U[k,j] = -C，Fixpipe 以 SetAtomicAdd 写回 outGM
//        ⇒ out = A - C。对角块一并整块写（j<i 部分写脏，见下）
//   对角块整块 atomic add 会把严格下三角写成累计脏值；该区域此后只被
//   ZeroLowerTriangles（upper=true）或 CholeskyTransposeSwapVf（upper=false 时
//   下三角整体被上三角覆盖）抹掉，算法自身只读 j>=i 区域，故不影响正确性。
// ===========================================================================

// 面板行 [panelStart,panelEnd) 的尾随段 + 转置导出（AIV）。
// 数值序与 UpdatePanelRowTrailing 完全一致（k 升序 Muls→Add 累积、单次 Sub、再 Muls）
// ⇒ 面板 U 值逐位不变；只有后续 Schur 更新的 K 维归约序被 Cube 替换。
template <typename T>
__aicore__ inline void Cholesky<T>::UpdatePanelRowTrailingCube(uint32_t panelStart, uint32_t panelEnd, bool firstPanel)
{
    if (panelEnd >= matSizeN_) {
        return;
    }
    const GlobalTensor<T>& srcGM = (firstPanel && !inputInOut_) ? matAGM_ : outGM_;
    LocalTensor<T> matScale = matLQueue_.AllocTensor<T>();
    LocalTensor<T> matAcc = matLeftQueue_.AllocTensor<T>();
    LocalTensor<T> matTmp = matResultQueue_.AllocTensor<T>();
    LocalTensor<T> accTile = matRightQueue_.AllocTensor<T>();
    LocalTensor<T> panelTile = matAQueue_.AllocTensor<T>();
    // cube 路径专用 UB：UT / UTn 转置块 + 转置索引（每块 64×64）
    LocalTensor<T> utTile = cubeUtBuf0_.GetWithOffset<T>(CUBE_UT_TILE_ELEMS, 0);
    LocalTensor<T> utNegTile = cubeUtBuf1_.GetWithOffset<T>(CUBE_UT_TILE_ELEMS, 0);
    LocalTensor<uint32_t> utIdx = cubeUtIdxBuf_.GetWithOffset<uint32_t>(CUBE_UT_TILE_ELEMS, 0);

    const uint32_t width = panelEnd - panelStart;
    const uint32_t panelColsPad = AlignToSlot(width);

    DataCopyExtParams scaleCopy{1, static_cast<uint32_t>(width * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> scalePad{false, 0, 0, 0};
    DataCopyPad(matScale, workspaceScaleGM_[static_cast<uint64_t>(group_) * CHOLESKY_PANEL_WIDTH], scaleCopy, scalePad);
    DataCopyExtParams panelCopy{static_cast<uint16_t>(width), static_cast<uint32_t>(width * sizeof(T)),
                                static_cast<uint32_t>((matSizeN_ - width) * sizeof(T)), 0, 0};
    DataCopyPadExtParams<T> panelPad{true, 0, static_cast<uint8_t>(panelColsPad - width), 0};
    DataCopyPad(panelTile, outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + panelStart], panelCopy, panelPad);
    SyncPipeMte2ToS();

    const uint32_t nColBlocks = (matSizeN_ - panelEnd + CUBE_PHASE_COLS - 1) / CUBE_PHASE_COLS;
    for (uint32_t jb = lane_; jb < nColBlocks; jb += groupCores_) {
        const uint32_t j0 = panelEnd + jb * CUBE_PHASE_COLS;
        const uint32_t jc = matSizeN_ - j0 > CUBE_PHASE_COLS ? CUBE_PHASE_COLS : matSizeN_ - j0;
        const uint32_t colsPad = AlignToSlot(jc);
        DataCopyExtParams copyA{static_cast<uint16_t>(width), static_cast<uint32_t>(jc * sizeof(T)),
                                static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> padA{true, 0, static_cast<uint8_t>(colsPad - jc), 0};
        DataCopyPad(accTile, srcGM[static_cast<uint64_t>(panelStart) * matSizeN_ + j0], copyA, padA);
        SyncPipeMte2ToV();
        for (uint32_t r = 0; r < width; ++r) {
            Duplicate(matAcc, zero_, jc);
            for (uint32_t k = 0; k < r; ++k) {
                T pivotValue = panelTile.GetValue(k * panelColsPad + r);
                Muls(matTmp, accTile[k * colsPad], static_cast<float>(pivotValue), jc);
                Add(matAcc, matAcc, matTmp, jc);
            }
            Sub(accTile[r * colsPad], accTile[r * colsPad], matAcc, jc);
            Muls(accTile[r * colsPad], accTile[r * colsPad], matScale.GetValue(r), jc);
        }
        SyncPipeVToMte3();
        DataCopyExtParams copyOut{static_cast<uint16_t>(width), static_cast<uint32_t>(jc * sizeof(T)), 0,
                                  static_cast<uint32_t>((matSizeN_ - jc) * sizeof(T)), 0};
        DataCopyPad(outGM_[static_cast<uint64_t>(panelStart) * matSizeN_ + j0], accTile, copyOut);
        if (jc == CUBE_PHASE_COLS && colsPad == CUBE_PHASE_COLS) {
            // 转置导出：UT[i][k] = accTile[k][i]（Gather 索引 = (p%64)*64 + p/64）。
            // 行号必须是**相对尾随区原点 panelEnd** 的偏移（与 CubeSchurPanel 的 i0/j0 同一坐标系），
            // 用绝对列号 j0 会整体错位 panelEnd*64 个元素 ⇒ Cube 读到上一面板的陈旧 -Uᵀ
            const uint32_t rel = j0 - panelEnd;
            // 标量转置：UT[i][k] = accTile[k][i]。Gather 在本平台的 Reg 微指令语义未被证实
            // （实测只填出前 128 个元素，其余为垃圾），改为纯标量循环，语义确定。
            SyncPipeVToS();
            for (uint32_t i = 0; i < CUBE_PHASE_COLS; ++i) {
                for (uint32_t k = 0; k < CUBE_BASE_K; ++k) {
                    utTile.SetValue(i * CUBE_BASE_K + k, accTile.GetValue(k * CUBE_PHASE_COLS + i));
                }
            }
            SetFlag<HardEvent::S_V>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::S_V>(CUBE_EVENT_ID);
            Muls(utNegTile, utTile, static_cast<float>(-1.0), CUBE_UT_TILE_ELEMS);
            SyncPipeVToMte3();
            DataCopyExtParams utCopy{1, static_cast<uint32_t>(CUBE_UT_TILE_ELEMS * sizeof(T)), 0, 0, 0};
            DataCopyPad(cubeUtGm_[static_cast<uint64_t>(rel) * CUBE_BASE_K], utTile, utCopy);
            DataCopyPad(cubeUtNegGm_[static_cast<uint64_t>(rel) * CUBE_BASE_K], utNegTile, utCopy);
        }
        SyncPipeMte3ToS();
    }
    matAQueue_.FreeTensor(panelTile);
    matRightQueue_.FreeTensor(accTile);
    matResultQueue_.FreeTensor(matTmp);
    matLeftQueue_.FreeTensor(matAcc);
    matLQueue_.FreeTensor(matScale);
}

// AIC 侧 L1/L0 缓冲（仅每 AIC 单份；K=64 一次进 L0，暂不做 ping-pong）
template <typename T>
__aicore__ inline void Cholesky<T>::InitCubeBuffers(TPipe* pipe)
{
    pipe->InitBuffer(cubeL1ABuf_, static_cast<uint64_t>(CUBE_L1_A_ELEMS) * sizeof(T));
    pipe->InitBuffer(cubeL1BBuf_, static_cast<uint64_t>(CUBE_L1_B_ELEMS) * sizeof(T));
    pipe->InitBuffer(cubeL0ABuf_, static_cast<uint64_t>(CUBE_L1_A_ELEMS) * sizeof(T));
    pipe->InitBuffer(cubeL0BBuf_, static_cast<uint64_t>(CUBE_L1_B_ELEMS) * sizeof(T));
    pipe->InitBuffer(cubeL0CBuf_, static_cast<uint64_t>(CUBE_L0C_ELEMS) * sizeof(T));
}

// GM(稠密 (rows,64) 行主序) → L1 NZ
// Nd2NzParams 取值与本仓 math/add_lora/op_kernel/add_lora_base.h:340-356 及
// asc/impl/adv_api/detail/matmul/stage/copy_cube_in/copy_tile_to_cube/data_copy_wrapper_nd.h:99 一致
template <typename T>
__aicore__ inline void Cholesky<T>::CubeUtCopyIn(const GlobalTensor<T>& src, uint32_t rowOffset, uint32_t rows,
                                                 const LocalTensor<T>& l1Dst)
{
    Nd2NzParams params{1,
                       static_cast<uint16_t>(rows),
                       static_cast<uint32_t>(CUBE_BASE_K),
                       0,
                       static_cast<uint64_t>(CUBE_BASE_K),
                       static_cast<uint16_t>(rows),
                       1,
                       0};
    DataCopy(l1Dst, src[static_cast<uint64_t>(rowOffset) * CUBE_BASE_K], params);
}

// L1(Nz, (m,64)) → L0A：regbase 上 fp32 matmul 的 L1→L0 实际走 Load2Dv2（LoadData3D 的 FMatrix
// SPR 只在 V2 结构体内部按 l1H/l1W 设置；V2Pro 无这两个字段，外部 SetFmatrix 前 SPR 未初始化 ⇒
// MTE1 整块不搬、L0C 恒 0）。逐行依据：
//   asc/impl/adv_api/detail/matmul/stage/split/load_to_l0a/load_to_l0a_load2dV2.h:142-155
//   （非转置分支 fp32：mStartPosition/kStartPosition 强制 0；mStep=CeilDiv(madM,16)、
//     kStep=CeilDiv(madK,8)、srcStride=CeilDiv(aL1M,16)、dstStride=CeilDiv(madM,16)、ifTranspose=false）
// 以及 asc-devkit 官方样例 load_data_2dv2_l12l0 场景 5（float, A=[m,k], B=[n,k]）。
template <typename T>
__aicore__ inline void Cholesky<T>::CubeLoadA(const LocalTensor<T>& l1Src, uint32_t mExt, const LocalTensor<T>& l0Dst)
{
    LoadData2DParamsV2 param;
    param.mStartPosition = 0;
    param.kStartPosition = 0;
    param.mStep = static_cast<uint16_t>(mExt / 16U);
    param.kStep = static_cast<uint16_t>(CUBE_BASE_K / 8U);
    param.srcStride = static_cast<uint16_t>(mExt / 16U);
    param.dstStride = static_cast<uint16_t>(mExt / 16U);
    param.ifTranspose = false;
    param.sid = 0;
    LoadData(l0Dst, l1Src, param);
}

// L1(Nz, (n,64)) → L0B：同一 2D 通道（L1 的 NZ(n,k) 与 L0B 所需 Zn 字节等价）。
// 依据 load_to_l0b_load2dV2.h:95-156 非转置分支（B 输入已按 [n,k] 存 GM）：
//   mStep=CeilDiv(nAlignL1,16)、kStep=CeilDiv(kbAlignL1,8)、
//   srcStride=CeilDiv(nAlignL1,16)、dstStride=CeilDiv(nAlignL0,16)、ifTranspose=false
template <typename T>
__aicore__ inline void Cholesky<T>::CubeLoadB(const LocalTensor<T>& l1Src, uint32_t nExt, const LocalTensor<T>& l0Dst)
{
    LoadData2DParamsV2 param;
    param.mStartPosition = 0;
    param.kStartPosition = 0;
    param.mStep = static_cast<uint16_t>(nExt / 16U);
    param.kStep = static_cast<uint16_t>(CUBE_BASE_K / 8U);
    param.srcStride = static_cast<uint16_t>(nExt / 16U);
    param.dstStride = static_cast<uint16_t>(nExt / 16U);
    param.ifTranspose = false;
    param.sid = 0;
    LoadData(l0Dst, l1Src, param);
}

// AIC：本面板尾随区（L = M - panelEnd）的 Schur 更新，按行块轮转分给各 AIC
template <typename T>
__aicore__ inline void Cholesky<T>::CubeSchurPanel(uint32_t panelStart, uint32_t panelEnd)
{
    (void)panelStart;
    const uint32_t base = panelEnd;
    const uint32_t lTrail = matSizeN_ - base;
    if (lTrail == 0U || cubeNum_ == 0U) {
        return;
    }
    LocalTensor<T> l1A = cubeL1ABuf_.Get<T>();
    LocalTensor<T> l1B = cubeL1BBuf_.Get<T>();
    LocalTensor<T> l0A = cubeL0ABuf_.Get<T>();
    LocalTensor<T> l0B = cubeL0BBuf_.Get<T>();
    LocalTensor<float> l0C = cubeL0CBuf_.Get<float>();
    const uint32_t nRowBlocks = lTrail / CUBE_BASE_M; // cube 路径要求 M % 64 == 0
    for (uint32_t ri = cubeIdx_; ri < nRowBlocks; ri += cubeNum_) {
        const uint32_t i0 = ri * CUBE_BASE_M;
        CubeUtCopyIn(cubeUtNegGm_, i0, CUBE_BASE_M, l1A);
        SetFlag<HardEvent::MTE2_MTE1>(CUBE_EVENT_ID);
        WaitFlag<HardEvent::MTE2_MTE1>(CUBE_EVENT_ID);
        CubeLoadA(l1A, CUBE_BASE_M, l0A);
        SetFlag<HardEvent::MTE1_M>(CUBE_EVENT_ID);
        WaitFlag<HardEvent::MTE1_M>(CUBE_EVENT_ID);
        for (uint32_t j0 = i0; j0 < lTrail; j0 += CUBE_BASE_N) {
            const uint32_t nc = lTrail - j0 > CUBE_BASE_N ? CUBE_BASE_N : lTrail - j0;
            CubeUtCopyIn(cubeUtGm_, j0, nc, l1B);
            SetFlag<HardEvent::MTE2_MTE1>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::MTE2_MTE1>(CUBE_EVENT_ID);
            CubeLoadB(l1B, nc, l0B);
            SetFlag<HardEvent::MTE1_M>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::MTE1_M>(CUBE_EVENT_ID);
            MmadParams mmadParams;
            mmadParams.m = static_cast<uint16_t>(CUBE_BASE_M);
            mmadParams.n = static_cast<uint16_t>(nc);
            mmadParams.k = static_cast<uint16_t>(CUBE_BASE_K);
            mmadParams.cmatrixSource = false;
            mmadParams.cmatrixInitVal = true;
            Mmad(l0C, l0A, l0B, mmadParams);
            SetFlag<HardEvent::M_FIX>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::M_FIX>(CUBE_EVENT_ID);
            FixpipeParamsV220 fixpipeParams(static_cast<uint16_t>(nc), static_cast<uint16_t>(CUBE_BASE_M),
                                            static_cast<uint16_t>(CUBE_BASE_M), static_cast<uint32_t>(matSizeN_),
                                            false);
            fixpipeParams.quantPre = QuantMode_t::NoQuant;
            SetAtomicAdd<float>();
            Fixpipe(outGM_[static_cast<uint64_t>(base + i0) * matSizeN_ + base + j0], l0C, fixpipeParams);
            SetAtomicNone();
            SetFlag<HardEvent::FIX_MTE2>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::FIX_MTE2>(CUBE_EVENT_ID);
        }
    }
}

// 面板循环（AIC/AIV 共享同一份控制流 ⇒ SyncAll<false> 到达次数两侧恒等）
// 每面板 3 次全核屏障：B1(面板分解完成) → 阶段A + 转置导出 → B2 → Cube Schur → B3
template <typename T>
__aicore__ inline void Cholesky<T>::RunUpperPanelsCube()
{
    // 单矩阵 = 一个组：groupCores_ = AIV 核数、lane_ = AIV 序号。
    // 缺这句会让 groupCores_ 保持默认 1 ⇒ 所有 AIV 都跑全部列块/都当面板属主（72 倍冗余）
    GetGroupGeometry(1);
    for (uint32_t panelStart = 0; panelStart < matSizeN_; panelStart += CHOLESKY_PANEL_WIDTH) {
        const uint32_t panelEnd = panelStart + CHOLESKY_PANEL_WIDTH < matSizeN_ ? panelStart + CHOLESKY_PANEL_WIDTH :
                                                                                  matSizeN_;
        const bool firstPanel = panelStart == 0;
        bool owner = false;
        if ASCEND_IS_AIV {
            owner = lane_ == (panelStart / CHOLESKY_PANEL_WIDTH) % groupCores_;
        }
        if (owner) {
            FactorPanelTriu(panelStart, panelEnd, firstPanel, panelEnd < matSizeN_);
        }
        AscendC::SyncAll<false>();
        if (panelEnd >= matSizeN_) {
            continue;
        }
        if ASCEND_IS_AIV {
            UpdatePanelRowTrailingCube(panelStart, panelEnd, firstPanel);
        }
        AscendC::SyncAll<false>();
        if ASCEND_IS_AIC {
            CubeSchurPanel(panelStart, panelEnd);
        }
        AscendC::SyncAll<false>();
    }
}

// UT[i][k] = accTile[k][i]（64×64 块转置）的 Gather 索引：idx[p] = (p%64)*64 + p/64
// 与 jc 无关（cube 路径阶段 A 列块恒为 CUBE_PHASE_COLS==CUBE_BASE_M==64），只建一次
template <typename T>
__aicore__ inline void Cholesky<T>::InitUtTransposeIndex()
{
    LocalTensor<uint32_t> idx = cubeUtIdxBuf_.GetWithOffset<uint32_t>(CUBE_UT_TILE_ELEMS, 0);
    // 4096 个索引只在启动时算一次（cube 路径 M>=2048，~5us 可忽略）；走标量写避免
    // Ands/Shift 在 regbase 上不支持 int32 的实例化限制
    for (uint32_t p = 0; p < CUBE_UT_TILE_ELEMS; ++p) {
        idx.SetValue(p, (p % CUBE_BASE_M) * CUBE_BASE_M + (p / CUBE_BASE_M));
    }
    SetFlag<HardEvent::S_V>(CUBE_EVENT_ID);
    WaitFlag<HardEvent::S_V>(CUBE_EVENT_ID);
}

// upper=false 的输入语义对齐 torch.linalg.cholesky：只读输入的**下三角**。
// 上三角分解要求源矩阵以上三角存放 A_low^T，故先把 input 的下三角转置写进 out 的
// 上三角（out[i,c] = in[c,i], i<=c）；随后直接以 out 为源做上三角分解，收尾再把
// U 转置成下三角 L=U^T。非对称输入（如 fp32 matmul 生成的 SPD 有少量不对称）下，
// 读错三角等价于分解了另一个矩阵，病态时会被放大到超出精度门限。
// 全程走 MTE2/MTE3（不用 SIMT VF）：与后续 MTE2 读源共用同一条 GM 可见性路径。
//
// 行组预置：对输出行 row ∈ [row0, row0+rows)，out 第 row 行的 [max(row, c0), c1) = 输入第 row 列的转置。
// 逐元素 2D 搬运在 UB 侧按 32B 槽位落位（isPad=true、rightPadding=slot-1），第 d 行用第 d 组
// CHUNK 个槽；一个列块内先发完 rows 次读再统一等 MTE2→MTE3，发完 rows 次写再统一等 MTE3→MTE2，
// 事件同步次数从每行 2 次降为每 (行组, 列块) 2 次。末轴转置的 NDDMA 搬运粒度退化为 4B 块，
// 单块开销无法避免，只能减少同步次数与 GM 往返。
template <typename T>
template <uint32_t CHUNK>
__aicore__ inline void Cholesky<T>::InitTrilRowsFromLower(uint64_t matBase, uint32_t row0, uint32_t rows,
                                                          const LocalTensor<T>& buf)
{
    constexpr uint32_t slot = BASIC_BLOCK / sizeof(T);
    for (uint32_t c0 = row0; c0 < matSizeN_; c0 += CHUNK) {
        const uint32_t c1 = c0 + CHUNK < matSizeN_ ? c0 + CHUNK : matSizeN_;
        for (uint32_t d = 0; d < rows; ++d) {
            // rows <= CHUNK ⇒ 行 row0+d 在本列块内至少有 1 个有效列（row0+d < c1）
            const uint32_t row = row0 + d;
            const uint32_t start = row > c0 ? row : c0;
            const uint32_t n = c1 - start;
            // 读输入第 row 列的行 [start, start+n)：每元素一个 4B 块、行距 M-1 元素
            DataCopyExtParams readParams{static_cast<uint16_t>(n), sizeof(T),
                                         static_cast<int64_t>((matSizeN_ - 1) * sizeof(T)), 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(slot - 1), 0};
            // 第 d 行的槽区起点：d × CHUNK 个 32B 槽（每槽 slot 个 float）
            DataCopyPad(buf[d * CHUNK * slot], matAGM_[matBase + static_cast<uint64_t>(start) * matSizeN_ + row],
                        readParams, padParams);
        }
        SetFlag<HardEvent::MTE2_MTE3>(CUBE_EVENT_ID);
        WaitFlag<HardEvent::MTE2_MTE3>(CUBE_EVENT_ID);
        for (uint32_t d = 0; d < rows; ++d) {
            const uint32_t row = row0 + d;
            const uint32_t start = row > c0 ? row : c0;
            const uint32_t n = c1 - start;
            // UB 侧每元素占 32B 槽（burst 4B + padding 28B ⇒ 槽距 32B）：UB->GM 的
            // srcStride 以 32B 为单位（见 dav_3510 CopyUbufToGmAlignV2），0 即按 burst 对齐到下一槽
            DataCopyExtParams writeParams{static_cast<uint16_t>(n), sizeof(T), 0, 0, 0};
            DataCopyPad(outGM_[matBase + static_cast<uint64_t>(row) * matSizeN_ + start], buf[d * CHUNK * slot],
                        writeParams);
        }
        SetFlag<HardEvent::MTE3_MTE2>(CUBE_EVENT_ID);
        WaitFlag<HardEvent::MTE3_MTE2>(CUBE_EVENT_ID);
    }
}

// 协同路径的预置：每个核负责每个矩阵一段连续的行区间（按核等分），行区间内按 RES_TX_GROUP_MAX 行合批，
// 调用方随后 SyncAll 再以 out 为源分解。matRightQueue_ 的缓冲（CHOLESKY_SCHUR_COLS × 64 × 4B = 128KB）
// 足够容纳合批所需的行组槽位。
template <typename T>
__aicore__ inline void Cholesky<T>::InitTrilInputFromLower()
{
    if (matrixNumCount_ == 0 || matSizeN_ == 0 || blockDim_ == 0) {
        return;
    }
    LocalTensor<T> buf = matRightQueue_.AllocTensor<T>();
    constexpr uint32_t chunk = RES_TX_SLOTS;
    constexpr uint32_t group = RES_TX_GROUP_MAX;
    const uint64_t rowTasks = matrixNumCount_ * matSizeN_;
    for (uint64_t task = blockIdx_; task < rowTasks; task += blockDim_) {
        const uint64_t matBase = (task / matSizeN_) * static_cast<uint64_t>(matSizeN_) * matSizeN_;
        const uint32_t row = static_cast<uint32_t>(task % matSizeN_);
        // 相邻 task 的行大多不连续，单行调用（rows=1）；合批留给驻留路径与下面的连续区间优化
        InitTrilRowsFromLower<chunk>(matBase, row, 1, buf);
    }
    matRightQueue_.FreeTensor(buf);
}

template <typename T>
__aicore__ inline void Cholesky<T>::InitUpperTriangleFromInput()
{
    LocalTensor<T> buf = matRightQueue_.AllocTensor<T>();
    const uint32_t chunk = CUBE_UT_TILE_ELEMS;
    for (uint32_t i = blockIdx_; i < matSizeN_; i += blockDim_) {
        for (uint32_t c = i; c < matSizeN_; c += chunk) {
            const uint32_t n = matSizeN_ - c > chunk ? chunk : matSizeN_ - c;
            DataCopyExtParams params{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(buf, matAGM_[static_cast<uint64_t>(i) * matSizeN_ + c], params, padParams);
            SetFlag<HardEvent::MTE2_MTE3>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::MTE2_MTE3>(CUBE_EVENT_ID);
            DataCopyPad(outGM_[static_cast<uint64_t>(i) * matSizeN_ + c], buf, params);
            SetFlag<HardEvent::MTE3_MTE2>(CUBE_EVENT_ID);
            WaitFlag<HardEvent::MTE3_MTE2>(CUBE_EVENT_ID);
        }
    }
    matRightQueue_.FreeTensor(buf);
}

template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTriuCube()
{
    if (ProcessDiagonalMatrix()) {
        return;
    }
    if (matrixNumCount_ == 0) {
        return;
    }
    if ASCEND_IS_AIV {
        InitUtTransposeIndex();
        InitUpperTriangleFromInput();
    }
    AscendC::SyncAll<false>();
    RunUpperPanelsCube();
    if ASCEND_IS_AIV {
        // 对角 tile 整块 atomic add 会写脏严格下三角 ⇒ upper=true 恒需收尾清零
        ZeroLowerTriangles(true);
    }
}

// 驻留路径 GM→UB 的 2D 搬入参数：每块搬入 cols 列，UB 侧行距补齐到 pitch。
// DataCopyPadExtParams::rightPadding 为 uint8_t，不能承载大行距；补齐量只做到 32B 对齐，
// 余下的行距用 UB 侧 dstStride（单位 32B）表达：块间步进 = AlignUp(blockLen + pad×4, 32B) + dstStride×32B = pitch×4B。
struct ResCopyInParams {
    DataCopyExtParams ext;
    DataCopyPadExtParams<float> pad;
};

__aicore__ inline ResCopyInParams MakeResCopyIn(uint32_t rows, uint32_t cols, uint32_t pitch, uint32_t srcGapBytes)
{
    const uint32_t tailPad = (RES_ALIGN - cols % RES_ALIGN) % RES_ALIGN;
    const uint32_t alignedCols = cols + tailPad;
    ResCopyInParams p;
    p.ext = DataCopyExtParams{static_cast<uint16_t>(rows), static_cast<uint32_t>(cols * sizeof(float)), srcGapBytes,
                              (pitch - alignedCols) / RES_ALIGN, 0};
    p.pad = DataCopyPadExtParams<float>{true, 0, static_cast<uint8_t>(tailPad), 0};
    return p;
}

template <typename T>
__aicore__ inline void Cholesky<T>::InitResident(TPipe* pipe, bool lower)
{
    resident_ = true;
    resPitch_ = (matSizeN_ + RES_ALIGN - 1) / RES_ALIGN * RES_ALIGN;
    const uint64_t pitch = resPitch_;
    residentFull_ = matSizeN_ <= RES_FULL_MAX_N;
    if (matSizeN_ == 1U) {
        // N=1 走逐元素开方：resBuf_ 只需「数据块 | 归约临时区 | 三个归约结果槽」，不需要下三角预置缓冲
        pipe->InitBuffer(
            resBuf_,
            VecRegGuardedBytes(static_cast<uint64_t>(RES_N1_TILE + RES_N1_REDUCE_TMP + 3U * RES_ALIGN) * sizeof(T)));
        resMatT_ = resBuf_.Get<T>();
        return;
    }
    // upper=false：源只取输入下三角，预置经 MTE 中转，每合批一行需要 RES_TX_SLOTS 个 32B 槽；
    // 先按 1 行预留预算，剩余空间再决定合批行数
    const uint64_t txRowBytes = VecRegGuardedBytes(static_cast<uint64_t>(RES_TX_SLOTS) * BASIC_BLOCK);
    const uint64_t txBytes = lower ? txRowBytes : 0;
    uint64_t floats = 0;
    if (residentFull_) {
        // +1 行护尾再加一个向量寄存器宽度：Reg::LoadAlign 按整 256B 寄存器无掩码装载，末行尾 tile 的越界读
        // 最多 RES_VEC_FLOATS 个元素；小 N 时行距不足 64 个 float，只留 1 行护尾覆盖不到
        floats = (static_cast<uint64_t>(matSizeN_) + 1) * pitch + RES_VEC_FLOATS;
    } else {
        uint32_t rows = RES_TRAIL_ROWS_MAX;
        while (rows > 1 && (CHOLESKY_PANEL_WIDTH + rows + 2) * pitch * sizeof(T) + txBytes > RES_UB_LIMIT_BYTES) {
            rows /= 2;
        }
        resTrailRows_ = rows;
        // 面板块(64 行 + 护尾) | 尾随行块(rows 行 + 护尾)；两块都以矩阵列号 c 为列基（UB 列下标 = c）
        floats = (CHOLESKY_PANEL_WIDTH + 1) * pitch + (rows + 1) * pitch;
    }
    pipe->InitBuffer(resBuf_, static_cast<uint32_t>(floats * sizeof(T)));
    resMatT_ = resBuf_.Get<T>();
    if (!residentFull_) {
        resTrailT_ = resMatT_[(CHOLESKY_PANEL_WIDTH + 1) * pitch];
    }
    if (lower) {
        const uint64_t spare = RES_UB_LIMIT_BYTES > floats * sizeof(T) ? RES_UB_LIMIT_BYTES - floats * sizeof(T) : 0;
        uint64_t group = spare / txRowBytes;
        if (group > RES_TX_GROUP_MAX) {
            group = RES_TX_GROUP_MAX;
        }
        if (group < 1) {
            group = 1;
        }
        resTxGroup_ = static_cast<uint32_t>(group);
        pipe->InitBuffer(resTxBuf_, static_cast<uint32_t>(group * txRowBytes));
    }
}

// N=1：1×1 矩阵的 Cholesky 分解就是逐元素开方。每个核认领一段连续区间，按块 GM→UB→GM，
// 不逐矩阵循环，也不做下三角预置和收尾转置（1×1 没有非对角元素，upper 的取值不影响结果）。
// 逐矩阵流程下每个矩阵的搬运与同步开销和计算本身同量级，大批量时完全由固定开销主导。
// 主元合法性沿用通用路径的口径：块内最小值非正或最大值超过最大有限值即判定输入非正定。
// ReduceMin/ReduceMax 在 arch35 上按 IEEE minNumber/maxNumber 语义忽略 NaN，拦不住 NaN 输入；
// NaN 在加法下必然传播，故对同一块再做 ReduceSum，以「块内和为 NaN」作为补充判据。
template <typename T>
__aicore__ inline void Cholesky<T>::SqrtBatchResident()
{
    const uint64_t per = (matrixNumCount_ + blockDim_ - 1) / blockDim_;
    const uint64_t begin = per * blockIdx_;
    if (begin >= matrixNumCount_) {
        return;
    }
    const uint64_t end = begin + per < matrixNumCount_ ? begin + per : matrixNumCount_;
    LocalTensor<T> reduceTmp = resMatT_[RES_N1_TILE];
    LocalTensor<T> reduceMin = resMatT_[RES_N1_TILE + RES_N1_REDUCE_TMP];
    LocalTensor<T> reduceMax = resMatT_[RES_N1_TILE + RES_N1_REDUCE_TMP + RES_ALIGN];
    LocalTensor<T> reduceSum = resMatT_[RES_N1_TILE + RES_N1_REDUCE_TMP + 2U * RES_ALIGN];
    for (uint64_t offset = begin; offset < end; offset += RES_N1_TILE) {
        const uint64_t rest = end - offset;
        const uint32_t count = static_cast<uint32_t>(rest < RES_N1_TILE ? rest : RES_N1_TILE);
        DataCopyExtParams copyParams{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(resMatT_, matAGM_[offset], copyParams, padParams);
        SyncPipeMte2ToV();
        ReduceMin(reduceMin, resMatT_, reduceTmp, static_cast<int32_t>(count));
        ReduceMax(reduceMax, resMatT_, reduceTmp, static_cast<int32_t>(count));
        ReduceSum(reduceSum, resMatT_, reduceTmp, static_cast<int32_t>(count));
        SyncPipeVToS();
        T minValue = reduceMin.GetValue(0);
        T maxValue = reduceMax.GetValue(0);
        T sumValue = reduceSum.GetValue(0);
        ascendc_assert((minValue > 0.0f && maxValue <= MAX_FINITE_FLOAT) && sumValue == sumValue,
                       "The factorization could not be completed because the input is not positive-definite.");
        Sqrt(resMatT_, resMatT_, static_cast<int32_t>(count));
        SyncPipeVToMte3();
        DataCopyPad(outGM_[offset], resMatT_, copyParams);
        SyncPipeMte3ToS();
    }
}

// 驻留主流程：矩阵 m 分给核 m % blockDim，每核串行处理自己的矩阵，核间无依赖、无 SyncAll
// （仅 upper=false 收尾转置前有一次全核屏障）。批量小于核数时多余的核心只参与该屏障。
// 上三角（upper=true）：UB 内清零严格下三角后整矩阵写回；
// 下三角（upper=false）：先按上三角分解写回，再一次 VF 调用整批原地转置。
template <typename T>
template <bool upper>
__aicore__ inline void Cholesky<T>::ProcessResident()
{
    if (matSizeN_ == 1U) {
        SqrtBatchResident();
        return;
    }
    const uint64_t elementsPerMatrix = static_cast<uint64_t>(matSizeN_) * matSizeN_;
    if constexpr (!upper) {
        // torch 语义：upper=false 只读输入下三角。每核为自己的矩阵做预置（out 上三角 = 输入下三角的
        // 转置），各核矩阵互不相交 ⇒ 无跨核依赖、不需要 SyncAll；此后本路径的源统一取 outGM_。
        // 与协同路径 InitTrilInputFromLower 共用同一单行实现，全程 MTE2/MTE3。
        inputInOut_ = true;
        LocalTensor<T> txBuf = resTxBuf_.Get<T>();
        for (uint64_t m = blockIdx_; m < matrixNumCount_; m += blockDim_) {
            const uint64_t matBase = m * elementsPerMatrix;
            for (uint32_t row0 = 0; row0 < matSizeN_; row0 += resTxGroup_) {
                const uint32_t rows = matSizeN_ - row0 < resTxGroup_ ? matSizeN_ - row0 : resTxGroup_;
                InitTrilRowsFromLower<RES_TX_SLOTS>(matBase, row0, rows, txBuf);
            }
        }
    }
    for (uint64_t m = blockIdx_; m < matrixNumCount_; m += blockDim_) {
        ResFactorMatrix<upper>(m * elementsPerMatrix);
    }
    if constexpr (!upper) {
        TransposeBatchResident();
    }
}

template <typename T>
__aicore__ inline void Cholesky<T>::TransposeBatchResident()
{
    // 各核矩阵数不同：全核屏障保证所有核的 MTE3 写回完成后再由 VF 读整批
    AscendC::SyncAll();
    const uint64_t elementsPerMatrix = static_cast<uint64_t>(matSizeN_) * matSizeN_;
    if (elementsPerMatrix > 0 && matrixNumCount_ > 0) {
        // 列槽距取不小于 N 的 2 的幂（列基按 4 列、行基按 8 行分块）；每轮并行的矩阵数 = 总线程数 / 单矩阵槽数（至少
        // 1）
        uint32_t pitchLog2 = RES_VF_COLS_LOG2;
        while ((1U << pitchLog2) < matSizeN_) {
            ++pitchLog2;
        }
        const uint32_t rowShift = pitchLog2 - RES_VF_COLS_LOG2;
        const uint32_t rowBlocks = (matSizeN_ + RES_VF_ROWS - 1) / RES_VF_ROWS;
        const uint32_t slotsPerMatrix = rowBlocks << rowShift;
        const uint64_t threads = static_cast<uint64_t>(blockDim_) * DIAGONAL_SCAN_THREADS;
        uint32_t group = static_cast<uint32_t>(threads / slotsPerMatrix);
        if (group == 0) {
            group = 1;
        }
        asc_vf_call<CholeskyTransposeBatchVf>(dim3(DIAGONAL_SCAN_THREADS), matrixNumCount_, matSizeN_, rowShift,
                                              slotsPerMatrix, group, elementsPerMatrix, (__gm__ float*)outBase_);
    }
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}

// 单矩阵的右看面板分解（UB 驻留形态）：面板行 j 的整行尾随段 [align8(j), N) 一次算完
// （行链 VF），面板尾随行按 4 行一组做 Schur 更新（尾随 VF），行距 pitch = AlignUp(N, 8)。
// 严格下三角位置可能被行链/尾随更新改写为无效值，但算法只读列号 >= 行号的元素，
// 输出前由 upper 的清零或原地转置整体覆盖。
template <typename T>
template <bool upper>
__aicore__ inline void Cholesky<T>::ResFactorMatrix(uint64_t offset)
{
    const uint32_t n = matSizeN_;
    const uint32_t pitch = resPitch_;
    __ubuf__ T* mat = (__ubuf__ T*)resMatT_.GetPhyAddr();
    // 首面板的源：upper=false 已预置到 out 上三角（inputInOut_），否则取输入 matAGM_
    const GlobalTensor<T>& firstSrcGM = inputInOut_ ? outGM_ : matAGM_;
    if (residentFull_) {
        const ResCopyInParams in = MakeResCopyIn(n, n, pitch, 0);
        DataCopyPad(resMatT_, firstSrcGM[offset], in.ext, in.pad);
        SyncPipeMte2ToV();
    }
    for (uint32_t panelStart = 0; panelStart < n; panelStart += CHOLESKY_PANEL_WIDTH) {
        const uint32_t panelEnd = panelStart + CHOLESKY_PANEL_WIDTH < n ? panelStart + CHOLESKY_PANEL_WIDTH : n;
        const uint32_t width = panelEnd - panelStart;
        // 面板块在 resMatT_ 内的元素偏移（full：矩阵行 [S,E) 原地；流式：独立块）。两种形态的列基都是
        // 矩阵列号 0（UB 列下标 = 列号），流式形态只搬入列 [S,N)，列 [0,S) 留给 upper 的清零后整行写回
        uint64_t panelOff = static_cast<uint64_t>(panelStart) * pitch;
        if (!residentFull_) {
            panelOff = 0;
            const GlobalTensor<T>& srcGM = panelStart == 0 ? firstSrcGM : outGM_;
            // 目的地址从列 S 起：块 r 落在 [S + r*pitch, n + r*pitch)
            const ResCopyInParams in = MakeResCopyIn(width, n - panelStart, pitch, panelStart * sizeof(T));
            DataCopyPad(resMatT_[panelStart], srcGM[offset + static_cast<uint64_t>(panelStart) * n + panelStart],
                        in.ext, in.pad);
            SyncPipeMte2ToV();
        }
        __ubuf__ T* panel = mat + panelOff;
        for (uint32_t j = panelStart; j < panelEnd; ++j) {
            const uint32_t kNum = j - panelStart;
            const uint32_t segStart = j / RES_ALIGN * RES_ALIGN;
            const uint32_t segOff = segStart;
            const uint32_t count = n - segStart;
            CholeskyResRowChain(panel + (j - panelStart) * pitch, panel, pitch, j, kNum, segOff, count);
        }
        // 面板结束统一校验主元：行缩放后对角元 U[j][j] 必须有限且为正（NaN/Inf/非正定输入在此拦截）
        SyncPipeVToS();
        for (uint32_t j = panelStart; j < panelEnd; ++j) {
            T diag = resMatT_[panelOff + static_cast<uint64_t>(j - panelStart) * pitch + j].GetValue(0);
            ascendc_assert(diag > 0.0f && diag <= MAX_FINITE_FLOAT,
                           "The factorization could not be completed because the input is not positive-definite.");
        }
        if (!residentFull_) {
            if constexpr (upper) {
                // 面板行的严格下三角段 [0, r) 在 UB 内清零，随整行 [0,N) 一起写回
                for (uint32_t r = panelStart; r < panelEnd; ++r) {
                    Duplicate(resMatT_[(r - panelStart) * pitch], zero_, static_cast<int32_t>(r));
                }
            }
            SyncPipeVToMte3();
            // UB→GM 整行写回：UB 侧 block 间隔 = AlignUp(blockLen,32B) + srcStride×32B，行距 pitch 恰为
            // AlignUp(N×4B,32B)，故 srcStride 取 0；dstStride 为 GM 侧行间隔，单位 Byte
            DataCopyExtParams copyOut{static_cast<uint16_t>(width), static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            DataCopyPad(outGM_[offset + static_cast<uint64_t>(panelStart) * n], resMatT_, copyOut);
            SyncPipeMte3ToS();
        }
        if (panelEnd < n) {
            ResUpdateTrailing<upper>(offset, panelStart, panelEnd, panelOff);
        }
    }
    if (residentFull_) {
        if constexpr (upper) {
            for (uint32_t r = 0; r < n; ++r) {
                Duplicate(resMatT_[r * pitch], zero_, static_cast<int32_t>(r));
            }
        }
        SyncPipeVToMte3();
        // UB→GM 整行写回（srcStride 语义见流式形态面板行写回处）：AlignUp(N×4B, 32B) = pitch×4B，srcStride 取 0
        DataCopyExtParams copyOut{static_cast<uint16_t>(n), static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(outGM_[offset], resMatT_, copyOut);
        SyncPipeMte3ToS();
    }
}

// 面板尾随行 i ∈ [panelEnd, N) 的 Schur 更新：A[i][c] -= Σ_{k∈面板} U[k][i]·U[k][c]（c >= align8(i)）
// full 形态尾随矩阵就在 resMatT_ 里，直接就地更新；流式形态按 resTrailRows_ 行块 GM→UB→GM，
// 行块列基同为矩阵列号 0（只搬入列 [i0,N)），upper 时列 [0,i) 在 UB 内清零后整行写回。
template <typename T>
template <bool upper>
__aicore__ inline void Cholesky<T>::ResUpdateTrailing(uint64_t offset, uint32_t panelStart, uint32_t panelEnd,
                                                      uint64_t panelOff)
{
    const uint32_t n = matSizeN_;
    const uint32_t pitch = resPitch_;
    const uint32_t kNum = panelEnd - panelStart;
    __ubuf__ T* panel = (__ubuf__ T*)resMatT_.GetPhyAddr() + panelOff;
    if (residentFull_) {
        __ubuf__ T* tb = (__ubuf__ T*)resMatT_.GetPhyAddr() + static_cast<uint64_t>(panelEnd) * pitch;
        for (uint32_t i0 = panelEnd; i0 < n; i0 += RES_ROW_GROUP) {
            const uint32_t rows = n - i0 < RES_ROW_GROUP ? n - i0 : RES_ROW_GROUP;
            const uint32_t segStart = i0 / RES_ALIGN * RES_ALIGN;
            CholeskyResTrail(tb + static_cast<uint64_t>(i0 - panelEnd) * pitch, pitch, panel, pitch, i0, kNum, segStart,
                             n - segStart, rows);
        }
        return;
    }
    const GlobalTensor<T>& srcGM = (panelStart == 0 && !inputInOut_) ? matAGM_ : outGM_;
    for (uint32_t i0 = panelEnd; i0 < n; i0 += resTrailRows_) {
        const uint32_t i1 = i0 + resTrailRows_ < n ? i0 + resTrailRows_ : n;
        const uint32_t blk = i1 - i0;
        // 尾随行块 [i0, i1) × [i0, N)：一次 2D 搬入，块 r 落在 UB 的 [i0 + r*pitch, N + r*pitch)
        const ResCopyInParams in = MakeResCopyIn(blk, n - i0, pitch, i0 * sizeof(T));
        DataCopyPad(resTrailT_[i0], srcGM[offset + static_cast<uint64_t>(i0) * n + i0], in.ext, in.pad);
        SyncPipeMte2ToV();
        __ubuf__ T* tb = (__ubuf__ T*)resTrailT_.GetPhyAddr();
        for (uint32_t i = i0; i < i1; i += RES_ROW_GROUP) {
            const uint32_t rows = i1 - i < RES_ROW_GROUP ? i1 - i : RES_ROW_GROUP;
            const uint32_t segStart = i / RES_ALIGN * RES_ALIGN;
            CholeskyResTrail(tb + static_cast<uint64_t>(i - i0) * pitch, pitch, panel, pitch, i, kNum, segStart,
                             n - segStart, rows);
        }
        if constexpr (upper) {
            // 行块内各行的严格下三角段 [0, i) 在 UB 内清零，随整行 [0,N) 一起写回
            for (uint32_t r = i0; r < i1; ++r) {
                Duplicate(resTrailT_[(r - i0) * pitch], zero_, static_cast<int32_t>(r));
            }
        }
        SyncPipeVToMte3();
        // UB→GM 整行写回（srcStride 语义见 ResFactorMatrix 的面板行写回处）
        DataCopyExtParams copyOut{static_cast<uint16_t>(blk), static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        DataCopyPad(outGM_[offset + static_cast<uint64_t>(i0) * n], resTrailT_, copyOut);
        SyncPipeMte3ToS();
    }
}
template <typename T>
__aicore__ inline void Cholesky<T>::ProcessTrilCube()
{
    if (ProcessDiagonalMatrix()) {
        return;
    }
    if (matrixNumCount_ == 0) {
        return;
    }
    // upper=false：out 上三角预置为输入下三角的转置，后续全部从 out 取源
    inputInOut_ = true;
    if ASCEND_IS_AIV {
        InitUtTransposeIndex();
        InitTrilInputFromLower();
    }
    AscendC::SyncAll<false>();
    RunUpperPanelsCube();
    if ASCEND_IS_AIV {
        // 下三角 = 上三角的逐 tile 转置（见 TransposeUpperToLowerTiles 的注释）
        TransposeUpperToLowerTiles();
    }
}
#endif

template <typename T>
__aicore__ inline void Cholesky<T>::FirstRow(uint64_t offset)
{
    LocalTensor<T> matALocal = matAQueue_.AllocTensor<T>();
    if (matrixNumCount_ == 1) {
        // 单元素 DataCopyPad 搬入首主元后经 MTE2_S 同步再标量读取，避免逐元素 GM 访问
        DataCopyExtParams pivotCopyParams{1, sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> pivotPadParams{false, 0, 0, 0};
        DataCopyPad(matALocal, matAGM_[offset], pivotCopyParams, pivotPadParams);
        SyncPipeMte2ToS();
        T a11 = matALocal.GetValue(0);
        ascendc_assert(a11 > 0.0f && a11 <= MAX_FINITE_FLOAT,
                       "The factorization could not be completed because the input is not positive-definite.");
        invSqrtA11_ = T(1 / sqrt(a11));
    }

    // 核内分块处理，每次处理blockSize大小的数据
    for (uint32_t blockStart = 0; blockStart < matSizeN_; blockStart += blockSize_) {
        if (matrixNumCount_ == 1 && (blockStart / blockSize_) % blockDim_ != blockIdx_) {
            continue;
        }
        uint32_t count = (matSizeN_ - blockStart) > blockSize_ ? blockSize_ : (matSizeN_ - blockStart);

        DataCopyExtParams copyParamsMatALocal{1, static_cast<uint32_t>(sizeof(T) * count), 0, 0, 0};
        DataCopyPadExtParams<T> padParamsMatALocal{false, 0, 0, 0};
        DataCopyPad(matALocal, matAGM_[offset + blockStart], copyParamsMatALocal, padParamsMatALocal);
        SyncPipeMte2ToV();

        // 只在处理第一个元素时计算平方根并存储缩放因子
        if (blockStart == 0 && matrixNumCount_ > 1) {
            SyncPipeMte2ToS();
            T a11 = matALocal.GetValue(0);
            ascendc_assert(a11 > 0.0f && a11 <= MAX_FINITE_FLOAT,
                           "The factorization could not be completed because the input is not positive-definite.");
            invSqrtA11_ = T(1 / sqrt(a11));
        }
        ScaleCholesky(matALocal, static_cast<float>(invSqrtA11_), count);

        // 搬出当前块的结果
        SyncPipeVToMte3();
        DataCopyExtParams dataCopyOutParams{1, static_cast<uint32_t>(sizeof(T) * count), 0, 0, 0};
        DataCopyPad(outGM_[offset + blockStart], matALocal, dataCopyOutParams);
        SyncPipeMte3ToS();
    }

    matAQueue_.FreeTensor(matALocal);
}

template <typename T>
__aicore__ inline void Cholesky<T>::SecondToNRow(uint32_t index, uint64_t offset)
{
    LocalTensor<T> matALocal = matAQueue_.AllocTensor<T>();
    LocalTensor<T> matLLocal = matLQueue_.AllocTensor<T>();
    LocalTensor<T> matLeftLocal = matLeftQueue_.AllocTensor<T>();
    LocalTensor<T> matRightLocal = matRightQueue_.AllocTensor<T>();
    LocalTensor<T> matResultLocal = matResultQueue_.AllocTensor<T>();

    // 存储当前行的缩放因子，所有分块共享同一个缩放因子
    T rowScaleFactor = 0.0f;
    if (matrixNumCount_ == 1) {
        DataCopyExtParams pivotCopyParams{1, sizeof(T), 0, 0, 0};
        DataCopyPadExtParams<T> pivotPadParams{false, 0, 0, 0};
        DataCopyPad(matALocal, matAGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + index], pivotCopyParams,
                    pivotPadParams);
        SyncPipeMte2ToV();
        Duplicate(matLLocal, zero_, BASIC_BLOCK / sizeof(T));
        ProcessRowDotProduct(matLLocal, matLeftLocal, matRightLocal, matResultLocal, index, offset, 0, 1);
        Sub(matLLocal, matALocal, matLLocal, 1);
        rowScaleFactor = ComputeScaleFactor(matLLocal);
    }

    // 对当前行的所有元素进行分块处理
    for (uint32_t blockStart = 0; blockStart < (matSizeN_ - index); blockStart += blockSize_) {
        if (matrixNumCount_ == 1 && (blockStart / blockSize_) % blockDim_ != blockIdx_) {
            continue;
        }
        // 计算当前块的大小
        uint32_t count = (matSizeN_ - index - blockStart) > blockSize_ ? blockSize_ : (matSizeN_ - index - blockStart);

        // 搬运当前块的count个A元素
        DataCopyExtParams copyParamsMatALocal{1, static_cast<uint32_t>(sizeof(T) * count), 0, 0, 0};
        DataCopyPadExtParams<T> padParamsMatALocal{false, 0, 0, 0};
        DataCopyPad(matALocal, matAGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + index + blockStart],
                    copyParamsMatALocal, padParamsMatALocal);
        SyncPipeMte2ToV();

        // 初始化当前块的L结果为0
        Duplicate(matLLocal, zero_, count);

        // 调用辅助函数处理点积计算
        ProcessRowDotProduct(matLLocal, matLeftLocal, matRightLocal, matResultLocal, index, offset, blockStart, count);

        // 执行计算操作
        Sub(matLLocal, matALocal, matLLocal, count);

        // 只在第一次分块时计算缩放因子
        if (blockStart == 0 && matrixNumCount_ > 1) {
            rowScaleFactor = ComputeScaleFactor(matLLocal);
        }

        // 对当前块的所有元素应用同一个缩放因子
        ScaleCholesky(matLLocal, static_cast<float>(rowScaleFactor), count);

        // 得到count个L元素并搬出
        SyncPipeVToMte3();
        DataCopyExtParams dataCopyOutParams{1, static_cast<uint32_t>(sizeof(T) * count), 0, 0, 0};
        DataCopyPad(outGM_[offset + static_cast<uint64_t>(index) * matSizeN_ + index + blockStart], matLLocal,
                    dataCopyOutParams);
        SyncPipeMte3ToS();
    }

    // 释放张量资源
    matResultQueue_.FreeTensor(matResultLocal);
    matRightQueue_.FreeTensor(matRightLocal);
    matLeftQueue_.FreeTensor(matLeftLocal);
    matLQueue_.FreeTensor(matLLocal);
    matAQueue_.FreeTensor(matALocal);
}

} // namespace Cholesky
#endif
