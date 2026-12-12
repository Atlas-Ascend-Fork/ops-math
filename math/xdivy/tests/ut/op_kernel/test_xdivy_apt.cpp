/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_xdivy_apt.cpp
 * \brief Xdivy Kernel UT — 方案2 CopyIn 策略(FLAT/MERGED/LEGACY)的数值正确性验证
 *
 * 覆盖 rank≥6(RANK=8 模板)下三条搬运路径的 GM→UB 数据与广播语义:
 *   - FLAT:    x1/x2 均稠密, 单条 DataCopyPad 平面搬运 (含尾 tile a_i_tail)
 *   - MERGED:  x2 尾部广播 (2,) 与稠密/广播交错 (35,1,1,2,1,1) 两种合并层形态
 *   - LEGACY:  交替广播合并层数超限回退, 以及 RANK=4 模板现状路径
 * golden 按 tf.xdivy 语义 CPU 计算: y = (x1 == 0) ? 0 : x1 / x2 (逐维广播)。
 * tiling 字段值与 host TilingFuncXdivy 对同一 shape 的输出一致 (经 host UT 交叉校验)。
 */
#include <cstdint>
#include <cstring>
#include <iostream>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#include "../../../op_kernel/arch35/xdivy_tiling_struct.h"
#include "../../../op_kernel/arch35/xdivy_kernel.h"

#ifndef GET_TILING_DATA_WITH_STRUCT
#define REGISTER_TILINGDATA_SIZE(tiling_struct, counter)
#if defined(ASCENDC_CPU_DEBUG)
template <class T>
inline __aicore__ void InitTilingData(const __gm__ uint8_t* p, T* td)
{
    constexpr uint64_t sz = sizeof(T);
    constexpr uint32_t judge = sz > 15 ? sz - 15 : 0;
    uint32_t i = 0;
    if (judge > 0) {
        for (; i < judge; i += 16) {
            (*(uint64_t*)((uint8_t*)td + i)) = (*(const __gm__ uint64_t*)((const __gm__ uint8_t*)p + i));
            (*(uint64_t*)((uint8_t*)td + i + 8)) = (*(const __gm__ uint64_t*)((const __gm__ uint8_t*)p + i + 8));
        }
    }
    if (sz & 0x08) {
        (*(uint64_t*)((uint8_t*)td + i)) = (*(const __gm__ uint64_t*)((const __gm__ uint8_t*)p + i));
        i += 8;
    }
    if (sz & 0x04) {
        (*(uint32_t*)((uint8_t*)td + i)) = (*(const __gm__ uint32_t*)((const __gm__ uint8_t*)p + i));
        i += 4;
    }
    if (sz & 0x02) {
        (*(uint16_t*)((uint8_t*)td + i)) = (*(const __gm__ uint16_t*)((const __gm__ uint8_t*)p + i));
        i += 2;
    }
    if (sz & 0x01) {
        (*(uint8_t*)((uint8_t*)td + i)) = (*(const __gm__ uint8_t*)((const __gm__ uint8_t*)p + i));
    }
}
#endif
#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    REGISTER_TILINGDATA_SIZE(tiling_struct, __COUNTER__);                   \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data);
#endif

namespace {
// CPU 模式包装入口: 直接实例化 Kernel 类, 绕过模板入口的 tilingKey 派发。
// 写法与同族 scale 的 kernel UT 一致。
void xdivy_float_rank8(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(XdivyTilingData<8>);
    GET_TILING_DATA_WITH_STRUCT(XdivyTilingData<8>, td, tiling);
    GM_ADDR ins[2] = {x1, x2};
    GM_ADDR outs[1] = {y};
    XdivyKernel<float, 8> kernel;
    kernel.Init(ins, outs, &td);
    kernel.Process();
}

void xdivy_float_rank4(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(XdivyTilingData<4>);
    GET_TILING_DATA_WITH_STRUCT(XdivyTilingData<4>, td, tiling);
    GM_ADDR ins[2] = {x1, x2};
    GM_ADDR outs[1] = {y};
    XdivyKernel<float, 4> kernel;
    kernel.Init(ins, outs, &td);
    kernel.Process();
}

void xdivy_half_rank8(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(XdivyTilingData<8>);
    GET_TILING_DATA_WITH_STRUCT(XdivyTilingData<8>, td, tiling);
    GM_ADDR ins[2] = {x1, x2};
    GM_ADDR outs[1] = {y};
    XdivyKernel<half, 8> kernel;
    kernel.Init(ins, outs, &td);
    kernel.Process();
}

// rank6 (35,2,2,2,2,2) 的公共 tiling 骨架: split axis0(前补2), a_i=4, a_o=9, a_i_tail=3,
// per_buf_elems=128 (per_buf_bytes=512)。x2 的 shape/stride/策略按 case 覆写。
void FillRank8Tiling(XdivyTilingData<8>* td, const int64_t (&x2Shape)[8], const int64_t (&x2Strides)[8],
                     int64_t x1Strat, int64_t x2Strat)
{
    memset(td, 0, sizeof(*td));
    td->split = {2, 4, 9, 3};
    td->multicore = {1, 9, 9, 0};
    td->rank = 6;
    td->per_buf_bytes = 512;
    const int64_t dst[8] = {1, 1, 35, 2, 2, 2, 2, 2};
    memcpy(td->max_bro_shape, dst, sizeof(dst));
    td->input_copy_strategies[0] = x1Strat;
    td->input_copy_strategies[1] = x2Strat;
    td->num_inputs = 2;
    td->num_outputs = 1;
    const int64_t x1Shape[8] = {1, 1, 35, 2, 2, 2, 2, 2};
    const int64_t x1Strides[8] = {0, 0, 32, 16, 8, 4, 2, 1};
    memcpy(td->input_shapes[0], x1Shape, sizeof(x1Shape));
    memcpy(td->input_strides[0], x1Strides, sizeof(x1Strides));
    memcpy(td->input_shapes[1], x2Shape, sizeof(x2Shape));
    memcpy(td->input_strides[1], x2Strides, sizeof(x2Strides));
    memcpy(td->output_shapes[0], x1Shape, sizeof(x1Shape));
    memcpy(td->output_strides[0], x1Strides, sizeof(x1Strides));
}

// rank8 全 2 维 (2^8) 整体入 UB: split axis0, a_i=2, a_o=1; per_buf_elems=256
void FillRank8FallbackTiling(XdivyTilingData<8>* td)
{
    memset(td, 0, sizeof(*td));
    td->split = {0, 2, 1, 2};
    td->multicore = {1, 1, 1, 0};
    td->rank = 8;
    td->per_buf_bytes = 1024;
    const int64_t dst[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    memcpy(td->max_bro_shape, dst, sizeof(dst));
    td->input_copy_strategies[0] = XDIVY_COPY_FLAT;   // x1 稠密
    td->input_copy_strategies[1] = XDIVY_COPY_LEGACY; // x2 交替广播, 合并层数 8 > 5 回退
    td->num_inputs = 2;
    td->num_outputs = 1;
    const int64_t x1Shape[8] = {2, 2, 2, 2, 2, 2, 2, 2};
    const int64_t x1Strides[8] = {128, 64, 32, 16, 8, 4, 2, 1};
    const int64_t x2Shape[8] = {2, 1, 2, 1, 2, 1, 2, 1};
    const int64_t x2Strides[8] = {8, 0, 4, 0, 2, 0, 1, 0};
    memcpy(td->input_shapes[0], x1Shape, sizeof(x1Shape));
    memcpy(td->input_strides[0], x1Strides, sizeof(x1Strides));
    memcpy(td->input_shapes[1], x2Shape, sizeof(x2Shape));
    memcpy(td->input_strides[1], x2Strides, sizeof(x2Strides));
    memcpy(td->output_shapes[0], x1Shape, sizeof(x1Shape));
    memcpy(td->output_strides[0], x1Strides, sizeof(x1Strides));
}

// rank2 (12,40) → RANK=4 模板: split axis0(前补2), a_i=3, a_o=4, a_i_tail=3, per_buf_elems=128
void FillRank4Tiling(XdivyTilingData<4>* td)
{
    memset(td, 0, sizeof(*td));
    td->split = {2, 3, 4, 3};
    td->multicore = {1, 4, 4, 0};
    td->rank = 2;
    td->per_buf_bytes = 512;
    const int64_t dst[4] = {1, 1, 12, 40};
    memcpy(td->max_bro_shape, dst, sizeof(dst));
    td->input_copy_strategies[0] = XDIVY_COPY_LEGACY;
    td->input_copy_strategies[1] = XDIVY_COPY_LEGACY;
    td->num_inputs = 2;
    td->num_outputs = 1;
    const int64_t shape[4] = {1, 1, 12, 40};
    const int64_t strides[4] = {0, 0, 40, 1};
    memcpy(td->input_shapes[0], shape, sizeof(shape));
    memcpy(td->input_strides[0], strides, sizeof(strides));
    memcpy(td->input_shapes[1], shape, sizeof(shape));
    memcpy(td->input_strides[1], strides, sizeof(strides));
    memcpy(td->output_shapes[0], shape, sizeof(shape));
    memcpy(td->output_strides[0], strides, sizeof(strides));
}
} // namespace

class XdivyKernelTest : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "XdivyKernelTest SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "XdivyKernelTest TearDown" << std::endl; }
};

// rank6 双稠密 → FLAT/FLAT: y[i] = x1[i] / x2[i], 含尾 tile(a_i_tail=3)与零值守卫
TEST_F(XdivyKernelTest, test_float_rank6_flat_both)
{
    constexpr int64_t TOTAL = 35 * 32;
    constexpr size_t ELEM = sizeof(float);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(XdivyTilingData<8>));

    float* x1F = reinterpret_cast<float*>(x1);
    float* x2F = reinterpret_cast<float*>(x2);
    float* yF = reinterpret_cast<float*>(y);
    for (int64_t i = 0; i < TOTAL; i++) {
        x1F[i] = static_cast<float>(i % 37 - 18) * 0.25f; // 含 0 (i%37==18)
        x2F[i] = static_cast<float>(i % 5 + 1) * 0.5f;    // 0.5 ~ 2.5, 恒非零
    }
    memset(y, 0, TOTAL * ELEM);

    FillRank8Tiling(reinterpret_cast<XdivyTilingData<8>*>(tiling), {1, 1, 35, 2, 2, 2, 2, 2},
                    {0, 0, 32, 16, 8, 4, 2, 1}, XDIVY_COPY_FLAT, XDIVY_COPY_FLAT);

    ICPU_SET_TILING_KEY(8);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(xdivy_float_rank8, 1, x1, x2, y, workspace, tiling);

    for (int64_t i = 0; i < TOTAL; i++) {
        float expected = (x1F[i] == 0.0f) ? 0.0f : x1F[i] / x2F[i];
        EXPECT_FLOAT_EQ(yF[i], expected) << "i=" << i;
    }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// rank6 尾部广播 x2=(2,) → FLAT/MERGED: 广播维与切分轴合并为 stride-0 层。
// 偶数内维走 0/0 (零值守卫), 奇数内维正常相除。
TEST_F(XdivyKernelTest, test_float_rank6_merged_trailing_bcast)
{
    constexpr int64_t TOTAL = 35 * 32;
    constexpr size_t ELEM = sizeof(float);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(2 * ELEM);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(XdivyTilingData<8>));

    float* x1F = reinterpret_cast<float*>(x1);
    float* x2F = reinterpret_cast<float*>(x2);
    float* yF = reinterpret_cast<float*>(y);
    x2F[0] = 0.0f;
    x2F[1] = 3.0f;
    for (int64_t i = 0; i < TOTAL; i++) {
        // 偶数内维配 0/0 守卫, 奇数内维配非零被除数
        x1F[i] = (i % 2 == 0) ? 0.0f : static_cast<float>(i % 31 - 15) * 0.25f;
    }
    memset(y, 0, TOTAL * ELEM);

    FillRank8Tiling(reinterpret_cast<XdivyTilingData<8>*>(tiling), {1, 1, 1, 1, 1, 1, 1, 2}, {0, 0, 0, 0, 0, 0, 0, 1},
                    XDIVY_COPY_FLAT, XDIVY_COPY_MERGED);

    ICPU_SET_TILING_KEY(8);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(xdivy_float_rank8, 1, x1, x2, y, workspace, tiling);

    for (int64_t i = 0; i < TOTAL; i++) {
        float expected = (x1F[i] == 0.0f) ? 0.0f : x1F[i] / x2F[i % 2];
        EXPECT_FLOAT_EQ(yF[i], expected) << "i=" << i;
    }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// rank6 稠密/广播交错 x2=(35,1,1,2,1,1) → FLAT/MERGED: 合并层内混合稠密段与广播段。
// 坐标 (n,a,b,f,d,e): x2 偏移 = n*2 + f。
TEST_F(XdivyKernelTest, test_float_rank6_merged_interleaved_bcast)
{
    constexpr int64_t TOTAL = 35 * 32;
    constexpr size_t ELEM = sizeof(float);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(70 * ELEM);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(XdivyTilingData<8>));

    float* x1F = reinterpret_cast<float*>(x1);
    float* x2F = reinterpret_cast<float*>(x2);
    float* yF = reinterpret_cast<float*>(y);
    for (int64_t i = 0; i < TOTAL; i++) {
        x1F[i] = static_cast<float>(i % 37 - 18) * 0.25f;
    }
    for (int64_t n = 0; n < 35; n++) {
        for (int64_t f = 0; f < 2; f++) {
            x2F[n * 2 + f] = 0.5f * static_cast<float>((n + f) % 3 + 1); // 恒非零
        }
    }
    memset(y, 0, TOTAL * ELEM);

    FillRank8Tiling(reinterpret_cast<XdivyTilingData<8>*>(tiling), {1, 1, 35, 1, 1, 2, 1, 1}, {0, 0, 2, 0, 0, 1, 0, 0},
                    XDIVY_COPY_FLAT, XDIVY_COPY_MERGED);

    ICPU_SET_TILING_KEY(8);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(xdivy_float_rank8, 1, x1, x2, y, workspace, tiling);

    for (int64_t i = 0; i < TOTAL; i++) {
        int64_t n = i / 32;
        int64_t f = (i / 4) % 2;
        float expected = (x1F[i] == 0.0f) ? 0.0f : x1F[i] / x2F[n * 2 + f];
        EXPECT_FLOAT_EQ(yF[i], expected) << "i=" << i;
    }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// rank8 交替广播回退: x1=(2^8) 走 FLAT, x2=(2,1,2,1,2,1,2,1) 合并层数 8 > 5 回退 LEGACY。
// 坐标 (i0..i7): x2 偏移 = i0*8 + i2*4 + i4*2 + i6。
TEST_F(XdivyKernelTest, test_float_rank8_run_overflow_fallback)
{
    constexpr int64_t TOTAL = 256;
    constexpr size_t ELEM = sizeof(float);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(16 * ELEM);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(XdivyTilingData<8>));

    float* x1F = reinterpret_cast<float*>(x1);
    float* x2F = reinterpret_cast<float*>(x2);
    float* yF = reinterpret_cast<float*>(y);
    for (int64_t i = 0; i < TOTAL; i++) {
        x1F[i] = static_cast<float>(i % 19 - 9) * 0.5f; // 含 0 (i%19==9)
    }
    for (int64_t o = 0; o < 16; o++) {
        x2F[o] = 0.5f * static_cast<float>(o % 4 + 1); // 0.5 ~ 2.0, 恒非零
    }
    memset(y, 0, TOTAL * ELEM);

    FillRank8FallbackTiling(reinterpret_cast<XdivyTilingData<8>*>(tiling));

    ICPU_SET_TILING_KEY(8);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(xdivy_float_rank8, 1, x1, x2, y, workspace, tiling);

    for (int64_t i = 0; i < TOTAL; i++) {
        int64_t o = (i / 128 % 2) * 8 + (i / 32 % 2) * 4 + (i / 8 % 2) * 2 + (i / 2 % 2);
        float expected = (x1F[i] == 0.0f) ? 0.0f : x1F[i] / x2F[o];
        EXPECT_FLOAT_EQ(yF[i], expected) << "i=" << i;
    }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// fp16 路径 (FLAT + MERGED + Cast): x2 取 2 的幂保证相除结果在 half 下无舍入,
// 偶数内维 0/0 覆盖守卫路径在 fp16 Cast 链路上的行为。
TEST_F(XdivyKernelTest, test_half_rank6_merged_trailing_bcast)
{
    constexpr int64_t TOTAL = 35 * 32;
    constexpr size_t ELEM = sizeof(half);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(2 * ELEM);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(XdivyTilingData<8>));

    half* x1H = reinterpret_cast<half*>(x1);
    half* x2H = reinterpret_cast<half*>(x2);
    half* yH = reinterpret_cast<half*>(y);
    x2H[0] = static_cast<half>(0.0f);
    x2H[1] = static_cast<half>(2.0f);
    for (int64_t i = 0; i < TOTAL; i++) {
        // 0.25 的倍数 / 2 = 0.125 的倍数, half 下精确
        x1H[i] = (i % 2 == 0) ? static_cast<half>(0.0f) : static_cast<half>(static_cast<float>(i % 15 - 7) * 0.25f);
    }
    memset(y, 0, TOTAL * ELEM);

    FillRank8Tiling(reinterpret_cast<XdivyTilingData<8>*>(tiling), {1, 1, 1, 1, 1, 1, 1, 2}, {0, 0, 0, 0, 0, 0, 0, 1},
                    XDIVY_COPY_FLAT, XDIVY_COPY_MERGED);

    ICPU_SET_TILING_KEY(8);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(xdivy_half_rank8, 1, x1, x2, y, workspace, tiling);

    for (int64_t i = 0; i < TOTAL; i++) {
        float xv = static_cast<float>(x1H[i]);
        float expected = (xv == 0.0f) ? 0.0f : xv / 2.0f;
        EXPECT_FLOAT_EQ(static_cast<float>(yH[i]), expected) << "i=" << i;
    }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}

// rank2 → RANK=4 模板现状路径 (LEGACY): 回归保护, 确认 R4 模板行为未受策略改动影响
TEST_F(XdivyKernelTest, test_float_rank2_rank4_legacy)
{
    constexpr int64_t TOTAL = 12 * 40;
    constexpr size_t ELEM = sizeof(float);
    uint8_t* x1 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* x2 = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* y = (uint8_t*)AscendC::GmAlloc(TOTAL * ELEM);
    uint8_t* workspace = (uint8_t*)AscendC::GmAlloc(16 * 1024 * 1024);
    uint8_t* tiling = (uint8_t*)AscendC::GmAlloc(sizeof(XdivyTilingData<4>));

    float* x1F = reinterpret_cast<float*>(x1);
    float* x2F = reinterpret_cast<float*>(x2);
    float* yF = reinterpret_cast<float*>(y);
    for (int64_t i = 0; i < TOTAL; i++) {
        x1F[i] = static_cast<float>(i % 13 - 6) * 0.5f; // 含 0 (i%13==6)
        x2F[i] = static_cast<float>(i % 7 + 1) * 0.25f; // 0.25 ~ 1.75, 恒非零
    }
    memset(y, 0, TOTAL * ELEM);

    FillRank4Tiling(reinterpret_cast<XdivyTilingData<4>*>(tiling));

    ICPU_SET_TILING_KEY(4);
    AscendC::SetKernelMode(KernelMode::AIV_MODE);
    ICPU_RUN_KF(xdivy_float_rank4, 1, x1, x2, y, workspace, tiling);

    for (int64_t i = 0; i < TOTAL; i++) {
        float expected = (x1F[i] == 0.0f) ? 0.0f : x1F[i] / x2F[i];
        EXPECT_FLOAT_EQ(yF[i], expected) << "i=" << i;
    }

    AscendC::GmFree(x1);
    AscendC::GmFree(x2);
    AscendC::GmFree(y);
    AscendC::GmFree(workspace);
    AscendC::GmFree(tiling);
}
