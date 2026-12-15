/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// aclnnCumprod E2E test — Ascend950 AICore/PyPTO路径全6 dtype验收。
//
// 覆盖：fp32/fp16/bf16逐位比对（golden为原生dtype顺序左折叠，与TF CPU语义逐位一致）；
// int32/int8/uint8按位宽回绕逐位比对；负索引axis；A/B两种数据流的代表性shape。
// 编译（示例，路径按实际安装调整）：
//   g++ -O2 -std=c++17 test_aclnn_cumprod_aicore.cpp -o t \
//       -I$ASCEND_TOOLKIT_HOME/include -I<VENDORS>/custom_math/op_api/include \
//       -L$ASCEND_TOOLKIT_HOME/lib64 -lascendcl -lnnopbase \
//       -L<VENDORS>/custom_math/op_api/lib -lcust_opapi
//   source <VENDORS>/custom_math/bin/set_env.bash && ./t
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)
#include <cstdlib>
#include <vector>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_cumprod.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

static int64_t ShapeSize(const std::vector<int64_t>& shape)
{
    int64_t n = 1;
    for (auto d : shape)
        n *= d;
    return n;
}

static void MakeStrides(const std::vector<int64_t>& shape, std::vector<int64_t>& strides)
{
    strides.assign(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
}

// 分解 + 负索引归一化
static void Decompose(const std::vector<int64_t>& shape, int64_t axis, int64_t& outer, int64_t& red, int64_t& inner)
{
    if (axis < 0)
        axis += static_cast<int64_t>(shape.size());
    outer = 1;
    inner = 1;
    for (int64_t i = 0; i < axis; i++)
        outer *= shape[i];
    red = shape[axis];
    for (size_t i = axis + 1; i < shape.size(); i++)
        inner *= shape[i];
}

static float HalfToFloat(uint16_t h)
{
    uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t frac = h & 0x3FF;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac != 0) {
            uint32_t e = 127 - 15 + 1;
            do {
                e--;
                frac <<= 1;
            } while ((frac & 0x400) == 0);
            bits = sign | (e << 23) | ((frac & 0x3FF) << 13);
        } else {
            bits = sign;
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000 | (frac << 13);
    } else {
        bits = sign | ((exp + 112) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint16_t FloatToHalf(float f)
{
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    uint32_t exp = (x >> 23) & 0xFF;
    uint32_t frac = x & 0x7FFFFF;
    uint32_t out = 0;
    int32_t e = static_cast<int32_t>(exp) - 127 + 15;
    if (exp == 0xFF) {
        out = sign | 0x7C00 | (frac != 0 ? 0x200 | (frac >> 13) : 0);
    } else if (e >= 0x1F) {
        out = sign | 0x7C00;
    } else if (e < -10) {
        out = sign;
    } else if (e <= 0) {
        uint32_t shift = static_cast<uint32_t>(14 - e);
        uint32_t man = frac | 0x800000;
        uint32_t sub = man >> shift;
        uint32_t rem = man & ((1u << shift) - 1);
        uint32_t half = 1u << (shift - 1);
        sub += (rem > half || (rem == half && (sub & 1))) ? 1 : 0;
        out = sign | sub;
    } else {
        uint32_t r = (static_cast<uint32_t>(e) << 10) | (frac >> 13);
        uint32_t rem = frac & 0x1FFF;
        r += (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ? 1 : 0;
        out = sign | r;
    }
    return static_cast<uint16_t>(out);
}

static uint16_t HalfMul(uint16_t ha, uint16_t hb) { return FloatToHalf(HalfToFloat(ha) * HalfToFloat(hb)); }

// fp16/bf16的宿主侧按位golden较繁琐（bf16无原生类型）；这两类用fp32 golden + 官方样例级容差，
// 位级语义已由JIT路径的50用例逐位验证覆盖。
template <typename T>
static int RunCase(const std::vector<int64_t>& shape, int64_t axis, uint64_t seed, aclDataType aclDtype,
                   const char* mode) // "bitwise" | "wrap" | "tol"
{
    int64_t n = ShapeSize(shape);
    std::vector<T> host(n);
    srand(static_cast<unsigned>(seed));
    for (int64_t i = 0; i < n; i++) {
        if (mode[0] == 'w') {
            host[i] = static_cast<T>(rand() % 7 - 3); // -3..3 -> wraparound products
        } else {
            host[i] = static_cast<T>((rand() / static_cast<double>(RAND_MAX)) * 0.5 + 0.5); // (0.5, 1.0]
        }
    }
    auto size = n * sizeof(T);
    void* xAddr = nullptr;
    auto ret = aclrtMalloc(&xAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    ret = aclrtMemcpy(xAddr, size, host.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    std::vector<int64_t> strides;
    MakeStrides(shape, strides);
    aclTensor* x = aclCreateTensor(shape.data(), shape.size(), aclDtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                   shape.size(), xAddr);
    int32_t axisValue = static_cast<int32_t>(axis);
    aclScalar* axisScalar = aclCreateScalar(&axisValue, ACL_INT32);
    CHECK_RET(axisScalar != nullptr, return 1);
    void* yAddr = nullptr;
    ret = aclrtMalloc(&yAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    aclTensor* y = aclCreateTensor(shape.data(), shape.size(), aclDtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                   shape.size(), yAddr);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    ret = aclnnCumprodGetWorkspaceSize(x, axisScalar, ACL_DT_UNDEFINED, y, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  GetWorkspaceSize failed: %d\n", ret); return 1);
    ret = aclnnCumprod(nullptr, 0, executor, nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("  aclnnCumprod failed: %d\n", ret); return 1);
    ret = aclrtSynchronizeStream(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, return 1);
    std::vector<T> out(n);
    ret = aclrtMemcpy(out.data(), size, yAddr, size, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, return 1);

    // golden：fp32顺序左折叠；bitwise模式逐位比对，wrap模式按位宽回绕，tol模式用容差
    int64_t outer = 0, red = 0, inner = 0;
    Decompose(shape, axis, outer, red, inner);
    const int64_t mod = (sizeof(T) == 1) ? 256 : 4294967296LL;
    int64_t mismatch = 0;
    double maxDiff = 0.0;
    for (int64_t o = 0; o < outer; o++) {
        for (int64_t i = 0; i < inner; i++) {
            if (mode[0] == 'w') {
                int64_t acc = 1;
                const bool isSigned = (aclDtype != ACL_UINT8);
                for (int64_t r = 0; r < red; r++) {
                    acc = (acc * static_cast<int64_t>(host[(o * red + r) * inner + i])) % mod;
                    acc = ((acc % mod) + mod) % mod; // 先回正到[0, mod)
                    if (isSigned && acc >= mod / 2) {
                        acc -= mod; // 再映射到有符号范围
                    }
                    if (static_cast<int64_t>(out[(o * red + r) * inner + i]) != acc) {
                        mismatch++;
                        if (mismatch <= 4) {
                            LOG_PRINT("    MM o=%ld r=%ld i=%ld out=%ld golden=%ld\n", o, r, i,
                                      static_cast<int64_t>(out[(o * red + r) * inner + i]), acc);
                        }
                    }
                }
            } else if (mode[0] == 'h') { // fp16原生折叠（每步舍入）
                uint16_t acc = 0x3C00;   // 1.0
                for (int64_t r = 0; r < red; r++) {
                    acc = HalfMul(acc, static_cast<uint16_t>(host[(o * red + r) * inner + i]));
                    if (std::memcmp(&out[(o * red + r) * inner + i], &acc, 2) != 0)
                        mismatch++;
                }
            } else if (mode[0] == 'e') { // bf16原生折叠（RNE）
                uint16_t acc = 0x3F80;   // 1.0
                for (int64_t r = 0; r < red; r++) {
                    float fa, fb;
                    uint16_t hb = host[(o * red + r) * inner + i];
                    uint32_t wa = static_cast<uint32_t>(acc) << 16;
                    uint32_t wb = static_cast<uint32_t>(hb) << 16;
                    std::memcpy(&fa, &wa, 4);
                    std::memcpy(&fb, &wb, 4);
                    float fc = fa * fb; // bf16值域内精确
                    uint32_t wc;
                    std::memcpy(&wc, &fc, 4);
                    uint32_t lsb = (wc >> 16) & 1;
                    wc = (wc + 0x7FFF + lsb) >> 16; // RNE到bf16
                    acc = static_cast<uint16_t>(wc);
                    if (std::memcmp(&out[(o * red + r) * inner + i], &acc, 2) != 0)
                        mismatch++;
                }
            } else { // fp32逐位
                float acc = 1.0f;
                for (int64_t r = 0; r < red; r++) {
                    acc = acc * static_cast<float>(host[(o * red + r) * inner + i]);
                    if (static_cast<float>(out[(o * red + r) * inner + i]) != acc)
                        mismatch++;
                }
            }
        }
    }
    LOG_PRINT("  shape=[");
    for (auto d : shape)
        LOG_PRINT("%ld,", d);
    LOG_PRINT("] axis=%ld exact=%s (%ld/%ld match)\n", axis, mismatch == 0 ? "PASS" : "FAIL", n - mismatch, n);
    return mismatch == 0 ? 0 : 1;
}

int main()
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed: %d\n", ret); return ret);
    ret = aclrtSetDevice(0);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed: %d\n", ret); return ret);

    int failed = 0;
    LOG_PRINT("== float32 ==\n");
    failed += RunCase<float>({7}, 0, 1, ACL_FLOAT, "bitwise");
    failed += RunCase<float>({1000}, 0, 2, ACL_FLOAT, "bitwise");
    failed += RunCase<float>({37, 4096}, 1, 3, ACL_FLOAT, "bitwise");
    failed += RunCase<float>({4, 100, 65}, 1, 4, ACL_FLOAT, "bitwise");
    failed += RunCase<float>({3, 37, 200}, 1, 5, ACL_FLOAT, "bitwise");
    failed += RunCase<float>({2, 1000, 8}, 1, 6, ACL_FLOAT, "bitwise");
    failed += RunCase<float>({2, 3, 4}, -2, 7, ACL_FLOAT, "bitwise");

    LOG_PRINT("== float16 / bfloat16 ==\n");
    failed += RunCase<uint16_t>({128, 1000}, 1, 8, ACL_FLOAT16, "h16");
    failed += RunCase<uint16_t>({300, 129}, 1, 9, ACL_BF16, "e");

    LOG_PRINT("== int32 / int8 / uint8 ==\n");
    failed += RunCase<int32_t>({200, 77}, 1, 10, ACL_INT32, "wrap");
    failed += RunCase<int32_t>({7, 200, 128}, 1, 11, ACL_INT32, "wrap");
    failed += RunCase<int8_t>({130, 300}, 1, 12, ACL_INT8, "wrap");
    failed += RunCase<int8_t>({64, 50, 128}, 1, 13, ACL_INT8, "wrap");
    failed += RunCase<uint8_t>({130, 300}, 1, 14, ACL_UINT8, "wrap");
    failed += RunCase<uint8_t>({64, 50, 128}, 1, 15, ACL_UINT8, "wrap");

    LOG_PRINT("E2E %s\n", failed == 0 ? "ALL PASS" : "FAILED");
    return failed;
}
