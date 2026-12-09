/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>
#include <random>
#include <cstring>
#include <cmath>
#include "acl/acl.h"
#include "aclnnop/aclnn_conv1d_long_k_deterministic.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t>& shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

using StreamPtr = std::unique_ptr<std::remove_pointer<aclrtStream>::type, decltype(&aclrtDestroyStream)>;
using DeviceMemPtr = std::unique_ptr<void, decltype(&aclrtFree)>;
using TensorPtr = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;

void PrintOutResult(std::vector<int64_t>& shape, DeviceMemPtr& deviceAddr)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr.get(),
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return);
    for (int64_t i = 0; i < size && i < 16; i++) {
        LOG_PRINT("acc result[%ld] is: %f\n", i, resultData[i]);
    }
}

int Init(int32_t deviceId, StreamPtr& stream, bool& initialized, bool& deviceSet)
{
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    initialized = true;
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    deviceSet = true;
    aclrtStream raw = nullptr;
    ret = aclrtCreateStream(&raw);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    stream.reset(raw);
    return 0;
}

// Convert float host data to IEEE-754 half precision (fp16) bit pattern.
static uint16_t FloatToFp16Bits(float value)
{
    // Round-to-nearest-even float32 -> float16 conversion (no host half type needed).
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16U) & 0x8000U;
    int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFU;
    if (exp >= 0x1F) { // overflow -> inf
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (exp <= 0) {
        // fp16 subnormal (|value| < 2^-14): the implicit-1 mantissa is shifted right by
        // 14 - exp and rounded to nearest even, so small-but-nonzero inputs keep their
        // value instead of flushing to zero.
        const uint32_t mant24 = mant | 0x800000U;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        if (shift > 24U) { // far below the fp16 subnormal range -> 0
            return static_cast<uint16_t>(sign);
        }
        uint32_t halfMant = mant24 >> shift;
        const uint32_t rem = mant24 & ((1U << shift) - 1U);
        const uint32_t halfway = 1U << (shift - 1U);
        if (rem > halfway || (rem == halfway && (halfMant & 1U) != 0U)) {
            halfMant += 1U;
        }
        // halfMant may round up into the smallest normal (0x0400); the encoding is continuous.
        return static_cast<uint16_t>(sign | halfMant);
    }
    // Round mantissa from 23 to 10 bits (round-to-nearest-even).
    uint32_t halfMant = mant >> 13U;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (halfMant & 1U) != 0U)) {
        halfMant += 1U;
        if (halfMant > 0x3FFU) {
            halfMant = 0U;
            exp += 1;
            if (exp >= 0x1F) {
                return static_cast<uint16_t>(sign | 0x7C00U);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | halfMant);
}

// Create a 2-D fp16 tensor; host data is float and is converted to fp16 bits before upload.
int CreateAclTensorF16(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclTensor** tensor)
{
    // fp16 is 2 bytes on device.
    auto size = GetShapeSize(shape) * sizeof(uint16_t);
    std::vector<uint16_t> fp16Data(hostData.size(), 0);
    for (size_t i = 0; i < hostData.size(); ++i) {
        fp16Data[i] = FloatToFp16Bits(hostData[i]);
    }
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, fp16Data.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT16, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

int CreateAclTensorF32(const std::vector<float>& hostData, const std::vector<int64_t>& shape, void** deviceAddr,
                       aclTensor** tensor)
{
    auto size = GetShapeSize(shape) * sizeof(float);
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }
    *tensor = aclCreateTensor(shape.data(), shape.size(), aclDataType::ACL_FLOAT, strides.data(), 0,
                              aclFormat::ACL_FORMAT_ND, shape.data(), shape.size(), *deviceAddr);
    return 0;
}

// Analytic golden for the constant inputs used below: x = 0.5 and w = 0.25 are exactly
// representable in fp16, so every tap contributes exactly 0.125 per reduction element and
//   acc[t, co] = 0.125 * C_in * (#taps whose window row t + tap - pad is inside [0, T)).
// All products and partial sums stay exact in fp32, so the check is a hard equality bound.
int VerifyOutResult(std::vector<int64_t>& shape, DeviceMemPtr& deviceAddr, int64_t T, int64_t C_in, int32_t taps,
                    int64_t pad)
{
    auto size = GetShapeSize(shape);
    std::vector<float> resultData(size, 0);
    auto ret = aclrtMemcpy(resultData.data(), resultData.size() * sizeof(resultData[0]), deviceAddr.get(),
                           size * sizeof(resultData[0]), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", ret); return -1);
    const int64_t cOut = shape[1];
    int64_t bad = 0;
    for (int64_t t = 0; t < T; ++t) {
        int64_t validTaps = 0;
        for (int32_t tap = 0; tap < taps; ++tap) {
            const int64_t r = t + tap - pad;
            if (r >= 0 && r < T) {
                validTaps++;
            }
        }
        const float expect = static_cast<float>(0.125 * static_cast<double>(C_in) * static_cast<double>(validTaps));
        for (int64_t co = 0; co < cOut; ++co) {
            const float got = resultData[t * cOut + co];
            if (std::fabs(got - expect) > 1e-3F) {
                if (bad == 0) {
                    LOG_PRINT("  first mismatch at (t=%ld, co=%ld): got %f, expect %f\n", t, co, got, expect);
                }
                bad++;
            }
        }
    }
    LOG_PRINT("acc verify: %ld / %ld mismatched element(s)\n", bad, static_cast<long>(size));
    return bad == 0 ? 0 : 1;
}

// Run one case: x[T,C_in] conv with weight[taps*C_in, C_out] -> fp32 acc[T,C_out].
int RunOneCase(int32_t deviceId, StreamPtr& stream, int64_t T, int64_t C_in, int64_t taps, int64_t C_out, int64_t pad)
{
    LOG_PRINT("=== case T=%ld C_in=%ld taps=%ld C_out=%ld pad=%ld ===\n", T, C_in, taps, C_out, pad);
    std::vector<int64_t> xShape = {T, C_in};
    std::vector<int64_t> wShape = {taps * C_in, C_out};
    std::vector<int64_t> bShape = {C_out};
    std::vector<int64_t> accShape = {T, C_out};

    std::vector<float> xHostData(GetShapeSize(xShape), 0.5f);
    std::vector<float> wHostData(GetShapeSize(wShape), 0.25f);
    std::vector<float> bHostData(GetShapeSize(bShape), 0.0f);
    std::vector<float> accHostData(GetShapeSize(accShape), 0.0f);

    void* xDeviceAddr = nullptr;
    void* wDeviceAddr = nullptr;
    void* bDeviceAddr = nullptr;
    void* accDeviceAddr = nullptr;
    aclTensor* x = nullptr;
    aclTensor* w = nullptr;
    aclTensor* b = nullptr;
    aclTensor* acc = nullptr;

    DeviceMemPtr xMem(xDeviceAddr, aclrtFree);
    DeviceMemPtr wMem(wDeviceAddr, aclrtFree);
    DeviceMemPtr bMem(bDeviceAddr, aclrtFree);
    DeviceMemPtr accMem(accDeviceAddr, aclrtFree);
    TensorPtr xT(x, aclDestroyTensor);
    TensorPtr wT(w, aclDestroyTensor);
    TensorPtr bT(b, aclDestroyTensor);
    TensorPtr accT(acc, aclDestroyTensor);

    CHECK_RET(CreateAclTensorF16(xHostData, xShape, &xDeviceAddr, &x) == 0, return -1);
    xMem.reset(xDeviceAddr);
    xT.reset(x);
    CHECK_RET(CreateAclTensorF16(wHostData, wShape, &wDeviceAddr, &w) == 0, return -1);
    wMem.reset(wDeviceAddr);
    wT.reset(w);
    CHECK_RET(CreateAclTensorF32(bHostData, bShape, &bDeviceAddr, &b) == 0, return -1);
    bMem.reset(bDeviceAddr);
    bT.reset(b);
    CHECK_RET(CreateAclTensorF32(accHostData, accShape, &accDeviceAddr, &acc) == 0, return -1);
    accMem.reset(accDeviceAddr);
    accT.reset(acc);

    uint64_t workspaceSize = 0;
    aclOpExecutor* executor = nullptr;
    auto ret = aclnnConv1dLongKDeterministicGetWorkspaceSize(x, w, b, pad, true, acc, &workspaceSize, &executor);
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnConv1dLongKDeterministicGetWorkspaceSize failed. ERROR: %d.\n[ERROR msg]%s", ret,
                        aclGetRecentErrMsg());
              return ret);

    void* workspaceAddr = nullptr;
    if (workspaceSize > 0) {
        ret = aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d.\n", ret); return ret);
    }

    ret = aclnnConv1dLongKDeterministic(workspaceAddr, workspaceSize, executor, stream.get());
    CHECK_RET(ret == ACL_SUCCESS,
              LOG_PRINT("aclnnConv1dLongKDeterministic failed. ERROR: %d.\n[ERROR msg]%s", ret, aclGetRecentErrMsg());
              return ret);

    ret = aclrtSynchronizeStream(stream.get());
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d.\n", ret); return ret);

    PrintOutResult(accShape, accMem);
    const int32_t verifyRet = VerifyOutResult(accShape, accMem, T, C_in, static_cast<int32_t>(taps), pad);

    if (workspaceSize > 0) {
        aclrtFree(workspaceAddr);
    }
    return verifyRet;
}

int main()
{
    int32_t deviceId = 0;
    StreamPtr stream(nullptr, aclrtDestroyStream);
    bool initialized = false;
    bool deviceSet = false;
    auto ret = Init(deviceId, stream, initialized, deviceSet);
    CHECK_RET(ret == 0, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    // Small C_out (kept whole), medium, and wide C_out.
    int32_t failed = 0;
    failed += (RunOneCase(deviceId, stream, 1024, 512, 3, 64, 1) == 0) ? 0 : 1;
    failed += (RunOneCase(deviceId, stream, 4096, 1024, 3, 64, 1) == 0) ? 0 : 1;
    failed += (RunOneCase(deviceId, stream, 1024, 256, 5, 128, 2) == 0) ? 0 : 1;
    // C_out > kNStayWhole(1024) forces the N axis to be split into several tiles, which is the
    // only path where the GEMM's B/C row stride (orgN) differs from a tile's width.
    failed += (RunOneCase(deviceId, stream, 512, 256, 3, 2048, 1) == 0) ? 0 : 1;

    aclrtResetDevice(deviceId);
    aclFinalize();
    if (failed > 0) {
        LOG_PRINT("%d case(s) FAILED\n", failed);
        return 1;
    }
    LOG_PRINT("all cases passed\n");
    return 0;
}
